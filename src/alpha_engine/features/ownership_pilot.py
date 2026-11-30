"""Outcome-blind Form 13F snapshots and historical CUSIP breadth feasibility."""
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zoneinfo import ZoneInfo
import gzip
import json
import shutil
import subprocess

import duckdb
import exchange_calendars as xc
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.ownership_archive import normalize_archive, submissions_metadata, digest_file, _copy
from alpha_engine.features.ownership_evidence import dated_name, normalized_company, parse_official_list, sec_common_class
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.return_labels import plan_window
from alpha_engine.features.source import grid

TZ=ZoneInfo("America/New_York")


def statutory_deadline(period):
    due=period+timedelta(days=45)
    holidays={x.date() for x in USFederalHolidayCalendar().holidays(str(due),str(due+timedelta(days=7)))}
    while due.weekday()>=5 or due in holidays:
        due+=timedelta(days=1)
    return due


def schedule(periods, processing_sessions):
    calendar=xc.get_calendar("XNYS",start=str(min(periods)),end=str(max(periods)+timedelta(days=110)))
    output={}
    for period in periods:
        deadline=statutory_deadline(period)
        month=deadline.replace(day=1)
        while True:
            decision=calendar.date_to_session(month,"next")
            if decision.date()>deadline:
                break
            month=(month+timedelta(days=32)).replace(day=1)
        prior=decision
        for _ in range(processing_sessions):
            prior=calendar.previous_session(prior)
        cutoff=datetime.combine(prior.date(),time.min,TZ)
        output[period]={"deadline":deadline,"decision_session":decision.date(),
                        "decision_at":calendar.session_open(decision).to_pydatetime()+timedelta(microseconds=1),
                        "cutoff":cutoff}
    return output


def report_chain(rows):
    """Recover one complete holdings report and the active additions as of one cutoff."""
    rows=sorted(rows,key=lambda r:(r["acceptance_at"],r["accession"]))
    if not rows or any(r["report_type"]!="13F HOLDINGS REPORT" for r in rows):
        return "notice_or_combination",[]
    if len({r["manager_number"] for r in rows})!=1 or not rows[0]["manager_number"]:
        return "manager_identifier_missing_or_inconsistent",[]
    first=rows[0]
    if first["submission_type"]!="13F-HR" or first["amendment_type"] or first["is_amendment"]=="Y":
        return "missing_original",[]
    active=[first]
    for next_number,r in enumerate(rows[1:],1):
        if r["submission_type"]!="13F-HR/A" or r["amendment_number"]!=next_number:
            return "amendment_chain_ambiguous",[]
        if r["amendment_type"]=="RESTATEMENT":
            active=[r]
        elif r["amendment_type"]=="NEW HOLDINGS":
            active.append(r)
        else:
            return "unknown_amendment_type",[]
    return None, active


def completed_partitions(raw,processed,settings,policy):
    output={}
    for archive in policy["pilot_filing_archives"]:
        p=raw/f"{archive}_form13f.zip"
        receipt=json.loads(p.with_suffix(".json").read_text())
        loc=processed/archive
        output[archive]=normalize_archive(p,receipt,loc,settings,policy)
        total=sum(f.stat().st_size for directory in (processed,raw) for f in directory.rglob("*") if f.is_file())
        if total>policy["persistent_growth_max_bytes"]:
            raise ValueError("Measured 13F persistence exceeded the registered disk cap")
    return output


def dictionary_rows(db, sql, parameters=None):
    query=db.execute(sql,parameters or [])
    names=[x[0] for x in query.description]
    return [dict(zip(names,row,strict=True)) for row in query.fetchall()]


def _views(db, root, partitions, periods):
    paths={kind:[str(root/q/(kind+".parquet")) for q in partitions]
           for kind in ("holdings","filings","other_managers","included_managers")}
    periods_sql=",".join(f"DATE '{p.isoformat()}'" for p in periods)
    for kind, paths_for_kind in paths.items():
        escaped="["+",".join("'"+p.replace("'","''")+"'" for p in paths_for_kind)+"]"
        db.execute(f"CREATE TEMP VIEW {kind} AS SELECT * FROM read_parquet({escaped}, union_by_name=true)")
    db.execute(f"""CREATE TEMP VIEW scoped_filings AS SELECT * FROM filings
                   WHERE report_period IN ({periods_sql})""")


def filing_quality(db):
    return {row["accession"]:row for row in dictionary_rows(db,"""
        SELECT h.accession, count(*) AS rows, sum(h.reported_value) AS raw_value,
               count(*) FILTER (WHERE upper(coalesce(discretion,''))<>'SOLE') AS shared_or_unknown,
               count(*) FILTER (WHERE nullif(trim(other_manager_sequence),'') IS NOT NULL) AS tagged_other,
               count(*) - count(DISTINCT (cusip,issuer_name,security_class,reported_value,reported_amount,
                   amount_type,put_call,discretion,other_manager_sequence,voting_sole,voting_shared,voting_none)) AS exact_repeat_rows,
               count(*) FILTER (WHERE upper(amount_type)='SH' AND put_call IS NULL AND reported_amount>0) AS long_share_rows,
               count(*) FILTER (WHERE put_call IS NOT NULL) AS option_rows,
               count(*) FILTER (WHERE upper(amount_type)='PRN') AS principal_rows
        FROM holdings h JOIN scoped_filings f USING (accession) GROUP BY h.accession
    """)}


def manager_snapshots(filings, sec_clocks, timing, quality, edges, risky_overlaps):
    selected, reports={},{}
    for p,flags in timing.items():
        cutoff=flags["cutoff"]
        by_cik=defaultdict(list)
        missing=set()
        dismissed=Counter()
        manager_ids=defaultdict(set)
        edge_sources=set()
        edge_ciks=set()
        edge_numbers=set()
        for f in filings:
            if f["report_period"]!=p:
                continue
            if f["filed_on"]>=cutoff.date():
                dismissed["filed_at_or_after_processing_cutoff"]+=1
                continue
            clock=sec_clocks.get(f["accession"])
            if not clock or clock["filed_on"]!=f["filed_on"]:
                missing.add(f["manager_cik"])
                dismissed["missing_or_conflicting_acceptance"]+=1
                continue
            if clock["acceptance_at"]>=cutoff:
                dismissed["accepted_at_or_after_processing_cutoff"]+=1
                continue
            f={**f,"acceptance_at":clock["acceptance_at"]}
            by_cik[f["manager_cik"]].append(f)
            if f["manager_number"]:
                manager_ids[f["manager_number"]].add(f["manager_cik"])
            for e in edges.get(f["accession"],[]):
                edge_sources.add(f["manager_cik"])
                if e["manager_cik"]:
                    edge_ciks.add(e["manager_cik"])
                if e["manager_number"]:
                    edge_numbers.add(e["manager_number"])
        retained={}
        for cik, group in sorted(by_cik.items()):
            if cik in missing:
                dismissed["manager_period_with_missing_clock"]+=1
                continue
            why, active=report_chain(group)
            if not why:
                number=active[0]["manager_number"]
                if len(manager_ids[number])!=1:
                    why="manager_number_collision"
                elif cik in edge_ciks or cik in edge_sources or number in edge_numbers:
                    why="explicit_other_manager_relationship"
                else:
                    why=complete_chain(active,quality,risky_overlaps)
            if why:
                dismissed[why]+=1
                continue
            retained[(cik,active[0]["manager_number"])]=active
        selected[p]=retained
        reports[p]={"deadline":flags["deadline"],"decision_session":flags["decision_session"],
                    "decision_at":flags["decision_at"],"acceptance_proxy_cutoff":cutoff,
                    "manager_ciks_before_screen":len(by_cik),"manager_without_complete_clock":len(missing),
                    "complete_standalone_managers":len(retained),
                    "active_accessions":sum(map(len,retained.values())),
                    "active_restated":sum(a[0]["amendment_type"]=="RESTATEMENT" for a in retained.values()),
                    "active_with_new_holdings":sum(len(a)>1 for a in retained.values()),
                    "latest_admitted_acceptance":max((f["acceptance_at"] for a in retained.values() for f in a),default=None),
                    "exclusions":dict(dismissed)}
    return selected,reports


def complete_chain(active,quality,risky_overlaps):
    for f in active:
        q=quality.get(f["accession"],{})
        if (f["included_manager_count"] not in (0,None) or q.get("tagged_other",0)
            or q.get("shared_or_unknown",0)):
            return "included_or_shared_discretion"
        if ((f["confidential_omitted"] or "").upper()=="Y" or (f["confidential_release"] or "").upper()=="Y"
            or f["confidential_release_date"] is not None):
            return "confidential_treatment_or_release"
        if f["cover_period"]!=f["report_period"] or not q.get("rows") or not q.get("long_share_rows"):
            return "incomplete_or_empty_holdings_report"
        if f["summary_entries"]!=q["rows"] or f["summary_value"]!=q["raw_value"]:
            return "holdings_count_or_value_mismatch"
        if q["exact_repeat_rows"]:
            return "duplicate_exact_holdings_rows"
        if f["amendment_type"]=="NEW HOLDINGS" and any(
            (f["accession"],old["accession"]) in risky_overlaps for old in active if old["acceptance_at"]<f["acceptance_at"]
        ):
            return "addition_overlaps_active_position"
    return None


def duplicate_additions(db):
    """Detect same security/type in an additive amendment and an earlier period filing."""
    return set(db.execute("""
        WITH added AS (SELECT accession,manager_cik,report_period FROM scoped_filings WHERE amendment_type='NEW HOLDINGS')
        SELECT DISTINCT a.accession,b.accession
        FROM added a JOIN scoped_filings b USING (manager_cik,report_period)
        JOIN holdings a_hold ON a_hold.accession=a.accession
        JOIN holdings b_hold ON b_hold.accession=b.accession AND b_hold.cusip=a_hold.cusip
                              AND b_hold.amount_type=a_hold.amount_type
                              AND b_hold.put_call IS NOT DISTINCT FROM a_hold.put_call
        WHERE a.accession<>b.accession
    """).fetchall())


def read_list(raw, receipt):
    url=receipt["source_url"]
    compressed=raw/"official_documents"/f"{sha256(url.encode()).hexdigest()}.gz"
    with gzip.open(compressed,"rb") as handle:
        handle.readline()
        original=handle.read()
    if sha256(original).hexdigest()!=receipt["payload_sha256"]:
        raise ValueError("Official 13(f) securities list did not match its receipt")
    pdf_text=subprocess.run(["pdftotext","-layout","-","-"],input=original,check=True,capture_output=True).stdout.decode("utf-8")
    claims=parse_official_list(pdf_text)
    if len(claims)<1000:
        raise ValueError("The official 13(f) list lacks sufficient parseable CUSIP rows")
    return claims


def load_universe(data):
    props=pq.read_table(data/"reports/phase5d/development_features_3000.parquet",
                        columns=["security_id","cik","decision_session","momentum_formation_supported","path_60"])
    rows=props.to_pylist()
    stable=defaultdict(set)
    for r in rows:
        stable[r["cik"]].add(r["security_id"])
    intervals=json.loads((data/"reports/phase5d/recovered_bookends.json").read_text())["intervals"]
    intervals=[i for i in intervals if i["security_id"] in stable[i["cik"]]]
    return stable,intervals,rows


def form4_aliases(data, ciks):
    """Use already retained contemporaneous subject-issuer CIK and trading symbol evidence."""
    with duckdb.connect(str(data/"event_intelligence/insider.duckdb"),read_only=True,config={"threads":1}) as db:
        years=dictionary_rows(db,"""
           SELECT f.issuer_cik, f.issuer_name, upper(f.ticker) AS ticker, f.filing_date,
                  f.accession, s.sha256 AS source_sha256
           FROM filings f JOIN sources s USING (source_id)
           WHERE f.issuer_cik IN (SELECT unnest(?::BIGINT[]))
             AND f.filing_date>=DATE '2017-07-01' AND f.filing_date<DATE '2019-04-01'
             AND length(trim(f.ticker)) BETWEEN 1 AND 8
        """,[sorted(ciks)])
    result=defaultdict(list)
    for i in years:
        result[i["issuer_cik"]].append(i)
    return result


def advisory_map(period, cutoff, official, stable, intervals, historical_forms, names):
    aliases=defaultdict(set)
    for interval in intervals:
        sid,cik,ticker=interval["security_id"],interval["cik"],interval["symbol"]
        cls=interval["first"]["share_class"]
        if cls!=interval["last"]["share_class"]:
            continue
        dated=[f for f in historical_forms[cik] if f["ticker"]==ticker and
               abs((f["filing_date"]-period).days)<=120 and f["filing_date"]<cutoff.date()]
        if not dated:
            continue
        for issuer in {f["issuer_name"] for f in dated} | {n for n,_ in dated_name(names.get(cik,{}),period)}:
            if clean:=normalized_company(issuer):
                aliases[(clean,cls)].add(sid)
    guesses={}
    ambiguous_cusips=set()
    for cusip, claims in official.items():
        if len(claims)>1:
            if any(x in aliases for x in claims):
                ambiguous_cusips.add(cusip)
            continue
        (claim,)=claims
        hits=aliases.get(claim,set())
        if len(hits)>1:
            ambiguous_cusips.add(cusip)
        elif hits:
            guesses[cusip]=(next(iter(hits)),claim[1])
    cusips_by_security=defaultdict(list)
    for cusip,(sid,cls) in guesses.items():
        cusips_by_security[sid].append(cusip)
    ambiguous_sids={sid for sid,x in cusips_by_security.items() if len(x)>1}
    for sid in ambiguous_sids:
        for cusip in cusips_by_security[sid]:
            guesses.pop(cusip)
            ambiguous_cusips.add(cusip)
    population=set().union(*stable.values())
    return guesses,{"supported_advisory_issues":len({v[0] for v in guesses.values()}),
                    "ambiguous_securities_with_multiple_cusips":len(ambiguous_sids),
                    "ambiguous_cusip_candidates":len(ambiguous_cusips),
                    "unresolved_or_unassigned_issues":len(population)-len(guesses)-len(ambiguous_sids),
                    "official_list_common_cusips":len(official)}


def _verified_controls(controls, prior, current, cutoffs, by_period, historical_forms):
    verified=[]
    for c in controls:
        if not all(o["passed"] for o in c["observations"]):
            continue
        evidence=sorted(c["observations"],key=lambda x:x["period_end"])
        approved_at=datetime.fromisoformat(evidence[-1]["acceptance_at"])
        first_accepted=datetime.fromisoformat(evidence[0]["acceptance_at"])
        if (approved_at>=cutoffs[current]["cutoff"] or first_accepted>=cutoffs[prior]["cutoff"]
            or date.fromisoformat(evidence[0]["period_end"])>prior or date.fromisoformat(evidence[-1]["period_end"])<current):
            continue
        for p in (prior,current):
            if c["cusip"] not in by_period[p]:
                break
            ds=[x for x in historical_forms[c["issuer_cik"]] if x["ticker"]==c["ticker"]
                and abs((x["filing_date"]-p).days)<=120 and x["filing_date"]<cutoffs[p]["cutoff"].date()]
            if not ds:
                break
        else:
            a,b=(by_period[p][c["cusip"]] for p in (prior,current))
            if a==b and a[1]==c["class"]:
                verified.append(c["cusip"])
    return set(verified)


def position_coverage(db, selected, cutoffs, guesses, control_cases, historical_forms, derived, *,
                      verified_by_period=None, classify=sec_common_class):
    # An active accession can appear in one reporting snapshot only.
    activity=[{"report_period":p,"manager":f"{key[0]}:{key[1]}","accession":f["accession"],
               "acceptance_at":f["acceptance_at"],"manager_value_scale":f["usd_value_multiplier"]}
              for p,by_manager in selected.items() for key,chain in by_manager.items() for f in chain]
    if not activity:
        raise ValueError("There are no reproducible, comparable reporting managers")
    portfolio_totals={}
    lookup={}
    for period, managers in selected.items():
        for (cik,number),chain in managers.items():
            manager=f"{cik}:{number}"
            portfolio_totals[(period,manager)]=sum(r["summary_value"]*r["usd_value_multiplier"] for r in chain)
            lookup.update({r["accession"]:(period,manager,r["usd_value_multiplier"]) for r in chain})
    candidate_cusips=sorted({c for entries in guesses.values() for c in entries})
    position_schema=pa.schema([("report_period",pa.date32()),("manager",pa.string()),("cusip",pa.string()),
                               ("security_id",pa.string()),("reported_shares",pa.int64()),("reported_value_usd",pa.int64()),
                               ("manager_portfolio_weight",pa.float64())])
    individual=derived/"standalone_candidate_positions.parquet"
    classes={}
    with pq.ParquetWriter(individual,position_schema,compression="zstd") as writer:
        for part in sorted(derived.parent.glob("20*q?/holdings.parquet")):
            kept={}
            cursor=db.execute("""
                SELECT accession,cusip,security_class,reported_amount,reported_value
                FROM read_parquet(?)
                WHERE accession IN (SELECT unnest(?::VARCHAR[]))
                 AND cusip IN (SELECT unnest(?::VARCHAR[]))
                 AND upper(amount_type)='SH' AND nullif(trim(put_call),'') IS NULL
                 AND reported_amount>0 AND upper(discretion)='SOLE' AND nullif(trim(other_manager_sequence),'') IS NULL
            """,[str(part),list(lookup),candidate_cusips])
            for batch in cursor.fetch_record_batch(20000):
                vals=[column.to_pylist() for column in batch.columns]
                for accession,cusip,cls,shares,value in zip(*vals,strict=True):
                    period,manager,scale=lookup[accession]
                    target=guesses[period].get(cusip)
                    if cls not in classes:
                        classes[cls]=classify(cls)
                    if target is not None and target[1]==classes[cls]:
                        entry=kept.setdefault((period,manager,cusip,target[0]),[0,0])
                        entry[0]+=shares
                        entry[1]+=value*scale
            writer.write_table(pa.Table.from_pylist([{"report_period":period,"manager":manager,"cusip":cusip,
                    "security_id":sid,"reported_shares":shares,"reported_value_usd":value,
                    "manager_portfolio_weight":value/portfolio_totals[(period,manager)] if portfolio_totals[(period,manager)] else None}
                    for (period,manager,cusip,sid),(shares,value) in sorted(kept.items())],schema=position_schema))
    db.execute("CREATE TEMP VIEW positions AS SELECT * FROM read_parquet("+ "'"+str(individual).replace("'","''")+"')")
    summary=[]
    all_features=[]
    for prior,current in zip(sorted(selected),sorted(selected)[1:]):
        joint=set(selected[prior])&set(selected[current])
        equal={c:x for c,x in guesses[current].items() if guesses[prior].get(c)==x}
        verified=(_verified_controls(control_cases,prior,current,cutoffs,guesses,historical_forms)
                  if verified_by_period is None else verified_by_period.get(current,set()))
        candidates=pa.Table.from_pylist([{"cusip":c,"security_id":v[0],"mapping_grade":
                                        "verified_dated" if c in verified else "supported_advisory"}
                                       for c,v in equal.items()],
                                       schema=pa.schema([("cusip",pa.string()),("security_id",pa.string()),
                                                         ("mapping_grade",pa.string())]))
        managers=pa.Table.from_pydict({"manager":pa.array([f"{k[0]}:{k[1]}" for k in sorted(joint)],type=pa.string())})
        db.register("pair_candidates",candidates)
        db.register("continuing",managers)
        try:
            values=dictionary_rows(db,"""
                WITH a AS (SELECT p.manager,p.cusip, sum(p.reported_value_usd)::HUGEINT AS reported_value_usd,
                                sum(p.manager_portfolio_weight) AS manager_portfolio_weight
                              FROM positions p SEMI JOIN continuing m USING(manager)
                              WHERE p.report_period=? GROUP BY p.manager,p.cusip),
                     b AS (SELECT p.manager,p.cusip, sum(p.reported_value_usd)::HUGEINT AS reported_value_usd,
                                sum(p.manager_portfolio_weight) AS manager_portfolio_weight
                              FROM positions p SEMI JOIN continuing m USING(manager)
                              WHERE p.report_period=? GROUP BY p.manager,p.cusip),
                     pairs AS (
                        SELECT coalesce(a.cusip,b.cusip) cusip,a.manager IS NOT NULL held_before,b.manager IS NOT NULL held_after,
                               b.manager_portfolio_weight,b.reported_value_usd
                        FROM a FULL OUTER JOIN b USING (manager,cusip)
                     )
                SELECT c.security_id,c.mapping_grade,
                       count(*) FILTER (WHERE p.held_before) AS n_previous,
                       count(*) FILTER (WHERE p.held_after) AS n_current,
                       count(*) FILTER (WHERE p.held_before AND p.held_after) AS n_persistent,
                       count(*) FILTER (WHERE p.held_after AND NOT p.held_before) AS n_new_reported,
                       count(*) FILTER (WHERE p.held_before AND NOT p.held_after) AS n_no_longer_reported,
                       avg(p.manager_portfolio_weight) AS mean_manager_portfolio_weight,
                       sum(p.reported_value_usd::DOUBLE * p.reported_value_usd::DOUBLE) /
                            nullif(sum(p.reported_value_usd)::DOUBLE ^ 2,0) AS holder_value_weight_hhi
                FROM pair_candidates c LEFT JOIN pairs p USING (cusip)
                GROUP BY c.security_id,c.mapping_grade ORDER BY c.security_id
            """,[prior,current])
        finally:
            db.unregister("continuing")
            db.unregister("pair_candidates")
        for r in values:
            r.update(previous_period=prior,report_period=current,decision_session=cutoffs[current]["decision_session"],
                     continuing_managers=len(joint),trade_interpretation="reported_position_only",
                     breadth_change=(r["n_current"]-r["n_previous"])/len(joint) if joint else None,
                     current_breadth=r["n_current"]/len(joint) if joint else None,
                     share_change_split_compatible=None)
        all_features.extend(values)
        valid=[r for r in values if r["mapping_grade"]=="verified_dated"]
        advisory=[r for r in values if r["mapping_grade"]=="supported_advisory"]
        summary.append({"previous_period":prior,"report_period":current,"decision_session":cutoffs[current]["decision_session"],
                        "continuing_managers":len(joint),"prior_only_managers":len(set(selected[prior])-joint),
                        "current_only_managers":len(set(selected[current])-joint),
                        "paired_advisory_names":len(advisory),"paired_verified_names":len(valid),
                        "advisory_names_with_reported_holding":sum(bool(x["n_current"] or x["n_previous"]) for x in advisory),
                        "verified_names_with_reported_holding":sum(bool(x["n_current"] or x["n_previous"]) for x in valid),
                        "verified_current_observations":sum(x["n_current"] for x in valid),
                        "verified_prior_observations":sum(x["n_previous"] for x in valid),
                        "advisory_names_nonzero_breadth_change":sum(bool(x["breadth_change"]) for x in advisory),
                        "verified_names_nonzero_breadth_change":sum(bool(x["breadth_change"]) for x in valid),
                        "verified_positions_with_share_change_adjustments":0,"verified_match_to_price_structure":0})
    pq.write_table(pa.Table.from_pylist(all_features),derived/"breadth_coverage.parquet",compression="zstd")
    pq.write_table(pa.Table.from_pylist(activity),derived/"active_filing_vintages.parquet",compression="zstd")
    return summary,all_features


def research_capacity(rows, features, policy, timing):
    """Count structural paths only, with no numerical prices or returns."""
    start=date.fromisoformat(policy["development_start"])
    lock=date.fromisoformat(policy["holdout_start"])
    calendar=grid(start-timedelta(days=5),lock)
    coverage=defaultdict(lambda:{"formations":0,"eligible_paths":0})
    lookup={}
    for row in rows:
        if start<=row["decision_session"]<lock and row["momentum_formation_supported"]:
            d=coverage[row["decision_session"]]
            d["formations"]+=1
            d["eligible_paths"]+=row["path_60"]
            lookup[(row["decision_session"],row["security_id"])]=row["path_60"]
    overlaps=[]
    for f in features:
        key=(f["decision_session"],f["security_id"])
        if f["mapping_grade"]=="verified_dated" and key in lookup:
            overlaps.append((key[0],lookup[key]))
    possible=Counter(d for d,eligible in overlaps if eligible)
    selected=[plan_window(calendar,d,policy["target_sessions"]) for d,n in possible.items() if n>=policy["minimum_marked_names"]]
    selected=[w for w in selected if w.mature]
    calendar_dates={r["decision_session"] for r in timing.values()}
    all_quarters=[date(y,m,d) for y in range(start.year-1,lock.year) for m,d in ((3,31),(6,30),(9,30),(12,31))
                  if start-timedelta(days=7)<=date(y,m,d)<lock or date(y,m,d)==date(start.year-1,12,31)]
    upper=[plan_window(calendar,x["decision_session"],policy["target_sessions"])
           for x in schedule(all_quarters,policy["processing_sessions"]).values() if x["decision_session"] in coverage
           and coverage[x["decision_session"]]["eligible_paths"]>=policy["minimum_marked_names"]]
    upper=[w for w in upper if w.mature]
    return {"pilot_dates_in_development_matrix":len(calendar_dates & coverage.keys()),
            "verified_momentum_formations":len(overlaps),"verified_compatible_60_session_paths":sum(possible.values()),
            "eligible_research_dates":len(selected),"eligible_disjoint_holds":disjoint_count(selected),"outcome_rows_read":0,
            "potential_quarterly_dates_before_verifying_ownership":[{"date":w.decision,"market_only_paths":coverage[w.decision]["eligible_paths"]} for w in upper],
            "potential_disjoint_quarterly_holds_before_verifying_ownership":disjoint_count(upper)}


def reported_counts(db, filings, quality, clocks, periods):
    number_has_claim=defaultdict(set)
    for f in filings:
        if f["manager_number"]:
            number_has_claim[f["manager_number"]].add(f["manager_cik"])
    coverage={}
    for p in periods:
        group=[f for f in filings if f["report_period"]==p]
        count=Counter(f["submission_type"] for f in group)
        amend=Counter(f["amendment_type"] for f in group if f["amendment_type"])
        q=[quality[f["accession"]] for f in group if f["accession"] in quality]
        coverage[p.isoformat()]={"filings":len(group),"manager_ciks":len({f["manager_cik"] for f in group}),
                                 "original_holdings_and_notices":count["13F-HR"]+count["13F-NT"],
                                 "form_counts":dict(count),"amendment_types":dict(amend),
                                 "holdings_rows":sum(v["rows"] for v in q),
                                 "option_rows":sum(v["option_rows"] for v in q),"principal_rows":sum(v["principal_rows"] for v in q),
                                 "duplicate_exact_rows":sum(v["exact_repeat_rows"] for v in q),
                                 "accession_acceptance_from_submissions":sum(f["accession"] in clocks for f in group),
                                 "acceptance_filing_date_agreement":sum(clocks.get(f["accession"],{}).get("filed_on")==f["filed_on"]
                                                                      for f in group),
                                 "confidential_omission_flags":sum(f["confidential_omitted"]=="Y" for f in group),
                                 "has_shared_or_unknown_discretion":sum(bool(v["shared_or_unknown"]) for v in q)}
    return coverage,{"file_numbers_shared_by_multiple_ciks_any_pilot_date":sum(len(x)>1 for x in number_has_claim.values()),
                     "all_other_manager_links":db.execute("SELECT count(*) FROM other_managers JOIN scoped_filings USING(accession)").fetchone()[0],
                     "all_included_manager_links":db.execute("SELECT count(*) FROM included_managers JOIN scoped_filings USING(accession)").fetchone()[0]}


def run_pilot(settings,policy,raw,processed,reports,started):
    archives=completed_partitions(raw,processed,settings,policy)
    acquired=json.loads((reports/"acquisition.json").read_text())
    controls_path=reports/"identity_controls.json"
    controls=json.loads(controls_path.read_text())["cases"] if controls_path.is_file() else []
    supplemental=reports/"identity_sample_audit.json"
    if supplemental.is_file():
        evidence=json.loads(supplemental.read_text())
        plan=json.loads((reports/"identity_sample_registration.json").read_text())
        expected={c["security_id"]:[o["url"] for o in c["observations"]] for c in plan["cases"]}
        for c in evidence["cases"]:
            if [o["url"] for o in c["observations"]]!=expected[c["security_id"]][:len(c["observations"])]:
                raise ValueError("The supplemental CUSIP source differs from its fixed sample")
            if c["all_controls_passed"]:
                for o in c["observations"]:
                    archive=raw/"official_documents"/f"{sha256(o['url'].encode()).hexdigest()}.gz"
                    with gzip.open(archive,"rb") as handle:
                        handle.readline()
                        if sha256(handle.read()).hexdigest()!=o["source"]["payload_sha256"]:
                            raise ValueError("A retained identity original differs from its verified contents")
                controls.append(c)
    periods=[date.fromisoformat(v) for v in policy["reporting_quarters"]]
    dates=schedule(periods,policy["processing_sessions"])
    if [str(v["deadline"]) for v in dates.values()]!=policy["published_deadlines"]:
        raise ValueError("Computed filing deadlines differ from the published historical due dates")
    original_list={date.fromisoformat(r["reporting_period"]):read_list(raw,r["payload"]) for r in acquired["lists"]}
    stable,intervals,market=load_universe(settings.data_dir)
    historical_forms=form4_aliases(settings.data_dir,set(stable))
    published=processed/"pilot"
    published.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="alpha-13f-spill-") as spill, TemporaryDirectory(dir=processed) as stage, duckdb.connect(config={
            "threads":settings.storage.threads,"memory_limit":f"{settings.storage.memory_mib}MiB",
            "max_temp_directory_size":f"{settings.storage.temp_limit_mib}MiB", "temp_directory":spill,
            "preserve_insertion_order":False}) as db:
        derived=Path(stage)
        _views(db,processed,archives,periods)
        filings=dictionary_rows(db,"SELECT * FROM scoped_filings ORDER BY accession")
        if len(filings)!=len({f["accession"] for f in filings}):
            raise ValueError("Filing archives overlap in accession keys")
        accession_ciks=defaultdict(set)
        for f in filings:
            accession_ciks[f["manager_cik"]].add(f["accession"])
        source=settings.data_dir/"raw/sec_bulk/filings.zip"
        metadata_source_hash=json.loads(source.with_suffix(".json").read_text())["sha256"]
        if digest_file(source)!=metadata_source_hash:
            raise ValueError("Local SEC submissions archive failed integrity check")
        clock,names=submissions_metadata(source,accession_ciks,stable,min(f["filed_on"] for f in filings),
                                         max(f["filed_on"] for f in filings))
        pq.write_table(pa.Table.from_pylist([{"accession":f["accession"],
                        "observed_acceptance_proxy_at":clock.get(f["accession"],{}).get("acceptance_at"),
                        "submissions_filing_date":clock.get(f["accession"],{}).get("filed_on"),
                        "submissions_member":clock.get(f["accession"],{}).get("source_member"),
                        "submissions_archive_sha256":metadata_source_hash} for f in filings]),
                       derived/"filing_clocks.parquet",compression="zstd")
        actual=filing_quality(db)
        if len(actual) > len(filings):
            raise ValueError("Normalized holdings lack scoped filing keys")
        counts,duplicates=reported_counts(db,filings,actual,clock,periods)
        edges=defaultdict(list)
        for r in dictionary_rows(db,"""
             WITH links AS (SELECT accession,manager_cik,manager_number FROM other_managers
                             UNION ALL SELECT accession,manager_cik,manager_number FROM included_managers)
             SELECT l.* FROM links l JOIN scoped_filings f USING(accession)
        """):
            edges[r["accession"]].append(r)
        overlap=duplicate_additions(db)
        duplicates["overlapping_accession_pairs_for_additions"]=len(overlap)
        snapshots,snapshot_stats=manager_snapshots(filings,clock,dates,actual,edges,overlap)
        if any(f["acceptance_at"]>=dates[p]["cutoff"] for p,managers in snapshots.items() for chain in managers.values() for f in chain):
            raise ValueError("An active source crossed its quarterly cutoff")
        mappings,coverage={},{}
        for period in periods:
            guesses,graded=advisory_map(period,dates[period]["cutoff"],original_list[period],stable,intervals,historical_forms,names)
            mappings[period]=guesses
            coverage[period.isoformat()]=graded
        summary,features=position_coverage(db,snapshots,dates,mappings,controls,historical_forms,derived)
        for artifact in derived.glob("*.parquet"):
            artifact.replace(published/artifact.name)
    capacity=research_capacity(market,features,policy,dates)
    verified_control_cases=sum(all(o["passed"] for o in r["observations"]) for r in controls)
    mapping_eligible=all(x["paired_verified_names"]>=policy["minimum_marked_names"] for x in summary)
    verified_sector_upper_bound=min(x["paired_verified_names"] for x in summary)
    sector_gate="too_few_verified_issues" if verified_sector_upper_bound<policy["minimum_verified_sector_count"] else "dated_sectors_unverified"
    growth={k:sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            for k,p in (("raw",raw),("processed",processed),("reports",reports))}
    total=sum(growth.values())
    gates={"reproducible_acceptance_cutoffs":True,
           "manager_completeness":all(x["continuing_managers"]>=policy["minimum_continuing_managers"] for x in summary),
           "verified_identity_sample":verified_control_cases>=policy["minimum_verified_identity_validation_cases"],
           "cross_sectional_verified_population":mapping_eligible,
           "verified_historical_sector_diversity":False,
           "storage_and_free_disk":total<=policy["persistent_growth_max_bytes"] and shutil.disk_usage(raw).free>=policy["minimum_free_bytes"]}
    result={"study_status":"structural_pilot_complete","archives":list(archives),
            "archive_totals":{"filings":sum(r["filings"] for r in archives.values()),
                              "holdings":sum(r["holding_rows"] for r in archives.values()),
                              "raw_zip_bytes":sum(r["source_bytes"] for r in archives.values())},
            "target_reporting_periods":counts,"distinct_manager_ciks_across_five_reporting_periods":len(accession_ciks),
            "acceptance_metadata":{"exact_acceptance_rows":len(clock),"scoped_filing_accessions":len(filings),
                                  "submissions_archive_sha256":metadata_source_hash,"proxy":"sec_edgar_acceptance_datetime"},
            "dedup_risks":duplicates,"snapshot_counts":{str(k):v for k,v in snapshot_stats.items()},
            "conditional_universe_issues":len(set().union(*stable.values())),
            "dated_form4_evidence_issuers":sum(bool(v) for v in historical_forms.values()),
            "original_identity_control_cases_exact":verified_control_cases,
            "stage2_bookends_before_first_pilot_decision":
                sum(date.fromisoformat(r["first"]["day"])<=min(x["decision_session"] for x in dates.values()) for r in intervals),
            "mapping_by_period":coverage,"breadth_change_quarters":summary,"research_capacity":capacity,
            "verified_sector_diversity_upper_bound_at_thinnest_pair":verified_sector_upper_bound,
            "sector_gate_evidence":sector_gate,
            "gates_for_expansion":gates,"historical_expansion_authorized_by_evidence":all(gates.values()),
            "historical_predictive_evaluation_performed":False,"holdout_prices_read":False,
            "numerical_price_outcomes_accessed":False,"historical_expansion_archives_acquired":0,
            "sys_resources":{"logical_storage_bytes_before_result":growth,"available_disk_bytes":shutil.disk_usage(raw).free,
                             "peak_rss_bytes":peak_rss_bytes(),"runtime_seconds":round(perf_counter()-started,3),
                             "provider_requests":0,"financial_cost_usd":0}}
    save_json(reports/"pilot_results.json",result)
    return result
