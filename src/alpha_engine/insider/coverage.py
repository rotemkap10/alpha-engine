"""Phase 4B eligibility accounting. Market projections are limited to predecision gates."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from time import perf_counter
import json
import re

import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.source import grid
from alpha_engine.insider import readiness
from alpha_engine.insider.ledger import LOCK_DATE, database, query
from alpha_engine.insider.rules import NY, NOT_SENIOR, SENIOR, combine_purchases, senior_officer


def cohort(store, data_dir):
    ids = json.loads((data_dir / "reports/phase1d_alpaca_cohort.json").read_bytes())
    return store.query("""
        SELECT cik,ticker,security_id FROM securities_master
        WHERE NOT benchmark AND security_type='common_stock'
          AND security_id IN (SELECT unnest(?::VARCHAR[]))
    """, [ids])


def prepare_rows(db, calendar, catalog):
    db.register("coverage_catalog", pa.Table.from_pylist(catalog))
    initial = date(2016,1,1)
    proxy_days = [initial+timedelta(days=i) for i in range((LOCK_DATE-initial).days)]
    positions = [bisect_right(calendar,datetime.combine(day,time.min,NY)) for day in proxy_days]
    db.register("coverage_sessions", pa.table({"proxy_day":proxy_days,
        "cutoff_at":[calendar[i] if i<len(calendar) else None for i in positions]}))
    invalidated, corrections, quality = readiness.amendment_index(db)
    db.register("coverage_invalidations", pa.table({
        "accession":pa.array([k[0] for k in invalidated], type=pa.string()),
        "derivative":pa.array([k[1] for k in invalidated], type=pa.bool_()),
        "source_row":pa.array([k[2] for k in invalidated], type=pa.string()),
        "expiry":pa.array([v[0] for v in invalidated.values()], type=pa.timestamp("us",tz="UTC")),
    }))
    db.register("coverage_corrections", pa.table({
        "accession":pa.array([k[0] for k in corrections], type=pa.string()),
        "derivative":pa.array([k[1] for k in corrections], type=pa.bool_()),
        "source_row":pa.array([k[2] for k in corrections], type=pa.string()),
    }))
    # Project a narrow per-record stage once. Join owner lists only in the coverage rollup.
    db.create_function("phase4b_senior",senior_officer,["VARCHAR"],"BOOLEAN")
    db.execute("""
      CREATE TEMP TABLE coverage_raw AS
      SELECT f.source_id,f.accession,f.issuer_cik,f.ticker,year(f.filing_date) AS year,
             m.cik IS NOT NULL AS represented_issuer,t.source_row,
             CASE WHEN t.derivative THEN 1
                  WHEN t.transaction_code IS DISTINCT FROM 'P' THEN 2
                  WHEN t.direct_indirect IS DISTINCT FROM 'D' THEN 3
                  WHEN t.value IS NULL OR t.price<=0 OR t.shares<=0 THEN 4
                  ELSE 5 END AS priced_stage
      FROM historical_filings f JOIN transactions t USING(source_id,accession)
      LEFT JOIN (SELECT DISTINCT cik FROM coverage_catalog WHERE cik IS NOT NULL) m ON m.cik=f.issuer_cik
      WHERE f.filing_date>=DATE '2016-01-01'
        AND (t.transaction_date IS NULL OR t.transaction_date<DATE '2023-01-01')
    """)
    db.execute("""
      CREATE TEMP TABLE coverage_early AS
      WITH priced AS (
        SELECT r.*,f.form,f.available_at,p.officer_title,p.n,p.unknown_owners,t.security_title,
               t.transaction_date,t.classification,t.acquisition_disposition,t.equity_swap,
               d.flag_available_at,i.expiry,c.accession IS NOT NULL AS corrected,
               p.accession IS NOT NULL AS canonical,clock.cutoff_at AS decision_clock
        FROM (SELECT * FROM coverage_raw WHERE priced_stage=5) r
        JOIN historical_filings f USING(source_id,accession)
        JOIN (SELECT * FROM transactions WHERE NOT derivative AND transaction_code='P') t
          USING(source_id,accession,source_row)
        LEFT JOIN panel_filings p ON p.source_id=r.source_id AND p.accession=r.accession
        LEFT JOIN duplicate_flags d USING(economic_fingerprint)
        LEFT JOIN coverage_invalidations i ON i.accession=r.accession AND NOT i.derivative AND i.source_row=r.source_row
        LEFT JOIN coverage_corrections c ON c.accession=r.accession AND NOT c.derivative AND c.source_row=r.source_row
        LEFT JOIN coverage_sessions clock ON timezone('America/New_York',f.available_at)::DATE=clock.proxy_day
      ), dispositions AS (
        SELECT *,CASE
          WHEN form NOT IN ('4','4/A') THEN 'not_form_4'
          WHEN NOT canonical THEN 'repeated_archive_accession'
          WHEN form='4/A' AND NOT corrected THEN 'unresolved_amendment_lineage'
          WHEN coalesce(decision_clock,available_at)>=flag_available_at THEN 'duplicate_already_disclosed'
          WHEN coalesce(decision_clock,available_at)>=expiry THEN 'superseded_or_ambiguous_line'
          WHEN n IS DISTINCT FROM 1 OR coalesce(unknown_owners,0)>0 THEN 'unattributed_or_joint_owners'
          WHEN classification!='verified_open_market_purchase' THEN 'open_market_evidence_unverified'
          WHEN acquisition_disposition IS DISTINCT FROM 'A' OR coalesce(equity_swap,false) THEN 'non_acquisition_or_swap'
          WHEN NOT regexp_matches(coalesce(security_title,''),'(?i)\\bcommon (stock|shares?)\\b')
            THEN 'common_issue_title_unverified'
          WHEN transaction_date IS NULL OR transaction_date<DATE '2016-01-01' THEN 'purchase_date_outside_development'
          WHEN decision_clock IS NULL OR transaction_date>CAST(timezone('America/New_York',available_at) AS DATE)
            THEN 'filing_clock_inconsistent_or_locked'
          ELSE 'admitted' END AS exclude
        FROM priced
      )
      SELECT accession,source_id,issuer_cik,ticker,year,represented_issuer,source_row,
             CASE WHEN exclude='admitted' THEN 8
                  WHEN exclude IN ('open_market_evidence_unverified','non_acquisition_or_swap','common_issue_title_unverified',
                                   'purchase_date_outside_development','filing_clock_inconsistent_or_locked') THEN 7
                  WHEN exclude='unattributed_or_joint_owners' THEN 6 ELSE 5 END AS stage,
             coalesce(phase4b_senior(officer_title),false) AS senior,
             coalesce(regexp_matches(lower(officer_title),?) AND NOT regexp_matches(lower(officer_title),?),false)
               AS legacy_senior,exclude
      FROM dispositions
      UNION ALL
      SELECT accession,source_id,issuer_cik,ticker,year,represented_issuer,source_row,priced_stage,false,false,
             CASE priced_stage WHEN 1 THEN 'derivative' WHEN 2 THEN 'not_code_p'
                               WHEN 3 THEN 'indirect_or_missing_ownership' ELSE 'invalid_price_or_shares' END
      FROM coverage_raw WHERE priced_stage<5
    """,[SENIOR,NOT_SENIOR])
    db.execute("DROP TABLE coverage_raw")
    return quality


def rollup_early(db, file):
    # Dimensions are separate marginals. Joint records appear once per distinct named owner.
    db.execute("""
      COPY (
        WITH tally AS (
          SELECT CASE WHEN grouping(year)=0 THEN 'filing_year' WHEN grouping(issuer_cik)=0 THEN 'issuer_cik'
                      ELSE 'total' END AS dimension,coalesce(year::VARCHAR,issuer_cik::VARCHAR,'all') AS key,
                 represented_issuer,stage,senior,exclude AS reason,count(*) AS records
          FROM coverage_early GROUP BY GROUPING SETS
            ((represented_issuer,stage,senior,exclude,year),(represented_issuer,stage,senior,exclude,issuer_cik),
             (represented_issuer,stage,senior,exclude))
          UNION ALL
          SELECT 'reporting_owner_cik',coalesce(o.owner_cik::VARCHAR,'unknown'),
                 e.represented_issuer,e.stage,e.senior,e.exclude,count(*)
          FROM coverage_early e LEFT JOIN
            (SELECT DISTINCT source_id,accession,owner_cik FROM owners) o USING(source_id,accession)
          GROUP BY ALL
        ) SELECT * FROM tally
      ) TO ? (FORMAT PARQUET, COMPRESSION ZSTD)
    """, [str(file)])
    return query(db, """SELECT represented_issuer,stage,senior,exclude,count(*) AS records
                         FROM coverage_early GROUP BY ALL ORDER BY 1,2,3""")


def ranked_events(rows, policy, cutoffs, strategy, *, legacy=False):
    by_owner = strategy=="A"
    senior = (lambda title: bool(re.search(SENIOR,title or "",re.I)
                                 and not re.search(NOT_SENIOR,title or "",re.I))) if legacy else senior_officer
    eligible = [r for r in rows if not by_owner or (senior(r["officer_title"]) and r["behavior"]=="opportunistic")]
    for row in eligible:
        row["decision_cutoff"] = cutoffs[row["session_index"]]
    settings = ("senior_window_sessions","senior_min_value_usd") if by_owner else (
        "cluster_window_sessions","cluster_min_value_usd")
    signals = combine_purchases(eligible, policy[settings[0]], 1, Decimal(policy[settings[1]]), by_owner=by_owner)
    grouped = defaultdict(list)
    for row in signals:
        grouped[row["security_id"],row["session_index"]].append(row)
    return eligible, grouped


def late_waterfall(rows, policy, days, cutoffs, gates, strategy, scope, *, legacy=False):
    eligible, grouped = ranked_events(rows,policy,cutoffs,strategy,legacy=legacy)
    counts = Counter()
    records = []
    blocks = set()
    for (issue,index), candidates in grouped.items():
        members = [m for signal in candidates for m in signal["member_rows"]]
        n = len({r["owner"] for r in members})
        threshold_sensitive = all(
            s["value"]-sum((r["shares"]*Decimal("0.005") for r in s["member_rows"]),Decimal(0))
            <Decimal(policy["senior_min_value_usd" if strategy=="A" else "cluster_min_value_usd"])
            for s in candidates
        )
        member_ids = {r["mapped_security_id"] for r in members}
        mapped = len(member_ids)==1 and None not in member_ids
        market_id = next(iter(member_ids)) if mapped else None
        window = gates.get((market_id,days[index]),{}) if mapped else {}
        clustered = strategy=="A" or n>=policy["cluster_distinct_owners"]
        mature = index+policy["holding_sessions"]+2<len(days)
        checks = [(10,True,""),(11,clustered,"too_few_distinct_owners"),
                  (12,mapped,"exact_issue_link_not_established_for_this_scope"),
                  (13,window.get("reference_present"),"prior_session_close_missing"),
                  (14,window.get("passed"),"liquidity_threshold_failed" if window.get("full_volume_window")
                   else "incomplete_trailing_volume_window")]
        highest, reason = 10, "advisory_mature"
        for stage,passed,failure in checks:
            if not passed:
                reason = failure
                break
            highest = stage
        if highest==14:
            counts["advisory_clock_passed"]+=1
            counts["market_window_known_at_cutoff"]+=bool(window.get("window_observed_before_cutoff"))
            counts["bulk_cent_threshold_sensitive"]+=threshold_sensitive
            if mature:
                counts["advisory_mature"]+=1
                blocks.add(index//60)
            else:
                reason="maturity_crosses_locked_boundary"
            counts["no_verified_filing_clock"]+=1
        for stage in range(10,highest+1):
            counts[str(stage)]+=1
        records.append({"scope":scope,"strategy":strategy,"issuer_cik":members[0]["issuer_cik"],
                        "owner_ciks":sorted({r["owner"] for r in members}),"year":days[index].year,
                        "decision_session":days[index],"issue_key":str(issue),"last_stage":highest,
                        "reason":reason,"advisory_identity":bool(highest>=12),
                        "known_market_window":bool(window.get("window_observed_before_cutoff")),
                        "advisory_mature":highest==14 and mature,"rounding_sensitive":threshold_sensitive})
    return {"strategy_behavior_eligible_rows":len(eligible),**{str(n):counts[str(n)] for n in range(10,18)},
            **{key:counts[key] for key in ("advisory_clock_passed","market_window_known_at_cutoff",
               "bulk_cent_threshold_sensitive","advisory_mature","no_verified_filing_clock")},
            "mature_advisory_60_session_block_occupancy":len(blocks)}, records


def audit(settings, path, output):
    start = perf_counter()
    output.mkdir(exist_ok=True,parents=True)
    policy = json.loads(readiness.CONFIG.read_bytes())
    if policy["outcomes_enabled"] or policy["historical_holdout_start"]!=str(LOCK_DATE):
        raise ValueError("Historical outcomes remain locked")
    days,_,_ = grid(date(2015,7,1),LOCK_DATE)
    cutoffs = [datetime.combine(d,time.fromisoformat(policy["historical_cutoff_et"]),NY) for d in days]
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        catalog = cohort(store,settings.data_dir)
    with database(path,settings.storage,read_only=True) as db:
        archive = query(db,"""
          SELECT year(f.filing_date) AS year,count(*) AS records,count_if(NOT t.derivative) AS nonderivative
          FROM transactions t JOIN filings f USING(source_id,accession)
          JOIN sources s USING(source_id) WHERE s.kind='archive' GROUP BY 1 ORDER BY 1
        """)
        quarters = [r[0] for r in db.execute("SELECT split_part(source_id,':',2) FROM sources WHERE kind='archive'").fetchall()]
        readiness.build_filing_panels(db)
        quality = prepare_rows(db,cutoffs,catalog)
        early = rollup_early(db,output/"transaction_coverage.parquet")
        role_deltas = query(db,"""
          SELECT represented_issuer,senior,legacy_senior,count(*) AS records FROM coverage_early
          WHERE stage>=7 GROUP BY ALL ORDER BY ALL
        """)
        evidence_detail = query(db,"""
          SELECT t.classification,coalesce(len(t.evidence_footnote_ids),0)>0 AS has_linked_footnote_ids,
                 e.represented_issuer,count(*) AS records
          FROM (SELECT * FROM coverage_early WHERE exclude='open_market_evidence_unverified') e
          JOIN panel_purchases_sales t USING(source_id,accession,source_row)
          GROUP BY ALL ORDER BY ALL
        """)
        role_detail = query(db,"""
          SELECT coalesce(o.officer,false) AS officer,coalesce(o.director,false) AS director,
                 coalesce(o.ten_percent,false) AS ten_percent,e.represented_issuer,count(*) AS records
          FROM (SELECT * FROM coverage_early WHERE stage=8) e
          JOIN panel_filings f USING(source_id,accession)
          JOIN (SELECT source_id,accession,owner_cik,bool_or(officer) AS officer,bool_or(director) AS director,
                       bool_or(ten_percent) AS ten_percent FROM owners GROUP BY 1,2,3) o
            ON o.source_id=e.source_id AND o.accession=e.accession AND o.owner_cik=f.owner_cik
          GROUP BY ALL ORDER BY ALL
        """)
        rows, metrics = readiness.behavior_and_candidates(db,quarters,cutoffs)
        audit_examples(db,output/"source_plan.json")
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        identity = readiness.advisory_identity(store,settings.data_dir,rows)
        gates = readiness.market_gates(store,rows,days,policy)
    for r in rows:
        r["mapped_security_id"] = r["security_id"]
    advisory = [r for r in rows if r["identity_status"]=="advisory"]
    found_ciks = {r["cik"] for r in catalog}
    identity_status = Counter(r["identity_status"] for r in rows)
    identity["issuer_present_without_unique_ticker_link"] = sum(
        r["issuer_cik"] in found_ciks and not r["mapped_security_id"] for r in rows)
    identity["issuer_absent_from_market_catalog"] = sum(r["issuer_cik"] not in found_ciks for r in rows)
    stages, event_details, behavior_details = {},[],[]
    panels = {"full_sec_reported_issue":[{**r,"security_id":(r["issuer_cik"],r["ticker"],
                                                            r["security_title"].strip().casefold())}
                                         for r in rows if r["ticker"] and r["issuer_cik"]],
              "represented_issue":advisory}
    for scope,panel in panels.items():
        stages[scope] = {}
        for strategy in ("A","B"):
            counts,detail = late_waterfall(panel,policy,days,cutoffs,gates,strategy,scope)
            stages[scope][strategy] = counts
            event_details.extend(detail)
        behavior_details.extend({"scope":scope,"issuer_cik":r["issuer_cik"],"owner_cik":r["owner"],
                                 "year":days[r["session_index"]].year,"accession":r["accession"],
                                 "behavior":r["behavior"],"senior_before":bool(re.search(SENIOR,r["officer_title"] or "",re.I)
                                    and not re.search(NOT_SENIOR,r["officer_title"] or "",re.I)),
                                 "senior_after":senior_officer(r["officer_title"]),"identity_status":r["identity_status"]}
                                for r in panel)
    actual_baseline,_ = late_waterfall(advisory,policy,days,cutoffs,gates,"A","represented_issue",legacy=True)
    pq.write_table(pa.Table.from_pylist(event_details),output/"event_coverage.parquet",compression="zstd")
    pq.write_table(pa.Table.from_pylist(behavior_details),output/"behavior_coverage.parquet",compression="zstd")
    early_counts = {scope:{str(stage):sum(r["records"] for r in early if r["stage"]>=stage
                     and (scope=="full_sec" or r["represented_issuer"])) for stage in range(1,9)}
                    for scope in ("full_sec","represented_issuer")}
    senior_counts = {scope:{str(stage):sum(r["records"] for r in early if r["stage"]>=stage
                     and (stage<7 or r["senior"]) and (scope=="full_sec" or r["represented_issuer"]))
                    for stage in range(1,9)} for scope in ("full_sec","represented_issuer")}
    return {"archive_context_by_year":archive,"archive_context_transaction_rows":sum(r["records"] for r in archive),
            "transaction_stages":{"B":early_counts,"A":senior_counts},"exclusive_exclusions":early,
            "clock_eligible_behavior_rows_full":dict(Counter(r["behavior"] for r in rows)),
            "clock_eligible_behavior_rows_represented_issuer":dict(Counter(r["behavior"] for r in rows
                                                                          if r["issuer_cik"] in found_ciks)),
            "clock_eligible_behavior_rows_represented_issue":dict(Counter(r["behavior"] for r in advisory)),
            "senior_behavior_rows_full":dict(Counter(r["behavior"] for r in rows if senior_officer(r["officer_title"]))),
            "senior_behavior_rows_represented_issuer":dict(Counter(r["behavior"] for r in rows
                if senior_officer(r["officer_title"]) and r["issuer_cik"] in found_ciks)),
            "identity_all_behavior_rows":{key:identity_status[key] for key in ("verified","advisory","ambiguous","unresolved")},
            "open_market_exclusion_detail":evidence_detail,"admitted_reported_roles":role_detail,
            "identity_evidence":identity,"event_stages":stages,
            "same_population_legacy_senior_role":actual_baseline,"officer_role_comparison":role_deltas,
            "changed_senior_titles":sorted({r["officer_title"] for r in rows if senior_officer(r["officer_title"])
               and re.search(NOT_SENIOR,r["officer_title"] or "",re.I)}),
            "frozen_phase4a_behavior_rows":metrics["behavior_purchase_rows"],"amendment_lineage":quality,
            "strict_historical_filing_clock_admissions":0,"numeric_outcomes_projected":False,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}


def audit_examples(db, file):
    planned = query(db,"""
      WITH pool AS (
        SELECT e.issuer_cik,e.accession,e.exclude,e.stage,e.ticker,t.transaction_date,t.shares,t.price,e.source_row,
               t.security_title,t.classification,t.evidence_footnote_ids,p.officer_title,p.owner_cik,
               CASE WHEN e.exclude='open_market_evidence_unverified' AND t.classification='ambiguous_purchase'
                           AND coalesce(len(t.evidence_footnote_ids),0)=0 THEN 'code_p_without_linked_footnote'
                    WHEN e.exclude='open_market_evidence_unverified' AND t.classification='ambiguous_purchase'
                         THEN 'code_p_with_linked_footnote'
                    WHEN e.stage>=7 AND e.senior AND NOT e.legacy_senior
                         THEN 'compound_officer_title'
                    WHEN e.exclude='unresolved_amendment_lineage' THEN 'unresolved_amendment'
                    WHEN e.exclude='unattributed_or_joint_owners' THEN 'owner_attribution' END AS stratum
        FROM coverage_early e JOIN panel_purchases_sales t USING(source_id,accession,source_row)
        JOIN panel_filings p USING(source_id,accession)
        WHERE e.stage>=5 AND e.represented_issuer AND p.n>=1
      ), distinct_filings AS (
        SELECT * FROM pool WHERE stratum IS NOT NULL
        QUALIFY row_number() OVER (PARTITION BY stratum,accession ORDER BY source_row)=1
      )
      SELECT * FROM distinct_filings
      QUALIFY row_number() OVER (PARTITION BY stratum ORDER BY sha256('phase4b-v1:'||accession))<=2
      ORDER BY stratum,accession
    """)
    file.write_text(json.dumps(planned,default=str,indent=2)+"\n")
