"""Audit Phase 11 network concentration using only the sealed predictor roster."""
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import date
from math import sqrt
from pathlib import Path
from statistics import NormalDist
from time import perf_counter
import json
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.source import grid
from massive_acceptance import load
from massive_archive import connect, file_hash, literal
from phase11_data import ID, LOCK, REG, ROOT, WARM, dated_industry, filing_records, guard, parquet, session_closes, settings
from phase11_network import borrow_reactions
from phase11_outcomes import ledger
from phase11_reversal import VALID, disjoint
from verify_massive_developer import verify_frozen

PROTOCOL=Path("docs/PHASE_11B_EVALUATION_PROTOCOL.md")
TRIAL="B_revision_11B"
REPORT=Path("data/reports/phase11b")


def source_receipts():
    """Verify filenames, schema, and receipts before reading predictor values."""
    rows=[json.loads(line) for line in (ROOT/"trial_ledger.jsonl").read_text().splitlines()]
    seal=next(r for r in rows if r["trial"]==TRIAL and r["stage"]=="coverage_protocol_frozen")
    if seal["evidence"]["sha256"]!=file_hash(PROTOCOL):
        raise ValueError("Phase 11B was not frozen under this protocol")
    original=load(ROOT/"b_coverage.json")
    original_gate=next(r for r in rows if r["trial"]=="B" and r["stage"]=="outcome_gate")
    pin=load(ROOT/"b_formation_pin.json")
    if (original["gate_passed"] or original["labels_read"] or original["holdout_rows"] or
            original_gate["evidence"]!={"passed":False,"pin":pin} or original["gates"]["calendar_concentration"]):
        raise ValueError("Original negative gate is not intact")
    for r in rows:
        if r["trial"] in {"B",TRIAL} and r["stage"] not in {
            "coverage_protocol_frozen","outcome_gate","fiscal_month_coverage_diagnostic","coverage_decision"
        }:
            raise ValueError("Network outcome or placebo ledger record requires investigation")
        if r["trial"]==TRIAL and r["evidence"].get("outcome_access"):
            raise ValueError("An earlier Phase 11B record permitted outcomes")
    study_paths=[p for p in ROOT.parent.rglob("*") if p.is_file() and any(
        re.fullmatch(r"phase[_-]?11b?",part,re.I) for part in p.relative_to(ROOT.parent).parts[:-1])]
    forbidden=[p for p in study_paths if re.search(r"placebo|network.*(outcome|result|label|portfolio|nav)|^b_(?:.*outcome|results|labels|portfolio|nav)|^phase11b_(?:outcomes|results|placebo)",p.stem,re.I)]
    if forbidden:
        raise ValueError("A network outcome or placebo artifact is present")
    expected={"b_graph":{"snapshot","cik","peer_cik","cosine","weight","source_accession","peer_accession","source_sha256","peer_sha256"},
              "b_triggers":{"cik","t","issue_i","session","peer_signal","response_gap","path_status"}}
    for key,record in pin["exports"].items():
        path=Path(record["path"])
        pf=pq.ParquetFile(path)
        if set(pf.schema.names)!=expected[key] or pf.metadata.num_rows!=record["rows"] or file_hash(path)!=record["sha256"]:
            raise ValueError("The sealed network artifact changed")
    if any((file_hash(p)!=h for p,h in ((REG,pin["registry_sha256"]),(ROOT/"network_inputs.npz",pin["predictions"]),
                                     (ROOT/"b_audit_packet.json",pin["source_audit"]),(ID,load(ROOT/"phase11_inputs_pin.json")["identity"])))):
        raise ValueError("Source pin mismatch")
    for trial,name in (("A","a_results.json"),("phase9_provider_bridge","paired_phase9_results.json")):
        result=next(r for r in rows if r["trial"]==trial and r["stage"]=="result")
        if file_hash(ROOT/name)!=result["evidence"]["sha256"]:
            raise ValueError("A preserved research result changed")
    final_cash=next(r for r in rows if r["trial"]=="A" and r["stage"]=="targeted_terminal_result")
    if file_hash(ROOT/"a_portfolio_verified.json")!=final_cash["evidence"]["sha256"]:
        raise ValueError("The final reversal economics changed")
    return original, {"prior_network_unlocks":0,"prior_network_outcome_or_placebo_files":len(forbidden),
        "prior_research_digests_verified":verify_frozen(settings()),"original_failed_gate_verified":True,
        "files_checked_by_name":len(study_paths),"protocol_sha256":file_hash(PROTOCOL),
        "original_graph_sha256":pin["exports"]["b_graph"]["sha256"],
        "original_trigger_roster_sha256":pin["exports"]["b_triggers"]["sha256"],
        "original_failed_gate_ledger_timestamp":original_gate["recorded_at"],
        "scope":"Local artifact inventory, schema metadata, digests, and trial ledger"}


def quarter(day):
    return day.year,(day.month-1)//3+1


def index_name(group):
    return f"{group[0]}-{group[1]:02d}" if isinstance(group,tuple) else str(group)


def skew(values):
    counter=Counter(values)
    rows=sum(counter.values())
    most=counter.most_common(1)
    return {"distinct":len(counter),"observations":rows,"largest_group":index_name(most[0][0]) if most else None,
            "largest_share":most[0][1]/rows if most else 0,
            "inverse_herfindahl":rows**2/sum(n*n for n in counter.values()) if rows else 0,
            "counts":{index_name(k):v for k,v in sorted(counter.items())}}


def structure(rows):
    dates=sorted({r["session"] for r in rows})
    weekly=[r["session"].isocalendar()[:2] for r in rows]
    q=skew(quarter(r["session"]) for r in rows)
    y=skew(r["session"].year for r in rows)
    issues=skew(r["cik"] for r in rows)
    w=skew(weekly)
    timing=Counter(r["t"] for r in rows)
    days=sorted(timing)
    overlap=[sum(v for j,v in timing.items() if abs(j-t)<10)-1 for t in days for _ in range(timing[t])]
    cluster_sizes=[sum(t-9<=q<=t for q in days) for t in days]
    return {"triggers":len(rows),"focal_issuers":issues,"iso_weeks":w,"quarters":q,"years":y,
            "decision_dates":len(dates),"first_decision":dates[0] if dates else None,"last_decision":dates[-1] if dates else None,
            "calendar_disjoint_ten_session_holds":disjoint(timing,10),"max_simultaneous_cohorts":max(cluster_sizes,default=0),
            "median_overlapping_other_triggers":float(np.median(overlap)) if overlap else None,
            "max_overlapping_other_triggers":max(overlap,default=0),
            "max_triggers_same_decision_date":max(timing.values(),default=0),
            "repeated_focal_triggers":len(rows)-issues["distinct"],"statuses":dict(Counter(r["path_status"] for r in rows))}


def power(rows,struct):
    weights=Counter(quarter(r["session"]) for r in rows)
    keys=sorted(weights)
    ticks=np.asarray([4*a+b for a,b in keys],dtype=int)
    w=np.asarray([weights[q] for q in keys],dtype=float)/len(rows)
    gap=np.abs(ticks[:,None]-ticks[None,:])
    scenarios={"nonoverlapping_ten_session_holds_optimistic":float(struct["calendar_disjoint_ten_session_holds"]),
               "equal_calendar_quarters_optimistic":float(len(keys))}
    for rho in (0,.25,.5):
        cov=np.power(rho,gap)
        scenarios[f"trigger_weighted_quarters_rho_{rho}"]=float(1/(w@cov@w))
    normal=NormalDist()
    return {name:{"effective_clusters":n,"mde_bps":{str(alpha):{str(s):
                (normal.inv_cdf(1-alpha/2)+normal.inv_cdf(.8))*s*10_000/sqrt(n)
                for s in (.02,.05,.08)} for alpha in (.05,.025)}} for name,n in scenarios.items() if n}


def identity_inputs(days,ix):
    with connect() as con:
        con.execute(f"""CREATE TEMP TABLE dated AS SELECT * FROM read_parquet({literal(ID)}) WHERE cik IS NOT NULL
            QUALIFY row_number() OVER(PARTITION BY ref_session,cik ORDER BY share_class_figi,ticker)=1""")
        ids=con.execute("SELECT DISTINCT segment,ticker,cik,share_class_figi FROM dated ORDER BY segment").fetchall()
        ids.append(("seed-iwm","IWM",0,"IWM"))
        positions={r[0]:i for i,r in enumerate(ids)}
        membership=np.zeros((len(ids),len(days)),dtype=bool)
        for segment,a,b in con.execute("SELECT segment,ref_session,end_day FROM dated").fetchall():
            membership[positions[segment],bisect_left(days,a):bisect_left(days,b)]=True
        membership[-1]=True
    ciks={r[2] for r in ids if r[2]}
    _,earnings,_,_=filing_records(ciks,days,session_closes(days))
    return {"days":days,"ix":ix,"identities":ids,"membership":membership,"earnings":earnings}


def exposures(rows,days,ix):
    """Reconstruct source accessions from archived predictor residuals and fixed peer edges."""
    p=identity_inputs(days,ix)
    with np.load(ROOT/"network_inputs.npz") as f:
        if f["identity"].tolist()!=[r[0] for r in p["identities"]]:
            raise ValueError("Frozen predictor identity order changed")
        saved_eligibility=f["eligible"]
        profiles,residual,events,_,_=borrow_reactions(p,f["resid"])
    graph=defaultdict(lambda:defaultdict(list))
    for e in pq.read_table(ROOT/"b_graph.parquet",columns=["snapshot","cik","peer_cik","weight"]).to_pylist():
        graph[e["cik"]][e["snapshot"]].append((e["peer_cik"],e["weight"]))
    snapshots={c:sorted(v) for c,v in graph.items()}
    focal_ciks={r["cik"] for r in rows}
    seen_peers={peer for c in focal_ciks for edges in graph[c].values() for peer,_ in edges}
    industries,_=dated_industry(focal_ciks|seen_peers,days)
    links=[]
    peers_by_trigger=[]
    dated_sectors=[]
    for row in rows:
        c,t,d=row["cik"],row["t"],row["session"]
        if profiles[c][t]!=row["issue_i"] or not saved_eligibility[row["issue_i"],t]:
            raise ValueError("A frozen trigger no longer has the original predecision identity or eligibility")
        available=snapshots[c]
        snap=available[bisect_right(available,d)-1]
        linked=[]
        for peer,weight in graph[c][snap]:
            observed=events.get(peer,{})
            for completed in range(max(0,t-4),t+1):
                if completed in observed:
                    reaction,acc,opened,_=observed[completed]
                    linked.append({"decision":d,"focal_cik":c,"peer_cik":peer,"source_accession":acc,
                                   "reaction_start":days[opened],"reaction_complete":days[completed],
                                   "weighted_reaction":float(weight*reaction)})
        active=sum(1 for peer,_ in graph[c][snap] if np.isfinite(residual[peer][t]) and profiles[peer][t]>=0)
        if active<8 or sum(a["weighted_reaction"] for a in linked)<=0 or not linked:
            raise ValueError("Original graph or peer signal cannot be reconstructed")
        links.extend(linked)
        peers_by_trigger.append(len({e["peer_cik"] for e in linked}))
        dated_sectors.append(int(industries[c][t]) if c in industries else 0)
    issue_event={ (e["peer_cik"],e["source_accession"]) for e in links}
    by_event=defaultdict(list)
    by_date=defaultdict(Counter)
    for e in links:
        key=e["peer_cik"],e["source_accession"]
        by_event[key].append((e["decision"],e["focal_cik"]))
        by_date[e["decision"]][key]+=1
    usage=Counter(len(v) for v in by_event.values())
    complete_by_source={(e["peer_cik"],e["source_accession"]):e["reaction_complete"] for e in links}
    industry_pair_counts=Counter()
    for link in links:
        sector=industries.get(link["focal_cik"])
        source=industries.get(link["peer_cik"])
        a=sector[ix[link["decision"]]] if sector is not None else 0
        b=source[ix[link["reaction_complete"]]] if source is not None else 0
        industry_pair_counts["unknown_dated_sector" if not a or not b else "same_sic2" if a==b else "different_sic2"]+=1
    result={"distinct_peer_earnings_issuers":len({e["peer_cik"] for e in links}),"unique_source_events":len(issue_event),
        "focal_trigger_source_links":len(links),"reused_source_links_above_one_per_event":len(links)-len(issue_event),
        "source_events_reused":sum(n for size,n in usage.items() if size>1),"source_event_use_histogram":dict(sorted(usage.items())),
        "source_events_shared_across_focals":sum(len({c for _,c in seen})>1 for seen in by_event.values()),
        "source_events_spanning_multiple_decisions":sum(len({d for d,_ in seen})>1 for seen in by_event.values()),
        "max_trigger_links_one_source_event":max(usage),"decision_dates_with_shared_source":sum(max(v.values())>1 for v in by_date.values()),
        "median_contributing_peer_issuers_per_trigger":float(np.median(peers_by_trigger)),
        "distinct_focal_source_pairs":len({(e["focal_cik"],e["peer_cik"]) for e in links}),
        "dated_focal_sic2":skew(dated_sectors),"dated_focal_source_sector_comparison":dict(industry_pair_counts),
        "source_reaction_completion_quarters":skew(quarter(d) for d in complete_by_source.values()),
        "source_reaction_completion_weeks":skew(d.isocalendar()[:2] for d in complete_by_source.values()),
        "source_links_crossing_calendar_quarters":sum(quarter(e["reaction_complete"])!=quarter(e["decision"]) for e in links),
        "unique_source_events_by_decision_year":{
            str(y):len({(e["peer_cik"],e["source_accession"]) for e in links if e["decision"].year==y}) for y in sorted({d.year for d in by_date})}}
    return links,result


def main():
    start=perf_counter()
    _,free=guard(20_000_000)
    original,integrity=source_receipts()
    days,_,ix=grid(WARM,LOCK)
    data=pq.read_table(ROOT/"b_triggers.parquet").to_pylist()
    rows=[r for r in data if r["path_status"]!="maturity_at_lock"]
    if len({(r["cik"],r["t"]) for r in rows})!=len(rows) or any(
        r["t"]+12>=len(days) or days[r["t"]]!=r["session"] or r["session"]>=LOCK for r in rows):
        raise ValueError("Trigger chronology or maturity crossed the eligible universe")
    all_paths=structure(rows)
    priced=structure([r for r in rows if r["path_status"] in VALID])
    gates={"focal_issuers_minimum_100":all_paths["focal_issuers"]["distinct"]>=100,
           "decision_weeks_minimum_40":all_paths["iso_weeks"]["distinct"]>=40,
           "calendar_quarters_minimum_20":all_paths["quarters"]["distinct"]>=20,
           "development_years_minimum_4":all_paths["years"]["distinct"]>=4,
           "maximum_single_quarter_share_20pct":all_paths["quarters"]["largest_share"]<=.2}
    retained={k:v for k,v in original["gates"].items() if k!="calendar_concentration"}
    passed=all(gates.values()) and all(retained.values())
    ledger(TRIAL,"outcome_gate",{"passed":passed,"outcome_access":False,"gates":gates,
                              "retained_original_gates":retained,"protocol_sha256":integrity["protocol_sha256"]})
    links,sharing=exposures(rows,days,ix)
    REPORT.mkdir(mode=0o700,exist_ok=True)
    output=REPORT/"peer_event_exposures.parquet"
    parquet(output,pa.Table.from_pylist(links))
    result={"original_gate":original["gates"],"revised_gate":gates,"retained_gates":retained,"gate_passed":passed,
        "decision":"eligible_for_registered_outcome_stage" if passed else "inconclusive_coverage_gate",
        "mature":all_paths,"price_compatible":priced,"peer_dependence":sharing,"mde_design":power(rows,all_paths),
        "paths_and_history":integrity,"last_maturity":max(days[r["t"]+12] for r in rows),
        "network_returns_read":0,"placebo_returns_read":0,"holdout_outcomes_read":0,"new_graphs_built":0,
        "exposures_sha256":file_hash(output),"free_disk_start_bytes":free,"runtime_seconds":round(perf_counter()-start,3),
        "peak_rss_bytes":peak_rss_bytes(),"financial_cost_usd":0}
    save_json(REPORT/"coverage.json",result)
    ledger(TRIAL,"coverage_decision",{"decision":result["decision"],"outcome_access":False,
        "exposure_digest":result["exposures_sha256"],"quarters":all_paths["quarters"]["distinct"],
        "years":all_paths["years"]["distinct"],"largest_quarter_share":all_paths["quarters"]["largest_share"]})
    print(json.dumps({"gate":gates,"decision":result["decision"],"links":len(links)},indent=2))


if __name__=="__main__":
    main()
