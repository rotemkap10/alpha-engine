"""Measure historical short-interest provenance and strictly separate proxy coverage."""
from collections import Counter
from datetime import date
from time import perf_counter
import json

import numpy as np

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from massive_archive import connect, literal, sql_paths
from massive_reference import NORMAL
from phase11_data import ID, LOCK, compatible, prepare_panel, settings
from phase11_reversal import VALID, disjoint, predictor_matrices
from phase12_common import A, ROOT, freeze_gate, pinned_protocol

LOCAL="data/processed/massive_enrichment/development/short_interest/*.parquet"
PRIMARY_DATES=(
    ("2020-06-30","2020-07-10","https://ir.nasdaq.com/news-releases/news-release-details/nasdaq-announces-end-month-open-short-interest-positions-153"),
    ("2020-11-30","2020-12-09","https://ir.nasdaq.com/news-releases/news-release-details/nasdaq-announces-end-month-open-short-interest-positions-158"),
    ("2021-08-31","2021-09-10","https://ir.nasdaq.com/node/103871"),
    ("2022-09-30","2022-10-11","https://ir.nasdaq.com/node/105431/pdf"),
)


def sql_coverage():
    with connect() as con:
        short=f"read_parquet('{LOCAL}')"
        by_year=con.execute(f"""SELECT year(observation_date) AS calendar_year,count(*) n_rows,count(DISTINCT observation_date) cycles,
            count(publication_date) publication_rows,count(DISTINCT publication_date) publication_days,
            count_if(regexp_matches(coalesce(extra_provider_fields_json,''),'(?i)revis|correc|amend')) revision_rows,
            min(retrieved_at) observed_from,max(retrieved_at) observed_through
            FROM {short} WHERE observation_date<DATE '{LOCK}' GROUP BY 1 ORDER BY 1""").fetch_arrow_table().to_pylist()
        con.execute(f"""CREATE TEMP TABLE cycles AS SELECT observation_date,row_number() OVER(ORDER BY observation_date) AS cycle_no
            FROM (SELECT DISTINCT observation_date FROM {short} WHERE observation_date<DATE '{LOCK}')""")
        con.execute(f"""CREATE TEMP TABLE linked AS SELECT s.*,w.cik,w.share_class_figi AS figi,c.cycle_no,
            count(*) OVER(PARTITION BY s.observation_date,w.cik,w.share_class_figi) class_dupes
            FROM {short} s JOIN cycles c USING(observation_date) JOIN read_parquet({literal(ID)}) w
            ON s.ticker=w.ticker AND s.observation_date>=w.ref_session AND s.observation_date<w.end_day
            WHERE w.cik IS NOT NULL AND w.share_class_figi IS NOT NULL AND s.usable_on_or_after_date<DATE '{LOCK}'""")
        base=con.execute("""SELECT count(*) total_linked,count(DISTINCT cik) linked_issuers,
            count(DISTINCT figi) linked_share_classes,count_if(class_dupes<>1) ambiguous_rows,
            count_if(short_interest IS NULL OR short_interest<=0) zero_negative_or_missing_positions,
            count_if(days_to_cover IS NULL OR NOT isfinite(days_to_cover)) missing_days_to_cover,
            count_if(avg_daily_volume IS NULL OR avg_daily_volume<=0) missing_or_nonpositive_adv
            FROM linked""").fetch_arrow_table().to_pylist()[0]
        con.execute("""CREATE TEMP TABLE successive AS SELECT *,lag(short_interest) OVER w previous_short,
            lag(cycle_no) OVER w previous_cycle,lag(ticker) OVER w previous_ticker,lag(observation_date) OVER w previous_settlement
            FROM linked WHERE class_dupes=1 AND short_interest>0 AND avg_daily_volume>0 AND isfinite(days_to_cover)
            AND days_to_cover>=0 WINDOW w AS (PARTITION BY cik,figi ORDER BY cycle_no)""")
        con.execute(f"""CREATE TEMP TABLE actions AS SELECT ticker,effective_session,action_kind FROM
            read_parquet({sql_paths([NORMAL/'splits.parquet',NORMAL/'dividends.parquet'])})
            WHERE effective_session<DATE '{LOCK}' AND (action_kind='splits' OR detail<>'recurring')""")
        con.execute("""CREATE TEMP TABLE pairs AS SELECT *, EXISTS(SELECT 1 FROM actions a WHERE
            a.effective_session BETWEEN p.previous_settlement+1 AND p.observation_date
            AND a.ticker IN (p.ticker,p.previous_ticker)) action_conflict
            FROM successive p WHERE p.previous_cycle+1=p.cycle_no""")
        coverage=con.execute(f"""SELECT year(observation_date) calendar_year,count(*) consecutive_pairs,
            count_if(action_conflict) split_or_special_action_censors,
            count_if(NOT action_conflict AND ticker<>previous_ticker) same_class_ticker_changes,
            count_if(NOT action_conflict) usable_proxy_pairs,count(DISTINCT CASE WHEN NOT action_conflict THEN cik END) issuers,
            count(DISTINCT CASE WHEN NOT action_conflict THEN cycle_no END) pair_cycles
            FROM pairs WHERE observation_date<DATE '{LOCK}' GROUP BY 1 ORDER BY 1""").fetch_arrow_table().to_pylist()
        # End the exploratory carry on the next market-wide proxy release, even with an absent issuer row.
        rows=con.execute("""SELECT p.cik,p.figi,p.observation_date,p.usable_on_or_after_date,p.short_interest,p.previous_short,
            p.days_to_cover
            FROM pairs p WHERE NOT action_conflict AND p.observation_date>=DATE '2019-11-01'
            ORDER BY p.cik,p.figi,p.observation_date""").fetchall()
        cycle_calendar=con.execute("SELECT observation_date FROM cycles ORDER BY cycle_no").fetchall()
    return by_year,base,coverage,rows,[x[0] for x in cycle_calendar]


def mechanical_positive_shocks(rows,cycles):
    """Count feasible formation candidates only. Retrospective share values remain unadmitted."""
    from datetime import timedelta
    from bisect import bisect_left, bisect_right
    p=prepare_panel()
    days=p["days"]
    features,flags,_,_,_=predictor_matrices(p)
    shocks=(features["z"]>=2)&flags["eligible"]
    by_class={}
    for c,figi,settle,release,current,prior,dtc in rows:
        by_class.setdefault((c,figi),{})[settle]=(release,current,prior,dtc)
    proxy=[d+timedelta(days=15) for d in cycles]
    counts=Counter()
    exposure=Counter()
    quarters=set()
    issuers=set()
    dates=set()
    compatible_dates=set()
    dtc_observed=[]
    for i,t in zip(*np.nonzero(shocks),strict=True):
        d=days[t]
        c,figi=p["identities"][i][2:]
        j=bisect_left(proxy,d)-1
        if j<0:
            continue
        settle=cycles[j]
        candidate=by_class.get((c,figi),{}).get(settle)
        if not candidate or candidate[0]>=d or (d-settle).days>45:
            counts["no_current_positive_pair_under_proxy"]+=1
            continue
        a=bisect_right(days,settle)
        if p["actions"]["bad"][i,a:t+1].any():
            counts["corporate_action_between_settlement_and_decision"]+=1
            continue
        _,cur,prev,dtc=candidate
        direction="decreasing" if cur<prev else "increasing" if cur>prev else "unchanged"
        counts[direction]+=1
        dates.add(d)
        issuers.add(c)
        quarters.add((d.year,(d.month-1)//3+1))
        exposure[settle]+=1
        dtc_observed.append(dtc)
        if compatible(p,i,t) in VALID:
            counts[direction+"_binary_price_compatible"]+=1
            compatible_dates.add(t)
    return {"positive_price_only_signals":int(shocks.sum()),"proxy_census":dict(counts),"proxy_distinct_focal_issuers":len(issuers),
            "proxy_distinct_decision_dates":len(dates),"proxy_distinct_reporting_cycles":len(exposure),
            "proxy_distinct_decision_quarters":len(quarters),"proxy_distinct_decision_years":len({d.year for d in dates}),
            "largest_proxy_cycle_share":max(exposure.values(),default=0)/max(sum(exposure.values()),1),
            "days_to_cover_proxy_candidate_median":float(np.median(dtc_observed)) if dtc_observed else None,
            "disjoint_proxy_holds":disjoint(compatible_dates),"proxy_cycle_counts":dict(sorted((str(k),v) for k,v in exposure.items())),
            "negative_detector_modified":False,"forward_outcomes_read":0}


def audit():
    start=perf_counter()
    seal=pinned_protocol(A)
    destination=ROOT/"positioning_coverage.json"
    if destination.exists():
        raise RuntimeError("Phase 12 short-interest gate is already recorded")
    years,identity,paired,rows,cycles=sql_coverage()
    s=settings()
    with Store(s.data_dir,s.batch_size,resources=s.storage,read_only=True) as store:
        shares=store.db.execute("SELECT count(*) FROM verified_share_counts WHERE measured_on<DATE '2023-01-01'").fetchone()[0]
    mech=mechanical_positive_shocks(rows,cycles)
    row_pub=sum(r["publication_rows"] for r in years)
    original_vintage_count=0  # No contemporaneous issue-level value or authoritative version receipts in this archive.
    output={"decision":"inconclusive_unverified_historical_vintages","gate_passed":False,"archive_development_cycles":len(cycles),
            "archive_development_quarters":len({(d.year,(d.month-1)//3+1) for d in cycles}),"by_settlement_year":years,
            "exact_publication_examples":[{"settlement":a,"aggregate_release_date":b,"primary_source":u} for a,b,u in PRIMARY_DATES],
            "stored_development_publication_rows":row_pub,"stored_development_revision_metadata_rows":sum(r["revision_rows"] for r in years),
            "strict_pre_cutoff_original_value_rows":original_vintage_count,"strict_publication_dates":0,"strict_release_cycles":0,
            "strict_eligible_issuers":0,"strict_candidate_count":0,"strict_decision_quarters":0,"strict_decision_years":0,
            "strict_mde_available":False,"mde_at_hypothetical_36_independent_cycles_bps":{str(s):2.8*s*10_000/6 for s in (.02,.05,.08)},
            "short_volume_read":False,"conditional_proxy_identity":identity,"conditional_proxy_pairs_by_year":paired,
            "verified_share_count_rows_before_lock":shares,"proxy_candidate_diagnostic":mech,"new_bulk_requests":0,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    freeze_gate(A,destination,output,False,seal)
    print(json.dumps({k:v for k,v in output.items() if k in ("decision","archive_development_cycles","strict_candidate_count")}))


if __name__=="__main__":
    audit()
