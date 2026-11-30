"""Frozen Phase 4E accounting, predictor readiness, and gated development analysis."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo
import json

import numpy as np
import pyarrow as pa

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.historical_eligibility import vendor_history_reasons
from alpha_engine.features.pead_evidence import digest, frozen_source
from alpha_engine.features.regimes import ranks
from alpha_engine.features.source import RAW_BASIS, grid
from alpha_engine.features.study_stats import BlockInference, build_effect, ic_effect

CONFIG = Path("config/phase4e_fundamental_inflection_v1.json")
START, LOCK = date(2020,1,1),date(2023,1,1)
NY = ZoneInfo("America/New_York")
METRICS = ("revenue","operating_income","operating_cash_flow","capital_expenditures","free_cash_flow")
CORNERS = ("strong_weak","strong_strong","weak_weak","weak_strong")


def load_policy():
    policy = json.loads(CONFIG.read_bytes())
    if (policy["development_start"]!=str(START) or policy["holdout_exclusive"]!=str(LOCK)
            or not policy["outcomes_must_be_locked_until_readiness_passes"]):
        raise ValueError("Fundamental inflection must preserve the locked dates")
    return policy


def original_facts(store):
    # The publication date and SEC acceptance are distinct. Only original,
    # same-calendar-accession values available before the lock enter this query.
    return store.query("""
      SELECT n.cik,n.fiscal_year,n.fiscal_quarter,n.period_start,n.period_end,n.metric,n.value,
             n.input_concepts,n.method,n.version_id,n.accession,f.filed_date,f.acceptance_at,
             n.verified_available_at,n.calendar_dependency_accessions
      FROM sec_normalized_v1 n JOIN filings f
        ON f.cik=n.cik AND f.accession=n.accession AND f.provider='sec'
      WHERE n.period_kind='quarter' AND n.vintage='current_period' AND n.accession=n.calendar_accession
        AND f.form IN ('10-K','10-Q') AND n.unit='USD' AND n.metric IN (SELECT unnest(?::VARCHAR[]))
        AND n.period_end BETWEEN DATE '2018-01-01' AND DATE '2022-12-31' AND f.filed_date<?
        AND f.acceptance_at<TIMESTAMPTZ '2023-01-01 05:00:00+00'
        AND (n.verified_available_at IS NULL OR n.verified_available_at<TIMESTAMPTZ '2023-01-01 05:00:00+00')
        AND n.period_start IS NOT NULL AND date_diff('day',n.period_start,n.period_end) BETWEEN 69 AND 110
      ORDER BY n.cik,n.fiscal_year,n.fiscal_quarter,n.metric,n.version_id
    """,[list(METRICS),LOCK])


def quarter_key(year,quarter,delta):
    absolute = year*4+quarter-1+delta
    return absolute//4,absolute%4+1


def public_clock(row):
    if row["verified_available_at"]:
        return row["verified_available_at"],"verified"
    clock = datetime.combine(row["filed_date"]+timedelta(days=1),time.min,NY)
    return max(clock,row["acceptance_at"]),"indexed_form_next_date_proxy"


def financial_score_inputs(now, last_year, previous, previous_year):
    """Compatible revenue acceleration, margin improvement and signed cash-flow quality."""
    if not all(metric in now and metric in last_year for metric in METRICS):
        return None,"matching_own_original_missing"
    if "revenue" not in previous or "revenue" not in previous_year:
        return None,"prior_revenue_history_missing"
    inputs = [now[m] for m in METRICS]+[last_year[m] for m in METRICS]+[previous["revenue"],previous_year["revenue"]]
    if (len({now[m]["accession"] for m in METRICS})!=1
            or len({last_year[m]["accession"] for m in METRICS})!=1):
        return None,"incompatible_original_filing"
    if any(n["input_concepts"]!=last_year[m]["input_concepts"] for m,n in now.items() if m in METRICS) or any(
            r["input_concepts"]!=now["revenue"]["input_concepts"] for r in
            (previous["revenue"],previous_year["revenue"])):
        return None,"different_accounting_concept_basis"
    rev = [panel["revenue"]["value"] for panel in (now,last_year,previous,previous_year)]
    if any(x<=0 for x in rev):
        return None,"nonpositive_revenue_denominator"
    for panel in (now,last_year):
        flow,capex,free = (panel[m]["value"] for m in METRICS[-3:])
        if capex<0 or abs(flow-capex-free)>Decimal("0.000001"):
            return None,"free_cash_flow_reconciliation_failed"
    curr,old,prev,prev_old = rev
    components = (float(curr/old-prev/prev_old),
                  float(now["operating_income"]["value"]/curr-last_year["operating_income"]["value"]/old),
                  float(now["free_cash_flow"]["value"]/curr-last_year["free_cash_flow"]["value"]/old))
    if not np.isfinite(components).all():
        return None,"nonfinite_component"
    return (components,inputs),None


def build_financial_panel(store):
    rows = original_facts(store)
    dependent = sorted({acc for row in rows for acc in row["calendar_dependency_accessions"]})
    known = {r["accession"]:r for r in store.query("""
       SELECT accession,filed_date,acceptance_at FROM filings WHERE provider='sec'
         AND accession IN (SELECT unnest(?::VARCHAR[])) AND filed_date<?
    """,[dependent,LOCK])}
    grouped = defaultdict(dict)
    conflicts = set()
    for row in rows:
        key = (row["cik"],row["fiscal_year"],row["fiscal_quarter"])
        old = grouped[key].get(row["metric"])
        if old and (old["value"]!=row["value"] or old["input_concepts"]!=row["input_concepts"]
                    or old["period_start"]!=row["period_start"]):
            conflicts.add(key)
        else:
            grouped[key][row["metric"]] = row
    tally = Counter()
    panel = []
    for key,now in grouped.items():
        cik,year,q = key
        if not 2019<=year<=2022 or "revenue" not in now:
            continue
        tally["original_revenue_issuer_quarters"]+=1
        compares = [(cik,*quarter_key(year,q,offset)) for offset in (-4,-1,-5)]
        if any(k in conflicts for k in (key,*compares)):
            tally["conflicting_original_quarter"]+=1
            continue
        result,reason = financial_score_inputs(now,*(grouped.get(k,{}) for k in compares))
        if reason:
            tally[reason]+=1
            continue
        values,inputs = result
        clocks = [public_clock(x) for x in inputs]
        base_clock = public_clock(now["revenue"])[0]
        dependencies = {a for row in inputs for a in row["calendar_dependency_accessions"]}
        if any(a not in known or known[a]["acceptance_at"] is None for a in dependencies):
            tally["calendar_dependency_unresolved"]+=1
            continue
        dependency_clocks = [public_clock({**known[a],"verified_available_at":None}) for a in dependencies]
        # Prior comparison requirements cannot be satisfied by a later disclosure.
        if any(t>base_clock for t,_ in clocks[5:]+dependency_clocks):
            tally["comparison_disclosed_after_current_original"]+=1
            continue
        anchor = now["revenue"]["period_end"]
        later_periods = [grouped[k]["revenue"]["period_end"] for k in compares]
        if not (350<=(anchor-later_periods[0]).days<=380 and 69<=(anchor-later_periods[1]).days<=110
                and 350<=(later_periods[1]-later_periods[2]).days<=380):
            tally["noncomparable_fiscal_quarter_span"]+=1
            continue
        all_clocks = clocks+dependency_clocks
        panel.append({"cik":cik,"fiscal_year":year,"fiscal_quarter":q,"period_end":anchor,
                      "available_at":max(t for t,_ in all_clocks),"component_values":values,
                      "source_versions":[x["version_id"] for x in inputs],
                      "accession":now["revenue"]["accession"],
                      "availability_basis":"verified" if all(b=="verified" for _,b in all_clocks) else
                                           "indexed_form_next_date_proxy"})
    return panel,tally


def monthly_pairs(panel,days,policy):
    by_issuer = defaultdict(list)
    for row in panel:
        by_issuer[row["cik"]].append(row)
    seen = set()
    pairs = []
    late = 0
    delay = policy["entry_delay_sessions"]
    hold = policy["holding_sessions"]
    for i,day in enumerate(days):
        month = (day.year,day.month)
        if day<START or month in seen:
            continue
        seen.add(month)
        right = i+delay+hold+policy["maturity_delay_sessions"]
        clock = datetime.combine(day,time(8,30),NY)
        left = clock-timedelta(days=policy["max_calendar_days_since_financial_availability"])
        for cik,records in by_issuer.items():
            eligible = [x for x in records if left<x["available_at"]<clock]
            if not eligible:
                continue
            row = max(eligible,key=lambda x:(x["period_end"],x["available_at"],x["accession"]))
            if right>=len(days):
                late+=1
                continue
            pairs.append({**row,"decision":day,"session_index":i,"maturity":days[right],"anchor":days[i-1],
                          "lookback":days[i-1-policy["prior_price_lookback_sessions"]],
                          "entry":days[i+delay],"exit":days[i+delay+hold]})
    return pairs,late


def market_support(store,pairs,days,policy):
    if not pairs:
        return {}
    store.db.register("inflection_candidates",pa.Table.from_pylist([
        {k:r[k] for k in ("security_id","decision","anchor","lookback")} for r in pairs]))
    store.db.register("inflection_sessions",pa.table({"d":days}))
    return {(r["security_id"],r["decision"]):r for r in store.query("""
      WITH expected AS (
        SELECT a.security_id,a.decision,a.anchor,a.lookback,d FROM inflection_candidates a
        JOIN inflection_sessions ON d BETWEEN a.lookback AND a.anchor
      ), present AS (
        SELECT a.*,p.close,p.volume,b.close AS benchmark_close,b.volume AS benchmark_volume
        FROM expected a
        LEFT JOIN daily_prices p ON p.security_id=a.security_id AND p.session=a.d AND p.provider='alpaca'
             AND p.adjustment=? AND p.currency='USD'
        LEFT JOIN daily_prices b ON b.security_id='seed-iwm' AND b.session=a.d AND b.provider='alpaca'
             AND b.adjustment=? AND b.currency='USD'
      )
      SELECT security_id,decision,count(*) AS requested_sessions,
             count_if(close>0 AND isfinite(close) AND volume>0 AND isfinite(volume)
                       AND benchmark_close>0 AND isfinite(benchmark_close) AND benchmark_volume>0) AS usable_sessions,
             coalesce(max(close) FILTER(WHERE d=anchor)>=?,false) AS prior_close_floor,
             coalesce(median(close*volume) FILTER(WHERE d>lookback AND close>0 AND volume>0)>=?,false) AS dollar_volume_floor
      FROM present GROUP BY security_id,decision
    """,[RAW_BASIS,RAW_BASIS,policy["minimum_prior_close_usd"],
         policy["minimum_60_session_vendor_median_dollar_volume_usd"]])}


def form_scores(rows):
    """Compute ranks before any target is accessible."""
    by_day = defaultdict(list)
    for r in rows:
        by_day[r["session_index"]].append(r)
    classified = []
    for _,xs in sorted(by_day.items()):
        values = np.array([x["component_values"] for x in xs])
        strength = np.array([ranks(c) for c in values.T]).mean(axis=0)/max(1,len(xs)-1)
        prior = np.array([r["certified_prior_excess"] for r in xs])
        med_score,med_prior = np.median(strength),np.median(prior)
        for row,f,p in zip(xs,strength,prior):
            if f==med_score or p==med_prior:
                classified.append({**row,"fundamental_rank":float(f),"corner":None})
                continue
            strong = "strong" if f>med_score else "weak"
            price = "strong" if p>med_prior else "weak"
            classified.append({**row,"fundamental_rank":float(f),"corner":f"{strong}_{price}"})
    return classified


def inference_gate(rows,policy):
    counts = defaultdict(Counter)
    for r in rows:
        if r["corner"] in CORNERS:
            counts[r["session_index"]][r["corner"]]+=1
    good = {d for d,bins in counts.items() if all(bins[g]>=policy["minimum_names_per_corner_per_date"] for g in CORNERS)}
    selected = [r for r in rows if r["session_index"] in good and r["corner"] in CORNERS]
    issuers = len({r["cik"] for r in selected})
    blocks = len({(d-min(good))//policy["holding_sessions"] for d in good}) if good else 0
    passed = (len(good)>=policy["readiness_minimum_monthly_dates"]
              and issuers>=policy["readiness_minimum_issuers"]
              and blocks>=policy["readiness_minimum_occupied_holding_blocks"])
    return passed,selected,{"eligible_dates":len(good),"issuers":issuers,"occupied_blocks":blocks}


def evaluate(rows,policy,outcome_loader):
    """A matched study. This is the only function allowed to call the outcome loader."""
    def eligible(r):
        if vendor_history_reasons(r["evidence"],r["decision"],r["maturity"]):
            return False
        clock=datetime.combine(r["decision"],time(8,30),NY)
        return (clock-timedelta(days=policy["max_calendar_days_since_financial_availability"])<r["available_at"]<clock
                and r["prior_price_through"]<r["decision"]<r["entry"]<r["exit"]<r["maturity"]<LOCK
                and np.isfinite(r["certified_prior_excess"]))
    evidence_ready = [r for r in rows if eligible(r)]
    dated = form_scores(evidence_ready)
    passed,selected,counts = inference_gate(dated,policy)
    if not passed:
        return {"status":"readiness_gate_failed","sample":counts,"outcomes_accessed":False}
    marks = outcome_loader(selected)
    # Recheck support after explicit missing values. Never re-bin on surviving outcomes.
    observations = []
    matched_benchmark = {}
    for r in selected:
        metric = marks.get((r["security_id"],r["decision"]))
        if metric is not None and len(metric)==2 and np.isfinite(metric).all() and min(metric)>=-1:
            key=(r["entry"],r["exit"])
            if matched_benchmark.setdefault(key,metric[1])!=metric[1]:
                raise ValueError("Benchmark returns disagree for identical entry and exit sessions")
            observations.append({**r,"excess":metric[0]-metric[1]})
    passed,observations,used = inference_gate(observations,policy)
    if not passed:
        return {"status":"outcome_availability_failed","sample":used,"outcomes_accessed":True,
                "missing_or_unmatched":len(selected)-len(observations)}
    observations.sort(key=lambda r:(r["session_index"],r["security_id"]))
    missing=len(selected)-len(observations)
    groups = np.array([r["corner"] for r in observations])
    excess = np.array([r["excess"] for r in observations])
    sessions = np.array([r["session_index"] for r in observations])
    rank = np.array([r["fundamental_rank"] for r in observations])
    issuer_levels = {x:i for i,x in enumerate(sorted({r["cik"] for r in observations}))}
    issuer = np.array([issuer_levels[r["cik"]] for r in observations])
    calendar = sessions.max()+1
    settings = {"block_bootstrap_replicates":policy["bootstrap_replicates"],"bootstrap_seed":policy["bootstrap_seed"],
                "minimum_inference_dates":policy["readiness_minimum_monthly_dates"],
                "minimum_inference_issuers":policy["readiness_minimum_issuers"],"minimum_inference_horizon_blocks":
                policy["readiness_minimum_occupied_holding_blocks"]}
    uncertainty = BlockInference(settings,np.arange(sessions.min(),calendar),len(issuer_levels))
    contrasts = {"primary":dict(zip(CORNERS,(1,-1,-1,1))),
                 "strong_fundamental":{CORNERS[0]:.5,CORNERS[1]:.5},
                 "fundamental_only":dict(zip(CORNERS,(.5,.5,-.5,-.5))),
                 "increment_vs_weak_fundamentals":{CORNERS[0]:1,CORNERS[2]:-1},
                 "weak_price_only":dict(zip(CORNERS,(.5,-.5,.5,-.5))),
                 **{g:{g:1} for g in CORNERS}}
    def contrast(ix,weights):
        contributions = np.zeros(len(ix))
        estimate = 0.
        for g,sign in weights.items():
            mask = groups[ix]==g
            y = excess[ix[mask]]
            if not len(y):
                return None
            estimate += sign*y.mean()
            contributions[mask] = sign*(y-y.mean())/len(y)
        return float(estimate),contributions
    summaries = {}
    primary_effect = None
    for name,weights in contrasts.items():
        effect = build_effect(sessions,issuer,calendar,np.ones(len(sessions),bool),lambda ix:contrast(ix,weights))
        summaries[name] = {str(length):uncertainty.summarize(effect,np.ones(calendar,bool),length)
                           for length in policy["resampling_block_sessions"]}
        if name=="primary":
            primary_effect=effect
    ic = ic_effect(rank,excess,sessions,issuer,calendar,5)
    temporal = defaultdict(list)
    regime = defaultdict(list)
    for r in observations:
        day=r["session_index"]
        temporal[r["decision"].year].append(day)
        regime[r.get("predecision_regime","unverified")].append(day)
    def subgroup(groups):
        result={}
        for k,ix in groups.items():
            mask=np.zeros(calendar,bool)
            mask[ix]=True
            result[str(k)]=uncertainty.summarize(primary_effect,mask,policy["holding_sessions"])
        return result
    bins=np.minimum(4,np.floor(rank*5)).astype(int)
    quintiles={}
    for q in range(5):
        month_returns=[float(excess[(bins==q)&(sessions==d)].mean())
                       for d in np.unique(sessions[bins==q])]
        quintiles[str(q+1)]={"issuer_months":int((bins==q).sum()),"months":len(month_returns),
                            "equal_month_benchmark_relative_mean":float(np.mean(month_returns)) if month_returns else None}
    primary=summaries["primary"][str(policy["holding_sessions"])]["effect"]
    return {"status":"exploratory_development_only","outcomes_accessed":True,"sample":used,
            "matched_issuer_quarter_rows":len(observations),"missing_or_unmatched":missing,
            "contrasts":summaries,"fundamental_quintiles_on_matched_corner_sample":quintiles,
            "rank_ic":uncertainty.summarize(ic,np.ones(calendar,bool),policy["holding_sessions"]),
            "by_year":subgroup(temporal),"by_predetermined_regime":subgroup(regime),
            "largest_issuer_share":max(Counter(r["cik"] for r in observations).values())/len(observations),
            "largest_month_share":max(Counter(r["decision"] for r in observations).values())/len(observations),
            "cost_sensitivity":{"equal_cost_primary_cancels":True,
                "corner_B_costs":{str(bps):summaries["strong_weak"][str(policy["holding_sessions"])]["effect"]-bps/10000
                                   for bps in policy["costs_round_trip_bps"]},
                "incremental_cost_stress":{str(bps):primary-bps/10000 for bps in policy["costs_round_trip_bps"]}}}


def documented_identity_candidates(settings, rows):
    previous=settings.data_dir/"reports/phase3f_ledger_v1"
    original=json.loads((previous/"readiness.json").read_bytes())
    path=previous/"ledger.json"
    if digest(path)!=original["ledger_sha256"]:
        raise ValueError("Historical identity evidence changed")
    ledger=json.loads(path.read_bytes())
    instruments={x["instrument_id"]:x for x in ledger["instruments"]}
    intervals=defaultdict(list)
    for r in ledger["ticker_claims"]:
        issue=instruments[r["instrument_id"]]
        if not (r["eligible_universe_interval"] and r["valid_from"] and r["valid_to_exclusive"]
                and issue["stable_link_proves_historical_continuity"] and issue["archive_link"]):
            continue
        source=ledger["sources"][r["source_id"]]
        if source["document_date"]:
            intervals[issue["archive_link"]["security_id"]].append(
                 (date.fromisoformat(r["valid_from"]),date.fromisoformat(r["valid_to_exclusive"]),
                  date.fromisoformat(source["document_date"])))
    return [r for r in rows if any(start<=r["lookback"] and r["exit"]<end and known<r["decision"]
                                     for start,end,known in intervals[r["security_id"]])]


def study(settings, *, predictors_path=None):
    timer = perf_counter()
    policy = load_policy()
    frozen_source(settings.data_dir)
    days,_,_ = grid(date(2019,8,1),LOCK)
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        baseline = store.db.execute("""
          SELECT count(*),count(DISTINCT cik) FROM (
            SELECT DISTINCT cik,fiscal_year,fiscal_quarter FROM fundamental_feature_snapshots
            WHERE mode='exploratory' AND period_end<?
              AND available_at<TIMESTAMPTZ '2023-01-01 05:00:00+00'
              AND revenue_acceleration IS NOT NULL AND operating_margin_yoy_change IS NOT NULL
              AND quarterly_operating_cash_flow IS NOT NULL AND quarterly_capital_expenditure IS NOT NULL
              AND free_cash_flow_margin IS NOT NULL)
        """,[LOCK]).fetchone()
        panel,failures = build_financial_panel(store)
        pairs,censored = monthly_pairs(panel,days,policy)
        catalog = defaultdict(list)
        cohorts = json.loads((settings.data_dir/"reports/phase1d_alpaca_cohort.json").read_bytes())
        for r in store.query("""
           SELECT cik,security_id FROM securities_master WHERE cik IS NOT NULL AND NOT benchmark
           AND security_type='common_stock' AND security_id IN (SELECT unnest(?::VARCHAR[]))
        """,[cohorts]):
            catalog[r["cik"]].append(r["security_id"])
        advisory = [{**r,"security_id":catalog[r["cik"]][0]} for r in pairs if len(catalog[r["cik"]])==1]
        supports = market_support(store,advisory,days,policy)
    observed_market_proxy = [
        r for r in advisory
        if (s:=supports.get((r["security_id"],r["decision"]),{})).get("usable_sessions")==policy["prior_price_lookback_sessions"]+1
        and s["prior_close_floor"] and s["dollar_volume_floor"]]
    dated = documented_identity_candidates(settings,observed_market_proxy)
    proxy_keys={(r["cik"],r["decision"]) for r in observed_market_proxy}
    dated_keys={(r["cik"],r["decision"]) for r in dated}
    if predictors_path is not None:
        import pyarrow.parquet as pq
        predictors_path.parent.mkdir(parents=True,exist_ok=True)
        pq.write_table(pa.Table.from_pylist([
            {**r,"prior_market_proxy_passes":(r["cik"],r["decision"]) in proxy_keys,
             "dated_identity_path_supported":(r["cik"],r["decision"]) in dated_keys}
            for r in pairs
        ]),predictors_path,compression="zstd")
    def forbidden_loader(_):
        raise ValueError("No certified pre-lock market and action path has been supplied")
    result = evaluate([{**r,"evidence":{"dated_issue_identity":True,"eligible_historical_universe":True,
                  "compatible_price_convention":False},"certified_prior_excess":None} for r in dated],
                      policy,forbidden_loader)
    development_q=[r for r in panel if START<=r["available_at"].astimezone(NY).date()<LOCK]
    mature_dates={r["decision"] for r in pairs}
    first_session = min((r["session_index"] for r in pairs),default=0)
    blocks = len({(r["session_index"]-first_session)//policy["holding_sessions"] for r in pairs})
    return {"policy_version":policy["version"],"policy_sha256":digest(CONFIG),"locked_boundary":str(LOCK),
            "phase4d_input_cohort":dict(zip(("issuer_quarters","issuers"),baseline)),
            "accounting_failures":dict(failures),"valid_original_financial_issuer_quarters":len(panel),
            "development_financial_issuer_quarters":len(development_q),
            "development_financial_issuers":len({r["cik"] for r in development_q}),
            "independently_verified_financial_clock_quarters":sum(r["availability_basis"]=="verified" for r in development_q),
            "observed_mature_monthly_candidates":len(pairs),"mature_months_before_identity":len(mature_dates),
            "candidate_holding_block_occupancy_upper_bound":blocks,"locked_maturity_censored":censored,
            "advisory_market_id_candidates":len(advisory),"complete_prior_raw_alpaca_proxy_and_liquidity":len(observed_market_proxy),
            "predeclared_eligibility":{"dated_issue_and_membership":len(dated),"compatible_prior_total_return":0,
                                      "certified_prospective_action_and_return_path":0},
            "planning_sensitivity":{"power_target":policy["planning_power"],
                "normal_approx_required_independent_blocks_by_assumed_block_sd_pct":
                   {str(sd):int(np.ceil((2.8016*sd/(policy["minimum_economic_increment_bps"]/100))**2))
                    for sd in (1,2,4)},"assumed_not_estimated":True},
            "study":result,"runtime_seconds":round(perf_counter()-timer,4),"peak_rss_bytes":peak_rss_bytes(),
            "cost_usd":0}
