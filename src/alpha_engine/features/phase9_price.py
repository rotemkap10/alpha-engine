"""Registered Phase 9 daily price-formation and label stages."""
from collections import Counter, defaultdict
from datetime import date, timedelta
from hashlib import sha256
from itertools import batched, groupby
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.ownership_archive import digest_file
from alpha_engine.features.phase6a_inputs import cited_universe, policy_for
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.research_universe import (
    BENCHMARKS, DEVELOPMENT, LOCK, action_terms, covering_action_window, grid,
)
from alpha_engine.features.return_labels import Request, Window, leg_return, marks, path_reasons, plan_window
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS

REGISTRY = Path("docs/PHASE_9_EXPERIMENT_REGISTRY.md")
COSTS = (40, 75, 150)
FEATURES = ("slope_60", "regression_r2", "trend_residual_variance", "volatility_normalized_slope",
            "trend_score", "slope_change_20", "relative_strength_20", "market_adjusted_cumulative_20",
            "relative_volume_20", "log_dollar_volume_anomaly_20", "shock_by_relative_volume",
            "volatility_5", "volatility_60", "downside_volatility_60", "volatility_ratio_5_60",
            "drawdown_60", "distance_to_high_20", "positive_fraction_60", "reversal_fraction_60",
            "path_efficiency_60")
MATCH = ("beta", "volatility", "log_dollar", "log_prior_price", "trend_20")


def registry_hash():
    frozen,_,_=REGISTRY.read_bytes().partition(b"\n<!-- Phase 9 result docket -->\n")
    return sha256(frozen).hexdigest()


def valid(values):
    return np.isfinite(values) & (values > 0)


def trailing(values, event_positions, size):
    return sliding_window_view(values, size)[event_positions - size]


def model(stock, market, event_stock, event_market):
    """Each stock and market matrix row consists exclusively of pre-event returns."""
    n = stock.shape[1]
    stock_mean = stock.mean(axis=1)
    market_mean = market.mean(axis=1)
    stock_demeaned = stock - stock_mean[:, None]
    market_demeaned = market - market_mean[:, None]
    denominator = np.sum(market_demeaned**2, axis=1)
    covariance = np.sum(stock_demeaned * market_demeaned, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        beta = covariance / denominator
        alpha = stock_mean - beta * market_mean
        residuals = stock - alpha[:, None] - beta[:, None] * market
        sigma = np.sqrt(np.sum(residuals**2, axis=1)/(n-2))
        epsilon = event_stock - alpha - beta*event_market
        z = (epsilon-residuals.mean(axis=1))/sigma
    allowed = ((denominator >= (n-1)*0.001**2) & (sigma >= 0.002)
               & (np.abs(beta) <= 5) & np.isfinite(z))
    return z, beta, epsilon, sigma, residuals, allowed


def trend(log_prices):
    time = np.arange(log_prices.shape[1], dtype=float)
    time -= time.mean()
    residual = log_prices - log_prices.mean(axis=1, keepdims=True)
    slope = np.sum(residual*time, axis=1) / np.sum(time*time)
    err = np.sum((residual-slope[:, None]*time)**2, axis=1)
    total = np.sum(residual**2, axis=1)
    r2 = np.divide(err, total, out=np.ones_like(err), where=total>0)
    return slope, np.clip(1-r2, 0, 1), err/(log_prices.shape[1]-2)


def characterization(logp, returns, market, volume, dollar, t, mkt20, residuals, z):
    p = trailing(logp, t, 60)
    slope, r2, err = trend(p)
    stock20 = returns[:, -20:].sum(axis=1)
    volatility = returns.std(axis=1, ddof=1)
    short = returns[:, -5:].std(axis=1, ddof=1)
    raw_vol = np.nanmedian(trailing(volume,t,20),axis=1)
    raw_dollar = np.nanmedian(trailing(dollar,t,20),axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        result = (slope, r2, err, slope/volatility, slope*r2,
                  trend(p[:, -20:])[0]-trend(p[:, -40:-20])[0],
                  stock20-mkt20, residuals[:, -20:].sum(axis=1),
                  volume[t]/raw_vol, np.log(dollar[t]/raw_dollar), z*np.log(volume[t]/raw_vol),
                  short, volatility, np.sqrt(np.mean(np.minimum(returns,0)**2, axis=1)), short/volatility,
                  np.exp(logp[t-1]-p.max(axis=1))-1, np.exp(logp[t]-p[:, -20:].max(axis=1))-1,
                  np.mean(returns>0,axis=1), np.mean(returns[:, 1:]*returns[:, :-1]<0,axis=1),
                  np.abs(returns.sum(axis=1))/np.abs(returns).sum(axis=1))
    return dict(zip(FEATURES, result, strict=True))


def read_formation_prices(store, ids, start):
    # Subsequent opens enter this stage only as boolean presence.
    return store.db.execute("""
        SELECT security_id,session,close,volume,
               coalesce(open>0 AND isfinite(open) AND volume>0 AND isfinite(volume)
                        AND payload_sha256 IS NOT NULL,FALSE) AS open_present,
               payload_sha256 IS NOT NULL AS sourced
        FROM daily_prices
        WHERE provider=? AND adjustment=? AND currency='USD' AND security_id IN (SELECT unnest(?::VARCHAR[]))
          AND session>=? AND session<? ORDER BY security_id,session
    """, [MARKET_PROVIDER, RAW_BASIS, list(ids), start, LOCK]).fetchall()


def arrays(rows, positions):
    price = np.full(len(positions), np.nan)
    volume = price.copy()
    opened = np.zeros(len(positions), bool)
    received = opened.copy()
    for _, day, close, vol, has_open, sourced in rows:
        q = positions.get(day)
        if q is None:
            continue
        received[q] = True
        opened[q] = has_open
        if sourced and close is not None and vol is not None:
            price[q], volume[q] = close, vol
    marked = valid(price) & valid(volume)
    price[~marked] = np.nan
    volume[~marked] = np.nan
    return price, volume, opened, received


def scope_terms(universe, symbol, cik, start, end, *, formation):
    scope = covering_action_window(universe.actions.get(symbol, ()), start, end)
    return action_terms(scope, universe.official.get(cik, ()), start, end, formation=formation)[1]


def compatibility(universe, span, calendar, t, horizon, opened, benchmark):
    days = calendar[0]
    e, x = t+1, t+1+horizon
    if x+1 >= len(days):
        return "maturity_at_locked_boundary"
    if not span.brackets(days[t],days[x]):
        return "identity_bookend_before_exit"
    if not benchmark[horizon][t]:
        return "benchmark_incompatible"
    if not opened[e]:
        return "missing_entry_open_or_volume"
    if not opened[x]:
        return "missing_exit_open_or_volume"
    if not np.all(opened[e+1:x]):
        return "missing_interior_open_or_volume"
    if str(days[e]) in universe.halt_sessions or str(days[x]) in universe.halt_sessions:
        return "documented_halt_at_endpoint"
    reason = scope_terms(universe, span.symbol, span.cik, days[e], days[x], formation=False)
    return reason[0] if reason else "compatible"


def benchmark_compatibility(universe, calendar, opened):
    days = calendar[0]
    compatible = {}
    for horizon in (5,21):
        result = np.zeros(len(days), bool)
        for t in range(len(days)-horizon-2):
            e, x = t+1, t+1+horizon
            result[t] = (np.all(opened[e:x+1]) and str(days[e]) not in universe.halt_sessions
                         and str(days[x]) not in universe.halt_sessions
                         and not scope_terms(universe,"IWM",None,days[e],days[x],formation=False))
        compatible[horizon] = result
    return compatible


def stock_formation(sid, rows, calendar, universe, market_log, formation_market, benchmark, stage, path_counts,
                    features, examples, *, trend_sessions=None):
    days, _, ix = calendar
    spans = universe.intervals[sid]
    earliest = next(i for i, d in enumerate(days) if d>=DEVELOPMENT)
    close, volume, opened, received = arrays(rows,ix)
    subset = np.array([any(span.brackets(day,day) for span in spans) for day in days])
    subset[:earliest] = False
    stage["corroborated_daily_session_slots"] += int(subset.sum())
    stage["corroborated_sessions_missing_row"] += int((subset & ~received).sum())
    stage["corroborated_sessions_with_valid_close_and_volume"] += int((subset & valid(close)).sum())
    stage["corroborated_sessions_with_valid_open_and_volume"] += int((subset & opened).sum())
    logp = np.log(close)
    daily = np.r_[np.nan,np.diff(logp)]
    dollar = close*volume
    t = np.arange(earliest,len(days)) if trend_sessions is None else trend_sessions
    eligible = valid(close[t]) & (close[t]>=5)
    stage["event_day_valid_close_and_minimum_price"] += int((eligible & subset[t]).sum())
    t = t[eligible & subset[t]]
    if not t.size:
        return []
    dvol = np.median(trailing(dollar,t,20),axis=1)
    z, beta, epsilon, sigma, residuals, stable = model(trailing(daily,t,60),trailing(market_log,t,60),daily[t],market_log[t])
    stable &= valid(dvol) & (dvol>=1_000_000) & formation_market[t]
    stage["stable_regression_and_liquid_before_continuity"] += int(stable.sum())
    intervals = {}
    for j in np.flatnonzero(stable):
        q = t[j]
        span = universe.identity(sid,days[q-61],days[q])
        if span is None:
            stage["formation_identity_not_continuous"] += 1
            continue
        why = scope_terms(universe,span.symbol,span.cik,days[q-61],days[q],formation=True)
        if why:
            stage["formation_"+why[0]] += 1
            continue
        intervals[j] = span
    if not intervals:
        return []
    j = np.array(list(intervals))
    tt = t[j]
    stock = trailing(daily,tt,60)
    market = trailing(market_log,tt,60)
    stock_risk = stock.std(axis=1,ddof=1)
    equity_trend = stock[:, -20:].sum(axis=1)
    context_risk = market[:, -20:].std(axis=1,ddof=1)
    math = characterization(logp,stock,market,volume,dollar,tt,market[:, -20:].sum(axis=1),residuals[j],z[j])
    for name, values in math.items():
        features[name] += int(np.isfinite(values).sum())
    output = []
    for k, original in enumerate(j):
        t0 = int(tt[k])
        span = intervals[original]
        # Holding-path checks never affect arm assignment or the event cooldown.
        if trend_sessions is not None:
            path = compatibility(universe,span,calendar,t0,21,opened,benchmark)
            output.append({"t":t0,"decision":days[t0],"security_id":sid,"cik":span.cik,"ticker":span.symbol,
                           "slope":float(math["slope_60"][k]),"r2":float(math["regression_r2"][k]),
                           "trend_score":float(math["trend_score"][k]),"drawdown":float(math["drawdown_60"][k]),
                           "momentum_log":float(stock[k].sum()),"volatility":float(stock_risk[k]),"beta":float(beta[original]),
                           "log_dollar":float(np.log(dvol[original])),"compatibility":path})
            continue
        checks = tuple(compatibility(universe,span,calendar,t0,h,opened,benchmark) for h in (5,21))
        for h, why in zip((5,21),checks,strict=True):
            path_counts[h][why] += 1
        if len(examples)<30 and t0 % 51 == 0:
            examples.append({"security_id":sid,"event":days[t0],**{n:float(x[k]) for n,x in math.items()}})
        output.append((t0,sid,span.cik,span.symbol,float(z[original]),float(daily[t0]),float(beta[original]),
                       float(stock_risk[k]),float(np.log(dvol[original])),float(logp[t0-1]),float(equity_trend[k]),
                       float(context_risk[k]),checks[0],checks[1]))
    return output


def match_arms(formations, calendar):
    all_output = []
    last_event = {}
    date_info = {}
    for t, values in sorted(formations.items()):
        event_rows = sorted(values,key=lambda x:x[1])
        eligible = [r for r in event_rows if r[4]<=-2.5]
        controls = [r for r in event_rows if r[4]>-2.5]
        chosen = []
        for item in eligible:
            issuer = item[2]
            if t-last_event.get(issuer,-100)<6:
                continue
            last_event[issuer] = t
            chosen.append(item)
        if not chosen:
            continue
        d = calendar[0][t]
        window = plan_window(calendar,d,5)
        date_info[str(d)] = {"formation":len(event_rows),"raw_shocks":len(eligible),"registered_shocks":len(chosen),
                             "has_mature_window":window.mature}
        if controls:
            x = np.asarray([r[6:11] for r in event_rows])
            iqr = np.diff(np.quantile(x,[.25,.75],axis=0),axis=0)[0]
            keep = iqr>1e-12
            donors = np.asarray([r[6:11] for r in controls])[:, keep]/iqr[keep]
        def record(arm,row,pair=None,distance=None):
            return {"arm":arm,"event":d,"security_id":row[1],"cik":row[2],"ticker":row[3],"z":row[4],
                    "raw_event_log_return":row[5],**dict(zip(MATCH,row[6:11],strict=True)),"iwm_trailing_vol":row[11],
                    "path_5":row[12],"path_21":row[13],"matched_to":pair,"match_distance":distance,
                    "entry":window.entry,"exit":window.exit,"maturity":window.maturity}
        for item in chosen:
            all_output.append(record("A",item,item[1]))
            if not controls:
                continue
            v = np.asarray(item[6:11])[keep]/iqr[keep]
            distance = np.sum((donors-v)**2,axis=1)
            for i, r in enumerate(controls):
                if r[2]==item[2]:
                    distance[i] = np.inf
            position = int(np.argmin(distance))
            if np.isfinite(distance[position]):
                all_output.append(record("B",controls[position],item[1],float(np.sqrt(distance[position]))))
        for arm, key in (("C",lambda r:(r[5],r[1])),("D",lambda r:(-r[10],r[1]))):
            all_output.extend(record(arm,item) for item in sorted(event_rows,key=key)[:len(chosen)])
    return all_output,date_info


def formation(settings, reports):
    start = perf_counter()
    policy_for(settings)
    calendar = grid(date(2019,8,1),LOCK)
    days, _, ix = calendar
    universe = cited_universe(settings)
    actions_input = settings.data_dir/"reports/phase5d/scale_actions.json"
    formations = defaultdict(list)
    feature_counts, stage = Counter(),Counter()
    examples = []
    paths = {5: Counter(),21: Counter()}
    sid_count = 0
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        baseline = store.query("""SELECT COUNT(*) AS raw_rows, COUNT(DISTINCT security_id) AS securities,
              count(*) FILTER(WHERE open>0 AND isfinite(open)) AS positive_open,
              count(*) FILTER(WHERE close>0 AND isfinite(close)) AS positive_close,
              count(*) FILTER(WHERE volume>0 AND isfinite(volume)) AS positive_volume
              FROM daily_prices WHERE provider=? AND adjustment=? AND currency='USD'
                 AND session>=? AND session<?""",[MARKET_PROVIDER,RAW_BASIS,DEVELOPMENT,LOCK])[0]
        checks = {}
        for ticker,sid in BENCHMARKS.items():
            price,vol,opened,received = arrays(read_formation_prices(store,[sid],days[0]),ix)
            ix_dev = np.array([d>=DEVELOPMENT for d in days])
            checks[ticker] = {"observed_rows":int(received[ix_dev].sum()),"positive_close_and_volume":int(valid(price[ix_dev]).sum()),
                              "positive_open_and_volume":int(opened[ix_dev].sum())}
            if ticker=="IWM":
                with np.errstate(invalid="ignore"):
                    market = np.r_[np.nan,np.diff(np.log(price))]
                formation_market = np.array([
                    t>=61 and not scope_terms(universe,"IWM",None,days[t-61],d,formation=True)
                    for t,d in enumerate(days)
                ])
                benchmark = benchmark_compatibility(universe,calendar,opened)
        for batch in batched(sorted(universe.intervals),72):
            rows = read_formation_prices(store,batch,days[0])
            for sid, group in groupby(rows,key=lambda r:r[0]):
                selection = stock_formation(sid,group,calendar,universe,market,formation_market,benchmark,
                                            stage,paths,feature_counts,examples)
                sid_count += bool(selection)
                for r in selection:
                    formations[r[0]].append(r)
    cohort, date_info = match_arms(formations,calendar)
    shocks = [r for r in cohort if r["arm"]=="A"]
    mature = [r for r in shocks if r["maturity"] is not None]
    dates = sorted({r["event"] for r in mature})
    temporal = {str(y):{"eligible_stock_days":sum(len(rr) for t,rr in formations.items() if days[t].year==y),
                        "events":sum(r["event"].year==y for r in shocks)} for y in (2020,2021,2022)}
    week_starts = [t for t in sorted(formations) if days[t].isocalendar()[:2]!=days[t-1].isocalendar()[:2]]
    weekly = {str(days[t]):sum(r[-1]=="compatible" for r in formations[t]) for t in week_starts}
    qualifying_weekly = [t for t in week_starts if weekly[str(days[t])]>=80]
    trend_windows = [Window(days[t],21,days[t+1],days[t+22],days[t+23]) for t in qualifying_weekly]
    structural = sum(r["path_5"]=="compatible" for r in mature)
    result = {"raw_market_archive":baseline,"benchmark_sessions":checks,
              "conditional_bookend_issues":len(universe.intervals),"eligible_formation_securities":sid_count,
              "eligible_daily_observations":sum(map(len,formations.values())),"daily_decision_dates":len(formations),
              "first_decision":days[min(formations)],"last_decision":days[max(formations)],"by_year":temporal,
              "detailed_daily_eligibility":dict(stage),"path_coverage":paths,"feature_coverage":dict(feature_counts),
              "trend_quality_weekly_upside_study_support":{"formation_weekly_sessions":len(weekly),
                  "compatible_rows":sum(weekly.values()),"dates_at_80_compatible_names":len(qualifying_weekly),
                  "disjoint_21_session_calendar_holds":disjoint_count(trend_windows),"weekly_compatible_names":weekly},
              "reproducible_predictor_examples":examples,"events_by_date":date_info,"detected_shocks_before_cooldown":
              sum(x["raw_shocks"] for x in date_info.values()),"registered_shocks":len(shocks),
              "mature_shocks":len(mature),"compatible_mature_shocks":structural,"shock_issue_count":len({r["security_id"] for r in mature}),
              "shock_issuer_count":len({r["cik"] for r in mature}),"event_dates":len(dates),
              "first_event":min(dates),"last_event":max(dates),
              "disjoint_calendar_holds":disjoint_count(plan_window(calendar,d,5) for d in dates),
              "median_cross_section":float(np.median([len(x) for x in formations.values()])),
              "numerical_outcome_fields_projected":False,"runtime_seconds":round(perf_counter()-start,3),
              "peak_rss_bytes":peak_rss_bytes()}
    result["gate_passed"] = (structural>=500 and result["shock_issuer_count"]>=100 and len(dates)>=60
                             and result["disjoint_calendar_holds"]>=30)
    registry = {"registry_sha256":registry_hash(),"actions_sha256":digest_file(actions_input)}
    pin = reports/"reversal_formation_pin.json"
    cohort_path = reports/"reversal_roster.parquet"
    staging = reports/"reversal_roster.tmp.parquet"
    pq.write_table(pa.Table.from_pylist(cohort),staging,compression="zstd")
    registry["roster_sha256"] = digest_file(staging)
    if pin.exists() and json.loads(pin.read_text()) != registry:
        staging.unlink()
        raise ValueError("The frozen daily roster or source changed on replay")
    staging.replace(cohort_path)
    save_json(pin,registry)
    save_json(reports/"reversal_formation.json",result)
    return {k:v for k,v in result.items() if k not in {"events_by_date","reproducible_predictor_examples"}}


def price_requests(store, rows, universe, calendar):
    requests = {}
    dayix = calendar[2]
    for row in rows:
        key = row["security_id"],row["event"]
        if key in requests:
            continue
        w = plan_window(calendar,row["event"],5)
        if row["path_5"] != "compatible" or not w.mature:
            requests[key] = None
            continue
        span = universe.identity(row["security_id"],calendar[0][dayix[row["event"]]-61],row["event"])
        if not span:
            raise ValueError("Frozen formation identity no longer exists")
        a = universe.leg(row["security_id"],row["ticker"],w,interval=span)
        b = universe.leg(BENCHMARKS["IWM"],"IWM",w)
        req = Request(w,a,b,"split_adjusted_price",round_trip_bps=COSTS)
        if path_reasons(req):
            raise ValueError("Frozen short path no longer reconciles")
        requests[key] = req
    marked = marks(store, [x for x in requests.values() if x], numeric=True)
    days, _, ix = calendar
    keys = {(sid,day) for (sid,_),req in requests.items() if req
            for day in days[ix[req.window.entry]:ix[req.window.exit]]}
    ranges = read_excursions(store,keys)
    values = {}
    for key, req in requests.items():
        if req is None:
            continue
        w = req.window
        need = [(leg.security_id,day,"open") for leg in (req.asset,req.benchmark) for day in (w.entry,w.exit)]
        if any(m not in marked for m in need):
            continue
        a,b = (leg_return(req,leg,marked) for leg in (req.asset,req.benchmark))
        prices = [ranges.get((key[0],day)) for day in days[ix[w.entry]:ix[w.exit]]]
        opening = marked[(key[0],w.entry,"open")]["mark_price"]
        adverse, favorable = excursions(w,req.asset.adjustments,prices,days,ix,opening)
        values[key] = {"asset":a,"iwm":b,"relative":a-b,"adverse":adverse,"favorable":favorable,
                       "asset_entry_open":opening,
                       "asset_entry_payload_sha256":marked[(key[0],w.entry,"open")]["payload_sha256"],
                       "asset_exit_payload_sha256":marked[(key[0],w.exit,"open")]["payload_sha256"],
                       "iwm_entry_payload_sha256":marked[(BENCHMARKS["IWM"],w.entry,"open")]["payload_sha256"],
                       "iwm_exit_payload_sha256":marked[(BENCHMARKS["IWM"],w.exit,"open")]["payload_sha256"]}
    return [{**r,**values.get((r["security_id"],r["event"]),{}),
             "outcome_status": "priced" if (r["security_id"],r["event"]) in values
             else r["path_5"] if r["path_5"]!="compatible" else "verified_endpoint_mark_missing"} for r in rows]


def read_excursions(store,keys):
    if not keys:
        return {}
    table = pa.Table.from_pylist([{"sid":sid,"session":day} for sid,day in sorted(keys)])
    store.db.register("phase9_excursion_keys",table)
    try:
        rows = store.db.execute("""
           SELECT p.security_id,p.session,p.low,p.high FROM phase9_excursion_keys k
           JOIN daily_prices p ON p.security_id=k.sid AND p.session=k.session
           WHERE p.session<? AND p.provider=? AND p.adjustment=? AND p.currency='USD' AND p.volume>0
             AND isfinite(p.volume) AND p.payload_sha256 IS NOT NULL AND p.low>0 AND isfinite(p.low)
             AND p.high>=p.open AND p.open>=p.low AND isfinite(p.high)
        """,[LOCK,MARKET_PROVIDER,RAW_BASIS]).fetchall()
    finally:
        store.db.unregister("phase9_excursion_keys")
    return {(sid,day):(lo,hi) for sid,day,lo,hi in rows}


def excursions(window, adjustments, prices, days, ix, opening):
    if any(price is None for price in prices):
        return None,None
    splits = {x.session:x.new_shares_per_old_share for x in adjustments}
    lo,hi,split = 0.0,0.0,1.0
    for k,(low,high) in enumerate(prices, ix[window.entry]):
        split *= splits.get(days[k],1)
        lo = min(lo, low*split/opening-1)
        hi = max(hi, high*split/opening-1)
    return lo,hi


def dependent_interval(sessions, issuers, other, effects, block, seed, *, weight_by_date=True):
    """Positive multiplicative issuer and contiguous time-block weights with equal-date means."""
    from numpy.random import default_rng
    if not len(effects):
        return None
    date_index = np.array(sessions,dtype=int)
    n_dates = int(date_index.max())+1
    tids = date_index//block
    issuer_keys = sorted(set(issuers)|set(other))
    ids = {cik:i for i,cik in enumerate(issuer_keys)}
    first = np.asarray([ids[x] for x in issuers],dtype=int)
    second = np.asarray([ids[x] for x in other],dtype=int)
    rng = default_rng(seed+block)
    used = np.unique(date_index)
    weights_one = np.ones(len(effects))
    denominators = np.bincount(date_index,weights_one,minlength=n_dates)
    observed = np.bincount(date_index,effects,minlength=n_dates)[used]/denominators[used]
    estimates = []
    for _ in range(999):
        iw = rng.exponential(size=len(ids))
        tw = rng.exponential(size=int(tids.max())+1)
        pair_w = iw[first] * np.where(first==second,1.0,iw[second])
        num = np.bincount(date_index,pair_w*effects,minlength=n_dates)[used]
        den = np.bincount(date_index,pair_w if weight_by_date else weights_one,minlength=n_dates)[used]
        estimates.append(float(np.average(num/den,weights=tw[used//block])))
    return {"point":float(observed.mean()),"interval_95":np.quantile(estimates,[.025,.975]).tolist(),
            "draws":len(estimates),"date_block_sessions":block,"issuer_groups":len(ids),"decision_dates":len(used)}


def equal_date(rows, key):
    values = defaultdict(list)
    for r in rows:
        if r.get(key) is not None:
            values[r["event"]].append(r[key])
    return float(np.mean([np.mean(xs) for xs in values.values()])) if values else None


def describe_arm(rows):
    priced = [r for r in rows if r["outcome_status"]=="priced"]
    raw = np.asarray([r["asset"] for r in priced])
    result = {"registered_allocations":len(rows),"observed":len(priced),
              "unique_issuers_priced":len({r["cik"] for r in priced}), "priced_dates":len({r["event"] for r in priced}),
              "status":dict(Counter(r["outcome_status"] for r in rows)),
              "volatility_before_marks":equal_date(rows,"volatility"),"beta_before_marks":equal_date(rows,"beta")}
    if not len(raw):
        return result
    costs = {}
    for bp in COSTS:
        fee = bp/10000
        net = [{**r,"positive":r["asset"]>fee,"outperformed":r["relative"]>fee,
                "severe":r["asset"]-fee<=-.05} for r in priced]
        costs[str(bp)] = {"equal_date_net_absolute":equal_date(priced,"asset")-fee,
                          "equal_date_net_iwm_relative":equal_date(priced,"relative")-fee,
                          "equal_date_positive_frequency":equal_date(net,"positive"),
                          "equal_date_iwm_beat_frequency":equal_date(net,"outperformed"),
                          "equal_date_severe_loss_frequency":equal_date(net,"severe")}
    excursion_count = sum(r["adverse"] is not None for r in priced)
    result.update({"equal_date_gross_absolute":equal_date(priced,"asset"),"pooled_mean_gross_absolute":float(raw.mean()),
                   "equal_date_gross_relative":equal_date(priced,"relative"),
                   "equal_date_gross_iwm":equal_date(priced,"iwm"),
                   "pooled_return_quantiles_05_25_50_75_95":np.quantile(raw,[.05,.25,.5,.75,.95]).tolist(),
                   "pooled_relative_quantiles_05_25_50_75_95":np.quantile([r["relative"] for r in priced],
                                                                      [.05,.25,.5,.75,.95]).tolist(),
                   "excursion_prices_available":excursion_count,
                   "mean_maximum_adverse_excursion":equal_date(priced,"adverse"),
                   "mean_maximum_favorable_excursion":equal_date(priced,"favorable"),
                   "round_trip_stress":costs})
    return result


def paired_analysis(rows,calendar):
    a = {(r["event"],r["matched_to"]):r for r in rows if r["arm"]=="A"}
    b = {(r["event"],r["matched_to"]):r for r in rows if r["arm"]=="B"}
    keys = sorted(a.keys() & b.keys())
    paired = [(a[k],b[k]) for k in keys if a[k]["outcome_status"]==b[k]["outcome_status"]=="priced"]
    ix = calendar[2]
    def diagnostic(items, full=False):
        exposure = [{"event":x["event"],"diff":x["asset"]-y["asset"],"mark_a":x["asset"],"mark_b":y["asset"],
                     "d_beta":x["beta"]-y["beta"],"d_vol":x["volatility"]-y["volatility"]} for x,y in items]
        result = {"paired":len(items),"dates":len({x["event"] for x,_ in items}),
                  "difference":equal_date(exposure,"diff"),"a_gross":equal_date(exposure,"mark_a"),
                  "b_gross":equal_date(exposure,"mark_b"),"beta_difference":equal_date(exposure,"d_beta"),
                  "volatility_difference":equal_date(exposure,"d_vol")}
        if items and (full or result["dates"]>=30):
            day=[ix[x["event"]] for x,_ in items]
            f=[x["cik"] for x,_ in items]
            s=[y["cik"] for _,y in items]
            differences=np.asarray([x["asset"]-y["asset"] for x,y in items])
            result["block_10"] = dependent_interval(day,f,s,differences,10,20260901)
            if full:
                result["block_21"] = dependent_interval(day,f,s,differences,21,20260901)
        return result
    primary = diagnostic(paired,True)
    primary["requested_pairs"] = len(keys)
    primary["unmatched_signals"] = len(a)-len(keys)
    primary["pairs_missing_or_censored"] = len(keys)-len(paired)
    primary["calendar_disjoint_priced_intervals"] = disjoint_count(
        plan_window(calendar,d,5) for d in {x["event"] for x,_ in paired})
    temporal = {str(y):diagnostic([(x,b) for x,b in paired if x["event"].year==y]) for y in (2020,2021,2022)}
    stability = {
        "high_trailing_iwm_volatility":diagnostic([(x,b) for x,b in paired if x["iwm_trailing_vol"]>=.015]),
        "lower_trailing_iwm_volatility":diagnostic([(x,b) for x,b in paired if x["iwm_trailing_vol"]<.015]),
        "excluding_covid_shock_window":diagnostic([(x,b) for x,b in paired if not date(2020,2,24)<=x["event"]<=date(2020,6,30)]),
        "excluding_2022":diagnostic([(x,b) for x,b in paired if x["event"].year!=2022]),
    }
    return primary,temporal,stability


def comparative_dates(rows):
    by_arm = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["outcome_status"]=="priced":
            by_arm[r["arm"]][r["event"]].append(r["relative"])
    result = {}
    for arm in ("C","D"):
        a,b = by_arm["A"],by_arm[arm]
        intersection = sorted(a.keys() & b.keys())
        effects = [np.mean(a[d])-np.mean(b[d]) for d in intersection]
        result["A_minus_"+arm] = {"same_priced_dates":len(intersection),"same_date_relative_lift":float(np.mean(effects)),
                                 "per_year":{str(y):float(np.mean([effect for d,effect in zip(intersection,effects,strict=True)
                                                                  if d.year==y])) for y in (2020,2021,2022)
                                             if any(d.year==y for d in intersection)}}
    return result


def event_filing_overlap(store,rows):
    events = [r for r in rows if r["arm"]=="A"]
    ciks = sorted({r["cik"] for r in events})
    filings = store.query("""SELECT DISTINCT cik, form, items,
                  CAST(timezone('America/New_York', acceptance_at) AS DATE) AS filing_day
        FROM filings WHERE provider='sec' AND form IN ('10-K','10-Q','8-K')
          AND cik IN (SELECT unnest(?::BIGINT[])) AND acceptance_at IS NOT NULL
          AND filed_date>=? AND filed_date<?""",[ciks,DEVELOPMENT,LOCK])
    by_stock = defaultdict(set)
    for r in filings:
        labels = by_stock[(r["cik"],r["filing_day"])]
        labels.add(r["form"])
        if r["form"]=="8-K":
            labels.update(f"8-K Item {x}" for x in (r["items"] or "").split(",") if x in {"1.01","2.02","2.03","3.02"})
    counts = Counter()
    subset = defaultdict(list)
    for r in events:
        found = by_stock[(r["cik"],r["event"])]
        counts.update(found)
        if found:
            counts["any"] += 1
        if r["outcome_status"]=="priced":
            subset["same_date_sec_acceptance" if found else "no_same_date_acceptance"].append(r)
    return {"same_new_york_calendar_date":dict(counts),
            "relative_gross_descriptive":{k:equal_date(xs,"relative") for k,xs in subset.items()},
            "matched_timing_basis":"SEC acceptance proxy. Actual earnings and other announcement clocks remain unverified."}


def evaluate(settings,reports):
    start = perf_counter()
    registry = json.loads((reports/"reversal_formation_pin.json").read_text())
    cohort = reports/"reversal_roster.parquet"
    if registry != {"registry_sha256":registry_hash(),
                    "actions_sha256":digest_file(settings.data_dir/"reports/phase5d/scale_actions.json"),
                    "roster_sha256":digest_file(cohort)}:
        raise ValueError("Daily outcome-blind registration changed")
    audit = json.loads((reports/"reversal_formation.json").read_text())
    if not audit["gate_passed"]:
        raise ValueError("Registered daily sample did not meet the structural gate")
    rows = pq.read_table(cohort).to_pylist()
    calendar = grid(date(2019,8,1),LOCK)
    universe = cited_universe(settings)
    outcomes = []
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        grouped = [list(v) for _,v in groupby(rows,key=lambda r:r["event"])]
        for group in batched(grouped,20):
            outcomes.extend(price_requests(store,[r for day in group for r in day],universe,calendar))
        filings = event_filing_overlap(store,outcomes)
    a = {arm:describe_arm([r for r in outcomes if r["arm"]==arm]) for arm in "ABCD"}
    primary, temporal, stability = paired_analysis(outcomes,calendar)
    progress = (primary["difference"]>=.005 and primary["block_10"]["interval_95"][0]>0 and
                a["A"]["round_trip_stress"]["75"]["equal_date_net_absolute"]>0 and
                sum(v["difference"]>0 for v in temporal.values())>=2)
    # Build the schema from priced records first so source columns are retained on censors as nulls.
    priced = [r for r in outcomes if r["outcome_status"]=="priced"]
    sample_schema = pa.Table.from_pylist(priced[:100]).schema
    pq.write_table(pa.Table.from_pylist(outcomes,schema=sample_schema),reports/"reversal_outcomes.parquet",compression="zstd")
    result = {"advances_to_specialized_ml":bool(progress),"arms":a,"primary_paired_A_minus_B":primary,
              "A_minus_B_by_year":temporal,"calendar_and_regime_sensitivity":stability,
              "same_date_baseline_comparisons":comparative_dates(outcomes),"filing_overlap":filings,
              "design":"event study, no concurrent capital or reinvestment simulation",
              "maximum_maturity":max(r["maturity"] for r in priced),"holdout_outcomes_read":0,
              "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    save_json(reports/"reversal_results.json",result)
    return result
