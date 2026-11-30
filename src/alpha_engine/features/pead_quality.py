"""Assemble a paired PEAD readiness dataset before projecting returns."""

from collections import Counter, defaultdict
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from itertools import batched
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.earnings_pilot import NY, eligible_decision, stats
from alpha_engine.features.fundamentals import compute_fundamentals
from alpha_engine.features.pead_actions import CASE_FILE, verify_action_evidence
from alpha_engine.features.pead_evidence import (
    PUBLIC_EVIDENCE, REGISTRATION, archive_match, digest, earlier_clock, frozen_source, read_registration,
    read_sample, write_json,
)
from alpha_engine.features.regimes import CLOCK_STEP, HOLDOUT_START, holdout_clock, market_path
from alpha_engine.features.source import align_market, grid, market_inputs, resolve_targets
from alpha_engine.features.study import build_folds, fold_masks, load_protocol

BASE_COLUMNS = ("event_id","sue","iwm_status_30","train_fold_mask_30","validation_fold_mask_30",
                "entry_session_30","exit_session_30","label_available_at_30","fundamental_snapshot_ids")
ARMS = {"A":("original","legacy"), "B":("corrected","legacy"),
        "C":("original","screened"), "D":("corrected","screened")}
PHASE3C_ACTIONS = {
    320193:[("2020-08-31","forward_split"),("2022-05-06","cash_dividend")],
    40545:[("2021-08-02","reverse_split")], 1326801:[("2022-06-09","name_change")],
    1418091:[("2022-10-27","cash_merger")], 51143:[("2021-11-04","spin_off")],
}


def eps_history(store, ciks):
    rows = store.query("""
        SELECT cik,version_id,metric,fiscal_year,fiscal_quarter,period_kind,period_start,period_end,unit,value,
               accession,calendar_accession,method,vintage,verified_available_at,acceptance_proxy_at,input_concepts
        FROM sec_normalized_v1 WHERE cik IN (SELECT unnest(?::BIGINT[])) AND metric='diluted_eps'
          AND period_kind='quarter' AND period_end<? AND coalesce(verified_available_at,acceptance_proxy_at)<?
        ORDER BY cik,coalesce(verified_available_at,acceptance_proxy_at),version_id
    """,[ciks,HOLDOUT_START,holdout_clock(HOLDOUT_START)])
    histories = defaultdict(list)
    for row in rows:
        histories[row["cik"]].append(row)
    return histories


def original_eps(history, event):
    matches = [r for r in history if r["period_end"]==event["period_end"]
               and r["accession"]==r["calendar_accession"]==event["event_accession"]
               and r["vintage"]=="current_period" and r["unit"]=="USD/shares"
               and r["method"]=="reported_standalone" and r["input_concepts"]==["EarningsPerShareDiluted"]]
    return matches[0] if len(matches)==1 else None


def recompute_sue(history, original, event, cutoff, basis):
    """The release is a separate observation. Prior sources must predate it."""
    if cutoff is None or original is None:
        return None, [], "release_eps_unverified"
    prior = [r for r in history if r["period_end"] < event["period_end"]
             and (r["verified_available_at"] or r["acceptance_proxy_at"]) < cutoff]
    quarter_slot = event["fiscal_year"]*4 + event["fiscal_quarter"]
    prior_ends = {r["period_end"] for r in prior if r["fiscal_year"]*4+r["fiscal_quarter"]==quarter_slot-1}
    if len(prior_ends)!=1 or next(iter(prior_ends))+timedelta(days=1)!=original["period_start"]:
        return None, [], "current_quarter_start_unconfirmed_from_pre_release_history"
    verified = basis=="source_corroborated_minute_end"
    # Reading the later periodic filing here validates identity, units and value only.
    # The new accession and version identify a release-backed EPS observation.
    current = {**original,"accession":event["item_accession"],"calendar_accession":event["item_accession"],
               "version_id":f"phase3d:exhibit:{event['item_accession']}:{event['period_end']}",
               "acceptance_proxy_at":cutoff,"verified_available_at":cutoff if verified else None}
    release_events = []
    if verified:
        release_events.append({"event_id":current["version_id"],"accession":current["accession"],
            "period_end":current["period_end"],"announcement_at":cutoff,"availability_at":cutoff,
            "announcement_method":basis,"availability_method":basis,"announcement_precision":"minute",
            "announcement_confidence":"verified","availability_confidence":"verified"})
    snapshots = compute_fundamentals([*prior,current], mode="exploratory", features=("sue",), events=release_events)
    snapshot = next((r for r in snapshots if r.period_end==event["period_end"] and r.available_at==cutoff),None)
    if not snapshot:
        return None, [], "no_sue_snapshot"
    value = snapshot.values.get("sue")
    flags = ",".join(snapshot.flags.get("sue", ()))
    clocks = {r["version_id"]:(r["verified_available_at"] or r["acceptance_proxy_at"]) for r in [*prior,current]}
    deps = [{"version_id":key,"available_at":clocks[key]} for key in snapshot.provenance.get("sue",())]
    if any(r["available_at"]>=cutoff for r in deps if r["version_id"]!=current["version_id"]):
        raise ValueError("A historical EPS dependency reached the release cutoff")
    return value, deps, flags or "eligible"


def plan_window(decision, calendar, folds):
    days, opens, index = calendar
    if not decision:
        return None, None, None, 0, 0
    entry = index[decision]+1
    if entry>=len(days):
        return None,None,None,0,0
    exit_ = entry+30
    if exit_+1>=len(days):
        return days[entry],None,None,0,0
    maturity = opens[exit_]
    if maturity >= holdout_clock(HOLDOUT_START):
        raise ValueError("Label maturity reached the locked holdout")
    return days[entry],days[exit_],maturity,*fold_masks(decision,days[exit_+1],folds)


def case_inventory(action_rows):
    by_cik = defaultdict(list)
    for issuer, events in PHASE3C_ACTIONS.items():
        by_cik[issuer].extend((date.fromisoformat(day),kind) for day,kind in events)
    for row in action_rows:
        if row["type"]=="halt":
            by_cik[None].extend((date.fromisoformat(day),"documented_marketwide_halt") for day in row["halt_days"])
        else:
            by_cik[row["cik"]].append((date.fromisoformat(row["day"]),row["type"]))
    return by_cik


def path_eligibility(source, key, calendar, window):
    entry, exit_, maturity, _, _ = window
    if entry is None or exit_ is None:
        return "censored_holdout_boundary", "censored_holdout_boundary", [], []
    assert maturity < holdout_clock(HOLDOUT_START)
    indices = calendar[2]
    a, b = indices[entry], indices[exit_]
    cutoff = maturity+CLOCK_STEP
    prices, edges = market_path(source,key,calendar,cutoff)
    aligned = align_market(source,key,calendar,cutoff)
    missing = []
    for i,label in ((a,"entry"),(b,"exit")):
        if not np.isfinite(prices[i]):
            missing.append(f"{label}_missing_or_ineligible_open")
    if not np.isfinite(prices[a:b+1]).all():
        missing.append("missing_or_ineligible_open_on_path")
    elif not edges[a+1:b+1].all():
        missing.append("discontinuity_ineligible_path")
    legacy = missing[0] if missing else "eligible"
    volume = aligned.series.volume
    zero = [label for i,label in ((a,"entry_zero_or_unknown_volume"),(b,"exit_zero_or_unknown_volume"))
            if not np.isfinite(volume[i]) or volume[i]<=0]
    if (not np.isfinite(volume[a:b+1]).all() or (volume[a:b+1]<=0).any()) and not zero:
        zero = ["zero_or_unknown_volume_inside_path"]
    endpoint_sources = [{k:aligned.rows.get(day,{}).get(k) for k in ("source_url","payload_sha256")}
                        for day in (entry,exit_)]
    return legacy, (missing+zero or ["eligible"])[0], missing+zero, endpoint_sources


def arm_entry_status(source, key, calendar, entry):
    if entry is None:
        return "censored_holdout_boundary", "censored_holdout_boundary"
    entry_pos = calendar[2][entry]
    entry_visible_at = calendar[1][entry_pos]+CLOCK_STEP
    if entry_visible_at>=holdout_clock(HOLDOUT_START):
        return "censored_entry_observability","censored_entry_observability"
    aligned = align_market(source,key,calendar,entry_visible_at)
    row = aligned.rows.get(entry,{})
    value = row.get("open")
    if value is None or not np.isfinite(value) or value<=0 or aligned.series.excluded[entry_pos]:
        return "entry_missing_or_ineligible_open","entry_missing_or_ineligible_open"
    volume = row.get("volume")
    screened = ("eligible_open_proxy" if volume is not None and np.isfinite(volume) and volume>0
                else "entry_zero_or_unknown_volume")
    return "eligible_open_proxy",screened


def classify_window(eligibility, benchmark, known_cases, entry, exit_, legacy_status=None):
    stock_legacy, stock_screened, stock_reasons, sources = eligibility
    peer_legacy, peer_screened, peer_reasons, peer_sources = benchmark
    crossed = sorted({kind for day,kind in known_cases if entry and exit_ and entry<=day<=exit_})
    legacy = legacy_status or (stock_legacy if stock_legacy!="eligible" else peer_legacy)
    if stock_screened!="eligible":
        screened = stock_screened
    elif peer_screened!="eligible":
        screened = f"iwm_{peer_screened}"
    else:
        screened = "unresolved_action_or_halt_on_path" if crossed else "eligible"
    return legacy,screened,stock_reasons+[f"iwm_{reason}" for reason in peer_reasons],crossed,sources,peer_sources


def readiness_gate(rows, calendar, policy):
    gate = policy["inference_gate"]
    matched = [r for r in rows if r["A_sue"] is not None and r["B_sue"] is not None
               and all(r[f"{arm}_status"]=="eligible" for arm in ARMS)
               and r["A_validation_fold_mask"] and r["A_validation_fold_mask"]==r["B_validation_fold_mask"]]
    for row in rows:
        row["matched_all_arms_same_fold"] = False
    for row in matched:
        row["matched_all_arms_same_fold"] = True
    pairs = {}
    for arm in ("A","B"):
        decision_counts = Counter(r[f"{arm}_decision_session"] for r in matched)
        scores_by_date = defaultdict(set)
        for r in matched:
            scores_by_date[r[f"{arm}_decision_session"]].add(r[f"{arm}_sue"])
        pairs[arm] = {"ranks":sum(n>=gate["minimum_names_per_rank_date"] and len(scores_by_date[day])>1
                                  for day,n in decision_counts.items()),
                       "quintiles":sum(n>=gate["minimum_names_per_quantile_date"] for n in decision_counts.values()),
                       "calendar_blocks":len({calendar[2][day]//30 for day in decision_counts}),
                       "distinct_dates":len(decision_counts)}
    failures = []
    if len(matched)<gate["minimum_matched_events"]:
        failures.append("matched_events")
    if len({r["cik"] for r in matched})<gate["minimum_issuers"]:
        failures.append("issuers")
    for arm, counts in pairs.items():
        if counts["ranks"]<gate["minimum_rankable_dates_per_clock"]:
            failures.append(f"{arm}_rankable_dates")
        if counts["calendar_blocks"]<gate["minimum_occupied_30_session_blocks_per_clock"]:
            failures.append(f"{arm}_occupied_blocks")
    attrition = Counter()
    for r in rows:
        if r["matched_all_arms_same_fold"]:
            attrition["matched"]+=1
        elif r["B_decision_session"] is None:
            attrition["no_validated_corrected_clock"]+=1
        elif r["A_sue"] is None or r["B_sue"] is None:
            attrition["missing_sue_under_either_clock"]+=1
        elif any(r[f"{arm}_status"]!="eligible" for arm in ARMS):
            attrition["ineligible_or_censored_path_in_any_arm"]+=1
        else:
            attrition["no_shared_original_validation_fold"]+=1
    return {"matched":len(matched),"unmatched":len(rows)-len(matched),"counts_by_clock":pairs,
            "sequential_attrition":dict(attrition),
            "passed":not failures,"failed_criteria":failures}


def metrics_for_audit(store):
    return store.query("""
        SELECT CASE WHEN session < DATE '2020-01-01' THEN 'pre2020'
                    ELSE CAST(year(session) AS VARCHAR) END AS period,
               count(*) AS bars, count(DISTINCT security_id) AS securities,
               count_if(open=high AND low=close AND open=close) AS flat,
               count_if(open>0 AND isfinite(open)) AS positive_recorded_open
        FROM daily_prices WHERE provider='alpaca' AND session<? AND volume=0
          AND security_id IN (SELECT unnest(?::VARCHAR[])) GROUP BY 1 ORDER BY 1
    """,[HOLDOUT_START, json.loads((store.path.parent.parent/"reports/phase1d_alpaca_cohort.json").read_bytes())])


def run_corrected(store, data_dir, root):
    if not store.read_only:
        raise ValueError("PEAD dataset requires a read-only store")
    started = perf_counter()
    rows = read_sample(root)
    policy = read_registration()
    baseline, protocol_hash = load_protocol()
    calendar = grid(date.fromisoformat(baseline["source_start"]), HOLDOUT_START)
    days, opens, index = calendar
    folds = build_folds(baseline,days)
    source = frozen_source(data_dir)
    ids = {r["event_id"] for r in rows}
    frozen = {r["event_id"]:r for r in pq.ParquetFile(source).read(columns=list(BASE_COLUMNS),
                use_threads=False).to_pylist() if r["event_id"] in ids}
    public = json.loads(PUBLIC_EVIDENCE.read_bytes())
    receipts = {r["event_id"]:r for r in map(json.loads,(root/"archive_receipts.jsonl").read_text().splitlines())}
    if set(receipts)!=ids or set(frozen)!=ids:
        raise ValueError("Source projections do not match the frozen sample")
    observed_actions = verify_action_evidence(root)
    inventory = case_inventory(observed_actions)
    _, benchmarks = resolve_targets(store,data_dir)
    iwm = benchmarks["IWM"].security_id
    peer_source = market_inputs(store,[iwm],days[0],HOLDOUT_START)
    peer_paths = {}
    data, timing = [], []
    for chunk in batched(rows,max(1,min(32,store.batch_size//160))):
        histories = eps_history(store,[r["cik"] for r in chunk])
        bars = market_inputs(store,[r["security_id"] for r in chunk],days[0],HOLDOUT_START)
        for r in chunk:
            eid, cik, security = r["event_id"], r["cik"], r["security_id"]
            external = public["cases"].get(str(cik))
            evidence = archive_match(root,r,receipts[eid],external)
            original = original_eps(histories[cik],r)
            eps = Decimal(original["value"]) if original else None
            cutoff,basis = earlier_clock(r,evidence,external,eps)
            corrected = eligible_decision(cutoff,days,opens)
            previous = r["decision_session"]
            phase3a = frozen[eid]
            sue,deps,reason = recompute_sue(histories[cik],original,r,cutoff,basis)
            published = datetime.fromisoformat(external["at"]) if external and external.get("at") else None
            public_session = eligible_decision(published+timedelta(minutes=1) if published else None,days,opens)
            local_time = published.astimezone(NY).time() if published else None
            clock_class = ("unknown" if local_time is None else "before_US_open" if local_time<time(9,30)
                           else "at_or_after_regular_US_close_clock" if local_time>=time(16) else "in_session_clock")
            if published and published.astimezone(NY).date() not in index:
                clock_class = "non_session"
            earlier = (index[previous]-index[corrected]) if corrected else None
            item_session = eligible_decision(r["item_acceptance_at"],days,opens)
            timing.append({"event_id":eid,"cik":cik,"ticker":r["ticker"],**evidence,"archive_receipts":receipts[eid],
                           "periodic_acceptance_at":r["periodic_acceptance_at"],"original_eps":eps,
                           "original_eps_version_id":original["version_id"] if original else None,
                           "public_evidence":external,"public_evidence_reviewed_at":public["reviewed_at_utc"] if external else None,
                           "public_evidence_timezone":public["display_timezone"] if external else None,
                           "public_clock_class":clock_class,"public_decision_session":public_session,
                           "item_acceptance_at":r["item_acceptance_at"],"item_acceptance_decision_session":item_session,
                           "corrected_basis":basis,"corrected_feature_cutoff":cutoff,"corrected_decision_session":corrected,
                           "original_decision_session":previous,"original_feature_cutoff":r["sec_acceptance_proxy_at"],
                           "archive_acceptance_delay_sessions":index[previous]-index[item_session] if item_session and evidence["archive_verified"] else None,
                           "public_to_frozen_session_delay":index[previous]-index[public_session] if public_session else None,
                           "corrected_clock_advance_sessions":earlier})
            event = {"event_id":eid,"economic_event_cik":cik,"cik":cik,"security_id":security,
                     "ticker_label_current":r["ticker"],"period_end":r["period_end"],"fiscal_year":r["fiscal_year"],
                     "fiscal_quarter":r["fiscal_quarter"],"periodic_form":r["periodic_form"],
                     "original_accession":r["event_accession"],"item_accession":r["item_accession"],
                     "original_decision_at":r["decision_at"],"original_feature_cutoff":r["sec_acceptance_proxy_at"],
                     "corrected_decision_at":opens[index[corrected]-1]+CLOCK_STEP if corrected else None,
                     "corrected_feature_cutoff":cutoff,"corrected_clock_basis":basis,"corrected_sue_diagnostic":reason,
                     "phase3a_snapshot_ids":phase3a["fundamental_snapshot_ids"],"corrected_sue_inputs":deps,
                     "accepted_timing_evidence_digest":receipts[eid].get("exhibit",{}).get("payload_sha256"),
                     "original_fold_mask":phase3a["validation_fold_mask_30"],
                     "original_train_fold_mask":phase3a["train_fold_mask_30"],
                     "strict_eligible":False,"historical_identity_basis":"stable stored security ID, historical listing unresolved"}
            for label, decision in (("original",previous),("corrected",corrected)):
                arm1,arm2 = ("A","C") if label=="original" else ("B","D")
                window = plan_window(decision,calendar,folds)
                entry,exit_,maturity,train,validation = window
                if label=="original" and (entry,exit_,maturity)!=(phase3a["entry_session_30"],
                        phase3a["exit_session_30"],phase3a["label_available_at_30"]):
                    raise ValueError("Window planning differs from frozen Phase 3A")
                if decision is None:
                    legacy = screened = entry_legacy = entry_screened = "no_verified_event_clock"
                    reasons,crossed,sec_sources,iwm_sources = [],[],[],[]
                else:
                    if window not in peer_paths:
                        peer_paths[window] = path_eligibility(peer_source,iwm,calendar,window)
                    market = path_eligibility(bars,security,calendar,window)
                    legacy,screened,reasons,crossed,sec_sources,iwm_sources = classify_window(market,peer_paths[window],
                        [*inventory[cik],*inventory[None]],entry,exit_,phase3a["iwm_status_30"] if label=="original" else None)
                    entry_legacy,entry_screened = arm_entry_status(bars,security,calendar,entry)
                    if entry and any(day==entry for day,_ in [*inventory[cik],*inventory[None]]):
                        entry_screened = "unresolved_action_or_halt_at_entry"
                for arm, status, entry_status in ((arm1,legacy,entry_legacy),(arm2,screened,entry_screened)):
                    event.update({f"{arm}_{k}":v for k,v in {
                        "decision_session":decision,"entry_session":entry,"exit_session":exit_,"maturity_at":maturity,
                        "train_fold_mask":train if status=="eligible" else 0,
                        "validation_fold_mask":validation if status=="eligible" else 0,"entry_status":entry_status,
                        "status":status,"path_flags":reasons,"action_classes":crossed,
                        "equity_bar_provenance":sec_sources,"iwm_bar_provenance":iwm_sources,
                        "sue":phase3a["sue"] if label=="original" else sue}.items()})
            data.append(event)
    gate = readiness_gate(data,calendar,policy)
    assert gate["matched"]+gate["unmatched"]==len(data)
    # The bounded pilot ends here. No return labels are projected through this interface.
    strict_status = {"strict_eligible_events":0,"holdout_locked":True,"return_columns_projected":[],
                     "frozen_phase3a_sha256":digest(source),"phase3a_protocol_sha256":protocol_hash,
                     "phase3d_registration_sha256":digest(REGISTRATION),
                     "public_evidence_sha256":digest(PUBLIC_EVIDENCE),"sample_sha256":digest(root/"sample.parquet"),
                     "action_case_sha256":digest(CASE_FILE),"frozen_phase3a_projection":list(BASE_COLUMNS)}
    db = store.path.stat()
    prior = json.loads((data_dir/"reports/phase3c_quality_verification.json").read_bytes())
    if db.st_size!=prior["database_bytes"] or not prior["database_size_and_mtime_unchanged"]:
        raise ValueError("Unexpected database size change")
    previous_run = json.loads((data_dir/"reports/phase3b_linear_v1/verification.json").read_bytes())
    if db.st_mtime_ns!=previous_run["database_modified_at_ns"]:
        raise ValueError("Authoritative database modification time changed")
    report = {**strict_status,"dataset_rows":len(data),"gate":gate,
        "retest_status":"source_quality_and_sample_gate_not_met" if not gate["passed"] else "separate_evaluation_required",
        "validated_archive_release_dates":sum(r["archive_verified"] for r in timing),
        "targeted_public_source_lookups":len(public["cases"]),
        "independent_minute_timestamps":sum(bool((r["public_evidence"] or {}).get("at")) for r in timing),
        "public_clock_classes":dict(Counter(r["public_clock_class"] for r in timing)),
        "timing_basis":dict(Counter(r["corrected_basis"] for r in timing)),
        "discrepancies":{field:stats([r[field] for r in timing if r.get(field) is not None]) for field in
                        ("archive_acceptance_delay_sessions","public_to_frozen_session_delay","corrected_clock_advance_sessions")},
        "delay_frequency":dict(sorted(Counter(r["corrected_clock_advance_sessions"] for r in timing
                                 if r["corrected_clock_advance_sessions"] is not None).items())),
        "arm_statuses":{a:dict(Counter(r[f"{a}_status"] for r in data)) for a in ARMS},
        "arm_entry_statuses":{a:dict(Counter(r[f"{a}_entry_status"] for r in data)) for a in ARMS},
        "arm_fold_eligible":{a:sum(bool(r[f"{a}_validation_fold_mask"]) for r in data) for a in ARMS},
        "sue_observed":{a:sum(r[f"{a}_sue"] is not None for r in data) for a in ARMS},
        "market_screen_changed_legacy_eligible":{a+screen:sum(r[f"{a}_status"]=="eligible" and
              r[f"{screen}_status"]!="eligible" for r in data) for a,screen in (("A","C"),("B","D"))},
        "zero_volume_archive":metrics_for_audit(store),"dataset_read_only":True,
        "database_bytes":db.st_size,"database_mtime_ns":db.st_mtime_ns,
        "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
    with (root/"timing_evidence.jsonl").open("x") as out:
        for record in timing:
            out.write(json.dumps(record,default=str)+"\n")
    write_json(root/"market_validation.json",observed_actions)
    dataset = root/"corrected_readiness.parquet"
    if dataset.exists():
        raise ValueError("Choose a fresh corrected dataset output")
    pq.write_table(pa.Table.from_pylist(data),dataset,compression="zstd")
    report["corrected_dataset_sha256"] = digest(dataset)
    write_json(root/"corrected_manifest.json",report)
    return report
