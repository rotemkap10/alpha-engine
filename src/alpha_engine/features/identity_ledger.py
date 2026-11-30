"""Evidence ledger and momentum readiness diagnostics. No return builder is exposed."""

from collections import Counter, defaultdict
from csv import DictReader
from datetime import date
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import gzip
import json

import numpy as np
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.momentum_readiness import load_registration, open_presence
from alpha_engine.features.pead_actions import verify_action_evidence
from alpha_engine.features.pead_evidence import digest, frozen_source, write_json
from alpha_engine.features.regimes import HOLDOUT_START
from alpha_engine.features.source import grid

DEVELOPMENT = date(2020,1,1)
TERMINAL = {"terminal_cash_entitlement","terminal_cash_and_stock_entitlement",
            "terminal_reorganization_election","terminal_explicit_no_distribution"}
READINESS_COLUMNS = ("security_id","decision_session")
BASIS = {
    "new_shares_per_old_share","cash_per_old_share","distributed_shares_per_parent_share",
    "continuing_identity","continuing_identity_new_cusip","documented_intraday_halt",
    "exchange_suspension_otc_transition",*TERMINAL,
}


def day(value):
    if value is None or value == "":
        return None
    stamp = date.fromisoformat(value)
    if stamp >= HOLDOUT_START:
        raise ValueError("Ledger date crosses the locked holdout")
    return stamp


def load(path):
    return json.loads(Path(path).read_bytes())


def verify_sec(root, spec_sha, policy):
    report = load(root/"sec_evidence.json")
    if report["spec_sha256"]!=spec_sha or set(report["sources"])!=set(policy["archive_checks"]):
        raise ValueError("SEC evidence does not match the registered ledger")
    for key, receipt in report["sources"].items():
        if "file" not in receipt:
            continue
        filename = root/receipt["file"]
        with gzip.open(filename,"rb") as payload:
            actual = sha256(payload.read()).hexdigest()
        if actual!=receipt["payload_sha256"] or receipt["source_url"]!=policy["sources"][key][1]:
            raise ValueError("SEC document receipt mismatch")
    return report


def make_sources(policy, archive):
    catalog = {}
    for source_id,(source_date,url,kind) in policy["sources"].items():
        day(source_date)
        receipt = archive["sources"].get(source_id,{})
        catalog[source_id] = {
            "source_id":source_id,"source_url":url,"source_kind":kind,
            "document_date":source_date,"as_of_basis":"document_date_only" if source_date else "retrospective_undated",
            "earliest_publication_at":None,"retrieved_at":receipt.get("retrieved_at"),
            "payload_sha256":receipt.get("payload_sha256"),"raw_archive_file":receipt.get("file"),
            "archive_check_status":receipt.get("status","official_document_review"),
            "availability_limit":"No exact historical dissemination time inferred",
        }
    return catalog


def vendor_checks(root):
    earlier, expanded = root/"phase3c_alpaca_pilot",root/"phase3d_pead_v1"
    checks = defaultdict(list)
    for row in map(json.loads,(earlier/"verified_actions.jsonl").read_text().splitlines()):
        src = row["source"]
        if digest(earlier/src["file"])!=src["payload_sha256"]:
            raise ValueError("Prior Alpaca action receipt mismatch")
        checks[row["case"]].append({"provider":"alpaca","status":"terms_matched",
                                    "payload_sha256":src["payload_sha256"],"retrieved_at":src["retrieved_at"]})
    original = load(earlier/"report.json")
    for row in original["cases"]:
        if row["name"]=="ibm_kyndryl_spinoff":
            src = row["action_response"]["provenance"]
            if digest(earlier/src["file"])!=src["payload_sha256"]:
                raise ValueError("Prior Alpaca spin-off receipt mismatch")
            checks[row["name"]].append({"provider":"alpaca","status":"typed_action_missing",
                                        "payload_sha256":src["payload_sha256"],"retrieved_at":src["retrieved_at"]})
    for row in verify_action_evidence(expanded):
        src = (row["action"] or {}).get("source") or row["bars"]["raw"]
        status = "terms_matched" if row["validation_status"]=="vendor_terms_matched" else row["validation_status"]
        checks[row["name"]].append({"provider":"alpaca","status":status,
                                    "payload_sha256":src.get("payload_sha256"),"retrieved_at":src.get("retrieved_at")})
    eod = load(root/"phase3e_enrichment_v1/public_demos.json")["results"]
    refs = (("apple_forward_split","aapl_split","issuer_ratio_matches"),
            ("tesla_split","tsla_split","issuer_ratio_matches"),
            ("microsoft_dividend","msft_dividend","matches_declared_cash_dividend"))
    for case,label,field in refs:
        row = eod[label]
        checks[case].append({"provider":"eodhd_demo","status":"terms_matched" if row.get(field) else "unverified",
                             "payload_sha256":row["response_sha256"],"retrieved_at":row["retrieved_at"]})
    return checks


def alpha_listing_audit(reports):
    path = reports/"phase3e_enrichment_v1/authenticated_probe.json"
    report = load(path)
    state = report["results"]
    observed = state["listing_2022-11-07_delisted"]
    active = state["listing_2022-11-07_active"]
    examples = {"TWTR":("delisted","2022-10-28"),"WORK":("delisted","2021-07-21"),
                "HTZ":("active","2021-07-01")}
    rows = []
    for ticker,(status,reference) in examples.items():
        source = observed if status=="delisted" else active
        matches = source.get("watch_memberships",{}).get(ticker,[])
        key = "delisting_date" if status=="delisted" else "ipo_date"
        rows.append({"ticker":ticker,"evidence_field":key,"listed_snapshot_state":status,"reference_date":reference,
                     "matched_reference_date":any(r[key]==reference for r in matches),
                     "provider_receipt_sha256":source.get("response_sha256"),"introduced_into_ledger":False})
    return {"source_summary_sha256":digest(path),"advisory_checks":rows,
            "snapshot_2022_11_07_active_rows":active.get("record_count"),
            "snapshot_2022_11_07_delisted_rows":observed.get("record_count"),
            "missing_old_symbols_in_either_snapshot":[s for s in ("FB","LB","HTZGQ","JCP","JCPNQ")
                                if s not in observed.get("watch_memberships",{}) and s not in active.get("watch_memberships",{})],
            "postdated_ticker_label_detected":"BEEP" in active.get("watch_memberships",{}),
            "listing_history_promoted":False}


def verify_trades(data,root):
    trade = load(root/"trade_presence.json")
    if trade["panel_sha256"]!=digest(data/"reports/phase3e_enrichment_v1/panel.json"):
        raise ValueError("Trade-presence sample does not match the frozen data-quality panel")
    if trade["trade_prices_retained"] or len(trade["cases"])!=9:
        raise ValueError("Unexpected trade-presence audit scope")
    for row in trade["cases"]:
        params = row["params"]
        if (not day(row["session"]) or (row["asof"]!="-" and not day(row["asof"]))
                or not day(params["start"][:10]) or not day(params["end"][:10]) or params["limit"]!=1):
            raise ValueError("Trade-presence request violates the registered date or page cap")
    return trade


def terms_legs(event):
    """Store contractual legs with exact units, without imputing settlements or values."""
    result = []
    if "cash" in event:
        cash = Decimal(event["cash"])
        if (not cash.is_finite() or cash<0 or (cash==0 and event["basis"]!="terminal_explicit_no_distribution")):
            raise ValueError("Invalid cash leg: a zero needs explicit no-distribution evidence")
        result.append({"type":"cash","amount":event["cash"],"units":"USD_per_old_share",
                       "payment_date":event.get("payment_date"),"observed_holder_settlement_date":None})
    if "numerator" in event or "denominator" in event:
        numerator,denominator = event.get("numerator"),event.get("denominator")
        if type(numerator) is not int or type(denominator) is not int or min(numerator,denominator)<=0:
            raise ValueError("A stock distribution requires a positive exact rational")
        result.append({"type":"share_ratio","numerator":numerator,"denominator":denominator,
                       "units":"new_shares_per_old_share","instrument_id":event.get("successor") or event["instrument"]})
    if event["basis"]=="terminal_reorganization_election":
        fraction = Decimal(event["new_common_aggregate_fraction"])
        if not 0<fraction<1:
            raise ValueError("Unexpected aggregate stock fraction")
        result.append({"type":"pro_rata_stock","amount":str(fraction),"units":"fraction_of_new_common_aggregate",
                       "instrument_id":event["successor"],"per_old_share":None})
        result.append({"type":"warrant_or_rights_election","warrant_instrument":event["election"]["warrant_instrument"],
                       "aggregate_warrants":event["election"]["aggregate_warrants"],
                       "alternative":event["election"]["alternative"],"per_holder_election":None})
    return result


def build_events(policy, catalog, instruments, cross_checks):
    events = {}
    for event in policy["events"]:
        key,basis = event["case"],event["basis"]
        if key in events or basis not in BASIS or not day(event["market_session"]):
            raise ValueError("Duplicate, invalid or undated ledger event")
        if any(event.get(field) not in instruments for field in ("instrument","successor") if event.get(field)):
            raise ValueError("Ledger event references unknown security")
        if not event["sources"] or any(s not in catalog for s in event["sources"]):
            raise ValueError("Ledger event has no known source")
        if basis=="terminal_explicit_no_distribution" and not {"jcp_plan","jcp_effective"}<=set(event["sources"]):
            raise ValueError("An explicit zero needs both plan and effective-event evidence")
        for stamp in [event.get("legal_date"),event.get("payment_date"),*event.get("related_sessions",[])]:
            day(stamp)
        sources = [catalog[source_id] for source_id in event["sources"]]
        verification = ("official_archive_checked" if any(s["archive_check_status"]=="matched" for s in sources)
                        else "official_document_review")
        events[key] = {"event_id":key,"instrument_id":event["instrument"],"linked_instrument_id":event.get("successor"),
                       "market_session":event["market_session"],"legal_effective_date":event.get("legal_date"),
                       "basis":basis,"related_sessions":event.get("related_sessions",[]),
                       "source_ids":event["sources"],"provider_cross_checks":cross_checks[key],
                       "consideration_legs":terms_legs(event),"verification_status":verification,
                       "terminal_terms_status":("explicit_no_distribution" if basis=="terminal_explicit_no_distribution"
                           else "election_not_valued" if basis=="terminal_reorganization_election"
                           else "contractual_entitlement_only" if basis in TERMINAL else "not_a_terminal_entitlement"),
                       "actual_terminal_cash_flow":None,"actual_terminal_return":None,
                       "point_in_time_market_admitted":False}
    return list(events.values())


def identity_claims(policy, instruments, sources):
    tickers, identifiers = [],[]
    used = defaultdict(list)
    for instrument,ticker,venue,start,end,source,status in policy["ticker_claims"]:
        a,b = day(start),day(end)
        if instrument not in instruments or source not in sources or not (a or b) or (a and b and b<=a):
            raise ValueError("Invalid historical ticker claim")
        for x,y in used[ticker,venue]:
            if a and b and x and y and max(a,x)<min(b,y):
                raise ValueError("Ticker reuse requires disjoint explicit intervals")
        used[ticker,venue].append((a,b))
        tickers.append({"instrument_id":instrument,"ticker":ticker,"venue":venue,"valid_from":start,
                        "valid_to_exclusive":end,"source_id":source,"verification_status":status,
                        "observed_availability_basis":sources[source]["as_of_basis"],
                        "eligible_universe_interval":False})
    for instrument,scheme,value,start,source,status in policy["identifier_claims"]:
        if instrument not in instruments or source not in sources or not day(start) or not value:
            raise ValueError("Invalid alternate identifier claim")
        identifiers.append({"instrument_id":instrument,"scheme":scheme,"value":value,"effective_on":start,
                            "source_id":source,"verification_status":status})
    return tickers,identifiers


def resolve_dated_ticker(ledger,ticker,venue,trading_day,as_of):
    """Resolve only explicit boundaries supported by a document already dated by the cutoff."""
    if not trading_day<=as_of<HOLDOUT_START:
        raise ValueError("Invalid historical lookup")
    matches = set()
    for row in ledger["ticker_claims"]:
        a,b = day(row["valid_from"]),day(row["valid_to_exclusive"])
        published = day(ledger["sources"][row["source_id"]]["document_date"])
        if (row["ticker"],row["venue"])==(ticker,venue) and a and b and published:
            if a<=trading_day<b and published<as_of:
                matches.add(row["instrument_id"])
    return next(iter(matches)) if len(matches)==1 else None


def make_instruments(store, policy):
    symbols = [symbol for _,_,_,allowed in policy["instruments"] for symbol in allowed]
    archived = store.query("""
        SELECT m.ticker,m.cik,m.security_id,min(p.session) AS first_bar,max(p.session) AS last_bar,
               count(p.session) AS archived_preholdout_bars
        FROM securities_master m LEFT JOIN daily_prices p
          ON m.security_id=p.security_id AND p.provider='alpaca' AND p.session<?
        WHERE m.ticker IN (SELECT unnest(?::VARCHAR[]))
        GROUP BY m.ticker,m.cik,m.security_id
    """,[HOLDOUT_START,symbols])
    instruments = {}
    for instrument,cik,issue,allowed in policy["instruments"]:
        links = [row for row in archived if row["cik"]==cik and row["ticker"] in allowed]
        if len(links)>1:
            raise ValueError("Ambiguous archival link")
        instruments[instrument] = {"instrument_id":instrument,"issuer_cik":cik,"issue_class":issue,
             "archive_link":links[0] if links else None,
             "archive_link_basis":"exact_current_ticker_and_cik_advisory" if links else "unmapped",
             "stable_link_proves_historical_continuity":False}
    return instruments


def inventory_cases():
    phase3c = load(Path("config/phase3c_pilot_v1.json"))["corporate_actions"]
    phase3d = load(Path("config/phase3d_action_cases_v1.json"))
    phase3e = load(Path("config/phase3e_validation_v1.json"))["extra_cases"]
    required = {row["name"] for row in [*phase3c,*phase3d]}
    required.update(row["id"] for row in phase3e if row["type"]!="issuer_eps_and_announcement")
    return required


def audit_momentum(store, data, ledger):
    version,policy_sha = load_registration("config/phase3c_momentum_v1.json")
    report_dir = data/"reports/phase3c_momentum"
    baseline = load(report_dir/"report.json")
    if (baseline["registration_sha256"]!=policy_sha or
            [version[k] for k in ("long_lookback_sessions","skip_sessions","holding_sessions")]!=[252,21,63]):
        raise ValueError("Momentum registration differs from the frozen specification")
    schedule = {}
    with (report_dir/"monthly_readiness.csv").open() as file:
        for row in DictReader(file):
            decision = day(row["decision"])
            if decision >= DEVELOPMENT:
                schedule[decision] = (day(row["planned_entry_session"]),day(row["planned_exit_session"]))
    calendar = grid(date.fromisoformat(version["source_start"]),HOLDOUT_START)
    index = calendar[2]
    mapped = {item["instrument_id"]:item["archive_link"]["security_id"] for item in ledger["instruments"]
              if item["archive_link"] and item["archive_link"]["archived_preholdout_bars"]}
    observed = open_presence(store,list(mapped.values()),DEVELOPMENT,calendar)
    watch = defaultdict(list)
    halt_sessions = set()
    for event in ledger["events"]:
        if event["basis"]=="documented_intraday_halt":
            halt_sessions.update(day(s) for s in [event["market_session"],*event["related_sessions"]])
        elif sid := mapped.get(event["instrument_id"]):
            watch[sid].append((day(event["market_session"]),event["event_id"],event["basis"]))
    rows = pq.ParquetFile(report_dir/"predictors_only.parquet").read(columns=list(READINESS_COLUMNS),use_threads=False)
    totals = Counter({"all_candidates_with_endpoint_on_halt_session":0})
    hits = defaultdict(Counter)
    for row in rows.to_pylist():
        decision,security = row["decision_session"],row["security_id"]
        if decision >= HOLDOUT_START:
            raise ValueError("Unexpected holdout decision in frozen predictors")
        if decision<DEVELOPMENT:
            continue
        totals["development_candidates"] += 1
        entry,exit_ = schedule[decision]
        if exit_ is None:
            totals["locked_maturity_censored"] += 1
            continue
        if entry in halt_sessions or exit_ in halt_sessions:
            totals["all_candidates_with_endpoint_on_halt_session"] += 1
        if any(entry<=stamp<=exit_ for stamp in halt_sessions):
            totals["all_candidates_with_documented_halt_on_path"] += 1
        if security not in observed:
            continue
        flags = [item for item in watch[security] if entry<=item[0]<=exit_]
        full = bool(np.all(observed[security][index[entry]:index[exit_]+1]))
        totals["archival_link_candidates"] += 1
        if full:
            totals["archival_link_candidates_with_full_positive_volume_path"] += 1
        if flags:
            totals["action_or_identity_review_candidates"] += 1
            totals["review_candidates_with_full_positive_volume_path"] += int(full)
        for _,key,_ in flags:
            hits[key]["candidate_windows"] += 1
            hits[key]["full_positive_volume_paths"] += int(full)
    counts = baseline["development_counts"]
    if (totals["development_candidates"]!=counts["eligible_exploratory"]
            or totals["locked_maturity_censored"]!=counts["censored_before_holdout"]):
        raise ValueError("Readiness audit no longer reconciles to Phase 3C")
    return {"calendar_cohorts":len(schedule),"cohorts_maturing_before_holdout":sum(b is not None for _,b in schedule.values()),
            "strict_ready_cohorts":0,"strict_ready_security_months":0,"new_labels_materialized":0,
            "frozen_candidate_columns_projected":list(READINESS_COLUMNS),
            "frozen_positive_volume_entries":counts["entry_open_present"],
            "frozen_full_positive_volume_paths":counts["complete_presence"],
            "mature_paths_missing_open_presence":counts["missing_open_presence"],
            "nonoverlapping_development_holding_upper_bound":baseline["development_nonoverlapping_calendar_holdings_bound"],
            "coverage_counts":dict(totals),"action_intersections":dict(hits),
            "missing_or_censored_before_further_validation":counts["missing_open_presence"]+counts["censored_before_holdout"],
            "historical_universe_reconstructed":False,"outcome_numeric_columns_projected":[]}


def audit_bars(store, ledger):
    hertz = next(x for x in ledger["instruments"] if x["instrument_id"]=="hertz_new_common")["archive_link"]
    rows = store.query("""
        SELECT count(*) AS bars,count_if(volume=0) AS zero_volume,
              count_if(volume>0 AND isfinite(volume)) AS positive_volume
        FROM daily_prices WHERE provider='alpaca' AND security_id=? AND session<?
    """,[hertz["security_id"] if hertz else None,date(2021,7,1)])
    return {"hertz_current_link_before_new_common_trading":rows[0],
            "caution":"Positive daily volume cannot assign old security economics to the reissued security."}


def build(settings,root,policy,spec_sha):
    started = perf_counter()
    if (root/"ledger.json").exists() or (root/"readiness.json").exists():
        raise ValueError("Use a fresh output root for a new ledger version")
    archive = verify_sec(root,spec_sha,policy)
    trades = verify_trades(settings.data_dir,root)
    sources = make_sources(policy,archive)
    reports = settings.data_dir/"reports"
    cross_checks = vendor_checks(reports)
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        instrument_map = make_instruments(store,policy)
        tickers,ids = identity_claims(policy,instrument_map,sources)
        events = build_events(policy,sources,instrument_map,cross_checks)
        by_id = {event["event_id"] for event in events}
        required = inventory_cases()
        if not required<=by_id:
            raise ValueError("Ledger omitted a registered market case")
        ledger = {"version":policy["version"],"spec_sha256":spec_sha,"sources":sources,
                  "instruments":list(instrument_map.values()),"ticker_claims":tickers,"identifier_claims":ids,
                  "events":events,"holdout_start":str(HOLDOUT_START),"authoritative_database_write":False,
                  "alpha_vantage_listing_evidence":alpha_listing_audit(reports)}
        metrics = audit_momentum(store,settings.data_dir,ledger)
        alias = audit_bars(store,ledger)
    term_counts = Counter(row["terminal_terms_status"] for row in events if row["basis"] in TERMINAL)
    write_json(root/"ledger.json",ledger)
    report = {"version":policy["version"],"scope_case_count":len(required),"ledger_events":len(events),
              "instruments":len(instrument_map),"ticker_claims":len(tickers),"alternate_identifier_claims":len(ids),
              "ticker_claims_both_bounds":sum(bool(r["valid_from"] and r["valid_to_exclusive"]) for r in tickers),
              "archival_links_advisory":sum(item["archive_link"] is not None for item in instrument_map.values()),
              "archival_links_with_market_bars":sum(bool(item["archive_link"] and item["archive_link"]["archived_preholdout_bars"])
                                                    for item in instrument_map.values()),
              "terminal_entitlement_cases":dict(term_counts),"trusted_terminal_returns":0,
              "action_events_with_vendor_terms_match":sum(any(r["status"]=="terms_matched" for r in event["provider_cross_checks"])
                                                            for event in events),
              "momentum_readiness":metrics,"price_identity_audit":alias,"authoritative_database_write":False,
              "trade_presence_statuses":dict(Counter(r["status"] for r in trades["cases"])),
              "trade_presence_sha256":digest(root/"trade_presence.json"),
              "ledger_sha256":digest(root/"ledger.json"),"runtime_seconds":round(perf_counter()-started,4),
              "peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
    write_json(root/"readiness.json",report)
    return report


def verify(settings,root,policy,spec_sha):
    started = perf_counter()
    verify_sec(root,spec_sha,policy)
    verify_trades(settings.data_dir,root)
    ledger, report = load(root/"ledger.json"),load(root/"readiness.json")
    if (digest(root/"ledger.json")!=report["ledger_sha256"] or ledger["spec_sha256"]!=spec_sha
            or digest(root/"trade_presence.json")!=report["trade_presence_sha256"]):
        raise ValueError("Ledger manifest mismatch")
    if any(r["actual_terminal_return"] is not None or r["actual_terminal_cash_flow"] is not None for r in ledger["events"]):
        raise ValueError("Phase 3F materialized a terminal return or holder-specific settlement")
    if any(report["momentum_readiness"][name] for name in
           ("new_labels_materialized","outcome_numeric_columns_projected","strict_ready_cohorts")):
        raise ValueError("Phase 3F violated the readiness-only scope")
    reports = settings.data_dir/"reports"
    prior = load(reports/"phase3b_linear_v1/verification.json")
    database = (settings.data_dir/"processed/alpha.duckdb").stat()
    if (database.st_size,database.st_mtime_ns)!=(prior["database_bytes"],prior["database_modified_at_ns"]):
        raise ValueError("Authoritative store changed")
    frozen_source(settings.data_dir)
    frozen_parameters = {
        Path("src/alpha_engine/features/phase3b_linear_v1.json"):
            load(reports/"phase3b_linear_v1/report.json")["registration_sha256"],
        Path("src/alpha_engine/features/phase3a_protocol_v1.json"):
            load(reports/"phase3a_frozen_v1.manifest.json")["protocol_sha256"],
        Path("config/phase3c_momentum_v1.json"):
            load(reports/"phase3c_momentum/report.json")["registration_sha256"],
        reports/"phase3b_linear_v1/validation_predictions.parquet":prior["prediction_sha256"],
        Path("config/phase3d_pead_v1.json"):load(reports/"phase3d_pead_v1/corrected_manifest.json")["phase3d_registration_sha256"],
        reports/"phase3d_pead_v1/corrected_readiness.parquet":
            load(reports/"phase3d_pead_v1/corrected_manifest.json")["corrected_dataset_sha256"],
    }
    if any(digest(path)!=expected for path,expected in frozen_parameters.items()):
        raise ValueError("Frozen research artifact changed")
    return {"passed":True,"holdout_start":str(HOLDOUT_START),"frozen_inputs_matched":True,
            "database_size_and_mtime_unchanged":True,"database_bytes":database.st_size,
            "ledger_events_verified":len(ledger["events"]),"numeric_labels_read":0,
            "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes()}
