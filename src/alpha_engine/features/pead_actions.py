"""Small independent action, alias and halt validation against Alpaca SIP evidence."""

from dataclasses import asdict
from datetime import date, timedelta
from math import isclose
from pathlib import Path
from time import perf_counter
import json

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.alpaca import AlpacaHTTP, URL
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from alpha_engine.features.action_pilot import (
    ACTION_URL, ActionsHTTP, action_window, bar_dates, compare_bars, fetch, split_check, verified_action,
)
from alpha_engine.features.pead_evidence import digest, write_json
from alpha_engine.features.regimes import HOLDOUT_START

CASE_FILE = Path("config/phase3d_action_cases_v1.json")
PHASE3C_CIK = {"AAPL":320193, "GE":40545, "FB":1326801, "TWTR":1418091, "IBM":51143}
MODES = {"forward_split": ("split",), "reverse_split": ("split",), "cash_dividend": ("dividend",),
         "spin_off": ("spin-off",), "name_change": ("exact",), "cash_stock_merger": (), "halt": ()}


def stock_cash_match(case, action):
    return (action.get("acquiree_symbol") == case["symbols"][0]
            and action.get("acquirer_symbol") == case["symbols"][1]
            and action.get("effective_date") == case["day"]
            and action.get("cash_rate") == case["amount"]
            and isclose(action.get("acquirer_rate",0),case["ratio"])
            and action.get("acquiree_rate") == 1)


def classify_records(case, records):
    if case["type"] == "cash_stock_merger":
        candidates = records.get("stock_and_cash_mergers", [])
        return [r for r in candidates if stock_cash_match(case,r)]
    if case["type"] in {"spin_off", "halt"}:
        return []  # These cases lack vendor terms suitable for automatic validation.
    return [r for r, _ in verified_action(case,records.get(case["key"], []))]


def verify_action_evidence(root):
    raw_report = json.loads((root/"action_evidence.json").read_bytes())
    if raw_report["case_file_sha256"] != digest(CASE_FILE):
        raise ValueError("The fixed action case file changed")
    evidence = []
    for row in raw_report["cases"]:
        source = row["action"]["source"] if row["action"] else None
        for receipt in [source, *row["bars"].values()]:
            if not receipt or "file" not in receipt:
                continue
            file = root/row["archive_folder"]/Path(receipt["file"]).name
            if digest(file) != receipt["payload_sha256"]:
                raise ValueError("Alpaca receipt payload mismatch")
        records = (json.loads((root/row["archive_folder"]/Path(source["file"]).name).read_bytes())["corporate_actions"]
                   if source else {})
        matches = classify_records(row,records)
        status = ("documented_halt_positive_daily_volume" if row["type"]=="halt" else
                  "vendor_terms_matched" if len(matches)==1 else
                  "vendor_record_missing_or_terms_unresolved")
        if date.fromisoformat(row["day"]) >= HOLDOUT_START:
            raise ValueError("Unexpected holdout action")
        evidence.append({**row,"validation_status":status,"verified_vendor_records":matches})
    return evidence


def run_action_evidence(root):
    started = perf_counter()
    payloads = root/"action_payloads"
    payloads.mkdir(mode=0o700)
    budget = RequestBudget(2, 23)
    settings = HttpSettings(attempts=1, timeout=12)
    # The shared budget and a single sequential loop cover both endpoints.
    arguments = ("alpaca_phase3d", "alpha-engine/0.1 historical QA", settings, budget,
                 DiskCache(payloads, 0, budget))
    actions, bars = (kind(*arguments, max_bytes=512*1024) for kind in (ActionsHTTP, AlpacaHTTP))
    results = []
    for case in json.loads(CASE_FILE.read_bytes()):
        day = date.fromisoformat(case["day"])
        start, end = action_window(day)
        if case["type"] == "halt":
            end = max(date.fromisoformat(d) for d in case["halt_days"]) + timedelta(days=1)
        row = {**case, "archive_folder": payloads.name, "action": None, "bars": {}, "coverage": {},
               "match_count": 0, "publication_at": None}
        symbols = ",".join(case["symbols"])
        if case["type"] != "halt" and not budget.halted:
            try:
                data, origin = fetch(actions, ACTION_URL, dict(symbols=symbols,start=start,end=end,limit=100), payloads)
                typed = data["corporate_actions"].get(case["key"], [])
                row["action"] = {"source":origin, "records":typed, "other_types":list(data["corporate_actions"]),
                                 "complete_page":not data.get("next_page_token")}
                row["match_count"] = len(classify_records(case, data["corporate_actions"]))
            except ProviderError as exc:
                row["action_error"] = exc.code
        loaded = {}
        for mode in ("raw", *MODES[case["type"]]):
            if budget.halted:
                break
            try:
                data, origin = fetch(bars, URL, dict(symbols=symbols,start=start,end=end,timeframe="1Day",feed="sip",
                    adjustment="raw" if mode=="exact" else mode, asof="-" if mode=="exact" else end,limit=1000), payloads)
                row["bars"][mode] = origin
                if data.get("next_page_token"):
                    raise ValueError("Unexpected continuation in bounded action query")
                loaded[mode] = {symbol:bar_dates(records,start,end) for symbol,records in data["bars"].items()}
                row["coverage"][mode] = {symbol:{"bars":len(records), "positive_volume_days":sum(item["v"]>0 for item in records.values())}
                                         for symbol,records in loaded[mode].items()}
            except ProviderError as exc:
                row["bars"][mode] = {"error":exc.code}
        raw = loaded.get("raw", {})
        row["adjustment_checks"] = {mode:{symbol:compare_bars(raw[symbol], data[symbol], day) for symbol in raw.keys() & data.keys()}
                                    for mode,data in loaded.items() if mode not in {"raw","exact"}}
        if case["type"] in {"forward_split","reverse_split"}:
            check = row["adjustment_checks"].get("split", {}).get(case["symbols"][0])
            row["split_factors_match"] = split_check(check,case["ratio"]) if check else None
        if case["type"] == "name_change":
            old, new = case["symbols"]
            old_exact = loaded.get("exact", {}).get(old, {})
            new_raw = raw.get(new,{})
            paired = old_exact.keys() & new_raw.keys()
            row["paired_prechange_exact_old_anchored_new_identical"] = sum(d<day and old_exact[d]==new_raw[d] for d in paired)
            row["new_symbol_exact_prechange_zero_volume"] = sum(d<day and v["v"]==0
                for d,v in loaded.get("exact",{}).get(new,{}).items())
        if case["type"] == "halt":
            row["halt_dates_with_positive_daily_volume"] = {symbol:[str(d) for d,v in records.items() if
                str(d) in case["halt_days"] and v["v"]>0] for symbol,records in raw.items()}
        results.append(row)
    report = {"case_file_sha256":digest(CASE_FILE), "cases":results, "requests":asdict(budget.counters),
              "runtime_seconds":round(perf_counter()-started,4), "peak_rss_bytes":peak_rss_bytes(), "cost_usd":0}
    write_json(root/"action_evidence.json", report)
    return {k:v for k,v in report.items() if k!="cases"}
