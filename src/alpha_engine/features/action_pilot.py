"""Bounded historical Alpaca evidence acquisition, isolated from authoritative tables."""

from dataclasses import asdict
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from urllib.parse import urlencode
from urllib.request import Request
import json
import math
import os

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.alpaca import AlpacaHTTP, URL, ZONE
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from alpha_engine.features.regimes import HOLDOUT_START

ACTION_URL = "https://data.alpaca.markets/v1/corporate-actions"
PRICE = ("o", "h", "l", "c")
ACTION_KEYS = {"forward_split": "forward_splits", "reverse_split": "reverse_splits",
               "cash_dividend": "cash_dividends", "cash_merger": "cash_mergers",
               "name_change": "name_changes", "spin_off": "spin_offs"}


class ActionsHTTP(AlpacaHTTP):
    def _request(self, url):
        if not url.startswith(f"{ACTION_URL}?"):
            raise ProviderError("invalid_alpaca_url", "Expected Alpaca corporate actions endpoint", stop=True)
        return Request(url, headers={**self._headers, "User-Agent": self.user_agent, "Accept-Encoding": "identity"})


def action_window(day):
    start, end = day-timedelta(days=7), day+timedelta(days=7)
    if end >= HOLDOUT_START:
        raise ValueError("Pilot action window crosses the locked holdout")
    return start, end


def persist(root, body, source):
    destination = root / f"{source.payload_sha256}.json"
    try:
        with open(destination, "xb", opener=lambda path, flags: os.open(path, flags, 0o600)) as handle:
            handle.write(body)
    except FileExistsError:
        if destination.read_bytes() != body:
            raise ValueError("Pilot payload digest conflict")
    return {**asdict(source), "file": f"payloads/{destination.name}", "publication_at": None}


def fetch(client, endpoint, params, root):
    raw, source = client.get(f"{endpoint}?{urlencode(params)}")
    provenance = persist(root, raw, source)
    result = json.loads(raw)
    if not isinstance(result, dict):
        raise ValueError("Pilot expected a JSON object")
    return result, provenance


def bar_dates(rows, start, end):
    out = {}
    for row in rows:
        stamp = datetime.fromisoformat(row["t"])
        if stamp.utcoffset() is None:
            raise ValueError("Unzoned bar timestamp")
        day = stamp.astimezone(ZONE).date()
        if not start <= day <= end or day >= HOLDOUT_START or day in out:
            raise ValueError("Unexpected bar date, duplicate or holdout bar")
        if not all(math.isfinite(row[k]) and row[k] > 0 for k in PRICE) or not math.isfinite(row["v"]) or row["v"] < 0:
            raise ValueError("Invalid bar")
        out[day] = row
    return out


def compare_bars(raw, adjusted, day):
    rows = {}
    for label, predicate in (("before", lambda d: d < day), ("on_or_after", lambda d: d >= day)):
        overlap = sorted(d for d in raw.keys() & adjusted.keys() if predicate(d))
        rows[label] = {
            "paired_days": len(overlap),
            "median_adjusted_to_raw": {field: median(adjusted[d][field] / raw[d][field] for d in overlap
                                                      if raw[d][field] > 0)
                                       for field in (*PRICE, "v") if any(raw[d][field] > 0 for d in overlap)},
            "unchanged_volume_days": sum(adjusted[d]["v"] == raw[d]["v"] for d in overlap),
        }
    return rows


def split_check(comparison, ratio):
    values = comparison["before"]["median_adjusted_to_raw"]
    if not all(name in values for name in (*PRICE, "v")):
        return None
    return all(math.isclose(values[field], 1/ratio, rel_tol=.002) for field in PRICE) and math.isclose(
        values["v"], ratio, rel_tol=.002)


def failed(error):
    return {"code": error.code if isinstance(error, ProviderError) else type(error).__name__,
            "detail": str(error) if isinstance(error, ProviderError) else "Unexpected pilot payload"}


def action_case(case, actions, bars, payloads):
    day = date.fromisoformat(case["day"])
    start, end = action_window(day)
    symbols = ",".join(case["symbols"])
    result = {**case, "start": start, "end_inclusive": end, "action_response": {}, "bars": {}}
    if not actions.budget.halted:
        try:
            data, source = fetch(actions, ACTION_URL, {"symbols": symbols, "start": start, "end": end, "limit": 100}, payloads)
            records = data["corporate_actions"]
            if not isinstance(records, dict) or any(not isinstance(v, list) for v in records.values()):
                raise ValueError("Unexpected action response")
            result["action_response"] = {"rows_by_type": {k: len(v) for k, v in records.items()},
                                         "expected_type_rows": records.get(ACTION_KEYS[case["type"]], []),
                                         "page_complete": not data.get("next_page_token"), "provenance": source}
        except (ProviderError, ValueError, TypeError, KeyError) as error:
            result["action_response"] = {"error": failed(error)}
    else:
        result["action_response"] = {"status": "skipped_after_provider_stop"}
    modes = ["raw", "split", "dividend", "all"]
    if case["type"] == "name_change":
        modes += ["exact"]
    if case["type"] == "spin_off":
        modes += ["spin-off"]
    loaded = {}
    for mode in modes:
        if bars.budget.halted:
            result["bars"][mode] = {"status": "skipped_after_provider_stop"}
            continue
        params = dict(symbols=symbols, start=start, end=end, timeframe="1Day", feed="sip",
                      adjustment="raw" if mode == "exact" else mode, asof="-" if mode == "exact" else end, limit=1000)
        try:
            data, source = fetch(bars, URL, params, payloads)
            if data.get("next_page_token"):
                raise ValueError("Unexpected continuation in bounded daily sample")
            if set(data["bars"]) - set(case["symbols"]):
                raise ValueError("Unexpected ticker")
            loaded[mode] = {symbol: bar_dates(series, start, end) for symbol, series in data["bars"].items()}
            result["bars"][mode] = {"coverage": {symbol: {"days": len(series), "first": min(series, default=None),
                                                        "last": max(series, default=None)}
                                                 for symbol, series in loaded[mode].items()}, "provenance": source}
        except (ProviderError, ValueError, TypeError, KeyError) as error:
            result["bars"][mode] = {"error": failed(error)}
    result["comparisons"] = {
        mode: {symbol: compare_bars(raw, titles[symbol], day)
               for symbol, raw in loaded.get("raw", {}).items() if symbol in titles}
        for mode, titles in loaded.items() if mode not in ("raw", "exact")
    }
    if case["type"] in ("forward_split", "reverse_split"):
        result["split_price_and_volume_ratio_matches"] = split_check(
            result["comparisons"].get("split", {}).get(case["symbols"][0], {"before": {"median_adjusted_to_raw": {}}}),
            case["ratio"])
    return result


def run_actions(spec_file, output):
    spec = json.loads(Path(spec_file).read_text())
    if spec["holdout_boundary_exclusive"] != HOLDOUT_START.isoformat():
        raise ValueError("Unrecognized holdout boundary")
    for case in spec["corporate_actions"]:
        action_window(date.fromisoformat(case["day"]))
    started = perf_counter()
    output = Path(output)
    output.mkdir(parents=True, mode=0o700)
    payloads = output / "payloads"
    payloads.mkdir(mode=0o700)
    settings = HttpSettings(timeout=15, attempts=1)
    budget_actions = RequestBudget(1, 8)
    budget_bars = RequestBudget(1, spec["alpaca_max_requests"] - 8)
    actions = ActionsHTTP("alpaca_actions_pilot", "alpha-engine/0.1 historical QA", settings, budget_actions,
                         DiskCache(payloads, 0, budget_actions), max_bytes=512*1024)
    bars = AlpacaHTTP("alpaca_bars_pilot", "alpha-engine/0.1 historical QA", settings, budget_bars,
                     DiskCache(payloads, 0, budget_bars), max_bytes=512*1024)
    cases = [action_case(case, actions, bars, payloads) for case in spec["corporate_actions"]]
    data = {"spec": spec["version"], "holdout_locked": True, "cases": cases,
            "requests": {"actions": asdict(budget_actions.counters), "bars": asdict(budget_bars.counters)},
            "runtime_seconds": round(perf_counter()-started, 4), "peak_rss_bytes": peak_rss_bytes(), "cost_usd": 0}
    (output / "report.json").write_text(json.dumps(data, indent=2, default=str) + "\n")
    return {k: data[k] for k in ("requests", "runtime_seconds", "peak_rss_bytes", "cost_usd")}



def verified_action(case, records):
    day = date.fromisoformat(case["day"])
    kind = case["type"]
    candidates = []
    for action in records:
        provider_day = action.get("ex_date") or action.get("effective_date") or action.get("process_date")
        if not provider_day or date.fromisoformat(provider_day) >= HOLDOUT_START:
            continue
        effective = date.fromisoformat(provider_day)
        matches_date = effective == day or kind == "cash_merger" and effective == day + timedelta(days=1)
        if not matches_date:
            continue
        if kind in ("forward_split", "reverse_split"):
            match = action.get("symbol") == case["symbols"][0] and action.get("old_rate", 0) > 0 and math.isclose(
                action["new_rate"]/action["old_rate"], case["ratio"])
        elif kind == "cash_dividend":
            match = action.get("symbol") == case["symbols"][0] and action.get("rate") == case["amount"]
        elif kind == "cash_merger":
            match = action.get("acquiree_symbol") == case["symbols"][0] and action.get("rate") == case["amount"]
        elif kind == "name_change":
            match = [action.get("old_symbol"), action.get("new_symbol")] == case["symbols"]
        else:
            match = False
        if match:
            candidates.append((action, effective))
    return candidates


def reconcile_actions(root):
    """Reconcile the independently fixed event list against immutable provider pages."""
    root = Path(root)
    raw_report = json.loads((root/"report.json").read_text())
    observed = []
    out = []
    for case in raw_report["cases"]:
        if "provenance" not in case["action_response"]:
            continue
        source = case["action_response"]["provenance"]
        body = (root / source["file"]).read_bytes()
        if sha256(body).hexdigest() != source["payload_sha256"]:
            raise ValueError("Corrupted action evidence page")
        records = json.loads(body)["corporate_actions"]
        typed = records.get(ACTION_KEYS[case["type"]], [])
        matches = verified_action(case, typed)
        summary = {"case": case["name"], "returned_types": case["action_response"]["rows_by_type"],
                   "matched_observations": len(matches), "source": source,
                   "terms_publication_at": None, "completeness_established": False}
        for action, effective in matches:
            observed.append({"case":case["name"], "action_type":case["type"], "provider_effective_date":effective,
                             "independent_event_date":case["day"], "independent_reference":case["reference"],
                             "raw_action":action, "source":source, "historical_publication_at":None,
                             "strict_eligible":False})
        if case["type"] == "cash_dividend":
            def read_mode(mode):
                provenance = case["bars"][mode]["provenance"]
                data = (root / provenance["file"]).read_bytes()
                if sha256(data).hexdigest() != provenance["payload_sha256"]:
                    raise ValueError("Corrupted daily bar evidence page")
                start, end = map(date.fromisoformat, (case["start"], case["end_inclusive"]))
                return bar_dates(json.loads(data)["bars"][case["symbols"][0]], start, end)

            if all("provenance" in case["bars"][mode] for mode in ("raw", "dividend")):
                unadj, adj = read_mode("raw"), read_mode("dividend")
                day = date.fromisoformat(case["day"])
                previous = max(d for d in unadj if d < day)
                boundary = (adj[previous]["c"]/unadj[previous]["c"]) / (adj[day]["c"]/unadj[day]["c"])
                expected = 1-case["amount"]/unadj[previous]["c"]
                summary.update(previous_close=unadj[previous]["c"], dividend_factor_step=boundary, expected_factor=expected,
                               price_step_matches=math.isclose(boundary, expected, rel_tol=1e-4),
                               every_paired_volume_unchanged=all(unadj[d]["v"]==adj[d]["v"] for d in unadj.keys() & adj.keys()))
        out.append(summary)
    with (root/"verified_actions.jsonl").open("x") as handle:
        for row in observed:
            handle.write(json.dumps(row, default=str)+"\n")
    result = {"matched_action_cases": sum(bool(r["matched_observations"]) for r in out), "cases":out,
              "observations_logged":len(observed), "strict_eligible_observations":0, "provider_requests":0}
    with (root/"reconciliation.json").open("x") as handle:
        json.dump(result, handle, indent=2, default=str)
        handle.write("\n")
    return result
