"""Local Yahoo capability inventory and a single instrumented acceptance probe."""
from dataclasses import asdict
from datetime import UTC, date, datetime
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.parse import urlsplit, urlunsplit
import inspect
import json
import sqlite3
import sys

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.models import Security
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from alpha_engine.data.providers.yahoo import YahooFinanceProvider
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.yahoo_pilot import policy

AUTHORIZATION = "user-reported permission for scripted yfinance and private local retention for personal research"
METHODS = {
    "market_and_action": ("history", "get_history_metadata", "get_actions", "get_splits", "get_dividends",
                          "get_capital_gains", "get_shares_full"),
    "statements": ("get_income_stmt", "get_balance_sheet", "get_cash_flow"),
    "analyst": ("get_earnings_estimate", "get_revenue_estimate", "get_eps_trend", "get_eps_revisions",
                "get_earnings_history", "get_growth_estimates", "get_upgrades_downgrades",
                "get_recommendations", "get_recommendations_summary", "get_analyst_price_targets"),
    "valuation": ("get_valuation_measures", "get_info", "get_fast_info"),
    "ownership": ("get_institutional_holders", "get_mutualfund_holders", "get_major_holders",
                  "get_insider_transactions", "get_insider_purchases", "get_insider_roster_holders"),
    "identity": ("get_info", "get_history_metadata", "get_isin"),
    "other": ("get_calendar", "get_earnings_dates", "get_news", "option_chain", "get_funds_data"),
}


def state_inventory(root):
    """Count entries and record metadata only. Never decode or export credentials."""
    result = {}
    for name, table in (("cookies.db", "_cookieschema"), ("tkr-tz.db", "_tz_kv")):
        path = (root / name).resolve()
        if not path.is_file():
            result[name] = {"exists": False}
            continue
        with sqlite3.connect(path.as_uri()+"?mode=ro", uri=True) as db:
            present = db.execute("SELECT 1 FROM sqlite_schema WHERE name=?", [table]).fetchone()
            total = db.execute(f'SELECT count(*) FROM "{table}"').fetchone()[0] if present else 0
            result[name] = {"exists": True, "rows": total, "bytes": path.stat().st_size}
            if present and name == "cookies.db":
                last = db.execute("SELECT max(fetch_date) FROM _cookieschema").fetchone()[0]
                result[name]["last_cached_local_clock"] = last
    return result


def copy_state(root, scratch):
    """Copy a consistent snapshot of ordinary existing yfinance cache state."""
    for name in ("cookies.db", "tkr-tz.db", "isin-tkr.db"):
        path = (root/name).resolve()
        if path.is_file():
            with sqlite3.connect(path.as_uri()+"?mode=ro", uri=True) as old, sqlite3.connect(scratch/name) as new:
                old.backup(new)


def versions_and_methods(data_dir):
    import yfinance as yf
    from yfinance.data import YfData

    metadata_names = ("yfinance", "curl_cffi", "pandas", "numpy", "requests", "peewee", "lxml")
    versions = {}
    for name in metadata_names:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    methods = {}
    for group, names in METHODS.items():
        methods[group] = {}
        for name in names:
            implementation = getattr(yf.Ticker, name, None)
            methods[group][name] = str(inspect.signature(implementation)) if callable(implementation) else None
    source = inspect.getsource(YfData)
    previous = []
    reports = data_dir/"reports"
    for name in ("phase4d/yahoo_pilot.json", "phase4e/yahoo_initial.json", "phase4f/yahoo_retry.json"):
        f = reports/name
        if f.is_file():
            record = json.loads(f.read_bytes())
            previous.append({"report": name, "status": record["status"],
                             "scope_rows": len(record["plan"]["cases"]),
                             "requests": record["actual_yahoo_requests"],
                             "case_statuses": [r["status"] for r in record["cases"]],
                             "network": record.get("network", {}),
                             "report_modified_at": datetime.fromtimestamp(f.stat().st_mtime, UTC),
                             "per_request_http_status_retained": False})
    legacy = data_dir/"raw/phase4d_yahoo"
    return {
        "python": sys.version.split()[0], "packages": versions,
        "methods_present_by_family_and_signature": methods,
        "upstream_can_signal_rate_limit_on_body_marker": "Too Many Requests" in source,
        "transport_trace_retains_only_status_timing_route_and_marker": True,
        "legacy_state": state_inventory(legacy/"yfinance_state"),
        "legacy_raw_chart_cache_objects": sum(1 for p in (legacy/"raw").glob("*.gz") if p.is_file()),
        "phase5b_report_paths": sorted(p.name for p in reports.glob("phase5[bB]*")),
        "authorization": AUTHORIZATION,
        "prior_runs": previous, "actual_provider_requests": 0,
    }


def probe(settings, output):
    result_path = output/"probe.json"
    if result_path.is_file():
        return json.loads(result_path.read_bytes())
    started = perf_counter()
    case = policy()["cases"][0]
    start, end = (date.fromisoformat(case[key]) for key in ("start", "end"))
    baseline = versions_and_methods(settings.data_dir)
    clock = datetime.now(UTC)
    base = {"observed_from": clock, "authorization": AUTHORIZATION, "library": baseline["packages"],
            "case": case, "historical_panel_size": len(policy()["cases"]),
            "conservative_request_rate_hz": min(settings.yahoo_requests_per_second, 0.5),
            "max_http_requests_including_session_setup": 3, "timeout_seconds": 12, "max_app_attempts": 1,
            "chart_flags": {"auto_adjust": False, "back_adjust": False, "repair": False, "keepna": True},
            "local_research_only": True, "cost_usd": 0}
    # Publish a marker before making the sole logical probe. A stopped or interrupted
    # probe cannot trigger another request by accident on a later invocation.
    save_json(result_path, {**base, "status": "started"})
    budget = RequestBudget(base["conservative_request_rate_hz"], base["max_http_requests_including_session_setup"])
    trace = []
    legacy = settings.data_dir/"raw/phase4d_yahoo"
    raw = settings.data_dir/"raw/phase5c_yahoo"
    error_text = None
    with TemporaryDirectory(prefix="alpha-yahoo-session-") as temporary:
        state = Path(temporary)
        copy_state(legacy/"yfinance_state", state)
        provider = YahooFinanceProvider(True, HttpSettings(timeout=12, attempts=1), budget,
                                        DiskCache(raw/"chart_cache", 7, budget), state, observe_http=trace.append)
        try:
            symbol = case["symbol"]
            reference = Security(f"yahoo-pilot:{symbol}", symbol, symbol, "XNAS",
                                 "https://finance.yahoo.com", clock, yahoo_symbol=symbol)
            batch = provider.history(reference, start, end)
            status = "observed" if batch.prices else "empty_chart"
            source = asdict(batch.source)
            original = urlsplit(source["source_url"])
            source["source_url"] = urlunsplit((original.scheme, original.hostname, original.path, "", ""))
            observations = {"price_rows": len(batch.prices), "corporate_action_rows": len(batch.actions),
                            "first_session": min((r.session for r in batch.prices), default=None),
                            "last_session": max((r.session for r in batch.prices), default=None),
                            "source": source}
        except ProviderError as error:
            status = error.code
            # The network library may include query parameters in its generic errors.
            # HTTP diagnostics are available separately without secrets.
            if error.code in {"throttled", "access_restricted", "provider_backoff", "provider_redirect",
                              "request_budget"} and str(error).startswith(("HTTP ", "Yahoo returned redirect HTTP ",
                                                                           "Reached the limit", "yfinance reported")):
                error_text = str(error).split(" (Retry-After:", 1)[0]
            observations = {"price_rows": 0, "corporate_action_rows": 0}
        finally:
            provider.close()
    report = {**base, "status": status, "sanitized_error": error_text, "observations": observations,
              "http_trace": [asdict(r) for r in trace], "network": asdict(budget.counters),
              "halted_on_provider_signal": bool(budget.halted and budget.halted.code != "request_budget"),
              "no_authoritative_writes": True, "runtime_seconds": round(perf_counter()-started, 3),
              "peak_rss_bytes": peak_rss_bytes()}
    save_json(result_path, report)
    return report
