"""Small pre-holdout Alpaca price-convention and ticker-mapping controls."""
from collections import defaultdict
from dataclasses import asdict
from datetime import date
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode
import json

from alpha_engine.config import HttpSettings, load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.alpaca import URL, ZONE
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.prospective_market import MarketHTTP
from alpha_engine.insider.shadow import retain

MODES = ("raw", "split", "dividend", "spin-off", "all")
CONTROLS = {"AAPL": ("2020-08-28", "2020-08-31"), "GE": ("2021-07-30", "2021-08-02"),
            "IBM": ("2021-11-03", "2021-11-04"), "T": ("2022-04-08", "2022-04-11"),
            "SPY": ("2022-09-15", "2022-09-16"), "IWM": ("2022-09-23", "2022-09-26")}


def run():
    settings = load_settings(Path("config/settings.yaml"))
    root = settings.data_dir/"raw/phase5d_alpaca"
    root.mkdir(parents=True, exist_ok=True)
    output = settings.data_dir/"reports/phase5d/alpaca_probe.json"
    if output.exists():
        return
    budget = RequestBudget(1, 9)
    market = MarketHTTP("alpaca", "alpha-engine/0.1 (private research)", HttpSettings(timeout=20, attempts=1),
                        budget, DiskCache(root, 0, budget), max_bytes=4*1024**2)
    at = perf_counter()
    marks = defaultdict(dict)
    receipts = []
    jobs = [(mode, sorted(CONTROLS), "2020-08-27", "2022-10-01", "2022-10-01") for mode in MODES]
    jobs += [("raw", ["FB", "META"], "2022-06-01", "2022-06-18", asof)
             for asof in ("2022-06-08", "2022-06-17", "-")]
    for mode, symbols, start, end, asof in jobs:
        if not date.fromisoformat(start) < date.fromisoformat(end) < date(2023, 1, 1):
            raise ValueError("Historical adjustment control crosses holdout")
        url = URL+"?"+urlencode({"symbols": ",".join(symbols), "feed": "sip", "timeframe": "1Day",
                                  "adjustment": mode, "asof": asof, "start": start, "end": end, "limit": 10000})
        try:
            body, source = market.get(url)
            parsed = json.loads(body)
            if parsed.get("next_page_token") or not isinstance(parsed.get("bars"), dict):
                raise ValueError("Incomplete adjustment control")
            receipt = {"mode": mode, "asof": asof, "source": asdict(source),
                       "file": retain(root, body, source.payload_sha256).name, "symbols": {}}
            for symbol, rows in parsed["bars"].items():
                days = [r["t"][:10] for r in rows]
                receipt["symbols"][symbol] = {"rows": len(rows), "starts": min(days, default=None),
                                               "ends": max(days, default=None),
                                               "observations_before_rename": sum(day < "2022-06-09" for day in days)}
                for r, day in zip(rows, days):
                    if day >= "2023-01-01":
                        raise ValueError("Unexpected held-out source row")
                    if day in CONTROLS.get(symbol, ()):
                        marks[(symbol, day)][mode] = [r["c"], r["v"], r["o"]]
            receipts.append(receipt)
        except ProviderError as error:
            receipts.append({"mode": mode, "asof": asof, "status": error.code})
            if error.stop:
                break
    report = {"receipts": receipts, "controls": [{"symbol": sym, "days": days,
                "close_volume_open_by_convention": {day: marks[(sym, day)] for day in days}}
                for sym, days in CONTROLS.items()], "network": asdict(budget.counters),
              "runtime_seconds": round(perf_counter()-at, 3), "peak_rss_bytes": peak_rss_bytes(),
              "cost_usd": 0, "historical_outcomes_evaluated": False}
    save_json(output, report)


if __name__ == "__main__":
    run()
