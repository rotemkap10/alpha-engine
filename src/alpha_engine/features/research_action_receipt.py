"""One bounded corporate-action request for documented but uncovered symbols."""
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode
import json

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, ProviderError, RequestBudget
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.pead_evidence import digest
from alpha_engine.features.research_universe import load, read_action_windows
from alpha_engine.insider.prospective_market import ACTIONS, MarketHTTP
from alpha_engine.insider.shadow import retain


def collect_missing(settings, output: Path):
    receipt = output/"benchmark_actions.json"
    if receipt.is_file():
        return load(receipt)
    attempt = output/"action_scope.json"
    if attempt.is_file():
        raise ValueError("The bounded action request already started; preserve its status for manual review")
    if (output/"momentum_freeze.json").is_file():
        raise ValueError("A registered outcome package has already frozen this evidence")
    sources = settings.data_dir/"reports/phase4f/action_receipts.json"
    raw = settings.data_dir/"raw"
    original = read_action_windows(sources, raw/"phase4f_evidence")
    intervals = load(output/"intervals.json")["conditional_bookends"]
    symbols = sorted({"SPY", *(r["symbol"] for r in intervals if r["symbol"] not in original)})
    if len(symbols) > 10:
        raise ValueError("Action scope exceeds this phase's documented symbol cap")
    params = {"symbols": ",".join(symbols), "start": "2018-11-01", "end": "2023-04-30",
              "limit": 1000, "data_quality": "all"}
    save_json(attempt, {"params": params, "max_requests": 2, "intervals_sha256": digest(output/"intervals.json")})
    start = perf_counter()
    raw = raw/"phase5a_evidence"
    raw.mkdir(parents=True, exist_ok=True)
    budget = RequestBudget(.5, 2)
    client = MarketHTTP("alpaca", "alpha-engine/0.1 (private research)", HttpSettings(timeout=15, attempts=1),
                        budget, DiskCache(raw, 0, budget), max_bytes=4*1024**2)
    records = []
    token = None
    try:
        for _ in range(2):
            body, source = client.get(ACTIONS+"?"+urlencode(params))
            data = json.loads(body)
            if not isinstance(data.get("corporate_actions"), dict):
                raise ValueError("Unexpected action response")
            stored = retain(raw, body, source.payload_sha256)
            records.append({"file": stored.name, "sha256": source.payload_sha256, "url": source.source_url,
                            "retrieved_at": source.retrieved_at})
            token = data.get("next_page_token")
            if not token:
                break
            params["page_token"] = token
        status = "incomplete_pagination" if token else "complete_response"
    except ProviderError as error:
        status = error.code
    result = {"groups": [{"symbols": symbols, "receipts": records, "status": status}],
              "network": asdict(budget.counters), "runtime_seconds": round(perf_counter()-start, 3),
              "peak_rss_bytes": peak_rss_bytes(), "cost_usd": 0}
    save_json(receipt, result)
    return result
