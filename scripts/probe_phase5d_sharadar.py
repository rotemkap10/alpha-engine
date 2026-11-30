"""Measure permitted public Sharadar demo controls without retaining vendor payloads."""
from datetime import date
from pathlib import Path
from urllib.parse import urlencode
import csv
import io

from alpha_engine.config import HttpSettings
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.research_universe import LOCK

def run():
    destination = Path("data/reports/phase5d/sharadar_public_sample.json")
    if destination.is_file():
        return
    # AAPL and IBM are Dow demo names. Ask only for pre-2023 price/action windows.
    controls = (
        ("tickers", {"ticker":"AAPL,IBM","table":"stocks","fields":"ticker,permaticker,exchange,isdelisted,firstpricedate,lastpricedate"}),
        ("stocks", {"ticker":"AAPL,IBM","from":"2022-09-01","to":"2022-09-30"}),
        ("actions", {"ticker":"AAPL,IBM","from":"2021-11-01","to":"2022-12-30"}),
    )
    client_budget = RequestBudget(.5, len(controls))
    client = HttpClient("sharadar_public_demo","alpha-engine/0.1 (private research)",HttpSettings(timeout=12,attempts=1),
                        client_budget,DiskCache(destination.parent/"unused",0,client_budget),max_bytes=512*1024)
    out=[]
    for table, params in controls:
        url = "https://api.sharadar.com/v1.0/data/"+table+"?"+urlencode(
            {"api_key":"test-api-key","limit":500,"format":"csv",**params})
        try:
            body, source = client.get(url)
            reader = csv.DictReader(io.StringIO(body.decode("utf-8-sig")))
            if "ticker" not in (reader.fieldnames or []):
                out.append({"table":table,"status":"unexpected_response","sha256":source.payload_sha256})
                break
            counts={}
            actions=set()
            returned=[]
            for row in reader:
                if row["ticker"] not in ("AAPL", "IBM"):
                    continue
                day = date.fromisoformat(row["date"]) if table != "tickers" else None
                if day and day >= LOCK:
                    continue
                counts[row["ticker"]]=counts.get(row["ticker"],0)+1
                if day:
                    returned.append(str(day))
                if table=="actions" and row.get("action"):
                    actions.add((row["ticker"],row["date"],row["action"]))
            out.append({"table":table,"status":"observed","columns":reader.fieldnames,"counts":counts,
                        "range":[min(returned),max(returned)] if returned else None,
                        "ibm_known_kyndryl_event_present":any(sym=="IBM" and day=="2021-11-04" and "spin" in act.lower()
                                                             for sym,day,act in actions) if table=="actions" else None,
                        "sha256":source.payload_sha256})
        except ProviderError as error:
            out.append({"table":table,"status":error.code,"message":str(error).split(" for ")[0]})
            if error.stop:
                break
    from dataclasses import asdict
    save_json(destination,{"mode":"vendor-published public demo","tables":out,"network":asdict(client_budget.counters),
                           "raw_sample_retained":False,"cost_usd":0})


if __name__=="__main__":
    run()
