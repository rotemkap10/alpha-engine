"""Run the read-only Phase 3F evidence, ledger and readiness audit."""

from argparse import ArgumentParser
from dataclasses import asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode, urlsplit
from urllib.request import Request
import gzip
import json
import re

import exchange_calendars

from alpha_engine.config import HttpSettings, load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.alpaca import AlpacaHTTP
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.earnings_pilot import FilingHTML, sec_contact
from alpha_engine.features.pead_evidence import digest, normalize, write_json
from alpha_engine.features.regimes import HOLDOUT_START

SPEC = Path("config/phase3f_ledger_v1.json")
TRADES = "https://data.alpaca.markets/v2/stocks/trades"


class TradesHTTP(AlpacaHTTP):
    def _request(self,url):
        if not url.startswith(TRADES+"?"):
            raise ProviderError("invalid_trade_url","Expected only the historical stock trades endpoint",stop=True)
        return Request(url,headers={**self._headers,"User-Agent":self.user_agent,"Accept-Encoding":"identity"})


def load_spec():
    policy = json.loads(SPEC.read_bytes())
    if date.fromisoformat(policy["holdout_start"]) != HOLDOUT_START:
        raise ValueError("Phase 3F requires the locked holdout")
    return policy


def archived_text(raw):
    decoded = raw.decode("utf-8", errors="replace")
    text = normalize(FilingHTML(decoded).text)
    return re.sub(r"\s+([.,])",r"\1",text).casefold()


def fetch_sec(root):
    started = perf_counter()
    policy = load_spec()
    root.mkdir(parents=True,exist_ok=True)
    payloads = root/"sec_payloads"
    payloads.mkdir(mode=0o700)
    budget = RequestBudget(2,11)
    client = HttpClient("sec_phase3f_identity",sec_contact(".env"),HttpSettings(attempts=1,timeout=15),
                        budget,DiskCache(payloads,0,budget),max_bytes=5*1024*1024)
    records = {}
    for key, anchors in policy["archive_checks"].items():
        source_date,url,kind = policy["sources"][key]
        parsed = urlsplit(url)
        if (kind!="sec" or parsed.scheme!="https" or parsed.netloc!="www.sec.gov"
                or not parsed.path.startswith("/Archives/edgar/data/")
                or date.fromisoformat(source_date)>=HOLDOUT_START):
            raise ValueError("Unexpected source outside the historical SEC archive scope")
        if budget.halted:
            records[key] = {"status":"skipped_after_provider_stop"}
            continue
        try:
            raw,source = client.get(url)
            file = payloads/f"{source.payload_sha256}.html.gz"
            if not file.exists():
                with file.open("xb") as out:
                    out.write(gzip.compress(raw,compresslevel=6,mtime=0))
            document = archived_text(raw)
            matched = {anchor:anchor.casefold() in document for anchor in anchors}
            records[key] = {**asdict(source),"file":str(file.relative_to(root)),"matched":matched,
                            "status":"matched" if all(matched.values()) else "manual_review_required"}
        except ProviderError as error:
            records[key] = {"status":"provider_error","code":error.code}
    report = {"spec_sha256":digest(SPEC),"requests":asdict(budget.counters),"sources":records,
              "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
    write_json(root/"sec_evidence.json",report)
    return report


def trade_presence(payload,symbol,start,end):
    rows = payload.get("trades") or {}
    if not isinstance(rows,dict) or set(rows)-{symbol}:
        raise ValueError("Unexpected historical trade symbols")
    prints = rows.get(symbol) or []
    if any(not start<=datetime.fromisoformat(row["t"])<=end for row in prints):
        raise ValueError("Trade print crossed its preregistered session window")
    more = bool(payload.get("next_page_token"))
    return {"trade_rows_on_page":len(prints),"continuation_exists":more,
            "status":"sip_print_observed" if prints else "unresolved_empty_page" if more else "no_sip_print_returned",
            "reported_conditions":sorted({condition for row in prints for condition in row.get("c",[])})}


def fetch_trades(settings,root):
    started = perf_counter()
    root.mkdir(parents=True,exist_ok=True)
    output = root/"trade_presence.json"
    if output.exists():
        raise ValueError("Choose a fresh trade audit root")
    panel_file = settings.data_dir/"reports/phase3e_enrichment_v1/panel.json"
    panel = json.loads(panel_file.read_bytes())
    work = [{"ticker":r["current_ticker"],"session":r["session"],"reference_zero_volume":r["zero_volume"],
             "reference_security_id":r["security_id"],"asof":"-","window":"regular_session"}
            for r in panel["development_rows"] if r["stratum_order"]==1]
    for ticker,asof in (("FB","-"),("META","-"),("META","2022-06-10")):
        work.append({"ticker":ticker,"session":"2022-06-07","asof":asof,"window":"first_regular_minute",
                     "reference_zero_volume":ticker=="META" and asof=="-"})
    if len(work)!=9:
        raise ValueError("Unexpected size for the nine-request trade pilot")
    calendar = exchange_calendars.get_calendar("XNYS")
    budget = RequestBudget(2,9)
    client = TradesHTTP("alpaca_phase3f_trades","alpha-engine historical trade-presence QA",HttpSettings(attempts=1,timeout=15),
                        budget,DiskCache(root,0,budget),max_bytes=64*1024)
    trial = []
    for case in work:
        session = date.fromisoformat(case["session"])
        if session>=HOLDOUT_START or (case["asof"]!="-" and date.fromisoformat(case["asof"])>=HOLDOUT_START):
            raise ValueError("Trade-presence case crosses holdout")
        start = calendar.session_open(case["session"]).to_pydatetime()
        duration = start+timedelta(minutes=1) if case["window"]=="first_regular_minute" else (
            calendar.session_close(case["session"]).to_pydatetime())
        end = duration-timedelta(microseconds=1)
        params = {"symbols":case["ticker"],"start":start.isoformat(),"end":end.isoformat(),
                  "asof":case["asof"],"feed":"sip","sort":"asc","limit":1}
        origin = {"endpoint":TRADES,"params":params}
        try:
            if budget.halted:
                event = {"status":"skipped_after_provider_stop"}
            else:
                raw,source = client.get(TRADES+"?"+urlencode(params))
                origin.update(retrieved_at=source.retrieved_at,payload_sha256=source.payload_sha256)
                event = trade_presence(json.loads(raw),case["ticker"],start,end)
        except ProviderError as error:
            event = {"status":"provider_error","code":error.code}
        trial.append({**case,**origin,**event})
    report = {"panel_sha256":digest(panel_file),"cases":trial,"requests":asdict(budget.counters),
              "trade_prices_retained":False,"opening_execution_proven":False,
              "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
    write_json(output,report)
    return report


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("stage",choices=("sec","trades","build","verify"))
    cli.add_argument("--root",type=Path)
    args = cli.parse_args()
    settings = load_settings(Path("config/settings.yaml"))
    root = args.root or settings.data_dir/"reports/phase3f_ledger_v1"
    if args.stage=="sec":
        result = fetch_sec(root)
    elif args.stage=="trades":
        result = fetch_trades(settings,root)
    else:
        from alpha_engine.features.identity_ledger import build, verify
        fn = build if args.stage=="build" else verify
        result = fn(settings, root, load_spec(), digest(SPEC))
    print(json.dumps(result,default=str,indent=2))


if __name__=="__main__":
    main()
