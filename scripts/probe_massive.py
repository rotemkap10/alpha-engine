"""Bounded free-plan diagnostic with sanitized receipts and no research ingestion."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, build_opener
import fcntl
import gzip
import json
import re
import shlex

from alpha_engine.data.providers.transport import NoRedirect
from alpha_engine.features.conditional_paths import save_json

ROOT = Path("data/reports/massive_pre_purchase")
HOST = "https://api.massive.com"
MAX_CALLS = 50
SPACING_SECONDS = 13
MAX_BODY = 4 * 1024 * 1024
RECENT = "2025-11-28"
OLD = "2020-09-30"


def credential():
    for line in Path(".env").read_text().splitlines():
        field, delimiter, value = line.strip().removeprefix("export ").partition("=")
        if delimiter and field.strip() == "MASSIVE_API_KEY":
            values = shlex.split(value, comments=True)
            if len(values) == 1 and re.fullmatch(r"[A-Za-z0-9._~-]+", values[0]):
                return values[0]
            break
    raise ValueError("The Massive credential setting is missing or malformed")


def plan():
    cases = {}
    def add(name, route, **params):
        cases[name] = (route, params)
    def membership(name, **params):
        add(name, "/v3/reference/tickers", market="stocks", limit=1000, **params)
    def details(ticker, day, label=None):
        add(label or f"detail_{ticker}_{day}", f"/v3/reference/tickers/{ticker}", date=day)
    def group(day, adjusted=False, otc=False):
        add(f"group_{day}_{'adjusted' if adjusted else 'otc' if otc else 'raw'}",
            f"/v2/aggs/grouped/locale/us/market/stocks/{day}",
            adjusted=str(adjusted).lower(), include_otc=str(otc).lower())
    def bars(label, ticker, first, last, adjusted=False):
        add(label, f"/v2/aggs/ticker/{ticker}/range/1/day/{first}/{last}",
            adjusted=str(adjusted).lower(), sort="asc", limit=500)
    def oc(ticker, day):
        add(f"open_close_{ticker}_{day}", f"/v1/open-close/{ticker}/{day}", adjusted="false")
    def event(label, id_):
        add(label, f"/vX/reference/tickers/{id_}/events")
    def corporate(name, kind, ticker, **params):
        add(name, f"/stocks/v1/{kind}", ticker=ticker, limit=100, **params)

    details("AAPL", RECENT, "auth_active_AAPL")
    for day in ("2024-12-02", "2025-08-27", "2025-11-17", RECENT, "2026-11-23"):
        group(day)
    group(RECENT, adjusted=True)
    group(RECENT, otc=True)
    group("2022-10-27")
    for ticker, day in (("AAPL", RECENT), ("IWM", RECENT), ("NFLX", "2025-11-17"),
                        ("AAPL", "2026-11-23")):
        oc(ticker, day)
    bars("NFLX_split_raw", "NFLX", "2025-11-12", "2025-11-20")
    bars("NFLX_split_adjusted", "NFLX", "2025-11-12", "2025-11-20", True)
    bars("AAPL_five_year_entitlement", "AAPL", "2021-12-01", "2021-12-03")
    bars("AAPL_ten_year_entitlement", "AAPL", "2016-12-01", "2016-12-02")
    bars("WBA_last_mark", "WBA", "2025-08-25", "2025-09-03")
    bars("TWTR_old_terminal", "TWTR", "2022-10-25", "2022-11-01")
    membership("active_common_page", date=RECENT, active="true", type="CS", sort="ticker")
    membership("inactive_common_page", date="2026-11-20", active="false", type="CS", sort="ticker")
    membership("alphabet_share_classes", date=RECENT, active="true", cik="0001652044")
    membership("alphabet_historical_classes", date=OLD, active="true", cik="0001652044")
    membership("WBA_active_on_last_session", date="2025-08-27", ticker="WBA", active="true")
    membership("WBA_inactive_recent", date="2026-11-20", ticker="WBA", active="false")
    membership("TWTR_active_2022", date="2022-10-27", ticker="TWTR", active="true")
    membership("TWTR_inactive_today", date="2026-11-20", ticker="TWTR", active="false")
    details("FB", "2022-06-08")
    details("META", "2022-06-10")
    details("SQ", "2025-01-17")
    details("XYZ", "2025-01-21")
    event("META_ticker_events", "META")
    event("XYZ_ticker_events", "XYZ")
    event("WBA_ticker_events", "WBA")
    event("IBM_ticker_events", "IBM")
    event("DD_ticker_events", "DD")
    details("Q", "2025-11-03")
    corporate("NFLX_split", "splits", "NFLX", **{"execution_date.gte": "2025-11-01", "execution_date.lte": "2025-11-30"})
    corporate("GRPN_historical_split", "splits", "GRPN", **{"execution_date.gte": "2020-06-01", "execution_date.lte": "2020-06-30"})
    corporate("AAPL_dividend_recent", "dividends", "AAPL", **{"ex_dividend_date.gte": "2025-01-01", "ex_dividend_date.lte": "2025-12-31"})
    corporate("IBM_historical_cash_dividends", "dividends", "IBM", **{"ex_dividend_date.gte": "2021-10-01", "ex_dividend_date.lte": "2021-11-30"})
    corporate("DD_post_spinoff_cash_dividends", "dividends", "DD", **{"ex_dividend_date.gte": "2025-10-01", "ex_dividend_date.lte": "2025-12-31"})
    for label, code, day in (("CUSIP_AAPL_recent","037833100",RECENT), ("CUSIP_GOOG_recent","02079K107",RECENT),
                             ("CUSIP_GOOGL_recent","02079K305",RECENT), ("CUSIP_GOOG_2020","02079K107",OLD),
                             ("CUSIP_GOOGL_2020","02079K305",OLD), ("CUSIP_GRPN_old","399473107","2020-03-31"),
                             ("CUSIP_GRPN_new","399473206","2020-06-30"), ("CUSIP_negative","000000000",RECENT)):
        membership(label, date=day, active="true", cusip=code)
    assert len(cases) == MAX_CALLS
    return cases


def reason(status, obj):
    if status == 200:
        return "success" if obj.get("status") in ("OK", "DELAYED") else "unclassified_response"
    message = str(obj.get("message","") or obj.get("error","")).lower()
    if status == 401 or "invalid api key" in message or "unknown api key" in message:
        return "authentication_failed"
    if status == 429:
        return "rate_limited"
    if status == 403:
        if any(word in message for word in ("timeframe","historical entitlement","historical timeframe","history")):
            return "historical_entitlement"
        if any(word in message for word in ("subscription","entitled","plan","permission for this endpoint")):
            return "endpoint_entitlement"
        return "access_restricted"
    if status == 404:
        return "not_found"
    return f"http_{status}" if status else "connection_issue"


def probe(label, endpoint, params, token, opener):
    response = None
    status = 0
    stamp = datetime.now(UTC).isoformat()
    started = monotonic()
    try:
        req = Request(HOST + endpoint + ("?" + urlencode(params) if params else ""),
                      headers={"Authorization": "Bearer " + token, "Accept": "application/json"})
        try:
            response = opener.open(req, timeout=14)
        except HTTPError as err:
            response = err
        with response:
            status = response.code
            raw = response.read(MAX_BODY+1)
    except (URLError, TimeoutError, OSError):
        raw = b""
    try:
        packet = json.loads(raw) if len(raw)<=MAX_BODY else {}
    except (UnicodeError, ValueError):
        packet = {}
    packet = packet if isinstance(packet,dict) else {}
    result = {"id":label, "endpoint":endpoint, "params":params, "http":status, "reason":reason(status,packet),
              "at_utc":stamp, "seconds":round(monotonic()-started,3), "received_bytes":len(raw)}
    if status == 200 and packet:
        result["results_count"] = len(packet.get("results", [])) if isinstance(packet.get("results"),list) else None
        result["pagination"] = bool(packet.get("next_url"))
        packet.pop("next_url", None)
        # Keep successful data only. Drop auth-related fields recursively and suppress literal key echoes.
        def sanitized(value):
            if isinstance(value,dict):
                return {k:sanitized(v) for k,v in value.items()
                        if token not in k and k.lower().replace("_","") not in {"apikey","authorization","token"}}
            if isinstance(value,list):
                return [sanitized(item) for item in value]
            return value.replace(token,"[redacted]") if isinstance(value,str) else value
        dst = ROOT / "responses" / (label+".json.gz")
        saved = json.dumps(sanitized(packet),separators=(",",":")).encode()
        dst.write_bytes(gzip.compress(saved,mtime=0))
        result["sha256"] = sha256(saved).hexdigest()
        result["file"] = str(dst.relative_to(ROOT))
    return result


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--plan", action="store_true")
    option = p.parse_args()
    calls = plan()
    if option.plan:
        print(len(calls), "registered HTTPS requests, max five per minute")
        return
    key = credential()
    ROOT.mkdir(parents=True,exist_ok=True,mode=0o700)
    (ROOT/"responses").mkdir(exist_ok=True,mode=0o700)
    opener = build_opener(NoRedirect())
    with (ROOT/"probe.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        logfile = ROOT/"requests.jsonl"
        saved = [json.loads(line) for line in logfile.read_text().splitlines()] if logfile.exists() else []
        if len(saved)>=MAX_CALLS or any(x["reason"] in {"rate_limited","authentication_failed","access_restricted"} for x in saved):
            print("Existing attempt history is sealed.")
            return
        if saved:
            sleep(SPACING_SECONDS)
        with logfile.open("a",buffering=1) as log:
            for label,(path,params) in calls.items():
                if any(x["id"]==label for x in saved):
                    continue
                now = monotonic()
                receipt = probe(label,path,params,key,opener)
                saved.append(receipt)
                log.write(json.dumps(receipt)+"\n")
                print(label,receipt["http"],receipt["reason"],receipt.get("results_count"),flush=True)
                if len(saved)>=MAX_CALLS or receipt["reason"] in {"rate_limited","authentication_failed","access_restricted"}:
                    break
                if label=="auth_active_AAPL" and receipt["reason"]!="success":
                    break
                sleep(max(0,SPACING_SECONDS-(monotonic()-now)))
        save_json(ROOT/"run.json", {"requests":len(saved),"maximum_requests":MAX_CALLS,
                  "minimum_seconds_between_request_starts":SPACING_SECONDS,
                  "actual_bytes":sum(x["received_bytes"] for x in saved),
                  "statuses": {str(s):sum(x["http"]==s for x in saved) for s in sorted({x["http"] for x in saved})},
                  "cash_cost_usd":0})


if __name__=="__main__":
    main()
