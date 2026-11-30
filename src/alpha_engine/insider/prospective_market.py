"""Small, observed Alpaca SIP snapshots for the prospective Form 4 workflow."""
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from hashlib import sha256
from html.parser import HTMLParser
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode, urlsplit
from urllib.request import Request
import gzip
import json
import math
import re

import exchange_calendars

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.alpaca import ADJUSTMENT, URL, AlpacaHTTP, parse_bar
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import Store, stable_hash
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.insider.ledger import database, query, transaction
from alpha_engine.insider.rules import NY

ACTIONS = "https://data.alpaca.markets/v1/corporate-actions"
AUCTIONS = "https://data.alpaca.markets/v2/stocks/auctions"
LISTING_CODES = {"XNAS":"Q","XNYS":"N","ARCX":"P"}
BENCHMARK_ID = "seed-iwm"
ENROLLED_LIMIT = 16
APPLE_COVER = "https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm"


def approval_path(settings):
    return settings.data_dir/"event_intelligence/phase4c_issue_approvals.json"


class CoverPage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.fields = {}
        self.field = None

    def handle_starttag(self, tag, attributes):
        attrs = {k:v for k,v in attributes}
        name = attrs.get("name","").lower()
        if tag=="ix:nonnumeric" and name in {"dei:entitycentralindexkey","dei:security12btitle",
                                             "dei:tradingsymbol","dei:securityexchangename"}:
            self.field = (name,attrs.get("contextref"))
            self.fields.setdefault(self.field,[])

    def handle_data(self, data):
        if self.field:
            self.fields[self.field].append(data)

    def handle_endtag(self, tag):
        if tag=="ix:nonnumeric":
            self.field = None


def apple_identity(body):
    parser = CoverPage()
    parser.feed(body.decode("utf-8",errors="replace"))
    values = {k:" ".join("".join(v).split()) for k,v in parser.fields.items()}
    ciks = {int(value) for (name,_),value in values.items() if name=="dei:entitycentralindexkey"}
    # Section 12(b) also lists debt. Only explicitly identified debt titles may
    # coexist with the single enrolled listed equity class.
    title = [(ctx,value) for (name,ctx),value in values.items()
             if name=="dei:security12btitle" and not re.fullmatch(r"[\d.]+% Notes due \d{4}",value)]
    if ciks!={320193} or len(title)!=1:
        raise ValueError("Issuer or ownership-class evidence is ambiguous")
    context, name = title[0]
    symbol = values.get(("dei:tradingsymbol",context))
    exchange = values.get(("dei:securityexchangename",context),"")
    if not (symbol=="AAPL" and exchange.upper() in {"NASDAQ","THE NASDAQ STOCK MARKET LLC"}
            and name.lower()=="common stock, $0.00001 par value per share"
):
        raise ValueError("Could not establish exact enrolled share class from SEC cover")
    return {"issuer_cik":320193,"symbol":symbol,"security_title":name,"exchange":"XNAS"}


def enroll_apple(settings):
    from alpha_engine.insider.operations import publish
    from alpha_engine.insider.shadow import retain

    path = approval_path(settings)
    existing = json.loads(path.read_bytes()) if path.is_file() else []
    if any(row["ticker"]=="AAPL" for row in enrollments(settings,datetime.now(UTC))):
        return {"status":"already_enrolled","ticker":"AAPL","network_requests":0,"cost_usd":0}
    root = settings.data_dir/"raw/phase4c_identity"
    root.mkdir(parents=True,exist_ok=True)
    budget = RequestBudget(settings.sec_requests_per_second,1)
    client = HttpClient("sec_identity",sec_contact(".env"),HttpSettings(timeout=15,attempts=1),
                        budget,DiskCache(root,0,budget),max_bytes=3*1024**2)
    try:
        body,origin = client.get(APPLE_COVER)
        receipt = retain(root,body,origin.payload_sha256)
        cover = apple_identity(body)
    except (ProviderError, ValueError) as error:
        return {"status":getattr(error,"code","cover_evidence_unresolved"),"network":asdict(budget.counters)}
    if any(row["payload_sha256"]==origin.payload_sha256 for row in existing):
        return {"status":"new_identity_evidence_required","network":asdict(budget.counters)}
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        matches = store.db.execute("""
          SELECT security_id FROM securities_master WHERE ticker=? AND cik=? AND exchange=? AND
          NOT benchmark AND security_type='common_stock' AND listing_status IN ('active','listed_observed') AND observed_at<?
        """,[cover["symbol"],cover["issuer_cik"],cover["exchange"],origin.retrieved_at]).fetchall()
    if len(matches)!=1:
        return {"status":"local_issue_reference_unresolved","network":asdict(budget.counters)}
    approved_at = datetime.now(UTC)
    enrollment = {"security_id":matches[0][0],"issuer_cik":cover["issuer_cik"],"ticker":cover["symbol"],
                  "exchange":cover["exchange"],"security_title":cover["security_title"],
                  "title_aliases":[cover["security_title"],"Common Stock"],"source_url":APPLE_COVER,
                  "payload_sha256":origin.payload_sha256,"observed_at":origin.retrieved_at.isoformat(),
                  "known_at":approved_at.isoformat(),"valid_from":approved_at.astimezone(NY).date().isoformat(),
                  "valid_to_exclusive":(approved_at.astimezone(NY).date()+timedelta(days=30)).isoformat()}
    publish(path,json.dumps([*existing,enrollment],indent=2)+"\n")
    return {"status":"enrolled","enrollment":enrollment,"source_file":str(receipt),
            "network":asdict(budget.counters),"cost_usd":0}


def enrollments(settings, at):
    path = approval_path(settings)
    if not path.is_file():
        return []
    rows = json.loads(path.read_bytes())
    active = []
    day = at.astimezone(NY).date().isoformat()
    for row in rows:
        observed = datetime.fromisoformat(row["observed_at"])
        known = datetime.fromisoformat(row["known_at"])
        if (not observed.tzinfo or not known.tzinfo or not observed<=known<at
                or not row["valid_from"]<=day<row["valid_to_exclusive"]):
            continue
        source = urlsplit(row["source_url"])
        if (source.scheme,source.netloc)!=("https","www.sec.gov") or not re.fullmatch(r"[0-9a-f]{64}",row["payload_sha256"]):
            raise ValueError("Invalid security-evidence receipt")
        saved = settings.data_dir/"raw/phase4c_identity"/(row["payload_sha256"]+".gz")
        with gzip.open(saved,"rb") as payload:
            source_bytes = payload.read(3*1024**2+1)
        if len(source_bytes)>3*1024**2 or sha256(source_bytes).hexdigest()!=row["payload_sha256"]:
            raise ValueError("The retained SEC issue evidence does not match its receipt")
        active.append(row)
    if (len(active)>ENROLLED_LIMIT or len({r["ticker"] for r in active})!=len(active)
            or len({r["security_id"] for r in active})!=len(active)):
        raise ValueError("Duplicate or excessive operational issue enrollments")
    return active


class MarketHTTP(AlpacaHTTP):
    def _request(self,url):
        parts = urlsplit(url)
        if parts.scheme!="https" or parts.netloc!="data.alpaca.markets" or not parts.query or parts.fragment:
            raise ProviderError("invalid_alpaca_url","Expected the authorized historical data host")
        if parts.path not in {urlsplit(v).path for v in (URL, AUCTIONS, ACTIONS)}:
            raise ProviderError("invalid_alpaca_url","Unexpected data path")
        return Request(url,headers={**self._headers,"User-Agent":self.user_agent,"Accept-Encoding":"identity"})


def previous_session(now):
    calendar = exchange_calendars.get_calendar("XNYS")
    session = calendar.date_to_session(now.astimezone(NY).date().isoformat(),direction="next")
    return calendar.previous_session(session).date()


def opening_evidence(series, day, exchange):
    calendar = exchange_calendars.get_calendar("XNYS")
    opened = calendar.session_open(day.isoformat()).to_pydatetime()
    hits = []
    for bar in series:
        if bar.get("d")!=day.isoformat():
            continue
        for auction in bar.get("o") or []:
            if auction.get("c")!="O" or exchange is None or not auction.get("s",0)>0:
                continue
            at = datetime.fromisoformat(auction["t"])
            price = auction["p"]
            if (at.tzinfo and opened<=at<=opened+timedelta(minutes=15) and auction["x"]==exchange
                    and type(price) in (int,float) and math.isfinite(price) and price>0):
                hits.append({"timestamp":auction["t"],"price":price,"exchange":exchange,
                             "condition":"O","size":auction["s"]})
    return min(hits,key=lambda r:r["timestamp"]) if len({r["price"] for r in hits})==1 else None


def market_update(settings,path,*,now=None,client=None,smoke=False):
    from alpha_engine.insider.shadow import retain

    started = perf_counter()
    at = now or datetime.now(UTC)
    day = previous_session(at)
    legs = {r["ticker"]:r for r in enrollments(settings,at)}
    legs["IWM"] = {"security_id":BENCHMARK_ID,"exchange":"ARCX"}
    if smoke:
        legs.setdefault("SPY",{"security_id":"seed-spy","exchange":"ARCX"})
    # Continue collecting observed legs for already enrolled follow-ups, even when identity refresh becomes due.
    with database(path,settings.storage) as db:
        pending = query(db,"""
          SELECT DISTINCT ticker,security_id,decision_evidence->>'exchange' AS exchange
          FROM shadow_followups f WHERE review_session>=? AND NOT EXISTS (
            SELECT 1 FROM shadow_followup_observations o WHERE o.run_id=f.run_id
            AND o.accession=f.accession AND o.horizon=f.horizon AND o.status IN ('observed_legs','censored'))
        """,[day])
    for row in pending:
        if row["ticker"] not in legs:
            legs[row["ticker"]] = row
        elif legs[row["ticker"]]["security_id"]!=row["security_id"]:
            raise ValueError("Pending observation ticker conflicts with enrolled issue")
    if len(legs)>ENROLLED_LIMIT+2 or any(not re.fullmatch(r"[A-Z0-9.\-]{1,20}",s) for s in legs):
        raise ValueError("Invalid or excessive market watch list")
    root = settings.data_dir/"raw/phase4c_market"
    root.mkdir(parents=True,exist_ok=True)
    budget = client.budget if client else RequestBudget(2,3)
    try:
        client = client or MarketHTTP("alpaca","alpha-engine/0.1 (private research)",
                                      HttpSettings(timeout=10,attempts=1),budget,
                                      DiskCache(root,0,budget),max_bytes=3*1024**2)
    except ProviderError as error:
        return {"requested_session":day,"status":error.code,"network":asdict(budget.counters)}
    common = {"symbols":",".join(sorted(legs))}
    endpoints = (("bars",URL,"bars",{**common,"feed":"sip","timeframe":"1Day","adjustment":"raw",
                                    "start":str(day),"end":str(day),"asof":str(day),"limit":10000}),
                 ("auctions",AUCTIONS,"auctions",{**common,"start":str(day),"end":str(day),"limit":1000}),
                 ("actions",ACTIONS,"corporate_actions",{**common,"start":str(day-timedelta(days=10)),
                                 "end":str(at.astimezone(NY).date()),"data_quality":"all","limit":1000}))
    reports = []
    for kind,endpoint,field,parameters in endpoints:
        if budget.halted:
            reports.append({"kind":kind,"status":"provider_stop"})
            continue
        try:
            raw,source = client.get(endpoint+"?"+urlencode(parameters))
            saved = retain(root,raw,source.payload_sha256)
            page = json.loads(raw)
            payload = page[field]
            if not isinstance(payload,dict) or page.get("next_page_token"):
                raise ValueError("Bounded request returned incomplete data")
            if kind!="actions" and not payload.keys()<=legs.keys():
                raise ValueError("Unexpected ticker in market response")
            if any(not isinstance(series,list) or any(not isinstance(x,dict) for x in series)
                   for series in payload.values()):
                raise ValueError("Unexpected market row shape")
            parsed = {}
            if kind=="bars":
                for ticker,series in payload.items():
                    if len(series)>1:
                        raise ValueError("Multiple daily bars")
                    if series:
                        parsed[ticker] = parse_bar(series[0],day,day+timedelta(days=1))
                details = {"symbols_with_valid_bars":sorted(parsed),"volume_basis":ADJUSTMENT}
            elif kind=="auctions":
                details = {ticker:opening_evidence(series,day,LISTING_CODES.get(legs[ticker]["exchange"]))
                           for ticker,series in payload.items()}
            else:
                details = payload
            receipt = stable_hash([kind,str(day),source.source_url,source.payload_sha256,source.retrieved_at])
            with database(path,settings.storage) as db, transaction(db):
                db.execute("INSERT INTO shadow_market_receipts VALUES (?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                           [receipt,kind,day,sorted(legs),source.source_url,source.payload_sha256,source.retrieved_at,
                            str(saved),json.dumps(details)])
                if parsed:
                    now_ingested = datetime.now(UTC)
                    db.executemany("INSERT INTO shadow_market_bars VALUES (?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                                   [(legs[ticker]["security_id"],ticker,day,receipt,bar.open,bar.close,bar.volume,now_ingested)
                                    for ticker,bar in parsed.items()])
            reports.append({"kind":kind,"status":"observed","retrieved_at":source.retrieved_at,"receipt_id":receipt,
                            "payload_sha256":source.payload_sha256,"file":str(saved),
                            "record_count":sum(map(len,payload.values())),
                            "symbols_with_evidence":sorted(k for k,v in (details.items() if kind=="auctions" else parsed.items())
                                                           if v) if kind!="actions" else None})
        except (ProviderError,ValueError,KeyError,TypeError) as error:
            reports.append({"kind":kind,"status":getattr(error,"code","market_payload_unresolved")})
    return {"requested_session":day,"status":"updated" if reports and all(r["status"]=="observed" for r in reports)
            else "partial_or_unavailable","tickers":sorted(legs),"receipts":reports,
            "network":asdict(budget.counters),"runtime_seconds":round(perf_counter()-started,3),
            "peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}


def market_gates(settings,db,at,policy):
    """Return a frozen issue map using only observations that precede the current clock."""
    calendar = exchange_calendars.get_calendar("XNYS")
    session = calendar.date_to_session(at.astimezone(NY).date().isoformat(),direction="next")
    index = calendar.sessions.searchsorted(session)
    days = [d.date() for d in calendar.sessions[index-policy["trailing_dollar_volume_sessions"]:index]]
    result = {}
    from statistics import median

    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        for issue in enrollments(settings,at):
            key = (issue["issuer_cik"],issue["ticker"])
            sid = issue["security_id"]
            matches = store.db.execute("""
              SELECT count(*) FROM securities_master WHERE security_id=? AND cik=? AND ticker=? AND exchange=?
              AND security_type='common_stock' AND listing_status IN ('active','listed_observed') AND observed_at<?
            """,[sid,*key,issue["exchange"],at]).fetchone()[0]
            if matches!=1:
                continue
            older = store.db.execute("""
                SELECT session,close,volume,payload_sha256
                FROM daily_prices WHERE security_id=? AND provider='alpaca' AND currency='USD'
                AND adjustment=? AND session IN (SELECT unnest(?::DATE[])) AND payload_sha256 IS NOT NULL
                AND greatest(retrieved_at,ingested_at)<?
            """,[sid,ADJUSTMENT,days[:-1],at]).fetchall()
            current = db.execute("""
                SELECT b.session,b.close,b.volume,r.payload_sha256 FROM shadow_market_bars b
                JOIN shadow_market_receipts r USING(receipt_id)
                WHERE b.security_id=? AND b.ticker=? AND b.session IN (SELECT unnest(?::DATE[]))
                  AND greatest(b.ingested_at,r.retrieved_at)<?
                QUALIFY row_number() OVER(PARTITION BY b.session ORDER BY r.retrieved_at DESC,r.receipt_id)=1
            """,[sid,issue["ticker"],days,at]).fetchall()
            by_day = {r[0]:r[1:] for r in (*older,*current)}
            valid = {d:r for d,r in by_day.items() if r[0] and math.isfinite(r[0]) and r[0]>0
                     and r[1] and math.isfinite(r[1]) and r[1]>0}
            prev = by_day.get(days[-1])
            liquidity = median(r[0]*r[1] for r in valid.values()) if valid else None
            evidence = {"security_id":sid,"ticker":issue["ticker"],"exchange":issue["exchange"],
                        "identity_receipt":issue["source_url"],"identity_payload_sha256":issue["payload_sha256"],
                        "identity_observed_at":issue["observed_at"],"identity_approval_known_at":issue["known_at"],
                        "prior_market_session":str(days[-1]),"prior_close":prev[0] if prev else None,
                        "known_valid_sessions":len(valid),"vendor_median_dollar_volume":liquidity,
                        "volume_basis":ADJUSTMENT,"price_input_sha256":stable_hash(sorted(by_day.items()))}
            reasons = []
            if not prev or not prev[0] or not math.isfinite(prev[0]) or prev[0]<=0:
                reasons.append("stale_or_missing_prior_session_bar_at_cutoff")
            elif prev[0]<policy["prior_close_floor_usd"]:
                reasons.append("prior_close_below_floor")
            if len(valid)!=len(days):
                reasons.append("incomplete_60_session_market_window_at_cutoff")
            elif liquidity<policy["median_daily_dollar_volume_floor_usd"]:
                reasons.append("vendor_median_dollar_volume_below_floor")
            receipts = query(db,"""
                SELECT kind,receipt_id,details FROM shadow_market_receipts
                WHERE kind IN ('auctions','actions') AND session=? AND retrieved_at<? AND list_contains(symbols,?)
                QUALIFY row_number() OVER(PARTITION BY kind ORDER BY retrieved_at DESC,receipt_id)=1
            """,[days[-1],at,issue["ticker"]])
            action_page = next((r for r in receipts if r["kind"]=="actions"),None)
            auctions = next((r for r in receipts if r["kind"]=="auctions"),None)
            opening = json.loads(auctions["details"]).get(issue["ticker"]) if auctions else None
            if not opening:
                reasons.append("prior_regular_session_primary_trade_unverified")
            if not action_page:
                reasons.append("corporate_action_feed_unavailable")
            else:
                actions = [a for group in json.loads(action_page["details"]).values() for a in group
                           if issue["ticker"] in (a.get("symbol"),a.get("old_symbol"),a.get("new_symbol"))]
                action_dates = ("ex_date","effective_date","date")
                # Recent effective dates and incomplete action terms stay pending.
                if any(not any(a.get(field) for field in action_dates) or
                       any(str(days[-1])<=str(a[field])<=str(session.date()) for field in action_dates if a.get(field))
                       for a in actions):
                    reasons.append("recent_corporate_action_requires_review")
            evidence.update({"market_gate_passed":not reasons,"reasons":reasons,"entry_eligibility_basis":
                             "prior_regular_session_primary_opening_auction_observed" if opening else "unverified",
                             "prior_trade_evidence":opening,"market_receipt_ids":[r["receipt_id"] for r in receipts]})
            for title in issue["title_aliases"]:
                result[(*key,title.strip().lower())] = evidence
    return result
