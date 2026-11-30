"""Outcome-blind interval evidence for a bounded conditional price study."""
from collections import Counter,defaultdict
from dataclasses import asdict
from datetime import date,datetime,time
from hashlib import sha256
from itertools import batched
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode,urlsplit
from urllib.request import Request
import gzip
import json
import re

import pyarrow.parquet as pq

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache,HttpClient,ProviderError,RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features import inflection
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.features.pead_evidence import digest
from alpha_engine.insider.operations import publish
from alpha_engine.insider.prospective_market import ACTIONS,MarketHTTP
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import retain

POLICY = Path("config/phase4f_inflection_price_v1.json")
LOCK = date(2023,1,1)
PREFIX_BYTES = 384*1024
VENUES = {"NYSE":"XNYS","NEW YORK STOCK EXCHANGE":"XNYS","NEW YORK STOCK EXCHANGE LLC":"XNYS",
          "THE NEW YORK STOCK EXCHANGE":"XNYS","NASDAQ":"XNAS","THE NASDAQ STOCK MARKET LLC":"XNAS",
          "THE NASDAQ STOCK MARKET":"XNAS","NASDAQ GLOBAL SELECT MARKET":"XNAS",
          "THE NASDAQ GLOBAL SELECT MARKET":"XNAS","NASDAQ GLOBAL MARKET":"XNAS",
          "NYSE AMERICAN":"XASE","NYSE AMERICAN LLC":"XASE"}


def save_json(path,value):
    publish(path,json.dumps(value,indent=2,default=str)+"\n")


def load_policy():
    policy=json.loads(POLICY.read_bytes())
    if (policy["original_phase4e_policy_sha256"]!=digest(inflection.CONFIG)
            or policy["holdout_exclusive"]!=str(LOCK)):
        raise ValueError("Conditional analysis protocol no longer agrees with registration")
    return policy


def panel(settings):
    frame=pq.read_table(settings.data_dir/"reports/phase4e/inflection_predictors.parquet").to_pylist()
    if any(not r["decision"]<r["entry"]<r["exit"]<r["maturity"]<LOCK for r in frame):
        raise ValueError("Predictor input contains a held-out or invalid path")
    return frame


def identity_ledger(settings):
    root=settings.data_dir/"reports/phase3f_ledger_v1"
    source=root/"ledger.json"
    if digest(source)!=json.loads((root/"readiness.json").read_bytes())["ledger_sha256"]:
        raise ValueError("Frozen historical identity ledger changed")
    r=json.loads(source.read_bytes())
    instruments={x["instrument_id"]:x for x in r["instruments"]}
    by_cik=defaultdict(list)
    for event in r["events"]:
        inst=instruments.get(event["instrument_id"])
        if inst and inst["issuer_cik"] is not None:
            by_cik[inst["issuer_cik"]].append(event)
    halts={day for e in r["events"] if e["basis"]=="documented_intraday_halt"
           for day in [e["market_session"],*e["related_sessions"]] if day and e["instrument_id"] is None}
    return by_cik,halts


def make_sample(settings,output):
    output.mkdir(parents=True,exist_ok=True)
    p=load_policy()
    rows=panel(settings)
    covers=json.loads((settings.data_dir/"reports/phase4e/text_validation.json").read_bytes())["dated_cover_claims"]
    documented={x["issuer_cik"] for x in covers}
    actions,_=identity_ledger(settings)
    by_cik=defaultdict(list)
    for r in rows:
        by_cik[r["cik"]].append(r)
    ids=json.loads((settings.data_dir/"reports/phase1d_alpaca_cohort.json").read_bytes())
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as st:
        refs=st.query("""SELECT cik,ticker,exchange,security_id FROM securities_master
                         WHERE cik IS NOT NULL AND NOT benchmark AND security_type='common_stock'
                           AND security_id IN (SELECT unnest(?::VARCHAR[]))
                         QUALIFY count(*) OVER(PARTITION BY cik)=1""",[ids])
        by_reference={x["cik"]:x for x in refs}
        strata=defaultdict(list)
        for cik,xs in by_cik.items():
            good=[r for r in xs if r["prior_market_proxy_passes"]]
            if not good:
                continue
            years=sorted({r["decision"].year for r in good})
            key=(years[0],len(good)>=8,cik in documented,cik in actions,len(good)==len(xs))
            strata[key].append(cik)
        def order(key):
            return sha256(f'{p["version"]}:{key}'.encode()).hexdigest()
        for values in strata.values():
            values.sort(key=order)
        picked=[]
        grouping=sorted(strata,key=order)
        while len(picked)<p["sample_issuers"] and any(strata.values()):
            for key in grouping:
                if strata[key] and len(picked)<p["sample_issuers"]:
                    picked.append((strata[key].pop(0),key))
        filings=defaultdict(list)
        for f in st.query("""SELECT cik,accession,form,filed_date,document_url FROM filings WHERE provider='sec'
                             AND cik IN (SELECT unnest(?::BIGINT[])) AND form IN ('10-K','10-Q')
                             AND filed_date BETWEEN DATE '2018-12-01' AND DATE '2023-04-30'
                             ORDER BY filed_date,accession""",[[x[0] for x in picked]]):
            filings[f["cik"]].append(f)
    selection=[]
    for cik,stratum in picked:
        good=[r for r in by_cik[cik] if r["prior_market_proxy_passes"]]
        first=min(r["lookback"] for r in good)
        last=max(r["exit"] for r in good)
        fs=filings[cik]
        earlier=[r for r in fs if r["filed_date"]<=first]
        later=[r for r in fs if r["filed_date"]>=last]
        left=earlier[-1] if earlier else (fs[0] if fs else None)
        right=later[0] if later else (fs[-1] if fs else None)
        selection.append({**by_reference[cik],"stratum":stratum,"proxy_months":len(good),
                          "earliest_predictor_session":first,"last_mature_exit":last,
                          "earlier":left,"later":right})
    result={"version":p["version"],"policy_sha256":digest(POLICY),
            "predictor_sha256":digest(settings.data_dir/"reports/phase4e/inflection_predictors.parquet"),
            "strata":"first eligible year, depth at least eight months, existing dated cover, known action, complete prior-data support",
            "sample":selection,"returns_read":False}
    pth=output/"sample.json"
    if pth.is_file() and json.loads(pth.read_bytes())!=json.loads(json.dumps(result,default=str)):
        raise ValueError("Frozen sample cannot be changed")
    save_json(pth,result)
    return result


class CoverClient(HttpClient):
    def _download(self,url):
        self.budget.before_request()
        try:
            with self.opener.open(Request(url,headers={"User-Agent":self.user_agent,"Accept-Encoding":"identity",
                                                       "Range":f"bytes=0-{PREFIX_BYTES-1}"}),
                                  timeout=self.settings.timeout) as response:
                if response.status==206 and not response.headers.get("Content-Range","").startswith("bytes 0-"):
                    raise ProviderError("invalid_partial_response","SEC range does not start at byte zero")
                raw=response.read(PREFIX_BYTES)
                self.budget.record("download_bytes",len(raw))
                return raw
        except HTTPError as error:
            self.budget.record("failed_requests")
            with error:
                self.budget.check_status(error.code,error.headers.get("Retry-After"))
            raise ProviderError("http_error","SEC original unavailable") from None
        except (URLError,TimeoutError,ConnectionError,OSError):
            self.budget.record("failed_requests")
            raise ProviderError("connection","SEC original request did not complete") from None


def cover(raw,ref,issuer):
    from alpha_engine.insider.prospective_market import CoverPage

    parsed=CoverPage()
    parsed.feed(raw.decode("utf-8",errors="replace"))
    pairs={k:" ".join("".join(v).split()) for k,v in parsed.fields.items()}
    ciks={int(v) for (name,_),v in pairs.items() if name=="dei:entitycentralindexkey" and v.isdecimal()}
    if ciks!={issuer["cik"]}:
        return None
    found=set()
    for (name,ctx),title in pairs.items():
        if name!="dei:security12btitle" or not re.search(r"\bcommon (stock|shares?)\b",title,re.I):
            continue
        ticker=pairs.get(("dei:tradingsymbol",ctx))
        venue=VENUES.get(pairs.get(("dei:securityexchangename",ctx),"").upper())
        if ticker==issuer["ticker"] and venue==issuer["exchange"]:
            # Ignore par-value formatting but preserve an explicit class qualifier.
            class_tag=re.search(r"\b(class|series)\s+([a-z0-9]+)\b",title,re.I)
            found.add((ticker,venue,class_tag[0].lower() if class_tag else "unqualified_common"))
    if len(found)!=1:
        return None
    ticker,venue,cls=next(iter(found))
    return {"ticker":ticker,"venue":venue,"share_class":cls,"indexed_filing_date":ref["filed_date"]}


def capture_covers(settings,output):
    if (output/"formation_freeze.json").is_file():
        raise ValueError("The registered comparison already has frozen source evidence")
    started=perf_counter()
    plan=json.loads((output/"sample.json").read_bytes())
    raw=settings.data_dir/"raw/phase4f_evidence"
    raw.mkdir(parents=True,exist_ok=True)
    prev=output/"cover_receipts.json"
    prior=json.loads(prev.read_bytes()) if prev.is_file() else {}
    data=prior.get("receipts",{})
    budget=RequestBudget(settings.sec_requests_per_second,120)
    client=CoverClient("sec_cover_prefix",sec_contact(".env"),HttpSettings(timeout=12,attempts=1),
                       budget,DiskCache(raw,0,budget),max_bytes=PREFIX_BYTES)
    prior_text=json.loads((settings.data_dir/"reports/phase4e/text_sources.json").read_bytes())["sources"]
    for i in plan["sample"]:
        for side in ("earlier","later"):
            ref=i[side]
            if not ref or budget.halted:
                continue
            a=ref["accession"]
            if a in data:
                continue
            url=urlsplit(ref["document_url"])
            if (url.scheme,url.netloc)!=("https","www.sec.gov") or not re.fullmatch(
                    fr"/Archives/edgar/data/{i['cik']}/{a.replace('-','')}/[a-zA-Z0-9_.-]+\.html?",url.path):
                raise ValueError("Unexpected SEC source for dated identity")
            try:
                old=prior_text.get(a)
                if old and old["status"]=="observed":
                    from alpha_engine.insider.text_pilot import read_body
                    body=read_body(settings.data_dir/"raw/phase4d_text",old)[:PREFIX_BYTES]
                    sha=sha256(body).hexdigest()
                    first_seen=old["retrieved_at"]
                    basis="prefix_of_retained_original"
                else:
                    body,source=client.get(ref["document_url"])
                    sha=source.payload_sha256
                    first_seen=source.retrieved_at
                    basis="bounded_original_prefix"
                file=retain(raw,body,sha)
                data[a]={**ref,"issuer_cik":i["cik"],"sha256":sha,"file":file.name,"bytes":len(body),
                         "basis":basis,"observed_at":first_seen,"claim":cover(body,ref,i),"status":"observed"}
            except ProviderError as error:
                data[a]={**ref,"status":error.code}
            save_json(prev,{"receipts":data,"network":asdict(budget.counters),
                            "runtime_seconds":round(perf_counter()-started,3),"peak_rss_bytes":peak_rss_bytes()})
    return json.loads(prev.read_bytes())


def capture_actions(settings,output):
    if (output/"formation_freeze.json").is_file():
        raise ValueError("The registered comparison already has frozen source evidence")
    started=perf_counter()
    raw=settings.data_dir/"raw/phase4f_evidence"
    raw.mkdir(parents=True,exist_ok=True)
    plan=json.loads((output/"sample.json").read_bytes())
    budget=RequestBudget(.5,16)
    client=MarketHTTP("alpaca","alpha-engine/0.1 (private research)",HttpSettings(timeout=20,attempts=1),
                      budget,DiskCache(raw,0,budget),max_bytes=4*1024**2)
    symbols=sorted({"IWM",*(i["ticker"] for i in plan["sample"])})
    groups=[]
    for group in batched(symbols,12):
        if budget.halted:
            break
        params={"symbols":",".join(group),"start":"2019-07-01","end":"2023-04-30","limit":1000,"data_quality":"all"}
        reports=[]
        try:
            for _ in range(3):
                body,src=client.get(ACTIONS+"?"+urlencode(params))
                page=json.loads(body)
                parsed=page.get("corporate_actions")
                if not isinstance(parsed,dict) or any(not isinstance(v,list) for v in parsed.values()):
                    raise ValueError("Unexpected provider action envelope")
                reports.append({"sha256":src.payload_sha256,"retrieved_at":src.retrieved_at,"url":src.source_url,
                                "file":retain(raw,body,src.payload_sha256).name})
                token=page.get("next_page_token")
                if not token:
                    break
                params["page_token"]=token
            status="complete_response" if not token else "incomplete_pagination"
        except ProviderError as e:
            status=e.code
        groups.append({"symbols":group,"status":status,"receipts":reports})
    result={"groups":groups,"network":asdict(budget.counters),"runtime_seconds":round(perf_counter()-started,3),
            "peak_rss_bytes":peak_rss_bytes(),"cost_usd":0,"numeric_market_outcomes_accessed":False}
    save_json(output/"action_receipts.json",result)
    return result


def read_checked(raw,receipt):
    name=receipt["file"]
    if not re.fullmatch(r"[0-9a-f]{64}\.gz",name):
        raise ValueError("Unexpected archival evidence filename")
    with gzip.open(raw/name,"rb") as file:
        body=file.read(4*1024**2+1)
    if len(body)>4*1024**2 or sha256(body).hexdigest()!=receipt["sha256"]:
        raise ValueError("Provider evidence hash mismatch")
    return body


def action_evidence(settings,output):
    raw=settings.data_dir/"raw/phase4f_evidence"
    receipts=json.loads((output/"action_receipts.json").read_bytes())
    good=set()
    records=defaultdict(list)
    for group in receipts["groups"]:
        if group["status"]!="complete_response":
            continue
        good.update(group["symbols"])
        for receipt in group["receipts"]:
            page=json.loads(read_checked(raw,receipt))["corporate_actions"]
            for kind,entries in page.items():
                for entry in entries:
                    if not isinstance(entry,dict):
                        raise ValueError("Unrecognized action evidence")
                    syms={value for key,value in entry.items() if isinstance(value,str)
                          and (key=="symbol" or key.endswith("_symbol"))}
                    for symbol in syms&set(group["symbols"]):
                        records[symbol].append((kind,entry))
    return good,records


def interval_for(issuer,receipts,raw):
    early,late=(receipts.get(issuer[x]["accession"],{}) if issuer[x] else {} for x in ("earlier","later"))
    if not all(x.get("status")=="observed" for x in (early,late)):
        return None,"missing_either_original_cover"
    left,right=(cover(read_checked(raw,x),x,issuer) for x in (early,late))
    if not left or not right:
        return None,"cover_issuer_symbol_class_or_venue_unresolved"
    if any(left[k]!=right[k] for k in ("ticker","share_class","venue")):
        return None,"incompatible_share_class_or_exchange"
    a,b=(date.fromisoformat(x["indexed_filing_date"]) for x in (left,right))
    if a>=b:
        return None,"no_distinct_identity_bookends"
    return (a,b),None


def action_date(entry):
    for k in ("ex_date","effective_date","execution_date","date"):
        if day:=entry.get(k):
            return date.fromisoformat(day)
    return None


def compatible_actions(symbol,events,low,high):
    found=[]
    observed_cash=0
    for kind,entry in events[symbol]:
        d=action_date(entry)
        if kind=="cash_dividends" and entry.get("special") is False:
            observed_cash+=bool(d and low<d<=high)
            continue
        if kind=="cash_dividends" and entry.get("sub_type")=="regular" and entry.get("special") is None:
            observed_cash+=bool(d and low<d<=high)
            continue
        if d is None or low<d<=high:
            found.append({"kind":kind,"effective_date":str(d) if d else None,
                          "action_id":entry.get("id"),"process_date":entry.get("process_date")})
    return found,observed_cash


def documented_actions(by_cik,cik,low,high):
    found=[]
    for e in by_cik[cik]:
        if e["basis"] in {"cash_per_old_share","documented_intraday_halt"}:
            continue
        d=date.fromisoformat(e["market_session"]) if e["market_session"] else None
        if d is None or low<d<=high:
            found.append({"kind":e["basis"],"effective_date":str(d) if d else None,"action_id":e["event_id"]})
    return found


def marks_present(store,rows):
    import pyarrow as pa
    from alpha_engine.features.source import RAW_BASIS

    demands=pa.Table.from_pylist([{"security_id":x["security_id"],"decision":x["decision"],
                     "entry_day":x["entry"],"exit_day":x["exit"]} for x in rows])
    store.db.register("phase4f_demands",demands)
    result=store.query("""
      SELECT d.security_id,d.decision,q.side,
             count_if(p.close>0 AND isfinite(p.close) AND p.volume>0 AND isfinite(p.volume)
                      AND p.payload_sha256 IS NOT NULL)=2 AS present
      FROM phase4f_demands d CROSS JOIN LATERAL (VALUES ('entry',entry_day),('exit',exit_day)) q(side,session)
      LEFT JOIN daily_prices p ON p.session=q.session AND p.session < DATE '2023-01-01'
       AND p.security_id IN (d.security_id,'seed-iwm') AND p.provider='alpaca' AND p.adjustment=? AND p.currency='USD'
      GROUP BY 1,2,3
    """,[RAW_BASIS])
    return {(r["security_id"],r["decision"],r["side"]):bool(r["present"]) for r in result}


def certify(settings,output):
    started=perf_counter()
    load_policy()
    plan=json.loads((output/"sample.json").read_bytes())
    if (plan["policy_sha256"]!=digest(POLICY) or
            digest(settings.data_dir/"reports/phase4e/inflection_predictors.parquet")!=plan["predictor_sha256"]):
        raise ValueError("Outcome-blind sample no longer agrees with its source")
    if (output/"formation_freeze.json").is_file():
        kept=output/"path_audit.json"
        freeze=json.loads((output/"formation_freeze.json").read_bytes())
        if freeze["path_audit_sha256"]!=digest(kept):
            raise ValueError("Frozen evidence audit may not be rewritten")
        return json.loads(kept.read_bytes())
    raw=settings.data_dir/"raw/phase4f_evidence"
    receipts=json.loads((output/"cover_receipts.json").read_bytes())["receipts"]
    provider,events=action_evidence(settings,output)
    official,halts=identity_ledger(settings)
    refs={x["cik"]:x for x in plan["sample"]}
    intervals={i:interval_for(irow,receipts,raw) for i,irow in refs.items()}
    rows=panel(settings)
    selected=[{**x,"security_id":refs[x["cik"]]["security_id"],"ticker":refs[x["cik"]]["ticker"]}
              for x in rows if x["prior_market_proxy_passes"] and x["cik"] in refs]
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        presence=marks_present(store,selected)
    out=[]
    tallies=Counter()
    risks=Counter()
    for r in selected:
        issuer=r["cik"]
        symbol=r["ticker"]
        bounds,reason=intervals[issuer]
        entry,exit_=r["entry"],r["exit"]
        timing=(datetime.combine(r["decision"],time(8,30),NY)>r["available_at"] and r["maturity"]<LOCK)
        if not timing:
            reason="availability_or_holdout"
        if not reason and not (bounds[0]<=r["lookback"] and bounds[1]>=exit_):
            reason="outside_dated_identity_bookends"
        if not reason and (symbol not in provider or "IWM" not in provider):
            reason="incomplete_action_source"
        prior=[]
        after=[]
        if symbol in provider and "IWM" in provider:
            for k in (symbol,"IWM"):
                a,_=compatible_actions(k,events,r["lookback"],r["anchor"])
                b,cash=compatible_actions(k,events,r["anchor"],exit_)
                risks["ordinary_cash_distribution_count_across_paths"]+=cash
                prior+=a
                after+=b
            prior+=documented_actions(official,issuer,r["lookback"],r["anchor"])
            after+=documented_actions(official,issuer,r["anchor"],exit_)
        if not reason and prior:
            reason="incompatible_or_undated_prior_action"
        formation=reason is None
        missing=[]
        if formation:
            if not presence[(r["security_id"],r["decision"],"entry")]:
                missing.append("entry_price_or_trade_presence_unavailable")
            if not presence[(r["security_id"],r["decision"],"exit")]:
                missing.append("exit_price_or_trade_presence_unavailable")
            if str(entry) in halts or str(exit_) in halts:
                missing.append("documented_endpoint_halt")
            if after:
                missing.append("incompatible_or_undated_holding_action")
        risks.update(missing)
        tallies[reason or (missing[0] if missing else "compatible_conditional_price_path")]+=1
        out.append({"cik":issuer,"security_id":r["security_id"],"ticker":symbol,"decision":r["decision"],
                    "formation_supported":formation,"formation_exclusion":reason,"outcome_exclusions":missing,
                    "action_evidence":after,"entry_proxy_present":presence[(r["security_id"],r["decision"],"entry")],
                    "exit_proxy_present":presence[(r["security_id"],r["decision"],"exit")]})
    result={"version":load_policy()["version"],"policy_sha256":digest(POLICY),"sample_sha256":digest(output/"sample.json"),
            "cover_receipts_sha256":digest(output/"cover_receipts.json"),
            "action_receipts_sha256":digest(output/"action_receipts.json"),
            "global_prior_proxy_issuer_months":sum(r["prior_market_proxy_passes"] for r in rows),
            "phase4e_dated_eligible_issuer_months":sum(r["dated_identity_path_supported"] for r in rows),
            "sample_issuers":len(refs),"sample_issuer_months":len(selected),
            "matched_issue_intervals":sum(bool(a) for a,_ in intervals.values()),
            "issuer_level_cover_exclusions":dict(Counter(b for _,b in intervals.values() if b)),
            "complete_action_responses_symbols":len(provider),"exclusion_waterfall_first_reason":dict(tallies),
            "overlapping_outcome_and_cash_flags":dict(risks),"rows":out,
            "numeric_future_prices_accessed":False,"runtime_seconds":round(perf_counter()-started,4),
            "peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
    save_json(output/"path_audit.json",result)
    return result
