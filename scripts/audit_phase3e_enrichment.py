"""Register a development-only provider panel and run bounded capability probes."""

from argparse import ArgumentParser
from csv import DictReader
from dataclasses import asdict
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from time import perf_counter
from urllib.parse import urlencode
import json
import os
import re
import shlex

from alpha_engine.config import HttpSettings, load_settings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features.pead_evidence import digest, write_json
from alpha_engine.features.regimes import HOLDOUT_START

PANEL_SPEC = Path("config/phase3e_validation_v1.json")
WATCH = {"IBM", "KD", "T", "WBD", "LB", "BBWI", "FB", "META", "AAPL", "TSLA", "GE", "GRPN",
         "MSFT", "TWTR", "WORK", "CRM", "JCP", "JCPNQ", "HTZ", "HTZGQ", "VSCO"}
EMPTY = {"", "none", "null", "n/a", "nan", "0000-00-00"}
DATES = ("reportedDate", "fiscalDateEnding", "date", "ex_dividend_date", "effective_date", "periodEndDate")
EPS_REFERENCES = {
    ("IBM","2022-09-30"):("-3.54","1.81"),
    ("SYK","2019-12-31"):("1.90",None),
    ("KAI","2019-12-28"):("0.76",None),
    ("SBSI","2022-06-30"):("0.79",None),
    ("CFBK","2022-06-30"):("0.72",None),
}


def read_spec():
    policy = json.loads(PANEL_SPEC.read_bytes())
    if date.fromisoformat(policy["holdout_start"]) != HOLDOUT_START:
        raise ValueError("Phase 3E must use the locked holdout")
    return policy


def freeze_panel(settings, root):
    policy = read_spec()
    data = settings.data_dir
    params = policy["sampling"]
    ids = json.loads((data/"reports/phase1d_alpaca_cohort.json").read_bytes())
    started = perf_counter()
    with Store(data, settings.batch_size, resources=settings.storage, read_only=True) as store:
        rows = store.query("""
            WITH ranked AS (
              SELECT p.security_id,p.session,year(p.session) AS calendar_year,p.volume=0 AS zero_volume,
                     row_number() OVER (PARTITION BY p.security_id,year(p.session),p.volume=0
                         ORDER BY sha256(?||p.security_id||p.session::VARCHAR),p.session) AS per_security
              FROM daily_prices p WHERE p.provider='alpaca' AND p.session>=DATE '2020-01-01' AND p.session<?
                AND p.volume>=0 AND isfinite(p.volume)
                AND p.security_id IN (SELECT unnest(?::VARCHAR[]))
            ), capped AS (
              SELECT *, row_number() OVER (PARTITION BY calendar_year,zero_volume ORDER BY
                  sha256(?||security_id||session::VARCHAR),security_id) AS stratum_order
              FROM ranked WHERE per_security=1
            )
            SELECT c.security_id,c.session,c.calendar_year,c.zero_volume,s.ticker AS current_ticker,c.stratum_order
            FROM capped c JOIN securities_master s ON s.security_id=c.security_id
            WHERE c.stratum_order<=? ORDER BY c.calendar_year,c.zero_volume,c.stratum_order
        """,[params["salt"],HOLDOUT_START,ids,params["salt"],params["issuers_per_year_and_volume_stratum"]])
    watch = WATCH | {row["current_ticker"] for row in rows}
    panel = {"scope":policy["version"],"spec_sha256":digest(PANEL_SPEC),"development_rows":rows,
             "registered_source_files":{f:digest(PANEL_SPEC.parent/f) for group in policy["reference_cases"].values() for f in group},
             "symbols_for_snapshot_membership_checks":sorted(watch),
             "database_bytes":store.path.stat().st_size,"database_mtime_ns":store.path.stat().st_mtime_ns,
             "calendar_boundary":HOLDOUT_START,"selection_has_no_outcome_columns":True,
             "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes()}
    root.mkdir(parents=True)
    write_json(root/"panel.json",panel)
    return panel


def panel_for_probe(root):
    panel = json.loads((root/"panel.json").read_bytes())
    if panel["spec_sha256"] != digest(PANEL_SPEC) or any(
            digest(PANEL_SPEC.parent/name)!=sha for name,sha in panel["registered_source_files"].items()):
        raise ValueError("Registered Phase 3E validation sources changed")
    if any(date.fromisoformat(item["session"]) >= HOLDOUT_START for item in panel["development_rows"]):
        raise ValueError("Unexpected holdout sample")
    return panel


def alpha_key(dotenv=Path(".env")):
    if value := os.environ.get("ALPHA_VANTAGE_API_KEY"):
        if re.fullmatch(r"[a-zA-Z0-9]+",value):
            return value
        raise ValueError("ALPHA_VANTAGE_API_KEY is invalid")
    if dotenv.is_file():
        for line in dotenv.read_text().splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and key.strip()=="ALPHA_VANTAGE_API_KEY":
                tokens = shlex.split(value,comments=True)
                if len(tokens)==1 and re.fullmatch(r"[a-zA-Z0-9]+",tokens[0]):
                    return tokens[0]
    raise ValueError("ALPHA_VANTAGE_API_KEY is missing or invalid")


def clean(value):
    return str(value if value is not None else "").strip().lower() not in EMPTY


def number(value):
    try:
        parsed = Decimal(str(value))
        return parsed if parsed.is_finite() else None
    except InvalidOperation:
        return None


def vendor_date(value):
    if not clean(value):
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def date_span(values):
    dates = sorted(day for value in values if (day := vendor_date(value)) is not None and day<HOLDOUT_START)
    return {"first":dates[0],"last":dates[-1]} if dates else None


def preholdout(row):
    dates = [vendor_date(row[k]) for k in DATES if k in row and clean(row[k])]
    return bool(dates) and all(day is not None and day<HOLDOUT_START for day in dates)


def provider_notice(data):
    if not isinstance(data,dict):
        return None
    notice = next((str(v).lower() for k,v in data.items() if k.lower() in {"information","note","error message","error"}),None)
    if not notice:
        return None
    if "demo" in notice:
        return "demo_scope_restriction"
    if "rate limit" in notice or "25 requests" in notice or "frequency" in notice:
        return "throttled"
    if "premium" in notice or "subscription" in notice:
        return "paid_entitlement_required"
    if "api key" in notice or "api token" in notice:
        return "key_or_entitlement_required"
    return "provider_information_or_error"


def listing_summary(text, symbols, asof, state):
    if text.strip() in {"{}", "[]", ""}:
        return {"status":"empty_response_no_listing_csv"}
    reader = DictReader(text.splitlines())
    columns = reader.fieldnames or []
    if not {"symbol","exchange","ipoDate","delistingDate","status"} <= set(columns):
        return {"status":"unrecognized_csv_schema"}
    asof = date.fromisoformat(asof)
    records = list(reader)
    watch = sorted(symbols)
    rows = {}
    for row in records:
        entered, exited = vendor_date(row.get("ipoDate")), vendor_date(row.get("delistingDate"))
        if row["symbol"] in watch:
            rows.setdefault(row["symbol"],[]).append({
                "ipo_date":entered if entered and entered<HOLDOUT_START else None,
                "delisting_date":exited if exited and exited<HOLDOUT_START else None,
                "exchange":row["exchange"],"status":row["status"]})
    return {"status":"observed","record_count":len(records),"schema":columns,"watch_memberships":rows,
            "ipo_after_requested_snapshot":sum(bool((start:=vendor_date(r.get("ipoDate"))) and start>asof) for r in records),
            "delisting_after_requested_snapshot":sum(bool((end:=vendor_date(r.get("delistingDate"))) and end>asof) for r in records),
            "state_requested":state}


def earnings_summary(data, target_period):
    observations = data.get("quarterlyEarnings")
    if not isinstance(observations,list):
        return {"status":"unrecognized_earnings_schema"}
    rows = [r for r in observations if preholdout(r)]
    fields = sorted({k for r in rows for k in r})
    target = next((r for r in rows if r.get("fiscalDateEnding")==target_period),None)
    comparison = None
    if target:
        eps = number(target.get("reportedEPS"))
        comparison = {"period":target_period,"release_date":target.get("reportedDate"),
                      "reported_time_class":target.get("reportTime"),
                      "estimate_present":number(target.get("estimatedEPS")) is not None}
        if refs := EPS_REFERENCES.get((data.get("symbol"),target_period)):
            gaap,nongaap = refs
            comparison["eps_matches_issuer_gaap_total"] = eps==Decimal(gaap)
            if nongaap:
                comparison["eps_matches_issuer_nongaap_continuing"] = eps==Decimal(nongaap)
    return {"status":"observed","preholdout_quarters":len(rows),"row_fields":fields,"target_check":comparison,
            "reported_date_span":date_span(r.get("reportedDate") for r in rows),
            "preholdout_with_estimate_count":sum(number(r.get("estimatedEPS")) is not None for r in rows),
            "original_estimate_as_of_field_visible":any(re.search(r"asof|timestamp|snapshot|vintage",k,re.I) for k in fields)}


def estimates_summary(data):
    rows = data.get("estimates")
    if not isinstance(rows,list):
        return {"status":"unrecognized_estimates_schema"}
    fields = sorted({k for row in rows for k in row})
    periods = [vendor_date(row.get("date")) for row in rows]
    return {"status":"observed","row_fields":fields,"preholdout_period_count":sum(p is not None and p<HOLDOUT_START for p in periods),
            "preholdout_target_period_span":date_span(row.get("date") for row in rows),
            "preholdout_horizons":sorted({str(row.get("horizon")) for row,p in zip(rows,periods) if p and p<HOLDOUT_START}),
            "contains_dated_snapshot_field":any(re.search(r"asof|timestamp|snapshot|vintage|revisiondate",k,re.I) for k in fields),
            "relative_revision_columns":[k for k in fields if re.search(r"days_?ago|revision",k,re.I)]}


def action_summary(data, label):
    rows = [r for r in data["data"] if preholdout(r)]
    reference = {"splits_aapl":("2020-08-31","split_factor","4"),
                 "splits_ge":("2021-08-02","split_factor","0.125"),
                 "dividends_msft":("2021-11-17","amount","0.62")}.get(label)
    result = {"status":"observed","preholdout_rows":len(rows),
              "row_fields":sorted({k for r in rows for k in r}),
              "historical_span":date_span(r.get("effective_date") or r.get("ex_dividend_date") for r in rows)}
    if reference:
        day,key,value = reference
        matches = [r for r in rows if (r.get("effective_date") or r.get("ex_dividend_date"))==day]
        result["registered_case"] = {"date":day,"matched_rows":len(matches),
                                     "terms_match":len(matches)==1 and number(matches[0].get(key))==Decimal(value)}
    return result


def eod_checks(rows, label, expected):
    dates = [vendor_date(row.get("date")) for row in rows]
    if any(day is None or day>=HOLDOUT_START for day in dates):
        raise ValueError("Vendor daily or action demo returned an out-of-bound date")
    record = next((row for row in rows if row["date"]==expected),{})
    info = {"status":"observed","rows":len(rows),"row_fields":sorted(set().union(*(r for r in rows)))}
    if "split" in label:
        ratio = record.get("split","").split("/")
        expected_ratio = 4 if "aapl" in label else 3
        info["issuer_ratio_matches"] = len(ratio)==2 and number(ratio[0])==expected_ratio and number(ratio[1])==1
    elif "dividend" in label:
        value = number(record.get("unadjustedValue"))
        if value is None:
            value = number(record.get("value"))
        info["matches_declared_cash_dividend"] = value==Decimal("0.62")
    else:
        info["all_days_positive_volume"] = bool(rows) and all((number(row.get("volume")) or 0)>0 for row in rows)
        info["open_close_schema_present"] = all(key in info["row_fields"] for key in ("open","adjusted_close","close"))
    return info


def demo_requests(use_key):
    for datestr,state in (("2014-07-10","delisted"),("2022-10-26","active"),("2022-11-07","active"),("2022-11-07","delisted")):
        yield f"listing_{datestr}_{state}",dict(function="LISTING_STATUS",date=datestr,state=state),None
    for function in ("EARNINGS","EARNINGS_ESTIMATES","DIVIDENDS","SPLITS"):
        yield function.lower()+"_ibm",dict(function=function,symbol="IBM"),"2022-09-30"
    if use_key:
        for symbol,period in (("SYK","2019-12-31"),("KAI","2019-12-28"),("SBSI","2022-06-30"),("CFBK","2022-06-30")):
            yield f"earnings_{symbol.lower()}",dict(function="EARNINGS",symbol=symbol),period
        for function,symbol in (("SPLITS","AAPL"),("SPLITS","GE"),("DIVIDENDS","MSFT")):
            yield function.lower()+"_"+symbol.lower(),dict(function=function,symbol=symbol),None


def run_probes(root, use_key):
    started = perf_counter()
    spec = read_spec()["probe_requests"]
    panel = panel_for_probe(root)
    destination = root/("authenticated_probe.json" if use_key else "public_demos.json")
    if destination.exists():
        raise ValueError("Choose a fresh report root for a repeat run")
    auth = alpha_key() if use_key else "demo"
    records, counters = {}, {}
    av, eod = "alpha_vantage", "eodhd"
    sources = [(av,spec["alpha_vantage_max"])]
    if not use_key:
        sources.append((eod,spec["eodhd_max"]))
    for name, limit in sources:
        budget = RequestBudget(1,limit)
        client = HttpClient(name,"alpha-engine local research feasibility",HttpSettings(attempts=1,timeout=12),
                            budget,DiskCache(root,0,budget),max_bytes=spec["bytes_per_response"])
        if name==av:
            work = list(demo_requests(use_key))
        else:
            work = [
                ("aapl_split",{"path":"splits/AAPL.US","from":"2020-08-27","to":"2020-09-03"},"2020-08-31"),
                ("tsla_split",{"path":"splits/TSLA.US","from":"2022-08-19","to":"2022-08-30"},"2022-08-25"),
                ("msft_dividend",{"path":"div/MSFT.US","from":"2021-11-10","to":"2021-11-25"},"2021-11-17"),
                ("aapl_daily",{"path":"eod/AAPL.US","from":"2020-08-27","to":"2020-09-03"},"2020-08-31"),
            ]
        for label, spec_params, target in work:
            params = dict(spec_params)
            if name==av:
                endpoint = "https://www.alphavantage.co/query"
                secret_parameter, secret_value = "apikey",auth
            else:
                endpoint = "https://eodhd.com/api/"+params.pop("path")
                params.update(fmt="json")
                secret_parameter, secret_value = "api_token","demo"
            provenance = {"provider":name,"endpoint":endpoint,"public_parameters":params}
            if budget.halted:
                records[label] = {**provenance,"status":"skipped_after_stop"}
                continue
            try:
                raw, source = client.get(endpoint+"?"+urlencode(params | {secret_parameter:secret_value}))
                provenance.update(retrieved_at=source.retrieved_at,response_sha256=source.payload_sha256,response_bytes=len(raw))
                decoded = raw.decode("utf-8-sig")
                result = json.loads(decoded) if decoded.lstrip().startswith(("{","[")) else None
                notice = provider_notice(result)
                if notice:
                    summary = {"status":notice}
                    if notice=="throttled":
                        budget.halted = ProviderError("throttled","Provider request limit",stop=True)
                elif params.get("function")=="LISTING_STATUS":
                    summary = listing_summary(decoded,set(panel["symbols_for_snapshot_membership_checks"]),params["date"],params["state"])
                elif params.get("function")=="EARNINGS" and isinstance(result,dict):
                    summary = earnings_summary(result,target)
                elif params.get("function")=="EARNINGS_ESTIMATES" and isinstance(result,dict):
                    summary = estimates_summary(result)
                elif isinstance(result,list):
                    summary = eod_checks(result,label,target)
                elif isinstance(result,dict) and isinstance(result.get("data"),list):
                    summary = action_summary(result,label)
                else:
                    summary = {"status":"unrecognized_payload"}
            except ProviderError as exc:
                summary = {"status":"request_error","code":exc.code}
            records[label] = {**provenance,**summary}
        counters[name] = asdict(budget.counters)
    report = {"panel_sha256":digest(root/"panel.json"),"alpha_access":"user_key" if use_key else "public_demo",
              "results":records,"counters":counters,"raw_payloads_retained":False,"numeric_outcome_columns_read":[],
              "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes(),"financial_cost_usd":0}
    write_json(destination,report)
    return report


def local_inventory(settings, root):
    panel = panel_for_probe(root)
    started = perf_counter()
    with Store(settings.data_dir, settings.batch_size, resources=settings.storage, read_only=True) as store:
        stat = store.path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(panel["database_bytes"],panel["database_mtime_ns"]):
            raise ValueError("Database changed since the panel was registered")
        counts = store.query("""
            SELECT form,count(*) AS filings,count(DISTINCT cik) AS issuers,
                   count_if(acceptance_at IS NOT NULL) AS with_acceptance
            FROM filings WHERE provider='sec' AND filed_date>=DATE '2020-01-01' AND filed_date<?
              AND form IN ('4','4/A','8-K','25','25-NSE','15-12B','15-12G')
            GROUP BY form ORDER BY form
        """,[HOLDOUT_START])
        item = store.query("""
            SELECT count(*) AS filings,count(DISTINCT cik) AS issuers
            FROM filings WHERE provider='sec' AND filed_date>=DATE '2020-01-01' AND filed_date<?
              AND form='8-K' AND regexp_matches(items,'(^|[^0-9])2[.]02([^0-9]|$)')
        """,[HOLDOUT_START])[0]
        guidance = store.query("""
            SELECT cik,accession,acceptance_at,document_url,payload_sha256 FROM filings
            WHERE provider='sec' AND accession IN ('0000950170-22-018545','0000950170-22-012036')
              AND acceptance_at<?
            ORDER BY acceptance_at
        """,[HOLDOUT_START])
        action_count = store.db.execute("SELECT count(*) FROM corporate_actions WHERE session<?",[HOLDOUT_START]).fetchone()[0]
        panel_path_rows = {(r["security_id"],r["session"],r["zero_volume"]) for r in panel["development_rows"]}
        checked = {tuple(r) for r in store.db.execute("""
            SELECT security_id,session::VARCHAR,volume=0 FROM daily_prices
            WHERE provider='alpaca' AND session<? AND security_id IN (SELECT unnest(?::VARCHAR[]))
              AND session IN (SELECT unnest(?::DATE[]))
        """,[HOLDOUT_START,[r["security_id"] for r in panel["development_rows"]],
             [r["session"] for r in panel["development_rows"]]]).fetchall()}
        if not panel_path_rows<=checked:
            raise ValueError("A registered volume-presence observation changed")
    report = {"volume_panel_rows_verified":len(panel_path_rows),"stock_price_values_projected":False,
              "available_sec_form_metadata":counts,"item_2_02_development":item,"guidance_filing_metadata":guidance,
              "preholdout_authoritative_actions":action_count,"database_unchanged":True,
              "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes()}
    write_json(root/"local_inventory.json",report)
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("freeze","demos","alpha-free-key","local-inventory"))
    parser.add_argument("--root",type=Path)
    args = parser.parse_args()
    settings = load_settings(Path("config/settings.yaml"))
    root = args.root or settings.data_dir/"reports/phase3e_enrichment_v1"
    if args.stage=="freeze":
        report = freeze_panel(settings,root)
    elif args.stage=="local-inventory":
        report = local_inventory(settings,root)
    else:
        report = run_probes(root,args.stage=="alpha-free-key")
    print(json.dumps(report,default=str,indent=2))


if __name__=="__main__":
    main()
