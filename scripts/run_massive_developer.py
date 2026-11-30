"""Acquire authorized Massive daily history in bounded, restartable stages."""
from argparse import ArgumentParser
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from urllib.parse import quote, urlencode
from urllib.request import Request, build_opener
from urllib.error import HTTPError, URLError
import fcntl
import gzip
import hmac
import json
import re
import shlex
import shutil
import xml.etree.ElementTree as ET

from alpha_engine.data.providers.transport import NoRedirect
from alpha_engine.features.conditional_paths import save_json
from probe_massive import credential

REPORT = Path("data/reports/massive_developer")
RAW = Path("data/raw/massive_developer")
PROCESSED = Path("data/processed/massive_developer")
PREFIX = "us_stocks_sip/day_aggs_v1/"
BUCKET = "flatfiles"
S3 = "files.massive.com"
REST = "api.massive.com"
LIMIT = 6_000_000_000
FREE_RESERVE = 20 * 1024**3
MAX_BYTES = 8 * 1024**2
MARKET_DAY = re.compile(r"(\d{4})/(\d{2})/(\d{4}-\d{2}-\d{2})\.csv\.gz\Z")
CSV_HEADER = "ticker,volume,open,close,high,low,window_start,transactions"


def local_setting(name):
    for line in Path(".env").read_text().splitlines():
        k, separator, value = line.strip().removeprefix("export ").partition("=")
        if separator and k.strip()==name:
            words = shlex.split(value,comments=True)
            if len(words)==1 and words[0] and re.fullmatch(r"[A-Za-z0-9+/._=~-]+",words[0]):
                return words[0]
            break
    raise ValueError(f"Missing or invalid local setting {name}")


def digest_sign(key,value):
    return hmac.digest(key,value.encode(),"sha256")


def query_string(params):
    return urlencode(sorted(params.items()),quote_via=quote,safe="-_.~")


def s3_request(method,key,params,access,secret,now):
    path = "/"+BUCKET+("/"+quote(key,safe="/-_.~") if key else "")
    query = query_string(params)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    body_hash = sha256(b"").hexdigest()
    headers = {"host":S3,"x-amz-content-sha256":body_hash,"x-amz-date":stamp}
    signed = ";".join(headers)
    canonical = "\n".join((method,path,query,"".join(f"{k}:{v}\n" for k,v in headers.items()),signed,body_hash))
    day = stamp[:8]
    scope = f"{day}/us-east-1/s3/aws4_request"
    key_sig = ("AWS4"+secret).encode()
    for value in (day,"us-east-1","s3","aws4_request"):
        key_sig = digest_sign(key_sig,value)
    signature = digest_sign(key_sig,"\n".join(("AWS4-HMAC-SHA256",stamp,scope,sha256(canonical.encode()).hexdigest()))).hex()
    headers["Authorization"] = f"AWS4-HMAC-SHA256 Credential={access}/{scope}, SignedHeaders={signed}, Signature={signature}"
    return Request("https://"+S3+path+("?" + query if query else ""),headers=headers,method=method)


class Client:
    def __init__(self):
        self.api = credential()
        self.access = local_setting("MASSIVE_S3_ACCESS_KEY_ID")
        self.secret = local_setting("MASSIVE_S3_SECRET_ACCESS_KEY")
        self.secrets = (self.api,self.access,self.secret)
        self.count = {"rest":0,"s3":0}
        self.bytes = {"rest":0,"s3":0}
        self.mutex = Lock()
        self.halted = False
        self.rest_cap = None
        self.rest_interval = .275
        self.next_at = 0.

    def call(self, service, request, *, allowed=frozenset()):
        with self.mutex:
            if self.halted:
                raise RuntimeError("Provider requested a stop")
            if service=="rest":
                if self.rest_cap is not None and self.count["rest"]>=self.rest_cap:
                    raise RuntimeError("Registered REST request budget reached")
                sleep(max(0,self.next_at-monotonic()))
                self.next_at = monotonic()+self.rest_interval
            self.count[service] += 1
        observed = datetime.now(UTC).isoformat()
        status, headers = 0,{}
        try:
            try:
                response = build_opener(NoRedirect()).open(request,timeout=28)
            except HTTPError as error:
                response = error
            with response:
                status = response.code
                headers = response.headers
                payload = response.read(MAX_BYTES+1)
        except (URLError, OSError):
            raise RuntimeError(f"{service} connection or read failed") from None
        with self.mutex:
            self.bytes[service] += len(payload)
            if status in {401,403,429} and status not in allowed:
                self.halted=True
        if status!=200 and status not in allowed:
            raise RuntimeError(f"{service} returned HTTP {status}")
        if len(payload)>MAX_BYTES:
            raise RuntimeError(f"{service} body exceeded the registered byte limit")
        return status,headers,payload,observed

    def entry(self,key="",params=None, *, allowed=frozenset(), method="GET"):
        return self.call("s3",s3_request(method,key,params or {},self.access,self.secret,datetime.now(UTC)),
                         allowed=allowed)

    def rest(self,path,params=None, *, allowed=frozenset()):
        if not path.startswith("/") or "?" in path or any("apikey"==k.lower() for k in (params or {})):
            raise ValueError("Unexpected REST address")
        query = query_string(params or {})
        request = Request(f"https://{REST}{path}"+("?" + query if query else ""),
                          headers={"Authorization":"Bearer "+self.api,"Accept":"application/json"})
        status,head,body,when = self.call("rest",request,allowed=allowed)
        value = json.loads(body)
        return status,sanitize(value,self.secrets),when


def sanitize(value,secrets):
    if isinstance(value,dict):
        return {k:sanitize(v,secrets) for k,v in value.items()
                if all(s not in k for s in secrets) and k.lower().replace("_","") not in {"apikey","authorization","secret"}}
    if isinstance(value,list):
        return [sanitize(v,secrets) for v in value]
    if isinstance(value,str):
        for s in secrets:
            value = value.replace(s,"[redacted]")
    return value


def object_key(day):
    return f"{PREFIX}{day[:4]}/{day[5:7]}/{day}.csv.gz"


def check_space(extra=0):
    items = sum(p.stat().st_size for root in (RAW,PROCESSED,REPORT) if root.is_dir()
                for p in root.rglob("*") if p.is_file())
    free = shutil.disk_usage(".").free
    if items+extra>LIMIT or free-extra<FREE_RESERVE:
        raise RuntimeError("Massive storage forecast exceeds 6 GB or reduces free disk below 20 GiB")
    return items,free


def list_objects(client,first,last):
    request = {"list-type":"2","prefix":PREFIX,"start-after":object_key(first),"max-keys":"1000"}
    accumulated = []
    while True:
        status, _, body, when=client.entry(params=request)
        xml = ET.fromstring(body)
        for item in xml.findall("{*}Contents"):
            k = item.findtext("{*}Key","")
            m = MARKET_DAY.fullmatch(k.removeprefix(PREFIX)) if k.startswith(PREFIX) else None
            if m and first<m[3]<=last:
                accumulated.append({"day":m[3],"key":k,"bytes":int(item.findtext("{*}Size","0")),
                                    "etag":item.findtext("{*}ETag"),"last_modified":item.findtext("{*}LastModified")})
        cursor = xml.findtext("{*}NextContinuationToken")
        if not cursor:
            break
        request.pop("start-after",None)
        request["continuation-token"] = cursor
    if len({x["day"] for x in accumulated})!=len(accumulated):
        raise ValueError("Duplicate sessions in the S3 listing")
    return sorted(accumulated,key=lambda row:row["day"])


def fetch_object(client,day, *, accepted=None, raw_root=RAW):
    path=raw_root/"daily"/day[:4]/day[5:7]/f"{day}.csv.gz"
    receipt=path.with_suffix(".json")
    if path.exists() and receipt.exists():
        saved=json.loads(receipt.read_text())
        if sha256(path.read_bytes()).hexdigest()!=saved["sha256"]:
            raise ValueError("Daily gzip differs from its receipt")
        return saved
    status,head,body,when = client.entry(object_key(day),allowed=accepted or frozenset())
    if status!=200:
        return {"day":day,"status":status,"received_at":when}
    if body[:2]!=b"\x1f\x8b":
        raise ValueError("Daily object is not gzip")
    size = head.get("Content-Length")
    if size and len(body)!=int(size):
        raise ValueError("Daily object did not match Content-Length")
    if any(key.encode() in body for key in client.secrets):
        raise ValueError("Credential unexpectedly present in compressed response")
    with gzip.GzipFile(fileobj=BytesIO(body)) as f:
        header = f.readline().decode("ascii").rstrip()
        if header!=CSV_HEADER:
            raise ValueError("Unexpected daily aggregate CSV header")
        rows=sum(1 for _ in f)
    saved={"day":day,"key":object_key(day),"status":status,"received_at":when,"bytes":len(body),"rows":rows,
            "sha256":sha256(body).hexdigest(),"etag":head.get("ETag"),"last_modified":head.get("Last-Modified"),
            "version_id":head.get("x-amz-version-id"),"consistent_csv_header":header}
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    tmp=path.with_suffix(".partial")
    tmp.write_bytes(body)
    tmp.replace(path)
    save_json(receipt,saved)
    return saved


def preflight(client):
    previous=REPORT/"preflight.json"
    if previous.exists():
        return json.loads(previous.read_text())
    clock=monotonic()
    bytes_now,free=check_space()
    ref={}
    for nickname,path,params in (
        ("earliest_developer_control","/v2/aggs/ticker/AAPL/range/1/day/2016-12-01/2016-12-02",{"adjusted":"false"}),
        ("historical_reference","/v3/reference/tickers",{"date":"2022-10-27","ticker":"TWTR","active":"true","market":"stocks"}),
        ("inactive_reference","/v3/reference/tickers",{"ticker":"TWTR","active":"false","market":"stocks"}),
        ("historical_cusip","/v3/reference/tickers",{"date":"2020-09-30","cusip":"02079K305","active":"true","market":"stocks"}),
        ("historical_split","/stocks/v1/splits",{"ticker":"GRPN","execution_date":"2020-06-11"}),
        ("historical_dividend","/stocks/v1/dividends",{"ticker":"IBM","ex_dividend_date":"2021-11-09"}),
    ):
        status,packet,at=client.rest(path,params,allowed={403})
        ref[nickname]={"path":path,"params":params,"status":status,"retrieved_at":at,"packet":packet}
    save_json(REPORT/"preflight_rest.json",ref)
    indexed = list_objects(client,"2016-11-20","2026-11-27")
    save_json(REPORT/"s3_listing.json",indexed)
    prior={403,404}
    probes=[]
    for day in ("2016-11-25","2016-11-28","2016-11-29","2016-12-01","2026-11-25","2026-11-27"):
        probes.append(fetch_object(client,day,accepted=prior))
    result={"rest_status":{k:v["status"] for k,v in ref.items()},"objects_in_window":len(indexed),
            "listed_first":indexed[0] if indexed else None,"listed_last":indexed[-1] if indexed else None,
            "listed_compressed_bytes":sum(x["bytes"] for x in indexed),"s3_control_objects":probes,
            "externally_observed_requests":client.count,"provider_bytes":client.bytes,"free_disk_before_bytes":free,
            "existing_phase_bytes":bytes_now,"runtime_seconds":round(monotonic()-clock,3)}
    save_json(previous,result)
    return result


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("preflight","acceptance","diagnostics","requalify","disagreements","zero-census",
                                  "independent-controls","bulk","references","identity-events","coverage"))
    stage=p.parse_args().stage
    REPORT.mkdir(parents=True,exist_ok=True,mode=0o700)
    group = ("reference" if stage in {"references","disagreements","identity-events"} else stage
             if stage in {"zero-census","independent-controls"} else "phase")
    with (REPORT/(group+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if stage=="preflight":
            result=preflight(Client())
        elif stage=="diagnostics":
            from massive_gate_diagnostics import diagnostics
            result=diagnostics(Client())
        elif stage=="acceptance":
            from massive_acceptance import acceptance
            result=acceptance(Client())
        elif stage in {"requalify","disagreements"}:
            from massive_requalification import run, diagnose
            result=(run if stage=="requalify" else diagnose)(Client())
        elif stage=="zero-census":
            from massive_requalification import zero_census
            result=zero_census(Client())
        elif stage=="independent-controls":
            from massive_requalification import independent_controls
            result=independent_controls(Client())
        elif stage=="references":
            from massive_reference import run
            result=run(Client())
        elif stage=="identity-events":
            from massive_reference import observed_ticker_transitions
            result=observed_ticker_transitions()
        elif stage=="coverage":
            from massive_coverage import run
            result=run()
        else:
            from massive_archive import bulk
            result=bulk(Client())
    print(json.dumps(result,default=str,indent=2))


if __name__=="__main__":
    main()
