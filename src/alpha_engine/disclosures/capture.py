"""Bounded SEC discovery and original-source retention."""
from collections import Counter
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.parse import urljoin, urlsplit
import re
import shutil

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import FilingHTML, sec_contact
from alpha_engine.insider.rules import NY
from alpha_engine.insider.shadow import ARCHIVE_ROOT, document_reference, previous_sec_date, retain

FORMS={"8-K","8-K/A"}
ITEM=re.compile(r"(?<![\d.])1\.01(?!\d)")
ACCESSION=re.compile(r"\d{10}-\d{2}-\d{6}")
ARCHIVE_LIMIT=140_000_000
BODY_LIMIT=4*1024**2
MIN_FREE=20*2**30


def open_space(root):
    root.mkdir(mode=0o700,parents=True,exist_ok=True)
    if shutil.disk_usage(root).free<MIN_FREE+ARCHIVE_LIMIT:
        raise RuntimeError("Insufficient disk headroom for bounded SEC capture")


def official_index(day):
    return f"{ARCHIVE_ROOT}edgar/daily-index/{day.year}/QTR{(day.month-1)//3+1}/master.{day:%Y%m%d}.idx"


def index_rows(raw,expected,forms=FORMS):
    text=raw if isinstance(raw,str) else raw.decode("latin-1")
    header=re.search(r"(?mi)^CIK\|Company Name\|Form Type\|Date Filed\|File\s?Name\s*$",text)
    if not header:
        raise ValueError("Expected an official SEC daily master index")
    output={}
    for line in text[header.end():].splitlines():
        parts=line.split("|")
        if len(parts)!=5 or (forms is not None and parts[2] not in forms):
            continue
        cik,name,form,filed,path=parts
        if not cik.isdecimal() or date.fromisoformat(filed)!=expected:
            continue
        accession,url=document_reference(ARCHIVE_ROOT+path)
        output[(int(cik),accession)]={"cik":int(cik),"name":name,"form":form,"filed":filed,
                                     "accession":accession,"submission_url":url}
    return list(output.values())


def cover_url(submission):
    return submission.removesuffix(".txt")+"-index.htm"


def select_rows(discovered,known,limit):
    """Balance by date, include known Item 1.01 cases and reserve independent controls."""
    by_day={}
    for row in discovered:
        by_day.setdefault(row["filed"],[]).append(row)
    if not by_day:
        return []
    dates=sorted(by_day,reverse=True)
    rows=[]
    for j,day in enumerate(dates):
        quota=limit//len(dates)+(j<limit%len(dates))
        key=lambda r:sha256(("phase14-index-audit/"+r["accession"]+"/"+str(r["cik"])).encode()).digest()
        ordered=sorted(by_day[day],key=key)
        positives=[r for r in ordered if ITEM.search(known.get((r["cik"],r["accession"]),"") or "")]
        baseline=[r for r in ordered if r not in positives]
        a=positives[:max(0,quota*3//4)]
        chosen=a+baseline[:max(0,quota-len(a))]
        chosen+=positives[len(a):len(a)+max(0,quota-len(chosen))]
        rows.extend({**r,"sample_stratum":"locally_tagged_item_1_01" if r in positives else "index_control_or_unknown"}
                    for r in chosen)
    return rows


def supplemental_links(url,document,*,primary_forms=FORMS,preferred_exhibit="EX-10"):
    """Limit fallback files to original safe paths within the asserted accession."""
    table=FilingHTML(document.decode("utf-8",errors="replace"))
    base=urlsplit(url).path.rsplit("/",1)[0]+"/"
    found=[]
    for row in table.rows:
        if len(row)<4 or not row[2][1]:
            continue
        link=urljoin(url,row[2][1]); parts=urlsplit(link)
        if parts.path=="/ixviewer/doc/action" or parts.path in {"/ix","/ix.xhtml"}:
            from urllib.parse import parse_qs
            raw=parse_qs(parts.query).get("doc",[])
            if len(raw)!=1 or not raw[0].startswith(base):
                continue
            link="https://www.sec.gov"+raw[0]; parts=urlsplit(link)
        tail=parts.path.removeprefix(base)
        if (parts.scheme,parts.netloc)!=("https","www.sec.gov") or parts.query or parts.fragment or tail==parts.path or not re.fullmatch(r"[A-Za-z0-9_.-]+\.html?",tail,re.I):
            continue
        kind=row[3][0].upper()
        if kind in primary_forms or re.fullmatch(r"EX-(?:10|99)(?:\.\d+)?",kind):
            found.append((kind,tail,link))
    return sorted(set(found),key=lambda x:(x[0] not in primary_forms,not x[0].startswith(preferred_exhibit),x[0],x[1]))[:3]


def capture(settings,root,*,days=4,limit=100,through=None,mode="demonstration",clock=None):
    if mode not in {"demonstration","prospective"} or not 1<=limit<=100 or not 1<=days<=10:
        raise ValueError("Capture supports at most 100 audited filings and 10 SEC dates")
    start=perf_counter(); now=clock or datetime.now(UTC)
    today=now.astimezone(NY).date(); recent=previous_sec_date(today)
    through=through or recent
    if through>recent or through<today-timedelta(days=30):
        raise ValueError("Only already completed, recent SEC index dates are permitted")
    if mode=="prospective" and through!=recent:
        raise ValueError("Prospective capture requires the latest completed SEC index date")
    open_space(root)
    payloads=root/"payloads"; payloads.mkdir(mode=0o700,exist_ok=True)
    key=now.strftime("%Y%m%dT%H%M%S%fZ")
    budget=RequestBudget(2,225)
    client=HttpClient("sec",sec_contact(".env"),HttpSettings(timeout=15,attempts=1),budget,DiskCache(payloads,0,budget),max_bytes=BODY_LIMIT)
    def get(url):
        if budget.counters.download_bytes+BODY_LIMIT+1>ARCHIVE_LIMIT:
            raise ProviderError("transfer_cap","Bounded SEC response budget reached",stop=True)
        raw,source=client.get(url)
        retain(payloads,raw,source.payload_sha256)
        return raw,{"url":url,"sha256":source.payload_sha256,"observed_at":source.retrieved_at,"bytes":len(raw)}

    indices=[]; found=[]; selected=[]; stop=None
    for _ in range(days):
        day=through
        through=previous_sec_date(through)
        try:
            raw,s=get(official_index(day)); rows=index_rows(raw,day)
            # CIK/accession is deduplicated across index dates below. Keep each actual SEC receipt.
            indices.append({"day":str(day),"status":"observed","rows":len(rows),"source":s})
            found.extend(rows)
        except (ProviderError,ValueError) as error:
            reason=getattr(error,"code","index_schema_error")
            indices.append({"day":str(day),"status":reason})
            if getattr(error,"stop",False):
                stop=reason; break
    found=list({(r["cik"],r["accession"]):r for r in reversed(found)}.values())
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as db:
        known={(c,a):i for c,a,i in db.db.execute("""SELECT cik,accession,items FROM filings
            WHERE provider='sec' AND accession IN (SELECT unnest(?::VARCHAR[])) AND retrieved_at<=?""",
            [[x["accession"] for x in found],now]).fetchall()}
    selected=select_rows(found,known,limit)
    manifest_path=root/f"capture-{key}.json"
    selected_keys={(r["cik"],r["accession"]) for r in selected}
    tagged={str(d):sum(1 for r in selected if r["filed"]==str(d)) for d in sorted({r["filed"] for r in selected})}
    save_json(root/f"sample-{key}.json",{"mode":mode,"created_at":now,"universe":len(found),
        "selection":"date-stratified hash order with separate local Item 1.01 and untagged/control strata",
        "selected":selected,"deferred":[r for r in found if (r["cik"],r["accession"]) not in selected_keys]})
    sources=[]
    for r in selected:
        if stop:
            sources.append({**r,"status":"not_attempted_after_"+stop,"sources":[]}); continue
        refs=[]
        try:
            _,source=get(r["submission_url"])
            refs=[{**source,"kind":"submission"}]
        except ProviderError as error:
            if error.code=="payload_too_large":
                url=cover_url(r["submission_url"])
                try:
                    body,index=get(url); refs=[{**index,"kind":"filing_index"}]
                    for kind,name,link in supplemental_links(url,body):
                        try:
                            _,source=get(link); refs.append({**source,"kind":kind,"name":name})
                        except ProviderError as nested:
                            if getattr(nested,"stop",False):
                                stop=nested.code; break
                except (ProviderError,ValueError) as nested:
                    if getattr(nested,"stop",False):
                        stop=nested.code
            elif getattr(error,"stop",False):
                stop=error.code
            if not refs:
                sources.append({**r,"status":error.code,"sources":[]}); continue
        sources.append({**r,"status":"captured","sources":refs,"local_metadata_items":known.get((r["cik"],r["accession"]))})
    final={"mode":mode,"started_at":now,"finished_at":datetime.now(UTC),"indexes":indices,"discovered":len(found),
           "selected_by_day":tagged,"selected":len(selected),"rows":sources,"stop_reason":stop,
           "capture_counts":dict(Counter(x["status"] for x in sources)),"http":asdict(budget.counters),
           "duration_s":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    save_json(manifest_path,final)
    return manifest_path
