"""Reproducible point-in-time Item 1 graph and outcome-blind network eligibility."""
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from itertools import batched
from threading import local
from time import perf_counter
from urllib.parse import urlsplit
from zipfile import ZipFile
import fcntl
import gzip
import json
from math import log, sqrt
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.features.source import grid
from alpha_engine.insider.shadow import retain
from alpha_engine.insider.text_compare import FilingParser, heading_context
from massive_acceptance import load
from massive_archive import connect, file_hash, literal
from phase11_data import DEV, ID, LOCK, RAW, ROOT, WARM, guard, filing_records, parquet, session_closes, stage_pin
from phase11_sec_budget import DOCUMENT_LIMIT, TRANSFER_CEILING, TransferCeiling

ENGLISH_STOPWORDS = frozenset("""
about above across after again against all almost alone along already also although always among another any anybody anyone
anything anywhere are around because been before behind being below beside between beyond both but can cannot could did does
doing down during each either else enough even every everybody everyone everything everywhere few first following for former
from further had has have having here however into its itself just last latter least less may many might more most much
must neither never next nobody none nor nothing now off often once one only onto other others ought our ours ourselves out
over own per please rather same several shall she should since some somebody someone something sometimes still such than
that the their theirs them themselves then there these they this those though through throughout thus together too toward
under until unto upon used using very via was well were what whatever when whenever where whereas wherever whether which
while whom whose will with within without would yet you your yours yourself yourselves
""".split())
TOKEN = re.compile(r"\b[a-zA-Z]{3,}\b")


def term_counts(text):
    return Counter(w for w in TOKEN.findall(text.lower()) if w not in ENGLISH_STOPWORDS)


def section_item_one(body):
    block=FilingParser(body.decode("utf8",errors="replace")).blocks
    heads=heading_context(block)
    accepted=[]
    for n,(a,part,num,title) in enumerate(heads):
        if num!="1" or part not in (None,"I") or not re.match(r"(?i)^(description of )?(our )?business\b",title):
            continue
        b=next((v for v,_,key,_ in heads[n+1:] if key in {"1a","1b","1c","2"}),None)
        if b is None:
            continue
        excerpts=[x.text for x in block[a+1:b] if not x.navigation_link and not x.in_table_cell and len(x.text)>25]
        text=" ".join(excerpts)
        if 150<=len(re.findall(r"\b[A-Za-z]{3,}\b",text))<=120000:
            accepted.append((a,b,text,title,block[b].text))
    if len(accepted)!=1:
        return None
    a,b,text,title,stop=accepted[0]
    return text,title,stop,(block[a].start,block[b].start)


def raw_index():
    out={}
    base=ROOT.parent
    for p,folder in ((base/"phase9"/"text_capture.jsonl","phase9_text"),(ROOT/"sec_requests.jsonl","phase11")):
        if not p.exists():
            continue
        with p.open() as f:
            for line in f:
                r=json.loads(line)
                if r.get("status")=="observed" and r.get("form")=="10-K":
                    path=ROOT.parent.parent/"raw"/folder/r["file"]
                    if path.exists():
                        out[r["accession"]]=(path,r["payload_sha256"])
    for p in (base/"phase4d"/"text_sources.json",base/"phase4e"/"current_text"/"text_sources.json"):
        if not p.exists():
            continue
        for acc,r in load(p).get("sources",{}).items():
            if r.get("status")=="observed" and r.get("form")=="10-K":
                path=ROOT.parent.parent/"raw"/r.get("archive","phase4d_text")/r["file"]
                if path.exists():
                    out.setdefault(acc,(path,r["payload_sha256"]))
    return out


def eligible_documents():
    with connect() as c:
        ciks={x[0] for x in c.execute(f"SELECT DISTINCT cik FROM read_parquet({literal(ID)}) WHERE cik IS NOT NULL").fetchall()}
    days,_,_=grid(WARM,LOCK)
    _,earnings,annual,_=filing_records(ciks,days,session_closes(days))
    return ciks,annual,earnings,days


def extraction_inventory(annual,days):
    document_keys={x["accession"]:x for rows in annual.values() for x in rows if date.fromisoformat(x["filed_date"])<LOCK}
    catalog=raw_index()
    results=[]
    facts=Counter()
    for acc,doc in sorted(document_keys.items()):
        if acc not in catalog:
            continue
        original,digest=catalog[acc]
        try:
            body=gzip.decompress(original.read_bytes())
        except (OSError,EOFError):
            facts["unreadable_original"]+=1
            continue
        if sha256(body).hexdigest()!=digest:
            raise ValueError("SEC document hash does not match its receipt")
        item=section_item_one(body)
        status="accepted" if item else "section_unresolved"
        facts[status]+=1
        if item:
            text,start,stop,span=item
            results.append({**doc,"source_sha256":digest,"source_path":str(original),"text":text,"terms":term_counts(text),
                            "item_heading":start,"next_item_heading":stop,"char_start":span[0],"char_end":span[1]})
    # The graph must never use a vendor copy unless the same original is matched and parsed.
    return results,dict(facts),len(catalog)


def month_points(days):
    return [i for i,d in enumerate(days) if d>=DEV and (not i or d.month!=days[i-1].month)]


def eligible_monthly(annual,extracted,days):
    known={d["accession"]:d for d in extracted}
    slots={}
    for j in month_points(days):
        resolved={}
        for cik,rows in annual.items():
            possible=[r for r in rows if r["available_idx"]<=j and
                      0<=(days[j]-date.fromisoformat(r["filed_date"])).days<=457]
            if possible and possible[-1]["accession"] in known:
                resolved[cik]=known[possible[-1]["accession"]]
        slots[j]=resolved
    return slots


def plan_docs():
    start=perf_counter()
    ciks,annual,earnings,days=eligible_documents()
    extracted,counts,local_count=extraction_inventory(annual,days)
    slots=eligible_monthly(annual,extracted,days)
    month_audit={days[j].isoformat():len(rows) for j,rows in slots.items()}
    options=[]
    catalog=raw_index()
    for cik in sorted(annual,key=lambda x:sha256(f"phase11-business-coverage-v1/{x}".encode()).digest()):
        if cik not in earnings:
            continue
        targets={}
        for y in (2020,2021,2022):
            cutoff=date(y,4,30)
            t=[r for r in annual[cik] if date.fromisoformat(r["filed_date"])<=cutoff and
                  (cutoff-date.fromisoformat(r["filed_date"])).days<=457]
            if t and t[-1]["accession"] not in catalog:
                targets[t[-1]["accession"]]=t[-1]
        if targets:
            options.append(list(targets.values()))
    plan=[r for issuer in options[:150] for r in issuer][:360] if min(month_audit.values(),default=0)<160 else []
    out={"available_raw_annual_originals":local_count,"extraction":counts,"monthly_eligible":month_audit,
         "planned_new_originals":len(plan),"market_ciks":len(ciks),"registered_max_requests":360,
         "numerical_outcomes_read":0,"runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    path=ROOT/"sec_plan.json"
    if not path.exists():
        save_json(path,{"audit":out,"plan":plan})
        stage_pin("sec_plan",{"plan_sha256":file_hash(path)})
    return load(path)


def collect():
    guard()
    with (ROOT/"sec_collect.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return collect_under_lock()


def collect_under_lock():
    start=perf_counter()
    path=ROOT/"sec_plan.json"
    doc=load(path)
    stage_pin("sec_plan",{"plan_sha256":file_hash(path)})
    dst=ROOT/"sec_acquisition.json"
    if dst.exists():
        return load(dst)
    RAW.mkdir(parents=True,exist_ok=True,mode=0o700)
    ledger=ROOT/"sec_requests.jsonl"
    past={r["accession"]:r for line in ledger.read_text().splitlines() if line for r in [json.loads(line)]} if ledger.exists() else {}
    budget=RequestBudget(2,max(1,360-len(past)))
    contact=sec_contact(".env")
    tls=local()
    limit=DOCUMENT_LIMIT
    transfer_path=ROOT/"sec_transfer_budget.jsonl"
    previous_download=sum(r.get("transferred_bytes",limit+1 if r["status"]!="unscoped_source_url" else 0)
                          for r in past.values() if not r.get("payload_reservation"))
    transfer=TransferCeiling(transfer_path,legacy_bytes=previous_download)
    if any(r.get("payload_reservation") for r in past.values()) and not transfer_path.is_file():
        raise RuntimeError("The durable SEC transfer ledger is missing")
    def get(r):
        url=urlsplit(r["document_url"])
        if url.scheme!="https" or url.netloc!="www.sec.gov" or url.query or url.fragment or not re.fullmatch(
          fr"/Archives/edgar/data/{r['cik']}/{r['accession'].replace('-','')}/[A-Za-z0-9._-]+\.html?",url.path):
            return {**r,"status":"unscoped_source_url"}
        if not hasattr(tls,"http"):
            tls.http=HttpClient("phase11_sec",contact,HttpSettings(timeout=15,attempts=1),
                                budget,DiskCache(RAW,0,budget),max_bytes=limit)
        reservation=transfer.reserve()
        if reservation is None:
            return {**r,"status":"transfer_budget"}
        try:
            body,src=tls.http.get(url.geturl())
        except ProviderError as err:
            return {**r,"status":err.code,"payload_reservation":reservation}
        transfer.settle_success(reservation,len(body))
        file=retain(RAW,body,src.payload_sha256)
        return {**r,"status":"observed","payload_sha256":src.payload_sha256,"file":file.name,
                "retrieved_at":src.retrieved_at,"transferred_bytes":len(body),"payload_reservation":reservation}
    todo=[r for r in doc["plan"] if r["accession"] not in past]
    stop=None
    with ledger.open("a",buffering=1) as f, ThreadPoolExecutor(max_workers=4) as pool:
        for batch in batched(todo,6):
            guard(40_000_000)
            if sum(p.stat().st_size for p in RAW.glob("*.gz"))>=TRANSFER_CEILING-6*limit:
                stop="compressed_storage_budget"
                break
            for r in pool.map(get,batch):
                if r["status"]=="transfer_budget":
                    stop="transfer_budget"
                    continue
                past[r["accession"]]=r
                f.write(json.dumps(r,default=str)+"\n")
            if budget.halted:
                stop=budget.halted.code
                break
            if stop:
                break
    out={"retained_results":len(past),"counts":dict(Counter(r["status"] for r in past.values())),
         "this_run_requests":asdict(budget.counters),"stop_reason":stop,"runtime_seconds":round(perf_counter()-start,3),
         "new_source_bytes":sum(p.stat().st_size for p in RAW.glob("*.gz")),"peak_rss_bytes":peak_rss_bytes()}
    save_json(dst,out)
    return out


def top_graph(documents):
    """Fit a sparse snapshot vocabulary and retain at most ten directed edges."""
    ciks=sorted(documents)
    if len(ciks)<12:
        return {},0
    counts=[documents[c]["terms"] if "terms" in documents[c] else term_counts(documents[c]["text"]) for c in ciks]
    document_frequency=Counter(word for row in counts for word in row)
    idf={word:1+log((len(ciks)+1)/(df+1)) for word,df in document_frequency.items() if 2<=df<=.75*len(ciks)}
    vectors=[]
    postings=defaultdict(list)
    for n,row in enumerate(counts):
        features={word:(1+log(count))*idf[word] for word,count in row.items() if word in idf}
        length=sqrt(sum(x*x for x in features.values()))
        vector={word:value/length for word,value in features.items()}
        vectors.append(vector)
        for word,value in vector.items():
            postings[word].append((n,value))
    inverted={word:(np.asarray(idx,dtype=int),np.asarray(w,dtype=np.float32))
              for word,entries in postings.items() for idx,w in [zip(*entries,strict=True)]}
    graph={}
    for j in range(0,len(ciks),128):
        cell=np.zeros((min(128,len(ciks)-j),len(ciks)),dtype=np.float32)
        for k,vector in enumerate(vectors[j:j+128]):
            for word,value in vector.items():
                n,w=inverted[word]
                cell[k,n]+=value*w
        for k,sim in enumerate(cell):
            sim[j+k]=0
            pool=np.flatnonzero(sim>0)
            rank=pool[np.lexsort((pool,-sim[pool]))][:10]
            weight=sim[rank]
            if len(rank):
                weight=weight/weight.sum()
            graph[ciks[j+k]]=[(ciks[q],float(w),float(sim[q])) for q,w in zip(rank,weight,strict=True)]
    return graph,len(idf)


def borrow_reactions(panel,resid):
    from phase11_data import event_session, session_closes
    n=len(panel["days"])
    by=defaultdict(list)
    for q,(seg,t,cik,f) in enumerate(panel["identities"]):
        if cik:
            by[cik].append(q)
    profiles={}
    observed={}
    document_coverage=Counter()
    own_events=defaultdict(set)
    daily_resid={}
    closes=session_closes(panel["days"])
    for c,idx in by.items():
        n2=np.full(n,-1,dtype=np.int32)
        for i in idx:
            n2[panel["membership"][i]]=i
        # Per-date dated share-class selection, with no substitution if its own marks are absent.
        refer=np.clip(n2,0,None)
        rs=resid[refer,np.arange(n)].copy()
        rs[n2<0]=np.nan
        daily_resid[c]=rs
        profiles[c]=n2
        for t,acc,accepted in panel["earnings"].get(c,()):
            record_clock=event_session(accepted,panel["days"],panel["ix"],closes,earnings=False)
            if record_clock is not None:
                own_events[c].add(record_clock)
            k=t+1
            if k>=n or n2[t]<0 or n2[t]!=n2[k] or not np.isfinite(rs[t:k+1]).all():
                document_coverage["timed_but_no_residual_pair"]+=1
                continue
            raw=float(rs[t:k+1].sum()/np.sqrt(2))
            observed.setdefault(c,{})
            old=observed[c].get(k)
            if not old or acc<old[1]:
                observed[c][k]=(raw,acc,t,accepted)
            document_coverage["timed_price_compatible"]+=1
    return profiles,daily_resid,observed,own_events,dict(document_coverage)


def response_curve(x,y):
    """Rolling empirical RMS and response fit over earlier nonzero peer signals."""
    from phase11_reversal import window_sum
    n=len(x)
    q=np.arange(252,n)
    valid=np.isfinite(x)&np.isfinite(y)&(x!=0)
    x=np.where(valid,x,0.)
    y=np.where(valid,y,0.)
    ax,ay=window_sum(x,252)[q-1],window_sum(y,252)[q-1]
    cnt=window_sum(valid.astype(float),252)[q-1]
    axx=window_sum(x*x,252)[q-1]
    axy=window_sum(x*y,252)[q-1]
    with np.errstate(invalid="ignore",divide="ignore"):
        mx=ax/cnt
        my=ay/cnt
        scale=np.sqrt(axx/cnt)
        v=axx-ax*mx
        slope=(axy-ax*my)/v
        expected=my+slope*(x[q]-mx)
        signal=x[q]/scale
    okay=(cnt>=30)&(v>1e-10)&valid[q]
    norm=np.full(n,np.nan)
    gap=np.full(n,np.nan)
    norm[q[okay]]=signal[okay]
    gap[q[okay]]=expected[okay]-y[q[okay]]
    return norm,gap


def structural_graph(panel,docs,selected,residual,eligible):
    from phase11_data import compatible
    from phase11_reversal import VALID,disjoint
    profiles,rs,reactions,own,audit=borrow_reactions(panel,residual)
    days=panel["days"]
    last=len(days)
    points=sorted(selected)
    network_scores=defaultdict(lambda:np.zeros(last,dtype=np.float32))
    candidate_index=defaultdict(lambda:np.full(last,-1,dtype=np.int32))
    records=[]
    snapshots=[]
    yearly_issuers=defaultdict(set)
    exact_coverage=[]
    for value,j in enumerate(points):
        end=points[value+1] if value+1<len(points) else last
        documents={c:r for c,r in selected[j].items() if c in profiles and profiles[c][j]>=0}
        yearly_issuers[days[j].year].update(documents)
        graph,vocabulary=top_graph(documents)
        snapshots.append({"date":days[j],"active_docs":len(documents),"edges":sum(map(len,graph.values())),
                          "vocabulary":vocabulary,"eligible_document_issuers_before_market_join":len(selected[j])})
        for c,near in graph.items():
            for p,weight,score in near:
                records.append({"snapshot":days[j],"cik":c,"peer_cik":p,"cosine":score,"weight":weight,
                                "source_accession":documents[c]["accession"],"peer_accession":documents[p]["accession"],
                                "source_sha256":documents[c]["source_sha256"],"peer_sha256":documents[p]["source_sha256"]})
            for t in range(j,end):
                idx=profiles[c][t]
                active=sum(1 for p,_,_ in near if np.isfinite(rs[p][t]) and profiles[p][t]>=0)
                if idx>=0 and eligible[idx,t]:
                    candidate_index[c][t]=idx
                    exact_coverage.append(active)
                if active<8:
                    continue
                number=0.
                for p,weight,_ in near:
                    h=reactions.get(p,{})
                    number+=weight*sum(h[q][0] for q in range(max(0,t-4),t+1) if q in h)
                network_scores[c][t]=number
    triggers=[]
    opposite=Counter()
    for c,x in network_scores.items():
        r=rs[c]
        focus=(r+np.r_[np.nan,r[:-1]])/np.sqrt(2)
        signal,gap=response_curve(x,focus)
        idx=candidate_index[c]
        for t in np.flatnonzero(np.isfinite(signal)&(idx>=0)):
            if abs(signal[t])>=1:
                opposite["positive" if signal[t]>0 else "negative"]+=1
            if signal[t]<1 or gap[t]<=0 or any(q in own[c] for q in range(t-6,t+1)):
                continue
            i=int(idx[t])
            triggers.append({"cik":c,"t":int(t),"issue_i":i,"session":days[t],"peer_signal":float(signal[t]),
                             "response_gap":float(gap[t]),"path_status":compatible(panel,i,t)})
    compatible_rows=[r for r in triggers if r["path_status"] in VALID]
    mature=[r for r in triggers if r["path_status"]!="maturity_at_lock"]
    after={y:{"months":sum(r["date"].year==y for r in snapshots),
              "distinct_active_document_issuers":len(yearly_issuers[y]),
              "minimum_active_doc_issuers":min((r["active_docs"] for r in snapshots if r["date"].year==y),default=0),
              "maximum_active_doc_issuers":max((r["active_docs"] for r in snapshots if r["date"].year==y),default=0)}
           for y in (2020,2021,2022)}
    concentration=Counter((r["session"].month-1)%3+1 for r in mature)
    weeks={(r["session"].isocalendar().year,r["session"].isocalendar().week) for r in mature}
    independent=disjoint(r["t"] for r in compatible_rows)
    score={"daily_focal_formation_records":len(exact_coverage),
           "priced_peer_median":float(np.median(exact_coverage)) if exact_coverage else 0,
           "priced_peers_at_least_eight_fraction":sum(x>=8 for x in exact_coverage)/max(len(exact_coverage),1),
           "priced_peer_count_histogram":dict(Counter(exact_coverage)),
           "trigger_rows":len(triggers),"mature_trigger_rows":len(mature),"trigger_issuers":len({r["cik"] for r in mature}),
           "trigger_calendar_weeks":len(weeks),"disjoint_priced_holds":independent,
           "compatible_trigger_rows":len(compatible_rows),"priceable_fraction":len(compatible_rows)/max(len(mature),1),
           "quarter_month_trigger_counts":dict(concentration),"largest_quarter_month_fraction":max(
               concentration.values(),default=0)/max(len(mature),1),
           "event_reaction_observations":sum(len(x) for x in reactions.values()),"event_audit":audit,
           "diagnostic_positive_negative_signals":dict(opposite),"years":after,
           "assumed_5pct_block_scale_design_mde":.14/np.sqrt(independent) if independent else None}
    return records,triggers,snapshots,score,reactions


def audit_samples(docs,reactions):
    """Produce preserved source comparison packets without reading numerical strategy labels."""
    selected=sorted(docs,key=lambda x:sha256(("phase11-source-audit/"+x["accession"]).encode()).digest())[:20]
    samples=[]
    for r in selected:
        body=gzip.decompress(__import__("pathlib").Path(r["source_path"]).read_bytes())
        if sha256(body).hexdigest()!=r["source_sha256"]:
            raise ValueError("Item 1 audit source changed")
        text,title,stop,span=section_item_one(body)
        first=" ".join(text.split()[:24])
        last=" ".join(text.split()[-12:])
        samples.append({"accession":r["accession"],"cik":r["cik"],"start":title,"end":stop,
                        "source_path":r["source_path"],"start_words":first,"end_words":last,
                        "exact_reparse":text==r["text"],"char_span":span})
    event_pairs=[(c,k,v) for c,rs in reactions.items() for k,v in rs.items()]
    candidates=sorted(event_pairs,key=lambda r:sha256(("phase11-timestamp-audit/"+r[2][1]).encode()).digest())[:20]
    by=defaultdict(list)
    for c,k,v in candidates:
        by[c].append((k,v))
    times=[]
    with ZipFile("data/raw/sec_bulk/filings.zip") as archive:
        for c,records in by.items():
            filename=f"CIK{c:010d}.json"
            if filename not in archive.namelist():
                continue
            index=json.loads(archive.read(filename))
            lists=[index["filings"]["recent"]]
            for member in index["filings"].get("files",[]):
                try:
                    lists.append(json.loads(archive.read(member["name"])))
                except KeyError:
                    continue
            for k,(_,acc,start,stamp) in records:
                saved=None
                for group in lists:
                    try:
                        pos=group["accessionNumber"].index(acc)
                    except ValueError:
                        continue
                    item=group.get("items",[""]*len(group["accessionNumber"]))[pos]
                    source=group["acceptanceDateTime"][pos]
                    known=datetime.fromisoformat(source.replace("Z","+00:00"))
                    # SEC submissions timestamp strings carry an explicit UTC offset.
                    saved={"accession":acc,"cik":c,"stored_acceptance_utc":stamp.isoformat(),"source_acceptance":source,
                           "source_items":item,"reaction_start_index":start,"reaction_completion_index":k,
                           "source_agreement":known==stamp and bool(re.search(r"(?<!\d)2\.02(?!\d)",item))}
                    break
                times.append(saved or {"accession":acc,"cik":c,"source_agreement":False,"missing_from_zip":True})
    return samples,times


def run_coverage():
    dest=ROOT/"b_coverage.json"
    if dest.exists():
        return load(dest)
    from phase11_data import prepare_panel
    start=perf_counter()
    p=prepare_panel()
    doc,health,n=extraction_inventory(p["annual"],p["days"])
    snapshot=eligible_monthly(p["annual"],doc,p["days"])
    aux=ROOT/"network_inputs.npz"
    with np.load(aux) as f:
        if f["identity"].tolist()!=[r[0] for r in p["identities"]]:
            raise ValueError("Pinned network predictor identities changed")
        edges,triggers,by_snap,coverage,reactions=structural_graph(p,doc,snapshot,f["resid"],f["eligible"])
    audits,times=audit_samples(doc,reactions)
    qa=ROOT/"b_audit_packet.json"
    save_json(qa,{"extraction_review":audits,"timestamp_review":times,
        "source_check_is_local_reparse_and_archived_submissions_comparison":True})
    paths={}
    for name,rows in (("b_graph",edges),("b_triggers",triggers)):
        if rows:
            path=ROOT/(name+".parquet")
            parquet(path,pa.Table.from_pylist(rows))
            paths[name]={"path":str(path),"rows":len(rows),"sha256":file_hash(path)}
    coverage["snapshots"]=by_snap
    struct={"enough_annual_document_depth":all(x["distinct_active_document_issuers"]>=100 for x in coverage["years"].values()),
         "priced_peers":coverage["priced_peers_at_least_eight_fraction"]>=.7,
         "trigger_support":coverage["mature_trigger_rows"]>=400 and coverage["trigger_issuers"]>=100 and coverage["trigger_calendar_weeks"]>=60,
         "disjoint_holds":coverage["disjoint_priced_holds"]>=25,
         "calendar_concentration":coverage["largest_quarter_month_fraction"]<=.35,
         "price_compatibility":coverage["priceable_fraction"]>=.8,
         "extraction_replay_audit":len(audits)>=20 and sum(x["exact_reparse"] for x in audits)>=.9*len(audits),
         "timestamp_original_source_audit":len(times)>=20 and sum(x["source_agreement"] for x in times)>=.9*len(times)}
    accepted=all(struct.values())
    pin=stage_pin("b_formation",{"exports":paths,"predictions":file_hash(aux),"source_audit":file_hash(qa)})
    from phase11_outcomes import ledger
    ledger("B","outcome_gate",{"passed":accepted,"pin":pin})
    out={"gate_passed":accepted,"gates":struct,"coverage":coverage,
         "document_source_health":health,"retained_original_count":n,
         "extraction_audit_replayed":sum(x["exact_reparse"] for x in audits),"timestamp_source_matches":sum(x["source_agreement"] for x in times),
         "audit_denominators":[len(audits),len(times)],"exports":paths,"holdout_rows":0,"labels_read":0,
         "decision":"eligible_for_outcomes" if accepted else "inconclusive_coverage_gate",
         "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    save_json(dest,out)
    return out


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("plan", "collect", "coverage"))
    command = parser.parse_args().stage
    functions = {"plan": plan_docs, "collect": collect, "coverage": run_coverage}
    result = functions[command]()
    if command == "coverage":
        print(json.dumps({"decision": result["decision"], "gates": result["gates"]}))
