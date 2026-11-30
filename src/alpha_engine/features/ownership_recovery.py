"""Outcome-blind historical Form 13F identity and activation checks."""
import csv
import gzip
import html
import io
import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import date, datetime, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from zipfile import ZipFile

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.models import Source
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.features.ownership_archive import digest_file, submissions_metadata
from alpha_engine.features.ownership_evidence import NY, cusip_valid, normalized_company
from alpha_engine.features.ownership_pilot import (
    _views, dictionary_rows, duplicate_additions, filing_quality, manager_snapshots, position_coverage,
    reported_counts, schedule,
)
from alpha_engine.features.phase6a_inputs import cited_universe
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.research_universe import LOCK, action_date, covering_action_window
from alpha_engine.features.return_labels import plan_window
from alpha_engine.features.source import grid

MATRIX="reports/phase5d/development_features_3000.parquet"
COLUMNS=("security_id","cik","decision_session","decision_at","identity_accessions",
         "momentum_formation_supported","raw_252_21_price_momentum","path_60")


def registry_digest(path):
    frozen,_,_=path.read_bytes().partition(b"\n<!-- Phase 8B result docket -->\n")
    return sha256(frozen).hexdigest()


def market_timing(data, policy, first_policy):
    matrix=data/MATRIX
    if digest_file(matrix)!=policy["market_matrix_sha256"]:
        raise ValueError("The Phase 5D predictor-only matrix changed")
    rows=pq.read_table(matrix,columns=list(COLUMNS),use_threads=False).to_pylist()
    if any(row["decision_session"]>=LOCK for row in rows):
        raise ValueError("The matrix crossed the registered development boundary")
    periods=[date.fromisoformat(x) for x in policy["reporting_quarters"]]
    clocks=schedule(periods,first_policy["processing_sessions"])
    dates={date.fromisoformat(x) for x in policy["pilot_decisions"]}
    keyed=defaultdict(list)
    for row in rows:
        keyed[row["decision_session"]].append(row)
    calendar=grid(date(2019,10,1),LOCK)
    target=first_policy["target_sessions"]
    results=[]
    for prior,current in zip(periods,periods[1:]):
        clock=clocks[current]
        day=clock["decision_session"]
        if day not in dates or any(r["decision_at"]!=clock["decision_at"] for r in keyed[day]):
            raise ValueError("SEC and market decision clocks differ")
        window=plan_window(calendar,day,target)
        candidates=keyed[day]
        issue_keys={r["security_id"] for r in candidates}
        if not candidates or not window.mature or len(issue_keys)!=len(candidates):
            raise ValueError("Pilot window or formation universe failed its source contract")
        momentum=[r for r in candidates if r["momentum_formation_supported"] and r["raw_252_21_price_momentum"] is not None]
        results.append({"report_period":current,"prior_report_period":prior,
                        "statutory_deadline":clock["deadline"],"decision_session":day,"decision_at":clock["decision_at"],
                        "cutoff":clock["cutoff"],"prior_snapshot_cutoff":clocks[prior]["cutoff"],
                        "formation":len(candidates),"distinct_ciks":len({r["cik"] for r in candidates}),
                        "issue_cover_records_present":sum(bool(r["identity_accessions"]) for r in candidates),
                        "momentum_formation":len(momentum),"compatible_path_any":sum(r["path_60"] for r in candidates),
                        "momentum_and_compatible":sum(r["path_60"] for r in momentum),
                        "entry":window.entry,"exit":window.exit,"maturity":window.maturity})
    if {r["decision_session"] for r in results}!=dates:
        raise ValueError("Some requested decisions did not match a report period")
    periods_all=[date(y,m,d) for y in range(2019,2023) for m,d in ((3,31),(6,30),(9,30),(12,31))
                 if date(2019,12,31)<=date(y,m,d)<LOCK]
    ranked_dates=[]
    windows=[]
    for period,timing in schedule(periods_all,first_policy["processing_sessions"]).items():
        day=timing["decision_session"]
        if day not in keyed:
            continue
        window=plan_window(calendar,day,target)
        available=sum(r["momentum_formation_supported"] and r["path_60"] for r in keyed[day])
        if window.mature and available>=first_policy["minimum_marked_names"]:
            ranked_dates.append({"report_period":period,"decision":day,"market_only_upper_bound":available})
            windows.append(window)
    return {"dates":results,"matrix_rows":len(rows),"all_market_dates":sorted(keyed),
            "market_only_ceiling":ranked_dates,"market_only_disjoint_ceiling":disjoint_count(windows),
            "historical_price_outcomes_accessed":False}, rows, clocks


FORMS={"SC 13G","SC 13G/A","SC 13D","SC 13D/A"}
SEED="phase8b.market-2020.identity-hash-order"
SPECIAL = {
    "ticker_change":{"FB","META","ANTM","ELV","PKI","RVTY","VTRS","VIAC","PARA"},
    "cusip_change":{"GRPN","LB","BBWI","RTX","UTX","COTY","NLOK"},
    "merger":{"RTX","UTX","TIF","TWTR","FIS","WORK","MYL","VTRS"},
    "spinoff":{"OTIS","CARR","RTX","IBM","T","DOW","DD","LB","BBWI","TAP","VTRS"},
    "depositary":{"BABA","JD","NTES","TSM","NVS","AZN","SNY"},
    "similar_names":{"GOOG","GOOGL","LBRDA","LBRDK","FIS","FISV","CBS","VIAC","BKR","BK"},
}
TITLES={"COM","COMMON","COMMON STOCK","COMMON SHARES","COM STK","COM NEW","COM SHS","ORD","ORD SHS","ORDINARY SHARES","SHS","SHARES"}


def issue_class(text):
    clean=" ".join(re.findall(r"[A-Z0-9]+",(text or "").upper()))
    if re.search(r"\b(?:ADR|ADRS|ADS|ADSS|DEPOSITARY|DEPOSITORY)\b",clean):
        return "depositary"
    if re.search(r"\b(?:PFD|PREFERRED|PREF|WARRANT|EXP|DEBT|NOTE|NOTES|UNIT|UNITS|RIGHT|RIGHTS|OPTION)\b",clean):
        return None
    match=re.search(r"\b(?:CL|CLASS) ([A-Z]|[123])\b",clean)
    if match:
        return "class "+match[1].lower()
    if clean in TITLES or "COMMON STOCK" in clean or "COMMON SHARES" in clean or "ORDINARY SHARES" in clean or clean=="UNQUALIFIED COMMON":
        return "unqualified_common"
    return None


def fixed_list(body):
    result=defaultdict(set)
    for row in body.decode("latin-1").splitlines():
        if len(row)<67 or row[67:70].strip() in {"*D*","D"}:
            continue
        cusip=row[:9].strip()
        if cusip_valid(cusip):
            title=row[40:67].strip()
            result[cusip].add((normalized_company(row[10:40]),issue_class(title) or "unsupported",title))
    if len(result)<2000:
        raise ValueError("Official fixed-width securities list parsed below its expected shape")
    return dict(result)


def key_order(row):
    return sha256(f"{SEED}:{row['security_id']}".encode()).digest()


def dated_issuer_metadata(data, ciks, first, cutoff):
    result=defaultdict(list)
    for path in sorted((data/"raw/phase5d_sec_notes").glob("*_notes.zip")):
        if path.name > "2020q3_notes.zip":
            continue
        with ZipFile(path) as z, z.open("sub.tsv") as sub:
            if z.getinfo("sub.tsv").file_size>60*1024**2:
                raise ValueError("Unexpectedly large historical SUB table")
            for r in csv.DictReader(io.TextIOWrapper(sub,encoding="utf-8",errors="replace"),delimiter="\t"):
                try:
                    cik=int(r["cik"])
                    day=datetime.strptime(r["filed"],"%Y%m%d").date()
                except ValueError:
                    continue
                if cik not in ciks or not first<=day<cutoff:
                    continue
                result[cik].append({"filed":day,"name":r["name"],"former_active_name_candidate":r.get("former") or None,
                                    "sic":r.get("sic"),"incorporation":r.get("countryinc"),"accession":r["adsh"],
                                    "archive":path.name})
    return result


def suitable_names(metadata,cik,cuts):
    return {normalized_company(r["name"]) for r in metadata[cik] if r["filed"]<cuts.date() and r["name"]}


def action_identifier(symbol, actions, prior, current, prior_cutoff, cutoff, explicit_lookback):
    """Require recurring unambiguous dated identifiers around both report ends."""
    dated=[]
    separated=[]
    if not actions:
        return [],[],[]
    unique={(kind,r.get("id")):(window,kind,r) for window in actions for kind,r in window.events if r.get("id")}
    cash_start=prior-timedelta(days=365)
    event_start=prior-timedelta(days=max(365,explicit_lookback))
    for scope,kind,row in unique.values():
        try:
            asof=action_date(row)
        except (ValueError,TypeError):
            continue
        if not asof or not event_start<=asof<cutoff.date():
            continue
        if kind=="cash_dividends" and row.get("symbol")==symbol and cusip_valid(row.get("cusip","")):
            dated.append({"day":asof,"cusip":row["cusip"],"record_id":row["id"],"origin":scope.evidence})
        elif kind not in {"cash_dividends"}:
            separated.append({"kind":kind,"day":asof,"id":row["id"],"old":row.get("old_cusip"),
                              "new":row.get("new_cusip"),"cusip":row.get("cusip")})
    starts=[r for r in dated if cash_start<=r["day"]<=prior and r["day"]<prior_cutoff.date()]
    ends=[r for r in dated if r["day"]>=current]
    return starts,ends,separated


def blocking_action(events,start,end,cusip):
    for item in events:
        if not start<=item["day"]<=end:
            continue
        if item["kind"] in {"forward_splits","reverse_splits"}:
            if item["old"] and item["old"]==item["new"]==cusip:
                continue
        return True
    return False


def listed_code(lists,period,code,kind):
    choices=lists[period].get(code,set())
    classes={x[1] for x in choices}
    return bool(classes and classes=={kind})


def name_candidates(lists,prior,current,kind,names):
    a={c for c,claims in lists[prior].items() if any(n in names and k==kind for n,k,_ in claims)}
    b={c for c,claims in lists[current].items() if any(n in names and k==kind for n,k,_ in claims)}
    return sorted(a&b)


def asof_issue(universe,sid,cik,earlier,later,cutoff):
    options=[x for x in universe.intervals.get(sid,[]) if x.cik==cik and
             x.brackets(earlier,later) and x.first.day<cutoff.date() and
             x.first.symbol==x.last.symbol and x.first.share_class==x.last.share_class]
    keys={(r.symbol,r.first.share_class,r.first.venue) for r in options}
    return max(options,key=lambda x:x.first.day) if len(keys)==1 else None


def phase_context(settings, rows, clocks, lists, policy):
    universe=cited_universe(settings)
    focus={r["decision_session"] for r in clocks.values()}
    market={d:{r["security_id"]:r for r in rows if r["decision_session"]==d} for d in focus}
    selected={s:r for m in market.values() for s,r in m.items()}
    metadata=dated_issuer_metadata(settings.data_dir,{r["cik"] for r in selected.values()},
                                  date(2019,7,1),max(v["cutoff"] for v in clocks.values()).date())
    result={}
    for prior,cur in zip(sorted(clocks),sorted(clocks)[1:]):
        now,prev=clocks[cur],clocks[prior]
        choices=market[now["decision_session"]]
        mapped={}
        for sid,r in choices.items():
            span=asof_issue(universe,sid,r["cik"],prior,now["decision_session"],prev["cutoff"])
            if not span:
                continue
            kind=issue_class(span.first.share_class)
            if kind not in {"unqualified_common", "class a","class b","class c","class 1","class 2","class 3"}:
                continue
            names=suitable_names(metadata,r["cik"],prev["cutoff"])
            possible_names=name_candidates(lists,prior,cur,kind,names)
            acts=universe.actions.get(span.symbol,[])
            first,last,events=action_identifier(span.symbol,acts,prior,cur,prev["cutoff"],now["cutoff"],
                                                policy["explicit_continuity_lookback_days"])
            combinations=[(f,l) for f in first for l in last if f["cusip"]==l["cusip"] and f["day"]<l["day"] and
                          all(listed_code(lists,p,f["cusip"],kind) for p in (prior,cur)) and
                          covering_action_window(acts,f["day"],l["day"]) and
                          not blocking_action(events,f["day"],now["cutoff"].date()-timedelta(days=1),f["cusip"])]
            codes={f["cusip"] for f,l in combinations}
            # A second observed code during the bridge is a potential identifier change.
            chosen=None
            if len(codes)==1 and len({r["cusip"] for r in first+last})==1:
                chosen=min(combinations,key=lambda p:(p[1]["day"],-p[0]["day"].toordinal()))
            sector=next((x for x in sorted(metadata[r["cik"]],key=lambda v:v["filed"],reverse=True)
                         if x["filed"]<prev["cutoff"].date() and (x["sic"] or "").isdigit()),None)
            mapped[sid]={"security_id":sid,"cik":r["cik"],"ticker":span.symbol,"kind":kind,"venue":span.first.venue,
                         "cover_first":span.first.day,"cover_accession":span.first.accession,"cover_sha256":span.first.sha256,
                         "advisory_codes":possible_names,"action_cusip":chosen[0]["cusip"] if chosen else None,
                         "action_evidence":chosen,"events":events,"dated_sector":sector,
                         "momentum":r["momentum_formation_supported"],"path_60":r["path_60"],
                         "prior_report":prior,"report":cur,"cutoff":now["cutoff"],"prior_cutoff":prev["cutoff"]}
        result[cur]=mapped
    return universe,market,metadata,result


def issuer_filings(path, ciks, first, last):
    result={}
    with ZipFile(path) as archive:
        for cik in sorted(ciks):
            try:
                with archive.open(f"CIK{cik:010}.json") as file:
                    obj=json.load(file)
            except KeyError:
                continue
            filings=obj["filings"]
            hits={}
            def extract(block):
                for i,a in enumerate(block["accessionNumber"]):
                    day,form=block["filingDate"][i],block["form"][i]
                    if not first<=day<last or form not in FORMS:
                        continue
                    clock=block["acceptanceDateTime"][i]
                    if clock:
                        url=f"https://www.sec.gov/Archives/edgar/data/{cik}/{a}.txt"
                        hits[a]={"filed":day,"form":form,"accession":a,"indexed_acceptance":clock,"url":url}
            extract(filings["recent"])
            for s in filings["files"]:
                if s["filingTo"]>=first and s["filingFrom"]<last:
                    with archive.open(s["name"]) as file:
                        extract(json.load(file))
            result[cik]=list(hits.values())
    return result


def sampled_keys(settings, policy, market, metadata, mappings, universe):
    dates={date.fromisoformat(s) for s in policy["pilot_decisions"]}
    compatible={}
    all_rows={}
    for day in sorted(dates):
        for sid,r in market[day].items():
            all_rows[sid]=r
            if r["momentum_formation_supported"] and r["path_60"]:
                compatible[sid]=r
    immediate=sorted(compatible.values(),key=key_order)[:policy["ordinary_probability_sample"]]
    selected={r["security_id"]:"hash_sample_compatible" for r in immediate}
    joined={}
    for month,data in mappings.items():
        joined.update(data)
    for sid,r in sorted(compatible.items(),key=lambda k:key_order(k[1])):
        if len(selected)>=policy["sample_size"]:
            break
        x=joined.get(sid,{})
        letter=x.get("kind","").startswith("class ")
        foreign=any(z["incorporation"] not in {"","US",None} for z in metadata[r["cik"]])
        if sid not in selected and (letter or foreign or any(x.get("ticker") in v for v in SPECIAL.values())):
            selected[sid]="stress_compatible"
    for r in sorted(compatible.values(),key=key_order):
        if len(selected)>=policy["sample_size"]:
            break
        selected.setdefault(r["security_id"],"supplement_hash_compatible")
    plan=[]
    for sid,stratum in selected.items():
        row=compatible.get(sid,all_rows.get(sid))
        more=joined.get(sid)
        plan.append({"security_id":sid,"cik":row["cik"],"stratum":stratum,
                     "kind":more["kind"] if more else None,"ticker":more["ticker"] if more else None,
                     "eligible_dates":[str(d) for d in sorted(dates) if sid in market[d] and
                                       market[d][sid]["momentum_formation_supported"] and market[d][sid]["path_60"]]})
    return plan


def registered_lists(bodies):
    return {date.fromisoformat(k):fixed_list(v) for k,v in bodies.items()}


def planned_sources(candidates, after=None):
    after=after or "2020-05-29"
    old=[f for f in candidates if f["filed"]<after]
    newer=[f for f in candidates if after<=f["filed"]<"2020-08-31"]
    priority=lambda f:(f["form"].startswith("SC 13G"),f["filed"],f["accession"])
    annual=[f for f in old if "2020-01-01"<=f["filed"]<"2020-03-01"]
    first=max(annual or old or newer,key=priority) if candidates else None
    if not first:
        return []
    others=[r for r in old+newer if r["accession"]!=first["accession"]]
    # A second independent document can resolve class-specific filing displays.
    second=max(others,key=lambda f:(f["accession"][:10]!=first["accession"][:10],*priority(f))) if others else None
    return [x for x in (first,second) if x]


def prepare_plan(settings,policy,rows,clocks,bodies,reports,start):
    official=registered_lists(bodies)
    universe,market,metadata,maps=phase_context(settings,rows,clocks,official,policy)
    candidates=sampled_keys(settings,policy,market,metadata,maps,universe)
    ciks={r["cik"] for r in candidates}
    scope=issuer_filings(settings.data_dir/"raw/sec_bulk/filings.zip",ciks,"2019-01-01","2020-08-31")
    controls=policy["allowlisted_issuer_control_ciks"]
    summaries={}
    for p,m in maps.items():
        summaries[str(p)]={"dated_cover_issues":len(m),"exact_name_candidates":sum(bool(x["advisory_codes"]) for x in m.values()),
                            "action_candidates":sum(bool(x["action_cusip"]) for x in m.values()),
                            "action_candidates_with_momentum_and_path":sum(bool(x["action_cusip"] and x["momentum"] and x["path_60"]) for x in m.values())}
    for s in candidates:
        s["source_candidates"]=planned_sources(scope.get(s["cik"],[]))[:policy["maximum_source_documents_per_issue"]]
        s["by_period"]={str(p): {k:m[s["security_id"]][k] for k in ("advisory_codes","action_cusip","kind","ticker")}
                        for p,m in maps.items() if s["security_id"] in m}
    plan={"sample_size":len(candidates),"sample":candidates,"by_pair":summaries,
          "n_sources":len({d["url"] for r in candidates for d in r["source_candidates"]}),
          "explicit_controls_ciks":controls,"originals_or_returns_accessed":False}
    target=reports/"mapping_plan.json"
    if target.exists() and json.loads(target.read_text())!=plan:
        raise ValueError("The identity sampling plan changed")
    if not target.exists():
        save_json(target,plan)
    return {"sample_size":len(candidates),"sample_strata":dict(Counter(s["stratum"] for s in candidates)),
            "with_a_document":sum(bool(s["source_candidates"]) for s in candidates),"n_sources":plan["n_sources"],"by_pair":summaries,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}


MONTHS=("JANUARY","FEBRUARY","MARCH","APRIL","MAY","JUNE","JULY","AUGUST","SEPTEMBER","OCTOBER","NOVEMBER","DECEMBER")


def cover_event(text):
    tag=re.search(r"DATE OF EVENT(?: WHICH REQUIRES FILING OF THIS STATEMENT)?",text)
    if not tag:
        return None
    nearby=text[max(0,tag.start()-90):tag.end()+40]
    tokens=re.findall(r"\b(?:"+ "|".join(MONTHS) +r")\s+\d{1,2},?\s+20\d{2}\b|\b\d{1,2}[/.-]\d{1,2}[/.-]20\d{2}\b",nearby)
    parsed=set()
    for token in tokens:
        try:
            if token[0].isdigit():
                m,d,y=map(int,re.split(r"[/.-]",token))
                parsed.add(date(y,m,d))
            else:
                m,d,y=token.replace(",","").split()
                parsed.add(date(int(y),MONTHS.index(m)+1,int(d)))
        except ValueError:
            continue
    return next(iter(parsed)) if len(parsed)==1 else None


def parse_direct(body,cik,indexed):
    header=body.split(b"</SEC-HEADER>",1)[0]
    header=header.split(b"<DOCUMENT>",1)[0]
    stamp=re.search(rb"<ACCEPTANCE-DATETIME>(\d{14})",header)
    blocks=re.findall(rb"SUBJECT COMPANY:\s*(.*?)(?=FILED BY:|SUBJECT COMPANY:|$)",header,re.S)
    subjects={int(m) for b in blocks for m in re.findall(rb"CENTRAL INDEX KEY:\s*(\d+)",b)}
    accepted=datetime.strptime(stamp[1].decode(),"%Y%m%d%H%M%S").replace(tzinfo=NY) if stamp else None
    indexed_at=datetime.fromisoformat(indexed)
    if subjects!={cik}:
        return {"reason":"subject_cik_missing_or_ambiguous","claims":[]}
    if not accepted or accepted!=indexed_at:
        return {"reason":"acceptance_missing_or_inconsistent","claims":[]}
    cover=body.split(b"<DOCUMENT>",1)[-1].split(b"</DOCUMENT>",1)[0]
    doc=" ".join(html.unescape(re.sub(rb"<[^>]*>",b" ",cover).decode("latin-1")).split()).upper()
    front=re.split(r"CHECK THE APPROPRIATE BOX|CHECK THE FOLLOWING BOX|NAME[S]? OF REPORTING PERSONS?",doc[:3500],maxsplit=1)[0]
    event=cover_event(front)
    possible=set()
    for label in re.finditer(r"\bCUSIP(?:\s+(?:NUMBER|NO\.?|NUMBER\(S\)))?\b",front):
        vicinity=front[max(0,label.start()-23):label.end()+32]
        for m in re.finditer(r"(?<![0-9A-Z])([A-Z0-9*@#]{6})[ -]?([A-Z0-9*@#]{2})[ -]?([0-9])(?![0-9A-Z])",vicinity):
            code="".join(m.groups())
            if cusip_valid(code):
                possible.add(code)
    evidence={"accepted":accepted,"event_date":event,"event_date_basis":"explicit_cover" if event else "original_acceptance_identity_only"}
    if len(possible)!=1:
        return {"reason":"cusip_missing_or_ambiguous","claims":[],**evidence}
    cls=issue_class(front)
    if cls not in {"unqualified_common","class a","class b","class c","class 1","class 2","class 3","depositary"}:
        return {"reason":"unsupported_or_ambiguous_class","claims":[],**evidence}
    if len(set(re.findall(r"\bCLASS\s+([A-Z])\b",front)))>1:
        return {"reason":"unsupported_or_ambiguous_class","claims":[],**evidence}
    return {"reason":None,"claims":[{"cusip":next(iter(possible)),"kind":cls}],**evidence}


def get_documents(settings,policy,raw,reports,secure_url,start):
    frozen=json.loads((reports/"mapping_plan.json").read_text())
    budget=RequestBudget(policy["sec_requests_per_second"],max(frozen["n_sources"],1))
    new_cache=DiskCache(raw/"official_documents",36500,budget)
    old_cache=DiskCache(settings.data_dir/"raw/phase8a/official_documents",36500,budget)
    client=HttpClient("sec",sec_contact(".env"),settings.http,budget,new_cache,max_bytes=2*1024**2)
    downloaded={}
    stopped=None
    for case in frozen["sample"]:
        for doc in case["source_candidates"]:
            url=secure_url(doc["url"])
            if url in downloaded:
                continue
            try:
                same=old_cache.get(url)
                if same:
                    when,body=same
                    source=Source("sec",url,when,sha256(body).hexdigest())
                else:
                    body,source=client.get(url)
                item=parse_direct(body,case["cik"],doc["indexed_acceptance"])
                downloaded[url]={"source":asdict(source),"case_cik":case["cik"],**item}
            except ProviderError as error:
                downloaded[url]={"error":error.code,"case_cik":case["cik"],"claims":[]}
                if error.stop:
                    stopped=error.code
                    break
        if stopped:
            break
    result={"documents":downloaded,"prespecified_sources":frozen["n_sources"],"actual_sources":len(downloaded),
            "sources_with_direct_identifier":sum(bool(x["claims"]) for x in downloaded.values()),
            "network":asdict(budget.counters),"stop_reason":stopped,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),
            "numerical_outcomes_accessed":False}
    save_json(reports/"originals.json",result)
    return {k:v for k,v in result.items() if k!="documents"}


def original_bridge(link, case, originals, lists, universe, lookback):
    prior,current=link["prior_report"],link["report"]
    acts=universe.actions.get(link["ticker"],[])
    found={}
    for doc in case["source_candidates"]:
        stored=originals.get(doc["url"],{})
        if not stored.get("claims"):
            continue
        when=datetime.fromisoformat(stored["accepted"])
        event=date.fromisoformat(stored["event_date"]) if stored.get("event_date") else when.astimezone(NY).date()
        if (when>=link["prior_cutoff"] or event>prior or prior-event>timedelta(days=lookback)
            or event>when.astimezone(NY).date()):
            continue
        for claim in stored["claims"]:
            c=claim["cusip"]
            if claim["kind"]!=link["kind"] or not all(listed_code(lists,p,c,link["kind"]) for p in (prior,current)):
                continue
            end=link["cutoff"].date()-timedelta(days=1)
            if not covering_action_window(acts,event,end) or blocking_action(link["events"],event,end,c):
                continue
            found[c]={"accepted_at":when,"event_date":event,"event_date_basis":stored["event_date_basis"],
                      "document":stored["source"],"id_code":c}
    return found


def audit_sample(plan,docs,maps,lists,universe,policy):
    cases={x["security_id"]:x for x in plan["sample"]}
    by_date={}
    observed={}
    for current,mapping in maps.items():
        audited={}
        for sid,case in cases.items():
            if sid not in mapping:
                audited[sid]={"stratum":case["stratum"],"ticker":case["ticker"],"classification":"no_dated_issue_bridge",
                              "action_check":"no_action_candidate","name_check":"no_name_candidate","direct":[]}
                continue
            link=mapping[sid]
            valid=original_bridge(link,case,docs,lists,universe,policy["explicit_continuity_lookback_days"])
            result={"stratum":case["stratum"],"ticker":link["ticker"],"kind":link["kind"],
                    "momentum_and_path":bool(link["momentum"] and link["path_60"]),
                    "classification":"one_original_identifier" if len(valid)==1 else "multiple_identifiers" if valid else "unresolved_original_bridge",
                    "direct":list(valid.values())}
            for source,v in (("action",[link["action_cusip"]] if link["action_cusip"] else []),
                             ("name",link["advisory_codes"])):
                result[source+"_check"]=("no_"+source+"_candidate" if not v else "ambiguous_"+source+"_candidates" if len(v)>1 else
                                          "inconclusive" if len(valid)!=1 else "confirmed" if v[0] in valid else "contradicted")
            audited[sid]=result
        observed[current]=audited
        by_date[current]={k:dict(Counter(row[k] for row in audited.values()))
                          for k in ("classification","action_check","name_check")}
    unique_action_confirmed={sid for checks in observed.values() for sid,r in checks.items() if r["action_check"]=="confirmed"}
    unique_action_contradicted={sid for checks in observed.values() for sid,r in checks.items() if r["action_check"]=="contradicted"}
    unique_action_explicit={sid for checks in observed.values() for sid,r in checks.items()
                            if r["action_check"]=="confirmed" and r.get("kind","").startswith("class ")}
    unique_original_verified={sid for checks in observed.values() for sid,r in checks.items()
                              if r["classification"]=="one_original_identifier"}
    unique_name_confirmed={sid for checks in observed.values() for sid,r in checks.items() if r["name_check"]=="confirmed"}
    unique_name_contradicted={sid for checks in observed.values() for sid,r in checks.items() if r["name_check"]=="contradicted"}
    return observed,{"by_reporting_pair":{str(k):v for k,v in by_date.items()},
            "unique_action_confirmed":len(unique_action_confirmed),"unique_action_contradicted":len(unique_action_contradicted),
            "unique_action_explicit_classes_confirmed":len(unique_action_explicit),
            "unique_original_issues_confirmed":len(unique_original_verified),
            "unique_name_candidates_confirmed":len(unique_name_confirmed),
            "unique_name_candidates_contradicted":len(unique_name_contradicted),
            "originals_by_issue_class":dict(Counter(case["kind"] for sid,case in cases.items() if sid in unique_original_verified))}


def make_admission(maps,audits,action_gate):
    by_period={}
    candidates=defaultdict(dict)
    verified_by_period={}
    for cur,links in maps.items():
        valid={}
        for sid,link in links.items():
            audited=audits[cur].get(sid,{})
            direct=audited.get("direct",[])
            act_code=link["action_cusip"]
            if len(direct)>1 or audited.get("action_check")=="contradicted":
                continue
            if len(direct)==1:
                selected=direct[0]["id_code"]
                grade="verified_original"
            elif act_code:
                selected=act_code
                grade="verified_action_corroborated" if action_gate else "unverified_action_candidate"
            elif len(link["advisory_codes"])==1:
                selected=link["advisory_codes"][0]
                grade="advisory_name_only"
            else:
                continue
            valid[sid]={**link,"cusip":selected,"grade":grade,"direct_evidence":direct}
        by_period[cur]=valid
    # Opposing issue assignments anywhere in the shared vintage invalidate the code.
    uses=defaultdict(set)
    for cur,accepted in by_period.items():
        for sid,r in accepted.items():
            for q in (r["prior_report"],cur):
                uses[(q,r["cusip"])].add((sid,r["kind"]))
    # The same market issue also cannot carry two identifiers within its shared quarterly snapshot.
    assigned=defaultdict(set)
    for (period,cusip),issues in uses.items():
        for sid,kind in issues:
            assigned[(period,sid)].add(cusip)
    excluded=[]
    for cur,accepted in by_period.items():
        verified_by_period[cur]=set()
        for sid,r in list(accepted.items()):
            code=r["cusip"]
            use=(r["prior_report"],cur)
            if any(len(uses[(q,code)])!=1 or len(assigned[(q,sid)])!=1 for q in use):
                excluded.append({"security_id":sid,"report_period":cur,"reason":"shared_vintage_identity_conflict"})
                accepted.pop(sid)
                continue
            for q in use:
                candidates[q][code]=(sid,r["kind"])
            if r["grade"].startswith("verified_"):
                verified_by_period[cur].add(code)
    return by_period,dict(candidates),verified_by_period,excluded


def approval_sector(sic):
    n=int(sic)
    divisions=((100,999,"agriculture"),(1000,1499,"mining"),(1500,1799,"construction"),
               (2000,3999,"manufacturing"),(4000,4999,"transport/utilities"),(5000,5199,"wholesale"),
               (5200,5999,"retail"),(6000,6799,"finance"),(7000,8999,"services"),(9100,9729,"public"))
    return next((name for a,b,name in divisions if a<=n<=b),None)


def special_checks(data, links, market, official, clocks, universe):
    frozen=json.loads((data/"reports/phase3f_ledger_v1/ledger.json").read_text())
    instruments={i["instrument_id"]:i for i in frozen["instruments"]}
    named=[{"action":e["event_id"],"session":e["market_session"],"kind":e["basis"],"proven_sources":e["source_ids"],
            "cik":instruments.get(e["instrument_id"],{}).get("issuer_cik")}
           for e in frozen["events"] if any(s in e["event_id"] for s in ("ticker_change","merger","spinoff","groupon"))]
    for record in named:
        cik=record["cik"]
        day=date.fromisoformat(record["session"]) if record["session"] else None
        status={}
        for cur,mapped in links.items():
            matching=[r for r in mapped.values() if r["cik"]==cik]
            previous=max(d for d in clocks if d<cur)
            crosses=bool(day and previous<=day<clocks[cur]["cutoff"].date())
            status[str(cur)]={"event_crosses_bridge":crosses,"candidates":sorted({r["ticker"] for r in matching}),
                              "market_formation_issues":sum(r["cik"]==cik for r in market[clocks[cur]["decision_session"]].values()),
                              "verified_bridges_crossing_action":sum(r["grade"].startswith("verified_") and
                                   r["prior_report"]<=day<r["cutoff"].date() for r in matching) if day else 0}
        record["pilot"]=status
    retained_actions={}
    named_actions={"PFE":"spin_offs","VTRS":"spin_offs","GILD":"cash_mergers","CVX":"stock_mergers",
                   "TDOC":"stock_and_cash_mergers","CURI":"unit_splits"}
    for symbol,kind in named_actions.items():
        for scope in universe.actions.get(symbol,[]):
            for category,row in scope.events:
                day=action_date(row)
                if category!=kind or day is None or not date(2020,3,31)<=day<date(2020,11,30):
                    continue
                events={}
                for cur,mapped in links.items():
                    if not max(p for p in clocks if p<cur)<=day<clocks[cur]["cutoff"].date():
                        continue
                    events[str(cur)]={"verified_bridges":sum(r["ticker"]==symbol and r["grade"].startswith("verified_")
                                                            for r in mapped.values()),
                                      "candidate_bridges":sum(r["ticker"]==symbol for r in mapped.values())}
                retained_actions[(symbol,kind,day)]={"symbol":symbol,"kind":kind,"event_date":day,
                                                     "receipt_ids":scope.evidence,"pilot_windows":events}
    class_controls={
        "alphabet_separate_classes":("02079K107","02079K305"),
        "alibaba_depositary":("01609W102",),
        "near_name_fidelity_and_fiserv":("31620M106","337738108"),
        "agba_share_right_unit":("G0120M109","G0120M125","G0120M133"),
    }
    official_controls={label:{str(q):{c:sorted(book.get(c,[])) for c in codes} for q,book in official.items()}
                       for label,codes in class_controls.items()}
    depositary={str(q):sum(any(c[1]=="depositary" for c in choices) for choices in book.values()) for q,book in official.items()}
    explicit=set()
    for m in links.values():
        explicit.update(r["kind"] for r in m.values() if r["kind"].startswith("class ") and r["grade"].startswith("verified_"))
    return {"corporate_identity_controls":named,"archived_vendor_action_controls":list(retained_actions.values()),
            "official_list_controls":official_controls,"official_separately_identified_depositary_codes":depositary,
            "verified_explicit_share_classes":sorted(explicit),
            "matched_distinct_google_classes":{str(cur):{r["ticker"]:r["grade"] for r in m.values()
                                                       if r["ticker"] in {"GOOG","GOOGL"}} for cur,m in links.items()}}


def phase_files_total(*roots):
    return sum(p.stat().st_size for root in roots for p in root.rglob("*") if p.is_file())


def analyze(settings,policy,base,rows,clocks,bodies,normalized,raw,processed,reports,start):
    lists=registered_lists(bodies)
    universe,market,_,maps=phase_context(settings,rows,clocks,lists,policy)
    docs=json.loads((reports/"originals.json").read_text())
    plan=json.loads((reports/"mapping_plan.json").read_text())
    by_period,metrics=audit_sample(plan,docs["documents"],maps,lists,universe,policy)
    audited_candidate_route=metrics["unique_action_confirmed"]>=base["minimum_verified_identity_validation_cases"] and (
        metrics["unique_action_contradicted"]==0 and metrics["unique_action_explicit_classes_confirmed"]>0)
    admitted,mapping,verified_by_period,conflicts=make_admission(maps,by_period,audited_candidate_route)
    periods=sorted(clocks)
    local=settings.data_dir/"raw/sec_bulk/filings.zip"
    receipt=json.loads(local.with_suffix(".json").read_text())
    if digest_file(local)!=receipt["sha256"]:
        raise ValueError("Historical acceptance-time archive changed")
    with TemporaryDirectory(prefix="alpha8b-spill-") as scratch, TemporaryDirectory(dir=processed) as temporary, duckdb.connect(config={
            "threads":settings.storage.threads,"memory_limit":f"{settings.storage.memory_mib}MiB",
            "max_temp_directory_size":f"{settings.storage.temp_limit_mib}MiB","temp_directory":scratch,
            "preserve_insertion_order":False}) as db:
        stage=Path(temporary)
        _views(db,processed,normalized,periods)
        filings=dictionary_rows(db,"SELECT * FROM scoped_filings ORDER BY accession")
        if len(filings)!=len({r["accession"] for r in filings}):
            raise ValueError("Pilot holding archives contain duplicate accession keys")
        ciks=defaultdict(set)
        for f in filings:
            ciks[f["manager_cik"]].add(f["accession"])
        acceptance,_=submissions_metadata(local,ciks,set(),min(f["filed_on"] for f in filings),max(f["filed_on"] for f in filings))
        retained_clocks=pa.Table.from_pylist([{"accession":f["accession"],"manager_cik":f["manager_cik"],
                "report_period":f["report_period"],"acceptance_at":acceptance.get(f["accession"],{}).get("acceptance_at"),
                "submissions_member":acceptance.get(f["accession"],{}).get("source_member")} for f in filings])
        pq.write_table(retained_clocks,stage/"filing_clocks.parquet",compression="zstd")
        quality=filing_quality(db)
        edges=defaultdict(list)
        for item in dictionary_rows(db,"""WITH links AS (SELECT accession,manager_cik,manager_number FROM other_managers
                  UNION ALL SELECT accession,manager_cik,manager_number FROM included_managers)
                  SELECT l.* FROM links l JOIN scoped_filings f USING(accession)"""):
            edges[item["accession"]].append(item)
        risky=duplicate_additions(db)
        snapshots,stats=manager_snapshots(filings,acceptance,clocks,quality,edges,risky)
        report_counts,risks=reported_counts(db,filings,quality,acceptance,periods)
        risks["additions_with_conflicting_security_type_pairs"]=len(risky)
        if not mapping or any(p not in mapping for p in periods):
            raise ValueError("No stable advisory security coverage to measure")
        manager_metrics,features=position_coverage(db,snapshots,clocks,mapping,[],{},stage,
                                                   verified_by_period=verified_by_period,classify=issue_class)
        enriched=[]
        for row in features:
            period=row["report_period"]
            sid=row["security_id"]
            identity=admitted[period].get(sid)
            if identity is None:
                continue # A candidate shared between neighboring pairs can be admitted on only one.
            r={**row,"cusip":identity["cusip"],"mapping_route":identity["grade"],"issuer_cik":identity["cik"],
               "historical_ticker":identity["ticker"],"share_class":identity["kind"],"venue":identity["venue"],
               "matched_cover_sha256":identity["cover_sha256"],
               "momentum_formation_supported":identity["momentum"],"structurally_compatible_path_60":identity["path_60"],
               "dated_sector":approval_sector(identity["dated_sector"]["sic"]) if identity["dated_sector"] else None}
            enriched.append(r)
        pq.write_table(pa.Table.from_pylist(enriched),stage/"recovery_features.parquet",compression="zstd")
        output=processed/"pilot"
        if phase_files_total(raw,processed,reports)>policy["phase_persistent_max_bytes"]:
            raise ValueError("Phase 8B exceeds its persistent resource cap")
        output.mkdir(exist_ok=True)
        for artifact in stage.glob("*.parquet"):
            artifact.replace(output/artifact.name)
    join={}
    for current in sorted(maps):
        xs=[r for r in enriched if r["report_period"]==current]
        v=[r for r in xs if r["mapping_route"].startswith("verified_")]
        formed=[r for r in v if r["momentum_formation_supported"]]
        paths=[r for r in formed if r["structurally_compatible_path_60"]]
        join[str(current)]={"potential_formation_before_ownership_gate":len(maps[current]),
            "with_unique_advisory_name_before_audit":sum(len(item["advisory_codes"])==1 for item in maps[current].values()),
            "action_candidates_before_audit":sum(item["action_cusip"] is not None for item in maps[current].values()),
            "reported_breadth_rows_all_grades":len(xs),"verified_institutional_features":len(v),
            "verified_and_momentum":len(formed),"verified_and_momentum_and_compatible_path":len(paths),
            "optimistic_paths_if_all_action_candidates_were_admitted":sum(
                r["momentum_formation_supported"] and r["structurally_compatible_path_60"] and
                r["mapping_route"]!="advisory_name_only" for r in xs),
            "dated_sic_divisions_with_compatible_paths":sorted({r["dated_sector"] for r in paths if r["dated_sector"]}),
            "verified_ownership_observations_prior":sum(r["n_previous"] for r in v),
            "verified_ownership_observations_current":sum(r["n_current"] for r in v),
            "verified_breadth_moves_nonzero":sum(r["breadth_change"]!=0 for r in v),
            "source_route_counts":dict(Counter(r["mapping_route"] for r in xs))}
    checks={
        "stable_pilot_clocks":all(r["latest_admitted_acceptance"]<clocks[p]["cutoff"] for p,r in stats.items()),
        "manager_completeness":all(m["continuing_managers"]>=base["minimum_continuing_managers"] for m in manager_metrics),
        "independent_confirmed_controls":metrics["unique_original_issues_confirmed"]>=base["minimum_verified_identity_validation_cases"],
        "action_route_passes_independent_validation":audited_candidate_route,
        "verified_minimum_cross_section_each_date":all(r["verified_and_momentum_and_compatible_path"]>=base["minimum_marked_names"] for r in join.values()),
        "dated_sector_diversity":all(len(r["dated_sic_divisions_with_compatible_paths"])>=base["minimum_verified_sector_count"] for r in join.values()),
        "persistent_resources":phase_files_total(raw,processed,reports)<policy["phase_persistent_max_bytes"]}
    early_boundary=sum(count for reported,form,amend,count in normalized["2020q1"]["report_period_and_form_counts"]
                       if reported==str(periods[0]))
    output={"sample_metrics":metrics,"holdings":report_counts,"snapshot_counts":{str(k):v for k,v in stats.items()},
            "march_reporting_period_filings_in_boundary_archive":early_boundary,
            "unique_manager_ciks_scoped":len(ciks),"acceptance_metadata_rows":len(acceptance),"manager_change_counts":manager_metrics,
            "deduplication":risks,"joins":join,"control_results":special_checks(settings.data_dir,admitted,market,lists,clocks,universe),
            "cross_date_identifier_conflicts":conflicts,"expansion_checks":checks,"expansion_gate_passed":all(
                value for key,value in checks.items() if key!="action_route_passes_independent_validation"),
            "status":"structural_pilot_complete","development_outcome_rows_read":0,"holdout_outcome_rows_read":0,
            "historical_price_outcomes_accessed":False,"bulk_expansion_archives":0,
            "phase_persistent_bytes_before_reports":phase_files_total(raw,processed,reports),
            "available_disk_bytes":shutil.disk_usage(raw).free,
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),"financial_cost_usd":0}
    save_json(reports/"mapping_audit.json",{str(p):x for p,x in by_period.items()})
    save_json(reports/"mapping_ledger.json",{str(p):x for p,x in admitted.items()})
    save_json(reports/"pilot_results.json",output)
    return output
