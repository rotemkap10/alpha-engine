"""Point-in-time original MD&A similarity and scheduled long-only comparisons."""
from collections import Counter, defaultdict
from datetime import UTC, date, datetime, timedelta
from hashlib import sha256
from html import unescape
from math import log, sqrt
from pathlib import Path
from time import perf_counter
import gzip
import json
import re

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.features.ownership_archive import digest_file
from alpha_engine.features.phase6a_inputs import cited_universe
from alpha_engine.features.phase6b_text import tagged_day
from alpha_engine.features.phase9_price import COSTS, registry_hash, scope_terms
from alpha_engine.features.research_benchmark import disjoint_count
from alpha_engine.features.research_universe import BENCHMARKS, DEVELOPMENT, LOCK, grid
from alpha_engine.features.return_labels import Request, evaluate as price_evaluate, path_reasons, plan_window
from alpha_engine.features.source import MARKET_PROVIDER, RAW_BASIS
from alpha_engine.insider.text_compare import WORDS, extract
from alpha_engine.insider.text_pilot import read_body

HISTORICAL_PROXY = "sec_acceptance_proxy"


def load(path):
    return json.loads(path.read_text())


def trigram_counts(blocks):
    tokens = []
    seen = set()
    spans = []
    for block in blocks:
        if block.in_table_cell or block.navigation_link:
            continue
        words = tuple("0" if any(ch.isdigit() for ch in x) else x.casefold() for x in WORDS.findall(block.text))
        if not words or words in seen:
            continue
        seen.add(words)
        tokens.extend(words)
        spans.append([block.start,block.end])
    return Counter(zip(tokens,tokens[1:],tokens[2:])), len(tokens), spans


def similarity(left,right):
    if not left or not right:
        return None
    common = left.keys() & right.keys()
    # Every trigram occurs in one or both of these two already-available documents.
    shared = lambda count: 1+log(count)
    unique = lambda count: (1+log(count))*(1+log(3/2))
    norm = lambda terms: sqrt(sum((shared(v) if k in common else unique(v))**2
                                  for k,v in sorted(terms.items())))
    dot = sum(shared(left[k])*shared(right[k]) for k in sorted(common))
    return min(1.0,dot/(norm(left)*norm(right)))


def body_for(settings, raw, receipt):
    if "compressed_bytes" in receipt:
        with gzip.open(raw/receipt["file"],"rb") as f:
            data = f.read(9*1024**2+1)
        if len(data)>9*1024**2 or sha256(data).hexdigest()!=receipt["payload_sha256"]:
            raise ValueError("Phase 9 original failed content hash")
        return data
    return read_body(settings.data_dir/"raw/phase4d_text",receipt)


def gather_originals(reports, plan, *, local_only=False):
    result = dict(plan["local"])
    if local_only:
        return result
    with (reports/"text_capture.jsonl").open() as handle:
        for line in handle:
            if line.endswith("\n"):
                item = json.loads(line)
                if item["status"]=="observed":
                    result[item["accession"]] = item
    return result


def parse_member(settings,raw,receipt,meta):
    fields = ("cik","accession","form","period_end","document_url")
    if any(str(meta[key])!=str(receipt[key]) for key in fields):
        raise ValueError("Indexed filing differs from archived source receipt")
    html = body_for(settings,raw,receipt).decode("utf-8",errors="replace")
    tags, extracted = extract(html,meta["form"])
    mda = extracted["md_and_a"]
    doc_cik = tags.get("dei:entitycentralindexkey","")
    doc_date = tagged_day(tags.get("dei:documentperiodenddate"))
    fy = tags.get("dei:documentfiscalyearfocus","")
    slot = tags.get("dei:documentfiscalperiodfocus")
    is_meta = (doc_cik.isdecimal() and int(doc_cik)==meta["cik"] and doc_date is not None and
               str(doc_date)==meta["period_end"] and tags.get("dei:documenttype")==meta["form"])
    m = {"accession":meta["accession"],"fiscal_year":int(fy) if fy.isdecimal() else None,
         "fiscal_slot":slot,"source_clock":meta["acceptance_at"],"retrieved_at":receipt["retrieved_at"],
         "document_url":meta["document_url"],"payload_sha256":receipt["payload_sha256"],"is_meta":is_meta,
         "mda_status":mda["status"],"source_period_end":str(doc_date) if doc_date else None,
         "words":0,"heading_span":None,"next_heading_span":None,"included_spans":[]}
    if mda["status"]!="extracted":
        return m,Counter()
    gram,words,spans = trigram_counts(mda["blocks"])
    m.update(words=words,heading_span=[mda["heading"].start,mda["heading"].end],
             next_heading_span=[mda["next_heading"].start,mda["next_heading"].end],included_spans=spans)
    return m,gram


def compare_documents(settings,raw,pairs,originals,metadata):
    by_company = defaultdict(list)
    for a,b in sorted(pairs):
        by_company[metadata[b]["cik"]].append((a,b))
    results = {}
    documents = {}
    for _, group in sorted(by_company.items()):
        docs = {}
        for accession in sorted({k for pair in group for k in pair}):
            if accession in originals:
                docs[accession] = parse_member(settings,raw,originals[accession],metadata[accession])
                documents[accession] = docs[accession][0]
        for prior,current in group:
            if prior not in docs or current not in docs:
                continue
            a,x = docs[prior]
            b,y = docs[current]
            expected = {"Q1","Q2","Q3"} if metadata[current]["form"]=="10-Q" else {"FY"}
            fiscal = a["is_meta"] and b["is_meta"] and a["fiscal_slot"]==b["fiscal_slot"] and a["fiscal_slot"] in expected
            if a["fiscal_year"] is not None and b["fiscal_year"] is not None:
                fiscal = fiscal and b["fiscal_year"]-a["fiscal_year"]==1
            ok_sections = min(a["words"],b["words"])>=100 and a["payload_sha256"]!=b["payload_sha256"]
            status = ("fiscal_period_or_source_tags_unresolved" if not fiscal else
                      "section_missing_or_fewer_than_100_words" if not ok_sections else "validated")
            score = similarity(x,y) if status=="validated" else None
            results[(prior,current)] = {"prior_accession":prior,"current_accession":current,"text_stability":score,
                                        "text_drift":1-score if score is not None else None,
                                        "status":status,"cik":metadata[current]["cik"],
                                        "form":metadata[current]["form"],"period_end":metadata[current]["period_end"],
                                        "min_words":min(a["words"],b["words"])}
    return results, documents


def sample_for_review(results, documents, metadata, store):
    """Select validation cases by year/form, then include both score and length tails."""
    salt = lambda p: sha256(f"phase9.text.audit:{p[1]}".encode()).digest()
    by_form = defaultdict(list)
    candidates = [(pair,r) for pair,r in results.items() if r["status"]=="validated"]
    for pair,r in candidates:
        by_form[(r["period_end"][:4],r["form"])].append(pair)
    baseline = []
    for _, items in sorted(by_form.items()):
        baseline.extend(sorted(items,key=salt)[:4])
    reserved = []
    for _, key in (("words",lambda item:item[1]["min_words"]),("similarity",lambda item:item[1]["text_stability"])):
        ranked = [p for p,_ in sorted(candidates,key=lambda item:(key(item),salt(item[0])))]
        reserved.extend(ranked[:3]+ranked[-3:])
    bad_cases = sorted([p for p,r in results.items() if r["status"]!="validated"],key=salt)
    sequence = list(dict.fromkeys(reserved+bad_cases[:8]+baseline+sorted(results,key=salt)))[:40]
    forms = store.query("""
       SELECT cik,form,period_end,filed_date,accession FROM filings WHERE provider='sec'
       AND form IN ('10-K/A','10-Q/A') AND filed_date<? AND cik IN (SELECT unnest(?::BIGINT[]))
       ORDER BY filed_date, accession
    """,[LOCK,sorted({metadata[p[1]]["cik"] for p in sequence})])
    dates = {(metadata[p[1]]["cik"],metadata[p[1]]["period_end"]) for p in sequence}
    excluded = sorted(forms,key=lambda r:((r["cik"],str(r["period_end"])) not in dates,
                                          sha256(r["accession"].encode()).digest()))[:8]
    if any(r["accession"] in documents for r in excluded):
        raise ValueError("An amended report entered the original-pair feature")
    return sequence, excluded


def opening_excerpt(html,span):
    if span is None:
        return ""
    fragment = html[span[0]:span[1]]
    fragment = re.sub(r"</?(?:span|font|b|i|em|strong|u|a|ix:nonnumeric|ix:nonfraction)\b[^>]*>","",
                      fragment,flags=re.I)
    return unescape(re.sub(r"<[^>]*>"," ",fragment))


def verified_in_source(html, meta, details):
    """Read independent SEC tag slices and verify actual opening/closing heading spans."""
    shadow = defaultdict(set)
    name = re.compile(r"\bname\s*=\s*[\"']dei:(entitycentralindexkey|documentperiodenddate|documenttype|documentfiscalperiodfocus|documentfiscalyearfocus)[\"']",re.I)
    stack = []
    for tag in re.finditer(r"<(/?)ix:nonnumeric\b([^>]*)>",html,re.I):
        if not tag[1]:
            claimed = name.search(tag[2])
            stack.append((claimed[1].lower() if claimed else None,tag.end()))
        elif stack:
            field,start = stack.pop()
            if field:
                payload = html[start:tag.start()]
                flat = " ".join(unescape(re.sub(r"<[^>]*>","",payload)).split())
                if flat:
                    shadow[field].add(flat)
    cik = str(meta["cik"])
    source_periods = {str(tagged_day(x)) for x in shadow["documentperiodenddate"]}
    ciks = {str(int(x)) for x in shadow["entitycentralindexkey"] if x.isdecimal()}
    fiscal = shadow["documentfiscalperiodfocus"]
    ok = (ciks=={cik} and source_periods=={meta["period_end"]} and shadow["documenttype"]=={meta["form"]})
    h,n = details["heading_span"],details["next_heading_span"]
    opening = closing = ""
    prose = ""
    source_words = 0
    section = None
    if h and n:
        opening = " ".join(opening_excerpt(html,[h[0],min(h[0]+2800,n[0])]).split())
        closing = " ".join(opening_excerpt(html,[n[0],min(n[0]+1200,len(html))]).split())
        item = "7" if meta["form"]=="10-K" else "2"
        start_ok = re.match(fr"ITEM\s*{item}\b",opening,re.I) and re.search(r"MANAGEMENT.{0,6}DISCUSSION\s+AND\s+ANALYSIS",
                                                                           opening[:320],re.I)
        end_ok = re.match(r"(?:ITEM\s*\d+[A-C]?\b|PART\s+(?:I|II)\b)",closing,re.I)
        middle = details["included_spans"]
        if middle:
            prose = " ".join(opening_excerpt(html,middle[len(middle)//2]).split())
            source_words = sum(len(WORDS.findall(opening_excerpt(html,span))) for span in middle)
        section = bool(start_ok and end_ok and h[0]<n[0] and all(h[0]<=x<=y<=n[0] for x,y in middle))
    return {"same_cik_form_period_by_source_tags":ok,"fiscal_slot_by_source_tags":sorted(fiscal),
            "fiscal_year_by_source_tags":sorted(shadow["documentfiscalyearfocus"]),
            "section_boundary_from_original":section,
            "source_words_in_prose_spans":source_words,
            "opening_excerpt":opening[:260],"ending_excerpt":closing[:200],"interior_excerpt":prose[:260]}


def audit_sources(settings,reports,raw,results,documents,originals,metadata,store):
    sample, amendments = sample_for_review(results,documents,metadata,store)
    evidence = []
    agreement = 0
    adjudicated = 0
    for pair in sample:
        expected = {"FY"} if metadata[pair[1]]["form"]=="10-K" else {"Q1","Q2","Q3"}
        reads = [verified_in_source(body_for(settings,raw,originals[k]).decode("utf-8",errors="replace"),
                                    metadata[k],documents[k]) for k in pair]
        slots = [set(x["fiscal_slot_by_source_tags"]) for x in reads]
        years = [x["fiscal_year_by_source_tags"] for x in reads]
        source_fiscal = (all(x["same_cik_form_period_by_source_tags"] for x in reads)
                         and slots[0]==slots[1] and len(slots[0])==1 and slots[0]<=expected)
        if all(len(x)==1 and x[0].isdecimal() for x in years):
            source_fiscal = source_fiscal and int(years[1][0])-int(years[0][0])==1
        structural = [x["section_boundary_from_original"] for x in reads]
        assessment = None
        if not source_fiscal or None not in structural:
            assessment = (source_fiscal and all(structural) and min(x["source_words_in_prose_spans"] for x in reads)>=100 and
                          documents[pair[0]]["payload_sha256"]!=documents[pair[1]]["payload_sha256"])
        agrees = None if assessment is None else assessment==(results[pair]["status"]=="validated")
        if agrees is not None:
            adjudicated += 1
            agreement += int(agrees)
        evidence.append({"prior":pair[0],"current":pair[1],"form":metadata[pair[1]]["form"],
                         "range_end":metadata[pair[1]]["period_end"],"independent_source_checks":reads,
                         "agrees_with_pipeline":agrees})
    save_json(reports/"text_blinded_source_checks.json",{"sample":evidence,"amendment_negative_controls":amendments})
    return {"sampled":len(sample),"adjudicated":adjudicated,"agreed":agreement,
            "unadjudicated":len(sample)-adjudicated,"independent_human_reviews":0,
            "agreement":agreement/adjudicated if adjudicated else None,
            "passed":adjudicated>=25 and agreement/adjudicated>=.90 if adjudicated else False,
            "amendment_negative_controls":len(amendments),
            "method":"Independent source tags and original heading spans. The evidence omits similarity values."}


def supports(rows,calendar,floor):
    days = sorted({r["event"] for r in rows})
    by_date = Counter(r["event"] for r in rows if r["path_60"])
    keep = [d for d in days if by_date[d]>=floor]
    selected = [r for r in rows if r["event"] in keep]
    return {"qualified_dates":keep,"count":len(keep),
            "distinct_compatible_issuers":len({r["cik"] for r in selected if r["path_60"]}),
            "disjoint_holds":disjoint_count(plan_window(calendar,d,60) for d in keep),
            "formation_observations":len(selected),"compatible_observations":sum(r["path_60"] for r in selected)}


def stage_data(settings,reports,raw,*,local_only=False):
    plan = load(reports/"text_plan.json")
    if plan["registry_sha256"]!=registry_hash():
        raise ValueError("Text policy differs from frozen plan")
    if plan["matrix_sha256"]!=digest_file(settings.data_dir/"reports/phase5d/development_features_3000.parquet"):
        raise ValueError("Phase 5D market predictor matrix changed")
    inputs = load(reports/"text_formation.json")
    assignments,metadata = inputs["assignments"],inputs["metadata"]
    originals = gather_originals(reports,plan,local_only=local_only)
    pairs = {tuple(r["pair"]) for r in assignments if r["pair"]}
    results,documents = compare_documents(settings,raw,pairs,originals,metadata)
    formation = []
    for r in assignments:
        pair = tuple(r["pair"]) if r["pair"] else None
        p = results.get(pair)
        if not p or p["status"]!="validated":
            continue
        prior,current = [metadata[x] for x in pair]
        at,cut = datetime.fromisoformat(current["acceptance_at"]),datetime.fromisoformat(r["cutoff"])
        if not datetime.fromisoformat(prior["acceptance_at"])<at<cut:
            raise ValueError("A future filing entered the frozen formation")
        formation.append({"event":date.fromisoformat(r["decision_session"]),"security_id":r["security_id"],"cik":r["cik"],
                          "path_60":r["path_60"],"momentum":r["raw_252_21_price_momentum"],
                          "text_stability":p["text_stability"],"prior_accession":pair[0],"current_accession":pair[1],
                          "decision_at":datetime.fromisoformat(r["decision_at"]),"cutoff":cut,
                          "acceptance_at":at,"availability_basis":HISTORICAL_PROXY})
    return formation, results, documents, originals, metadata


def preview(settings,reports,raw,*,local_only=False):
    start = perf_counter()
    formation,results,_,originals,_ = stage_data(settings,reports,raw,local_only=local_only)
    calendar = grid(DEVELOPMENT-timedelta(days=15),LOCK)
    return {"applicable_originals_available":len(originals),"pairs_both_documents":len(results),
            "validated_pairs":sum(r["status"]=="validated" for r in results.values()),
            "formal":supports(formation,calendar,100),"descriptive":supports(formation,calendar,30),
            "runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}


def audit(settings,reports,raw):
    start = perf_counter()
    formation,results,documents,originals,metadata = stage_data(settings,reports,raw)
    calendar = grid(DEVELOPMENT-timedelta(days=15),LOCK)
    formal = supports(formation,calendar,100)
    descriptive = supports(formation,calendar,30)
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        quality = audit_sources(settings,reports,raw,results,documents,originals,metadata,store)
    tier = "formal" if formal["count"]>=8 and formal["disjoint_holds"]>=8 else (
        "descriptive" if descriptive["count"]>=12 and descriptive["disjoint_holds"]>=6 and
        descriptive["distinct_compatible_issuers"]>=100 else "blocked")
    if not quality["passed"]:
        tier = "blocked"
    disposition = {"coverage_tier":tier,"formal":formal,"descriptive":descriptive,"source_quality":quality,
                   "compared_pairs":len(results),"validated_pairs":sum(r["status"]=="validated" for r in results.values()),
                   "validated_unique_filing_issuers":len({r["cik"] for r in results.values() if r["status"]=="validated"}),
                   "pair_status_counts":dict(Counter(x["status"] for x in results.values())),
                   "matched_monthly_formations":len(formation),"matched_compatible_monthly_formations":
                   sum(r["path_60"] for r in formation),
                   "carry_forward_duplicate_filing_pair_observations":len(formation)-len({
                       (r["cik"],r["prior_accession"],r["current_accession"]) for r in formation}),
                   "by_date":{str(d):[sum(r["event"]==d for r in formation),sum(r["event"]==d and r["path_60"] for r in formation)]
                              for d in sorted({r["event"] for r in formation})},
                   "historical_numerical_outcomes_read":0,"runtime_seconds":round(perf_counter()-start,3),
                   "peak_rss_bytes":peak_rss_bytes()}
    staging = reports/"text_scored_roster.tmp.parquet"
    pq.write_table(pa.Table.from_pylist(formation),staging,compression="zstd")
    dest = reports/"text_scored_roster.parquet"
    pins = {"registry":registry_hash(),"predictor_roster":digest_file(staging),
            "sources":digest_file(reports/"text_capture.jsonl"),"text_plan":digest_file(reports/"text_plan.json"),
            "text_formation":digest_file(reports/"text_formation.json"),
            "text_source_checks":digest_file(reports/"text_blinded_source_checks.json")}
    pin = reports/"text_score_pin.json"
    if pin.exists() and load(pin)!=pins:
        staging.unlink()
        raise ValueError("Text study roster changed on replay")
    staging.replace(dest)
    save_json(pin,pins)
    save_json(reports/"text_coverage.json",disposition)
    pq.write_table(pa.Table.from_pylist(list(results.values())),reports/"text_pair_scores.parquet",compression="zstd")
    with gzip.open(reports/"text_section_spans.json.gz","wt",encoding="utf-8") as f:
        json.dump(documents,f,separators=(",",":"))
    return disposition


def allocate(rows):
    """Similarity and momentum ranks always use the marked and unmarked formation names together."""
    from alpha_engine.features.linear_metrics import top_weights
    from alpha_engine.features.regimes import ranks
    outcome = []
    for day in sorted({r["event"] for r in rows}):
        group = sorted([r for r in rows if r["event"]==day],key=lambda r:r["security_id"])
        m = np.array([r["momentum"] for r in group])
        s = np.array([r["text_stability"] for r in group])
        percentile = lambda values: (ranks(values)+.5)/len(values)-.5
        score = .75*percentile(m)+.25*percentile(s)
        weights = (np.full(len(group),1/len(group)),top_weights(m,.2),top_weights(s,.2),top_weights(score,.2))
        for i,r in enumerate(group):
            outcome.append({**r,"composite":float(score[i]),**{"weight_"+key:float(w[i]) for key,w in zip("ABCD",weights)}})
    return outcome


def matched_exposure(store,rows,calendar,universe):
    """Compute comparable predecision exposure from dated raw closes on every arm."""
    days, _, ix = calendar
    span_by_key = {}
    for row in rows:
        event,sid = row["event"],row["security_id"]
        t = ix[event]
        if t<61:
            continue
        first,anchor = days[t-61],days[t-1]
        span = universe.identity(sid,first,event)
        if not span or scope_terms(universe,span.symbol,span.cik,first,anchor,formation=True):
            continue
        span_by_key[(sid,event)] = days[t-61:t]
    keys = [{"issue":sid,"event":event,"first":window[0],"anchor":window[-1]}
            for (sid,event),window in span_by_key.items()]
    benchmark = BENCHMARKS["IWM"]
    for event in sorted({r["event"] for r in keys}):
        t = ix[event]
        keys.append({"issue":benchmark,"event":event,"first":days[t-61],"anchor":days[t-1]})
    store.db.register("phase9_text_exposure",pa.Table.from_pylist(keys))
    try:
        observations = store.db.execute("""
            SELECT k.issue,k.event,p.session,p.close FROM phase9_text_exposure k JOIN daily_prices p
              ON p.security_id=k.issue AND p.session BETWEEN k.first AND k.anchor AND p.session<k.event
            WHERE p.session<? AND p.provider=? AND p.adjustment=? AND p.currency='USD'
              AND p.close>0 AND isfinite(p.close) AND p.volume>0 AND isfinite(p.volume) AND p.payload_sha256 IS NOT NULL
        """,[LOCK,MARKET_PROVIDER,RAW_BASIS]).fetchall()
    finally:
        store.db.unregister("phase9_text_exposure")
    by_window = defaultdict(dict)
    for sid,event,day,close in observations:
        by_window[sid,event][day] = close
    def returns(data, window):
        return np.diff(np.log([data.get(d,np.nan) for d in window]))
    exposures = {}
    for row in rows:
        key = row["security_id"],row["event"]
        beta = volatility = None
        if window := span_by_key.get(key):
            a = returns(by_window[key],window)
            b = returns(by_window[benchmark,key[1]],window)
            if len(a)==60 and np.isfinite(a).all() and np.isfinite(b).all() and b.var()>0:
                beta = float(np.cov(a,b)[0,1]/np.var(b,ddof=1))
                volatility = float(np.std(a,ddof=1)*np.sqrt(252.))
        exposures[key] = {"beta_iwm_60":beta,"realized_volatility_60":volatility}
    return exposures


def text_outcomes(store,rows,calendar,universe):
    keys = {(r["security_id"],r["event"]) for r in rows}
    baseline = store.path.parent.parent/"reports/phase5d/development_features_3000.parquet"
    structural = {(r["security_id"],r["decision_session"]):r for r in pq.read_table(
        baseline, columns=["security_id","decision_session","identity_accessions","standard_path_flags_json"],
        use_threads=False).to_pylist() if (r["security_id"],r["decision_session"]) in keys}
    requests = []
    requested = []
    outcomes = {}
    for r in rows:
        sid,day = r["security_id"],r["event"]
        w = plan_window(calendar,day,60)
        if not w.mature:
            raise ValueError("An immature outcome survived text registration")
        source = structural[(sid,day)]
        flags = json.loads(source["standard_path_flags_json"])["60"]
        why = sorted(set(flags["IWM"])|set(flags["SPY"]))
        if r["path_60"] != (not why):
            raise ValueError("Structural path disagrees with Phase 5D archived pair flags")
        if why:
            outcomes[(sid,day)] = {"status":"structurally_censored","reasons":why}
        else:
            a = next((s for s in universe.intervals[sid] if
                      [s.first.accession,s.last.accession]==source["identity_accessions"] and s.brackets(day,w.exit)),None)
            if not a:
                raise ValueError("Existing 60-session identity interval no longer reconciles")
            legs = (universe.leg(sid,a.symbol,w,interval=a),universe.leg(BENCHMARKS["IWM"],"IWM",w))
            req = Request(w,*legs,"split_adjusted_price",round_trip_bps=COSTS)
            if path_reasons(req):
                raise ValueError("Existing 60-session IWM request no longer reconciles")
            requested.append((sid,day))
            requests.append(req)
    for key, result in zip(requested,price_evaluate(store,requests,registered_windows=requests),strict=True):
        detail = {"status":result["status"]}
        if result["status"]=="observed":
            detail.update(asset=result["asset"],iwm=result["benchmark"],relative=result["excess"],
                          mark_digests=[x["payload_sha256"] for x in result["marks"]])
        else:
            detail["reasons"] = result.get("reasons",list(map(str,result.get("missing_marks",[]))))
        outcomes[key] = detail
    return [{**r,**outcomes[(r["security_id"],r["event"])],
             "maturity":plan_window(calendar,r["event"],60).maturity} for r in rows]


def text_summaries(rows,calendar):
    from alpha_engine.features.phase6a_metrics import weighted_effect
    from alpha_engine.features.study_stats import BlockInference, day_groups, finite_correlation

    weights = {k:np.array([r["weight_"+k] for r in rows]) for k in "ABCD"}
    asset = np.array([r.get("asset",np.nan) for r in rows])
    excess = np.array([r.get("relative",np.nan) for r in rows])
    market = np.array([r.get("iwm",np.nan) for r in rows])
    beta = np.array([r["beta_iwm_60"] if r["beta_iwm_60"] is not None else np.nan for r in rows])
    vol = np.array([r["realized_volatility_60"] if r["realized_volatility_60"] is not None else np.nan for r in rows])
    sessions = np.array([calendar[2][r["event"]] for r in rows])
    _, issuers = np.unique([r["cik"] for r in rows],return_inverse=True)
    priced = np.isfinite(excess)
    size = len(calendar[0])
    signed = defaultdict(list)
    market_dates = []
    losses, score_ics = defaultdict(Counter), defaultdict(list)
    common = []
    for d,full in day_groups(sessions,np.ones(len(sessions),bool)):
        have = full[priced[full]]
        if not all(weights[k][have].sum()>0 for k in "ABCD"):
            continue
        common.append(d)
        market_dates.append({"decision":calendar[0][d],"ranked_formation":len(full),"priced":len(have)})
        for arm,w in weights.items():
            a = w[have]/w[have].sum()
            chosen = have[a>0]
            expo = lambda x: float(w[full[np.isfinite(x[full])]]@x[full[np.isfinite(x[full])]]/
                                   w[full[np.isfinite(x[full])]].sum()) if w[full[np.isfinite(x[full])]].sum()>0 else None
            r = {"absolute":float(a@asset[have]),"relative":float(a@excess[have]),"iwm":float(a@market[have]),
                 "unpriced_before_mark_weight":float(1-w[have].sum()),"before_mark_beta":expo(beta),
                 "before_mark_volatility":expo(vol),"priced_selections":len(chosen),
                 "before_mark_beta_weight_covered":float(w[full[np.isfinite(beta[full])]].sum()),
                 "before_mark_vol_weight_covered":float(w[full[np.isfinite(vol[full])]].sum())}
            for bp in COSTS:
                fee=bp/10000
                r[f"fraction_positive_{bp}"] = float(a@(asset[have]>fee))
                r[f"fraction_loss_10pct_{bp}"] = float(a@(asset[have]-fee<=-.1))
                r[f"basket_positive_{bp}"] = float(r["absolute"]>fee)
            signed[arm].append(r)
        for arm,col in (("B","momentum"),("C","text_stability"),("D","composite")):
            rho = finite_correlation(np.array([rows[i][col] for i in have]),excess[have],rank=True)
            if rho is not None:
                score_ics[arm].append(rho)
    if not common:
        raise ValueError("Zero fully priceable text comparisons")
    arm_stats = {}
    for arm, daily in signed.items():
        def mean(key):
            values = [x[key] for x in daily if x[key] is not None]
            return float(np.mean(values)) if values else None
        costs = {str(bp):{"net_absolute":mean("absolute")-bp/10000,"net_iwm_relative":mean("relative")-bp/10000,
                          "positive_return_frequency":mean(f"fraction_positive_{bp}"),
                          "basket_positive_return_frequency":mean(f"basket_positive_{bp}"),
                          "severe_loss_frequency":mean(f"fraction_loss_10pct_{bp}")} for bp in COSTS}
        arm_stats[arm] = {"gross_absolute":mean("absolute"),"gross_iwm_relative":mean("relative"),"gross_iwm":mean("iwm"),
                          "equal_date_rank_ic":float(np.mean(score_ics[arm])) if score_ics[arm] else None,
                          "rank_ic_dates":len(score_ics[arm]),
                          "average_pre_mark_weight_censored":mean("unpriced_before_mark_weight"),
                          "pre_mark_beta_iwm_60":mean("before_mark_beta"),
                          "beta_weight_covered":mean("before_mark_beta_weight_covered"),
                          "pre_mark_annualized_volatility_60":mean("before_mark_volatility"),
                          "volatility_weight_covered":mean("before_mark_vol_weight_covered"),
                          "position_date_selections_priced":int(sum(x["priced_selections"] for x in daily)),
                          "cost_stresses":costs}
    policy = {"bootstrap_seed":20260902,"block_bootstrap_replicates":999,"minimum_inference_dates":6,
              "minimum_inference_issuers":20,"minimum_inference_horizon_blocks":3}
    boot = BlockInference(policy,np.arange(min(sessions),size),int(issuers.max())+1)
    allow = np.isin(sessions,common)
    def comparison(lhs,rhs):
        def norm(ix):
            a,b=weights[lhs][ix],weights[rhs][ix]
            return (a/a.sum(),b/b.sum()) if a.sum() and b.sum() else None
        effect = weighted_effect(np.where(allow,excess,np.nan),sessions,issuers,size,norm)
        def evaluate_selection(selection,length):
            value = boot.summarize(effect,selection,length)
            value.pop("nominal_p")
            return value
        all_rows = np.ones(size,bool)
        subsets = {str(y):np.asarray([d.year==y for d in calendar[0]]) for y in (2020,2021,2022)}
        subsets["excluding_covid_shock_window"] = np.asarray([not date(2020,2,24)<=d<=date(2020,6,30) for d in calendar[0]])
        subsets["excluding_2022"] = np.asarray([d.year!=2022 for d in calendar[0]])
        return {"block_60":evaluate_selection(all_rows,60),"block_120":evaluate_selection(all_rows,120),
                "temporal":{k:evaluate_selection(v,60) for k,v in subsets.items()}}
    return arm_stats,comparison("D","B"),comparison("D","A"),market_dates


def evaluate(settings,reports,raw):
    start=perf_counter()
    coverage=load(reports/"text_coverage.json")
    if coverage["coverage_tier"]=="blocked":
        raise ValueError("Text coverage or original-source validation gate did not pass")
    roster = reports/"text_scored_roster.parquet"
    pins = {"registry":registry_hash(),"predictor_roster":digest_file(roster),
            "sources":digest_file(reports/"text_capture.jsonl"),"text_plan":digest_file(reports/"text_plan.json"),
            "text_formation":digest_file(reports/"text_formation.json"),
            "text_source_checks":digest_file(reports/"text_blinded_source_checks.json")}
    if pins!=load(reports/"text_score_pin.json"):
        raise ValueError("Frozen text cohort or sources changed")
    selected = {date.fromisoformat(d) for d in coverage[coverage["coverage_tier"]]["qualified_dates"]}
    rows = allocate([r for r in pq.read_table(roster).to_pylist() if r["event"] in selected])
    calendar = grid(DEVELOPMENT-timedelta(days=15),LOCK)
    universe = cited_universe(settings)
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        exposures=matched_exposure(store,rows,calendar,universe)
        outcomes=text_outcomes(store,rows,calendar,universe)
    for r in outcomes:
        r.update(exposures[(r["security_id"],r["event"])])
    arms,primary,broad,dates = text_summaries(outcomes,calendar)
    est = primary["block_60"]
    lower = (est.get("interval_95") or [-np.inf])[0]
    advances = (coverage["coverage_tier"]=="formal" and est["effect"]>=.0075 and lower>0 and
                sum((primary["temporal"][str(y)]["effect"] or 0)>0 for y in (2020,2021,2022))>=2)
    schema = pa.Table.from_pylist([r for r in outcomes if r["status"]=="observed"][:25]).schema
    schema=schema.append(pa.field("reasons",pa.list_(pa.string())))
    pq.write_table(pa.Table.from_pylist(outcomes,schema=schema),reports/"text_outcomes.parquet",compression="zstd")
    result = {"coverage_tier":coverage["coverage_tier"],"date_counts":dates,"arms":arms,
              "primary_D_minus_B":primary,"D_minus_equal_weight":broad,
              "historical_outcome_observations":sum(r["status"]=="observed" for r in outcomes),
              "status_counts":dict(Counter(r["status"] for r in outcomes)),
              "censor_reasons":dict(Counter(x for r in outcomes for x in r.get("reasons",[]))),
              "maximum_maturity":max(r["maturity"] for r in outcomes),"text_feature_advances":bool(advances),
              "holdout_outcomes_read":0,"runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes()}
    save_json(reports/"text_results.json",result)
    return result
