"""Assemble source-linked candidates and update strictly prospective paper decisions."""
from collections import Counter,defaultdict
from datetime import UTC,date,datetime,timedelta
from decimal import Decimal
from pathlib import Path
from time import perf_counter
import json
import re

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.features.conditional_paths import save_json
from alpha_engine.insider.rules import NY

from .agreements import analyze
from .capture import ITEM,open_space
from .context import Context,MIN_DOLLAR,clock,paper_windows
from .journal import Journal,digest

ROUND_TRIP_BPS=75
BENCHMARK="IWM"


def materiality(terms,finance,direction="unverified"):
    revenue=finance.get("usd",{}).get("ttm_revenue")
    ratios=[]
    if revenue and revenue>0:
        for row in terms:
            if row["currency"]=="USD" and row["kind"] in ("stated_total","guaranteed_minimum","maximum_potential"):
                ratios.append({"term":row["kind"],"contract_amount_to_historical_ttm_revenue":float(Decimal(row["amount"])/Decimal(str(revenue))),
                               "amount_source":row["source"],"basis":"quoted amount divided by historical twelve-month revenue, no annualization"})
    return {"economic_materiality":"manual_confirmation_required" if ratios else "unknown",
            "comparison_basis":"commitment scale only, issuer is purchaser" if direction=="issuer_buys_or_procures" else "scale only, revenue direction and terms need independent confirmation",
            "comparisons":ratios}


def previous_items(context,candidate):
    accepted=clock(candidate.get("acceptance_at"))
    if not accepted:
        return []
    return context.db.query("""SELECT accession,acceptance_at,document_url FROM filings
      WHERE cik=? AND provider='sec' AND form IN ('8-K','8-K/A') AND acceptance_at<? AND acceptance_at>?
      AND retrieved_at<=? AND regexp_matches(coalesce(items,''),'(^|[^0-9])1[.]01([^0-9]|$)')
      ORDER BY acceptance_at DESC LIMIT 10""",[candidate["cik"],accepted,accepted-timedelta(days=120),context.cutoff])


def dissent(candidate):
    terms=candidate.get("terms",{})
    known=lambda k:terms.get(k,{}).get("status") not in (None,"unknown")
    result=["Verify whether prior disclosures or commercial expectations already included these terms.",
            "A limited observable price reaction cannot establish whether the agreement is priced in."]
    if not known("guaranteed_minimum"):
        result.append("Minimum enforceable purchase volume or revenue is unresolved.")
    if any(known(k) for k in ("capital_requirements","financing_requirements")):
        result.append("Read the cited financing and capital clauses for capacity, cash use or potential dilution.")
    if known("conditional_payments") or known("maximum_potential"):
        result.append("Conditional amounts may be earned only after milestones or firm orders.")
    if not known("new_or_replacement"):
        result.append("The agreement could replace existing business or extend previously disclosed commitments.")
    if not known("revenue_recognition"):
        result.append("The revenue recognition schedule and incremental operating margin are unresolved.")
    else:
        result.append("Confirm that reported recognition applies to this agreement and each performance obligation.")
    return result


def competitive_fingerprint(candidate):
    words=re.findall(r"[a-z0-9]+",candidate.get("economic_normalized_text",""))
    return set(zip(words,words[1:],words[2:]))


def score_candidate(row,root,context,prior,mode,discovered_at):
    candidate=analyze(row,root)
    observed=clock(candidate.get("first_local_observation"))
    accepted=clock(candidate.get("acceptance_at"))
    if any(t>context.cutoff for t in (observed,accepted) if t):
        raise ValueError("Original filing or observations postdate the evidence cutoff")
    default_key=f"{row['cik']}:{row['accession']}"
    candidate.update(event_id=default_key,discovery_at=discovered_at,information_cutoff=context.cutoff,mode=mode,
                     benchmark=BENCHMARK,round_trip_bps=ROUND_TRIP_BPS,paper_windows=None,research_decision="unevaluable")
    peers=[p for p in prior if p["cik"]==candidate["cik"] and p.get("item_1_01") is True and p.get("economic_fingerprint")]
    same=next((p for p in peers if p["accession"]==candidate["accession"]),None)
    if same:
        candidate["first_local_observation"]=min(same["first_local_observation"],str(candidate["first_local_observation"]))
    if candidate.get("economic_fingerprint"):
        exact=next((p for p in peers if p["accession"]!=candidate["accession"] and
                    p["economic_fingerprint"]==candidate["economic_fingerprint"]),None)
        if exact:
            return {**candidate,"research_decision":"rejected","reasons":["same_issuer_same_normalized_economic_text"],
                    "duplicates_event_id":exact["event_id"]}
        left=competitive_fingerprint(candidate)
        matches=[]
        for p in peers:
            if p["accession"]==candidate["accession"] or not left:
                continue
            right=competitive_fingerprint(p)
            overlap=len(left&right)/len(left|right) if right else 0.
            if overlap>=.82:
                matches.append({"event_id":p["event_id"],"accession":p["accession"],"trigram_similarity":overlap})
        if matches:
            candidate["possible_duplicate_prior_records"]=matches
    if candidate["filing_status"]=="rejected":
        return {**candidate,"research_decision":"rejected"}
    if candidate["filing_status"]=="unevaluable":
        return candidate
    identity=context.identity(candidate["cik"],candidate["symbols"])
    candidate["identity"]=identity
    if not accepted:
        return {**candidate,"reasons":[*candidate["reasons"],"original_acceptance_clock_unavailable"]}
    candidate["prior_item_1_01_accessions_for_comparison"]=previous_items(context,candidate)
    candidate["financial_context"]=context.finance(candidate["cik"])
    direction=candidate["agreement_direction"]["status"]
    candidate["materiality"]=materiality(candidate["amounts"],candidate["financial_context"],direction)
    candidate["market_context"]=context.market(identity,accepted)
    market=candidate["market_context"]
    if identity["status"]!="eligible_identity":
        return {**candidate,"reasons":[*candidate["reasons"],identity["status"]]}
    if market["status"]!="eligible_market":
        return {**candidate,"reasons":[*candidate["reasons"],market["status"]]}
    if market["latest_close"]<5 or market["median_20_session_dollar_volume"]<MIN_DOLLAR:
        return {**candidate,"research_decision":"rejected","reasons":[*candidate["reasons"],"below_price_or_liquidity_floor"]}
    candidate["short_interest_context"]=context.short_interest(identity["ticker"])
    candidate["insider_source_context"]=context.latest_insider_source(candidate["cik"])
    kind=candidate["filing_status"]
    if kind!="commercial_candidate":
        return {**candidate,"research_decision":"abstained","reasons":[*candidate["reasons"],"commercial_novelty_or_scope_requires_review"]}
    candidate["paper_windows"]=paper_windows(context.calendar,context.cutoff)
    candidate["research_decision"]="shortlisted"
    variant=", ".join(candidate.get("commercial_types",())).replace("_"," ")
    candidate["thesis"]=(f"The issuer reported a possible {variant}. Firm incremental volume, pricing and favorable terms could support "
                         "revenue or margin upside if the agreement adds business and can be financed on acceptable terms.")
    if direction=="issuer_buys_or_procures":
        candidate["thesis"]=(f"The issuer reported a possible {variant} as buyer. Supplier capacity could improve operating or launch readiness. "
                             "Commercial upside depends independently on demand, the issuer's ability to sell and favorable economics.")
    candidate["counter_thesis"]=dissent(candidate)
    candidate["business_checkpoints"]=["Confirm enforceable minimums, delivery milestones and the first reported revenue or backlog impact.",
                                           "Read the next relevant filing for margins, financing and any change, delay or termination."]
    candidate["invalidation_conditions"]=["Earlier disclosures establish substantially the same economics.",
                                             "Contract terms, funding, replacement volume or termination undermine incremental economics.",
                                             "Subsequent reporting contradicts anticipated orders, revenue timing or margin contribution."]
    return candidate


def stable_cutoff(manifest,override):
    return override or max(datetime.now(UTC),clock(manifest["finished_at"]))


def scan(settings,root,capture_file,*,cutoff=None):
    start=perf_counter()
    open_space(root)
    manifest=json.loads(Path(capture_file).read_text())
    at=stable_cutoff(manifest,cutoff)
    key=Path(capture_file).stem.removeprefix("capture-")
    if not re.fullmatch(r"\d{8}T\d{12}Z",key):
        raise ValueError("Use a Phase 14 capture receipt")
    version="v3"
    dest=root/f"scan-{key}-{version}.json"
    if dest.exists():
        with Journal(root):
            return dest
    dossiers=root/"dossiers"/f"{key}-{version}"; dossiers.mkdir(mode=0o700,parents=True,exist_ok=True)
    discovered={r["day"]:r.get("source",{}).get("observed_at") for r in manifest["indexes"]}
    with Journal(root) as journal, Context(settings,at) as context:
        prior=journal.values("candidate")
        output=[]
        for row in sorted(manifest["rows"],key=lambda r:(r["filed"],r["accession"],r["cik"])):
            result=score_candidate(row,root,context,prior+output,manifest["mode"],discovered.get(row["filed"]))
            output.append(result)
        for event in output:
            if event["research_decision"]=="shortlisted":
                p=dossiers/(event["event_id"].replace(":","-")+".md")
                p.write_text(dossier(event)); event["dossier"]=str(p)
        rows=[("candidate",f"candidate:{key}:{version}:{r['event_id']}",r) for r in output]
        added=journal.append(rows)
    all_dates=defaultdict(Counter)
    for r in output:
        all_dates[r["filing_date"]][r["research_decision"]]+=1
        all_dates[r["filing_date"]]["item_1_01"]+=int(r["item_1_01"] is True)
    item_agreement=Counter((str(r["native_item_tag"]),str(r["item_1_01"])) for r in output if r["native_item_tag"] is not None)
    summary={"study_mode":manifest["mode"],"scan_version":version,"source_capture":str(capture_file),"cutoff":at,"index_discovered":manifest["discovered"],
             "audited":len(output),"decision_counts":dict(Counter(r["research_decision"] for r in output)),
             "source_requests":manifest["http"],"by_index_date":{d:dict(c) for d,c in sorted(all_dates.items())},
             "reasons":dict(Counter(x for r in output for x in r["reasons"])),
             "item_vs_native_tag_counts":{f"{k[0]} -> {k[1]}":v for k,v in sorted(item_agreement.items())},
             "head_after_scan":json.loads((root/"journal-head.json").read_text()) if output else None,"journal_entries_added":added,
             "candidates":output,"runtime_seconds":round(perf_counter()-start,3),"peak_rss_bytes":peak_rss_bytes(),
             "runtime_ai_calls":0,"new_backtests":0,"financial_cost_usd":0}
    save_json(dest,summary)
    return dest


def as_num(x):
    return f"{x:,.2f}" if isinstance(x,(int,float)) else "unknown"


def dossier(r):
    m=r["market_context"]; f=r["financial_context"]
    items=[f"# {r['issuer']} · {r['identity']['ticker']}","",
           f"{r['mode'].title()} evidence review. Information cutoff `{r['information_cutoff']}`. The research disposition is shortlisted for review.",
           "",f"[Original SEC filing]({r['filing_url']}) · Accession `{r['accession']}`", "",
           "## What changed", "",r["thesis"],"",
           f"SEC acceptance `{r['acceptance_at']}`. First local observation `{r['first_local_observation']}`. Original public announcement time remains unverified.","",
           "## Historical financial and market context","", "| Metric | Value |", "| --- | ---: |"]
    items.extend(f"| {k.replace('_',' ')} | {as_num(v)} |" for k,v in f.get("usd",{}).items())
    items.extend(f"| {key.replace('_',' ')} | {as_num(m.get(key))} |" for key in (
        "latest_close","median_20_session_dollar_volume","daily_volatility_20_annualized","drawdown_from_252_session_high"))
    items.extend(["",f"Vendor `{m['price_vendor']}`. Latest session `{m['latest_session']}`. Market cap preference `{m['market_cap_preference']}`.",
                  f"Pre-acceptance move `{m.get('pre_acceptance_5_session')}`.",
                  f"First full reaction window `{m.get('first_full_session_after_acceptance_reaction')}`.",
                  f"VWAP `{m.get('latest_vwap_context')}`.", "", "## Contract terms and uncertainty", ""])
    for a in r["amounts"][:8]:
        items.append(f"- {a['verbatim'].strip()} was detected as {a['kind'].replace('_',' ')} with currency {a['currency']}. Verify its economic meaning in {a['source']}.")
    items.append("- Materiality status is "+r["materiality"]["economic_materiality"].replace("_"," ")+".")
    for name,x in r["terms"].items():
        items.append(f"- {name.replace('_',' ').capitalize()} is {x['status'].replace('_',' ')}"+(f" in {', '.join(x['evidence'])}." if x["evidence"] else "."))
    items.extend(["","## Counter-thesis and checkpoints",""])
    items.extend(f"- {v}" for v in r["counter_thesis"]+r["business_checkpoints"]+r["invalidation_conditions"])
    items.extend(["","## Sources available for review",""])
    for ev in r["evidence"][:12]:
        sample=" ".join(ev["text"].split()[:18])
        items.append(f"- {ev['id']} · {sample} […] [Official {ev['document_type']}]({ev['url']})")
    items.extend(["","## Research disposition","",
                  "Further research only. The proposed paper evaluation is 20 sessions with a 40-session diagnostic.",
                  "Original document hashes, exact spans and normalized-quarter lineage are recorded in the scan receipt."])
    return "\n".join(items)+"\n"


def record_decision(root,event_id,status,reason,now=None):
    if status not in {"selected","rejected","abstained","unevaluable"} or not reason.strip():
        raise ValueError("Record an explicit paper research decision and reason")
    from exchange_calendars import get_calendar
    now=now or datetime.now(UTC)
    with Journal(root) as j:
        r=j.latest_candidate(event_id)
        if not r or now<clock(r["information_cutoff"]):
            raise ValueError("No source-linked candidate is available at the decision time")
        if status=="selected" and (r["mode"]!="prospective" or r["research_decision"]!="shortlisted"
            or now-clock(r["first_local_observation"])>timedelta(days=7)
            or now-clock(r["acceptance_at"])>timedelta(days=7)
            or any(v["event_id"]==event_id and v["mode"]=="demonstration" for v in j.values("candidate"))):
            raise ValueError("Paper selection requires a recently observed prospective shortlist record")
        if status=="selected" and r.get("phase")==15:
            market=r.get("market_context",{})
            if market.get("latest_session")!=market.get("last_completed_session") or now-clock(r["information_cutoff"])>timedelta(hours=24):
                raise ValueError("Phase 15 paper approval requires a fresh packet and the latest completed equity session")
            family = {x["family"] for x in r.get("families",[])}
            if any(r["cik"]==p["cik"] and p["status"]=="selected" and p["event_id"]!=event_id and
                   family.intersection(p.get("event_families",[])) and now-clock(p["decision_at"])<=timedelta(days=14)
                   for p in j.values("decision")):
                raise ValueError("A related same-issuer paper thesis is already registered")
        prior=[x for x in j.values("decision") if x["event_id"]==event_id]
        if prior and (prior[-1]["status"],prior[-1]["reason"])==(status,reason):
            return prior[-1]
        if any(p["status"]=="selected" for p in prior):
            raise ValueError("A frozen selected thesis is immutable. Record follow-up evidence separately")
        semantic=next((v for v in reversed(j.values("semantic_import")) if v["event_id"]==event_id),None)
        d={"event_id":event_id,"ticker":r.get("identity",{}).get("ticker"),"security_id":r.get("identity",{}).get("security_id"),
           "cik":r["cik"],"status":status,"reason":reason,"decision_at":now,"information_cutoff":r["information_cutoff"],
           "discovery_at":r["discovery_at"],"acceptance_at":r["acceptance_at"],"first_local_observation":r["first_local_observation"],
           "sources":r["source_receipts"],"accession":r["accession"],"thesis":r.get("thesis"),"counter_thesis":r.get("counter_thesis"),
           "business_checkpoints":r.get("business_checkpoints",[]),"invalidation_conditions":r.get("invalidation_conditions",[]),
           "benchmark":BENCHMARK,"cost_bps":ROUND_TRIP_BPS,"proposed_entry_basis":"next_regular_session_open_vendor_proxy",
           "paper_windows":paper_windows(get_calendar("XNYS"),now) if status=="selected" else None,"validated_manual_analysis":semantic}
        if r.get("phase")==15:
            d.update(phase=15,cost_grid_bps=r["cost_grid_bps"],event_families=[f["family"] for f in r["families"]],
                     candidate_status=r["candidate_status"])
        j.append([("decision",f"decision:{event_id}:{len(prior)+1}",d)])
        return d


def matured(selection,now):
    if selection.get("status")!="selected":
        return {}
    return {name:w for name,w in selection["paper_windows"].items() if clock(w["maturity_at"])<=now}


def settle(settings,root,now=None):
    """Read marks only for due, recorded Phase 14 selections. No ticker or backdate option."""
    now=now or datetime.now(UTC)
    with Journal(root) as j:
        selected=[r for r in j.values("decision") if r["status"]=="selected"]
        known={(r["event_id"],str(r["horizon"])) for r in j.values("outcome")}
        due=[(r,h,w) for r in selected for h,w in matured(r,now).items() if (r["event_id"],h) not in known]
        if not due:
            return {"selected":len(selected),"due":0,"settled":0,"pending":0,"mark_rows_read":0}
        out=[]; pending=0
        with Context(settings,now) as context:
            for s,h,w in due:
                if date.fromisoformat(w["entry"])<clock(s["decision_at"]).astimezone(NY).date():
                    raise ValueError("Invalid paper entry predates the journal decision")
                identity=context.identity(s["cik"],[s["ticker"]])
                start,end=map(date.fromisoformat,(w["entry"],w["exit"]))
                if identity.get("security_id")!=s["security_id"]:
                    reason="dated_identity_changed_or_unresolved"
                elif any(start<=d<=end for d in context.action_dates(identity)):
                    reason="uncertified_split_or_terminal_economics"
                else:
                    series=context.series(s["ticker"],s["security_id"],start,end,alpaca_only=True)["alpaca"]
                    iwm=context.series("IWM","seed-iwm",start,end,alpaca_only=True)["alpaca"]
                    reason=None if all(d in x and x[d]["open"] is not None and x[d]["open"]>0 for x in (series,iwm) for d in (start,end)) else "recorded_alpaca_open_or_benchmark_unavailable"
                if reason and now<clock(w["maturity_at"])+timedelta(days=10):
                    pending+=1; continue
                asset=None if reason else series[end]["open"]/series[start]["open"]-1
                benchmark=None if reason else iwm[end]["open"]/iwm[start]["open"]-1
                result={"event_id":s["event_id"],"horizon":int(h),"window":w,"matured_as_of":now,"censor_reason":reason,
                        "basis":"Alpaca daily raw open paper proxy, excludes dividends and terminal proceeds",
                        "gross":asset,"net":None if asset is None else asset-s["cost_bps"]/10000,
                        "net_minus_iwm":None if asset is None else asset-benchmark-s["cost_bps"]/10000,
                        "benchmark":benchmark,"source_digests":None if reason else [x[d]["digest"] for x in (series,iwm) for d in (start,end)]}
                if s.get("cost_grid_bps"):
                    result["net_cost_sensitivity"]={str(bps):{"absolute":None if asset is None else asset-bps/10000,
                        "relative_iwm":None if asset is None else asset-benchmark-bps/10000} for bps in s["cost_grid_bps"]}
                out.append(("outcome",f"outcome:{s['event_id']}:{h}",result))
        return {"selected":len(selected),"due":len(due),"settled":j.append(out),"pending":pending}


def followup(settings,root,event_id,note,acc,now=None):
    from .capture import ACCESSION
    now=now or datetime.now(UTC)
    if not ACCESSION.fullmatch(acc) or not note.strip() or len(note)>3000:
        raise ValueError("Specify a valid follow-up accession and bounded evidence note")
    with Journal(root) as j, Context(settings,now) as context:
        event=j.latest_candidate(event_id)
        if not event:
            raise ValueError("Unknown source-linked disclosure")
        rows=context.db.query("""SELECT accession,acceptance_at,document_url,payload_sha256,retrieved_at FROM filings
          WHERE cik=? AND accession=? AND provider='sec' AND acceptance_at>? AND acceptance_at<=? AND retrieved_at<=?""",
          [event["cik"],acc,clock(event["acceptance_at"]),now,now])
        if len(rows)!=1:
            raise ValueError("No later same-issuer SEC filing with a verified local source receipt")
        v={"event_id":event_id,"source":rows[0],"note":note,"observed_at":now}
        return {"added":j.append([("followup",f"followup:{event_id}:{acc}:{digest(note)}",v)])}


def followup_queue(settings,root,now=None):
    now=now or datetime.now(UTC)
    with Journal(root) as j:
        shortlisted={r["event_id"]:r for r in j.values("candidate") if r["research_decision"]=="shortlisted"}
        reviewed={(r["event_id"],r["source"]["accession"]) for r in j.values("followup")}
        if not shortlisted:
            return []
        with Context(settings,now) as context:
            result=[]
            for event,r in shortlisted.items():
                rows=context.db.query("""SELECT accession,form,acceptance_at,document_url,retrieved_at FROM filings
                  WHERE cik=? AND provider='sec' AND form IN ('8-K','8-K/A','10-K','10-K/A','10-Q','10-Q/A')
                  AND acceptance_at>? AND acceptance_at<=? AND retrieved_at<=? ORDER BY acceptance_at LIMIT 25""",
                  [r["cik"],clock(r["acceptance_at"]),now,now])
                result.extend({"event_id":event,**f} for f in rows if (event,f["accession"]) not in reviewed)
            return result
