"""Recording-only incremental Form 4 shadow collection with independently observed clocks."""
from collections import Counter
from dataclasses import asdict
from datetime import UTC, date, datetime, time, timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET
import gzip
import json
import os
import re

import exchange_calendars
from pandas.tseries.holiday import USFederalHolidayCalendar

from alpha_engine.config import HttpSettings
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.providers.transport import DiskCache, HttpClient, ProviderError, RequestBudget
from alpha_engine.data.storage import stable_hash
from alpha_engine.data.storage import Store
from alpha_engine.features.earnings_pilot import sec_contact
from alpha_engine.insider.ledger import database, query, transaction
from alpha_engine.insider.ownership_xml import ACCESSION, ingest_live, parse_original
from alpha_engine.insider.rules import NY

POLICY = Path("config/phase4a_insider_v1.json")
ARCHIVE_ROOT = "https://www.sec.gov/Archives/"
RSS = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&owner=only&count=100&output=atom&type="
DOC = re.compile(r"^/Archives/edgar/data/(\d+)/(?:\d{18}/)?(\d{10}-\d{2}-\d{6})(?:-index\.html?|\.txt)$")
ATOM = {"a":"http://www.w3.org/2005/Atom"}


def document_reference(url):
    parsed = urlsplit(url)
    match = DOC.fullmatch(parsed.path)
    if parsed.scheme!="https" or parsed.netloc!="www.sec.gov" or not match:
        raise ValueError("Expected an official EDGAR filing link")
    cik,accession = match.groups()
    compact = accession.replace("-","")
    return accession,f"{ARCHIVE_ROOT}edgar/data/{cik}/{compact}/{accession}.txt"


def atom_rows(body):
    if b"<!DOCTYPE" in body.upper() or b"<!ENTITY" in body.upper():
        raise ValueError("Unsafe EDGAR feed XML")
    xml = ET.fromstring(body)
    if xml.tag!="{http://www.w3.org/2005/Atom}feed":
        raise ValueError("Expected the EDGAR Latest Filings Atom feed")
    result = []
    for row in xml.findall("a:entry",ATOM):
        category = row.find("a:category",ATOM)
        link = row.find("a:link",ATOM)
        term = category.get("term") if category is not None else None
        if term not in {"4","4/A"} or link is None or not link.get("href"):
            continue
        accession,url = document_reference(link.get("href"))
        result.append((accession,url,term))
    return result


def daily_index_rows(body):
    text = body.decode("latin-1")
    marker = re.search(r"(?mi)^CIK\|Company Name\|Form Type\|Date Filed\|File\s?Name\s*$",text)
    if marker is None:
        raise ValueError("Expected the official EDGAR master index")
    result = []
    for line in text[marker.end():].splitlines():
        fields = line.split("|")
        if len(fields)!=5 or fields[2] not in {"4","4/A"}:
            continue
        accession,url = document_reference(ARCHIVE_ROOT+fields[4])
        result.append((accession,url,fields[2]))
    return result


def previous_sec_date(today):
    holidays = {x.date() for x in USFederalHolidayCalendar().holidays(
        start=today-timedelta(days=10),end=today)}
    day = today-timedelta(days=1)
    while day.weekday()>=5 or day in holidays:
        day -= timedelta(days=1)
    return day


def collect_discoveries(db, discovery, rows, kind):
    with transaction(db):
        if rows:
            db.executemany("""INSERT INTO shadow_discoveries VALUES (?,?,?,?,?,?)
              ON CONFLICT(accession) DO NOTHING""",
                [(acc,url,form,discovery.retrieved_at,kind,discovery.payload_sha256) for acc,url,form in rows])


def retain(root, data, digest):
    final = root/(digest+".gz")
    if not final.exists():
        with NamedTemporaryFile(dir=root,delete=False) as temporary:
            filename = Path(temporary.name)
            try:
                with gzip.GzipFile(fileobj=temporary,mode="wb",mtime=0) as zipped:
                    zipped.write(data)
                temporary.flush()
                os.replace(filename,final)
            finally:
                filename.unlink(missing_ok=True)
    return final


def session_policy(when, cutoff_time=time(9), start_time=time(8,30)):
    local = when.astimezone(NY)
    cal = exchange_calendars.get_calendar("XNYS")
    today = local.date()
    cutoff = datetime.combine(today,cutoff_time,NY)
    if not cal.is_session(today.isoformat()):
        target = cal.date_to_session(today.isoformat(),direction="next").date()
        return today,cutoff,"non_session_recording",target
    if when>=cutoff:
        return today,cutoff,"missed_cutoff_deferred",cal.next_session(today.isoformat()).date()
    if local<datetime.combine(today,start_time,NY):
        return today,cutoff,"before_collection_window",today
    return today,cutoff,"on_time_recording",today


def build_dispositions(db, accessions, cutoff, mode, input_status, market_evidence, filing_date_floor=None, *,
                       recorded):
    rows = query(db,"""
        WITH versions AS (
          SELECT f.*, row_number() OVER (PARTITION BY f.accession ORDER BY f.first_seen_at DESC,f.source_id) AS n
          FROM filings f LEFT JOIN shadow_recovered_documents recovery USING(source_id)
          WHERE starts_with(f.source_id,'live:') AND f.accession IN (SELECT unnest(?::VARCHAR[]))
            AND coalesce(recovery.parsed_at,first_seen_at)<=?
            AND (coalesce(recovery.parsed_at,first_seen_at)<? OR ?<>'on_time_recording')
        ), purchase AS (
          SELECT source_id,accession,count_if(classification='verified_open_market_purchase' AND direct_indirect='D'
                                 AND NOT coalesce(equity_swap,false)) AS supported,
                 count_if(classification='ambiguous_purchase' AND direct_indirect='D') AS ambiguous_direct,
                 min(security_title) FILTER (WHERE classification='verified_open_market_purchase' AND direct_indirect='D') AS title,
                 count(DISTINCT security_title) FILTER (WHERE classification='verified_open_market_purchase'
                                          AND direct_indirect='D') AS title_count,
                 sum(value) FILTER (WHERE classification='verified_open_market_purchase' AND direct_indirect='D'
                                  AND NOT coalesce(equity_swap,false)) AS total,
                 count(DISTINCT economic_fingerprint) FILTER (WHERE economic_fingerprint IS NOT NULL) AS fingerprints,
                 count_if(economic_fingerprint IS NOT NULL) AS rows_with_fingerprint
          FROM transactions WHERE starts_with(source_id,'live:')
          AND accession IN (SELECT unnest(?::VARCHAR[])) GROUP BY source_id,accession
        ), distinct_reporters AS (
          SELECT source_id,accession,count(DISTINCT owner_cik) AS owner_count,
                 count_if(owner_cik IS NULL) AS unknown_count
          FROM owners WHERE starts_with(source_id,'live:')
          AND accession IN (SELECT unnest(?::VARCHAR[])) GROUP BY source_id,accession
        ), live_economic AS (
          SELECT v.accession,t.economic_fingerprint
          FROM versions v JOIN transactions t USING(source_id,accession) WHERE v.n=1
             AND t.economic_fingerprint IS NOT NULL
        ), overlapping AS (
          SELECT e.accession,count(*) AS overlaps FROM live_economic e
          JOIN (SELECT accession,economic_fingerprint,source_id FROM transactions
                WHERE starts_with(source_id,'live:') AND economic_fingerprint IS NOT NULL) t
            ON t.economic_fingerprint=e.economic_fingerprint AND t.accession<>e.accession
          JOIN filings f ON f.accession=t.accession AND f.source_id=t.source_id
          WHERE starts_with(f.source_id,'live:') AND f.first_seen_at<? GROUP BY 1
        ), already_ranked AS (
          SELECT DISTINCT c.accession FROM shadow_candidates c JOIN shadow_runs r USING(run_id)
          WHERE c.eligible AND r.mode='live' AND r.cutoff_at<?
        )
        SELECT x.accession,v.source_id,v.first_seen_at,v.form,v.issuer_cik,v.ticker,v.filing_date,p.title,p.title_count,
               p.supported,p.ambiguous_direct,p.total,p.fingerprints,p.rows_with_fingerprint,
               o.owner_count,o.unknown_count,e.overlaps,a.accession IS NOT NULL AS previously_ranked
        FROM (SELECT unnest(?::VARCHAR[]) AS accession) x
        LEFT JOIN versions v ON x.accession=v.accession AND v.n=1
        LEFT JOIN purchase p ON v.accession=p.accession AND v.source_id=p.source_id
        LEFT JOIN distinct_reporters o ON v.accession=o.accession AND v.source_id=o.source_id
        LEFT JOIN overlapping e ON x.accession=e.accession
        LEFT JOIN already_ranked a ON x.accession=a.accession
        ORDER BY x.accession
    """,[accessions,recorded,cutoff,mode,accessions,accessions,min(recorded,cutoff),cutoff,accessions])
    for row in rows:
        why = []
        if mode!="on_time_recording":
            why.append(mode)
        if receipt_status := input_status.get(row["accession"]):
            why.append(receipt_status)
        if row["first_seen_at"] is None:
            why.append("complete_document_not_available_at_cutoff")
        if filing_date_floor and row["filing_date"] and row["filing_date"]<filing_date_floor:
            why.append("filing_outside_recent_operational_window")
        if (row["owner_count"]!=1 or row["unknown_count"]) and row["first_seen_at"]:
            why.append("joint_or_missing_owner")
        if row["form"]=="4/A":
            why.append("amendment_needs_explicit_lineage")
        if not row["supported"] and row["ambiguous_direct"]:
            why.append("open_market_purchase_unverified")
        if not row["supported"] or row["total"] is None or row["total"]<50000:
            why.append("no_material_verified_direct_purchase")
        if row["overlaps"] or (row["rows_with_fingerprint"] or 0)>(row["fingerprints"] or 0):
            why.append("possible_duplicate_transaction")
        if row["previously_ranked"]:
            why.append("already_ranked_prior_session")
        if row["title_count"]!=1:
            why.append("single_verified_security_title_unavailable")
        key = (row["issuer_cik"],(row["ticker"] or "").upper(),(row["title"] or "").strip().lower())
        approval = market_evidence.get(key)
        if not approval:
            why.append("dated_issue_membership_unverified")
        elif not approval["market_gate_passed"]:
            why.extend(approval.get("reasons",["prospective_market_eligibility_unverified"]))
        row["market_evidence"] = approval
        row["reasons"] = why
        row["eligible"] = not why
    ranked = sorted((r for r in rows if r["eligible"]),key=lambda r:(-r["total"],r["first_seen_at"],r["accession"]))
    for position,row in enumerate(ranked,1):
        row["rank"] = position
    return rows


class CutoffElapsed(RuntimeError):
    pass


def persist_decision(db, accessions, started, recorded, receipts, *, mode="live", input_status=None,
                     market_evidence=None, filing_date_floor=None, observed_clock=None, sources_ready=True,
                     operational=False, collection_only=False):
    if not (started.tzinfo and recorded.tzinfo) or recorded<started or mode not in {"live","replay"}:
        raise ValueError("Shadow record has invalid clocks or mode")
    raw_policy = POLICY.read_bytes()
    policy = json.loads(raw_policy)
    cutoff_time=time.fromisoformat(policy["shadow_decision_cutoff_et"])
    start_time=time.fromisoformat(policy["shadow_collect_start_et"])
    day,cutoff,status,next_session = session_policy(recorded,cutoff_time,start_time)
    if mode=="replay":
        status = "historical_replay"
    elif db.execute("""SELECT count(*) FROM shadow_runs WHERE decision_session=? AND status='on_time_recording'
                     AND mode='live'""",[day]).fetchone()[0]:
        status = "already_recorded_session_collection_only"
    elif status=="on_time_recording" and collection_only:
        status = "backfill_collection_only"
    elif status=="on_time_recording" and not sources_ready:
        status = "source_incomplete_collection_only"
    accessions = sorted(set(accessions))
    rows = build_dispositions(db,accessions,cutoff,status,input_status or {},market_evidence or {},filing_date_floor,
                              recorded=recorded)
    if observed_clock is not None:
        recorded = observed_clock()
        day,cutoff,actual_status,next_session = session_policy(recorded,cutoff_time,start_time)
        if status=="on_time_recording" and actual_status!=status:
            status = actual_status
            for row in rows:
                row["eligible"] = False
                row.pop("rank",None)
                row["reasons"].append(status)
    policy_hash = sha256(raw_policy).hexdigest()
    input_hash = stable_hash({"sources":[{k:v for k,v in r.items() if k!="retrieved_at"} for r in receipts],
                             "source_versions":[(r["accession"],r["source_id"],r["reasons"],r["market_evidence"]) for r in rows]})
    run_id = stable_hash([str(day),mode,status,input_hash,policy_hash] + (["phase4c"] if operational else []))
    schedules = []
    if mode=="live" and status=="on_time_recording" and any(r["eligible"] for r in rows):
        calendar = exchange_calendars.get_calendar("XNYS")
        pos = calendar.sessions.searchsorted(next_session.isoformat())
        for horizon in (20,60,90):
            target = calendar.sessions[pos+horizon].date()
            review = calendar.sessions[pos+horizon+1].date()
            schedules.extend((run_id,r["accession"],horizon,next_session,target,review,recorded,
                              "awaiting_prospective_evidence") for r in rows if r["eligible"])
    states,followup_count = {},0
    try:
        with transaction(db):
            db.execute("INSERT INTO shadow_runs VALUES (?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                       [run_id,day,started,recorded,cutoff,mode,status,input_hash,policy_hash,
                        next_session,json.dumps(receipts,default=str)])
            if rows:
                db.executemany("""INSERT INTO shadow_candidates VALUES (?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
                               [(run_id,r["accession"],r["source_id"],r["first_seen_at"],r["eligible"],r.get("rank"),
                                 r["total"],r["reasons"]) for r in rows])
                db.executemany("INSERT INTO shadow_candidate_evidence VALUES (?,?,?) ON CONFLICT DO NOTHING",
                               [(run_id,r["accession"],json.dumps(r["market_evidence"],default=str))
                                for r in rows])
            if schedules:
                db.executemany("INSERT INTO shadow_outcome_checks VALUES (?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",schedules)
            if operational:
                from alpha_engine.insider.followups import freeze
                states,followup_count=freeze(db,rows,run_id,recorded,next_session,policy,
                                            status=="on_time_recording" and mode=="live")
            if operational and status=="on_time_recording" and observed_clock is not None:
                final_clock = observed_clock()
                if final_clock>=cutoff:
                    raise CutoffElapsed(final_clock)
    except CutoffElapsed as slipped:
        # A write that reaches the deadline is rolled back as one unit. Record
        # the same observation afterward without rank or outcome enrollment.
        return persist_decision(db,accessions,started,slipped.args[0],receipts,mode=mode,
                                input_status=input_status,market_evidence=market_evidence,
                                filing_date_floor=filing_date_floor,sources_ready=sources_ready,
                                operational=True,collection_only=collection_only)
    return {"run_id":run_id,"mode":mode,"status":status,"decision_session":day,"cutoff_at":cutoff,
            "next_execution_session":next_session,"candidate_records":len(rows),
            "eligible":sum(r["eligible"] for r in rows),"recorded_at":recorded,
            "event_states":states,"prospective_followups_enrolled":followup_count,
            "decision_observed_before_cutoff":status=="on_time_recording","outcome_checks_scheduled":len(schedules),
            "exclusion_counts":dict(Counter(reason for r in rows for reason in r["reasons"])),
            "ranked_accessions":[r["accession"] for r in sorted((r for r in rows if r["eligible"]),key=lambda r:r["rank"])]}


def market_approvals(settings, now):
    """Use separately reviewed dated identity receipts and known prior prices for live gates."""
    file = settings.data_dir/"event_intelligence/prospective_issue_approvals.json"
    if not file.is_file():
        return {}
    session,cutoff,status,_ = session_policy(now)
    if status!="on_time_recording":
        return {}
    calendar = exchange_calendars.get_calendar("XNYS")
    i = calendar.sessions.searchsorted(session.isoformat())
    preceding = [d.date() for d in calendar.sessions[i-60:i]]
    approval_hash = sha256(file.read_bytes()).hexdigest()
    evidence = {}
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        for row in json.loads(file.read_bytes()):
            known = datetime.fromisoformat(row["known_at"])
            if not known.tzinfo or known>=min(now,cutoff) or date.fromisoformat(row["valid_from"])>session:
                continue
            if row.get("valid_to_exclusive") and date.fromisoformat(row["valid_to_exclusive"])<=session:
                continue
            key = (row["issuer_cik"],row["ticker"].upper(),row["security_title"].strip().lower())
            if key in evidence:
                raise ValueError("Ambiguous prospective issue approval")
            result = store.db.execute("""
                SELECT count(*), count_if(p.close>0 AND p.volume>0 AND isfinite(p.close) AND isfinite(p.volume)),
                        max(p.close) FILTER(WHERE p.session=?),
                        median(p.close*p.volume),string_agg(p.session::VARCHAR||':'||p.payload_sha256,',' ORDER BY p.session)
                FROM daily_prices p JOIN securities_master m USING(security_id)
                WHERE p.security_id=? AND p.session IN (SELECT unnest(?::DATE[]))
                  AND p.provider='alpaca' AND p.currency='USD'
                  AND p.adjustment='alpaca_sip_raw_ny_daily_vendor_volume'
                  AND greatest(p.retrieved_at,p.ingested_at)<? AND p.payload_sha256 IS NOT NULL
                  AND m.cik=? AND m.ticker=? AND m.security_type='common_stock'
            """,[preceding[-1],row["security_id"],preceding,min(now,cutoff),key[0],key[1]]).fetchone()
            n,valid,close,liquidity,payloads = result
            reasons = []
            if close is None or close<=0:
                reasons.append("stale_or_missing_prior_session_bar_at_cutoff")
            elif close<5:
                reasons.append("prior_close_below_floor")
            if n!=60 or valid!=60:
                reasons.append("incomplete_60_session_market_window_at_cutoff")
            elif liquidity<1_000_000:
                reasons.append("vendor_median_dollar_volume_below_floor")
            evidence[key] = {"security_id":row["security_id"],"identity_receipt":row["source_url"],
                             "identity_approval_sha256":approval_hash,
                             "prior_market_input_sha256":sha256((payloads or "").encode()).hexdigest(),
                             "last_required_market_session":preceding[-1].isoformat(),
                             "known_sessions":n,"volume_basis":"alpaca_sip_raw_ny_daily_vendor_volume",
                             "market_gate_passed":not reasons,"reasons":reasons}
    return evidence


def live(settings,db_path,max_docs,*,operational=False,backfill_limit=0,index_dates=()):
    if not 0<=max_docs<=(60 if operational else 20) or not 0<=backfill_limit<=60 or (max_docs and backfill_limit):
        raise ValueError("Choose one supported per-lane collection limit")
    started = datetime.now(UTC)
    timer = perf_counter()
    root = settings.data_dir/"raw/sec_insider_live"
    root.mkdir(parents=True,exist_ok=True)
    budget = RequestBudget(settings.sec_requests_per_second,5+max_docs+backfill_limit)
    client = HttpClient("sec_insider_live",sec_contact(".env"),HttpSettings(timeout=10 if operational else 18,attempts=1),
                        budget,DiskCache(root,0,budget),max_bytes=5*1024**2)
    day = started.astimezone(NY).date()
    if index_dates and (not operational or not backfill_limit or len(set(index_dates))>3
                        or any(d>=day or d<date(2026,11,25) for d in index_dates)):
        raise ValueError("Use at most three past operational SEC index dates in the backfill lane")
    lookback = [previous_sec_date(day)]
    for _ in range(4):
        lookback.append(previous_sec_date(lookback[-1]))
    receipts, status, active = [],{},set()
    hydrated = 0
    eligible_start = lookback[-1]
    queue_metrics = None
    if operational:
        from alpha_engine.insider import queue, prospective_market
        from alpha_engine.insider.backpressure import receipts as original_receipts
        watched = [r["issuer_cik"] for r in prospective_market.enrollments(settings,started)]
        cohort = settings.data_dir/"reports/phase1d_alpaca_cohort.json"
        research = set(watched)
        if cohort.is_file():
            with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
                research.update(x[0] for x in store.db.execute("""
                  SELECT DISTINCT cik FROM securities_master WHERE security_type='common_stock'
                    AND cik IS NOT NULL AND security_id IN (SELECT unnest(?::VARCHAR[]))
                """,[json.loads(cohort.read_bytes())]).fetchall())
        queue_options = {"research_issuers":sorted(research),"carry_floor":lookback[2]}
        if backfill_limit and session_policy(started)[2] in {"on_time_recording","before_collection_window"}:
            raise ValueError("Run backfill after the morning cutoff or on a non-session")
    with database(db_path,settings.storage) as db:
        if operational:
            queue.seed_saved_metadata(db,root)
            before_queue = queue.summary(queue.inventory(db,lookback[0],day,watched,**queue_options))
        observed_indices = set()
        cached_indices = {}
        for row in db.execute("SELECT source_receipts FROM shadow_runs WHERE mode='live' AND decision_session>=?",
                              [eligible_start]).fetchall():
            for receipt in json.loads(row[0]):
                if "sha256" in receipt and (match := re.search(r"master\.(\d{8})\.idx$",receipt.get("url",""))):
                    index_date = datetime.strptime(match[1],"%Y%m%d").date()
                    observed_indices.add(index_date)
                    if (operational and datetime.fromisoformat(receipt["retrieved_at"]).astimezone(NY).date()==day
                            and (root/(receipt["sha256"]+".gz")).is_file()):
                        cached_indices[index_date]=receipt
        missing = [d for d in lookback[1:] if d not in observed_indices]
        index_days = sorted(set(index_dates)) if index_dates else [lookback[0],*missing[-2:]]
        sources = [("latest_atom_form4",RSS+"4",atom_rows,None),
                   ("latest_atom_amendments",RSS+"4%2FA",atom_rows,None)]
        for index_day in index_days:
            url = (f"{ARCHIVE_ROOT}edgar/daily-index/{index_day.year}/QTR{(index_day.month-1)//3+1}"
                   f"/master.{index_day:%Y%m%d}.idx")
            sources.append(("prior_master_reconciliation",url,daily_index_rows,index_day))
        ready = set()
        for kind,url,parse,index_day in sources:
            if index_day in cached_indices and not budget.halted:
                receipt = cached_indices[index_day]
                with gzip.open(root/(receipt["sha256"]+".gz"),"rb") as stored:
                    body = stored.read(5*1024**2+1)
                if len(body)>5*1024**2 or sha256(body).hexdigest()!=receipt["sha256"]:
                    raise ValueError("Cached SEC master index failed its digest check")
                receipts.append({**receipt,"catalog_cache_reused":True})
                ready.add(index_day)
                continue
            if budget.halted:
                receipts.append({"kind":kind,"url":url,"status":"skipped_after_provider_stop"})
                continue
            try:
                body,source = client.get(url)
                rows = parse(body)
                path = retain(root,body,source.payload_sha256)
                collect_discoveries(db,source,rows,kind)
                duplicates = len(rows)-len({r[0] for r in rows})
                if operational:
                    with transaction(db):
                        duplicates = queue.save_receipt(db,body,kind,source.payload_sha256,source.retrieved_at)
                active.update(r[0] for r in rows)
                ready.add(index_day or kind)
                if index_day:
                    observed_indices.add(index_day)
                receipts.append({"kind":kind,"rows":len(rows),"url":url,"sha256":source.payload_sha256,
                                 "retrieved_at":str(source.retrieved_at),"file":str(path),"duplicate_rows":duplicates})
            except ProviderError as error:
                receipts.append({"kind":kind,"url":url,"status":"provider_error","code":error.code})
            except (ValueError,ET.ParseError):
                receipts.append({"kind":kind,"url":url,"status":"invalid_source_payload"})
        if operational:
            inventory = queue.inventory(db,lookback[0],day,watched,**queue_options)
            discovery_queue = queue.summary(inventory)
            attempt_rows = queue.prioritize(inventory,fresh_limit=max_docs,backfill_limit=backfill_limit,
                                            deadline_allows_backfill=bool(backfill_limit),index_dates=index_dates)
            active = {r["accession"] for r in inventory if r["fresh"]}
            for row,lane in attempt_rows:
                if lane in {"backfill","watched_carry"}:
                    active.add(row["accession"])
                    status[row["accession"]]="backfill_collection_only" if lane=="backfill" else "late_watch_recovery_collection_only"
        else:
            remaining = query(db,"""
                SELECT accession,document_url AS url FROM shadow_discoveries d
                WHERE d.first_discovered_at>=? AND NOT EXISTS (
                  SELECT 1 FROM filings f WHERE f.accession=d.accession AND starts_with(f.source_id,'live:'))
                ORDER BY CASE WHEN discovery_kind='latest_atom_form4' THEN 0
                              WHEN form='4' THEN 1 ELSE 2 END,
                         first_discovered_at DESC, accession DESC
            """,[datetime.combine(eligible_start,time.min,NY)])
            active.update(r["accession"] for r in remaining)
            attempt_rows = [(row,"legacy") for row in remaining[:max_docs]]
        attempted, attempt_started = Counter(),perf_counter()
        initial_clock = session_policy(started)
        def may_send():
            return (not operational or initial_clock[2]!="on_time_recording"
                    or datetime.now(UTC)+timedelta(seconds=20)<initial_clock[1])

        if operational:
            arrivals = original_receipts(client,attempt_rows,may_send,workers=2)
        else:
            def sequential():
                for item,lane in attempt_rows:
                    if budget.halted:
                        return
                    current = datetime.now(UTC)
                    try:
                        body,source = client.get(item["url"])
                    except ProviderError as error:
                        yield item,lane,current,None,None,error.code
                    else:
                        yield item,lane,current,body,source,None
            arrivals = sequential()

        for item,lane,current,body,source,fetch_error in arrivals:
            accession,url = item["accession"],item["url"]
            active.add(accession)
            result_code = "observed"
            try:
                if fetch_error:
                    raise ProviderError(fetch_error,"SEC original was unresolved")
                path = retain(root,body,source.payload_sha256)
                filing,owners,footnotes,txs = parse_original(body,accession)
                _, inserted = ingest_live(db,filing,owners,footnotes,txs,sha=source.payload_sha256,
                                          path=path,url=url,seen=source.retrieved_at)
                hydrated += inserted
            except ProviderError as error:
                result_code=status[accession]=error.code
            except (ValueError,ET.ParseError):
                result_code=status[accession]="original_filing_parse_error"
                if operational and source:
                    db.execute("INSERT INTO shadow_failed_document_receipts VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING",
                               [accession,source.retrieved_at,url,source.payload_sha256,str(path)])
            attempted[lane]+=1
            if operational:
                db.execute("INSERT INTO shadow_document_attempts VALUES (?,?,?,?) ON CONFLICT DO NOTHING",
                           [accession,current,lane,result_code])
        hydration_runtime = perf_counter()-attempt_started
        if operational:
            after = queue.inventory(db,lookback[0],day,watched,**queue_options)
            queue_metrics = {"before_discovery":before_queue,"after_discovery_before_hydration":discovery_queue,
                             "after_hydration":queue.summary(after),"attempts_by_lane":dict(attempted),
                             "hydration_seconds":round(hydration_runtime,3),
                             "originals_per_minute_observed":round(60*hydrated/hydration_runtime,2) if hydrated else 0,
                             "duplicate_source_rows_this_pass":sum(r.get("duplicate_rows",0) for r in receipts
                                                                  if not r.get("catalog_cache_reused")),
                             "reused_index_receipts":sum(bool(r.get("catalog_cache_reused")) for r in receipts),
                             "hydration_workers":2,
                             "coverage_scope":"retained_research_cohort" if cohort.is_file() else "operational_enrollments"}
            backlog = sum(r["source_id"] is None for r in after)
            approvals = prospective_market.market_gates(settings,db,datetime.now(UTC),json.loads(POLICY.read_bytes()))
        else:
            active.update(x[0] for x in db.execute("""
                SELECT accession FROM filings
                WHERE starts_with(source_id,'live:') AND first_seen_at>=?
            """,[datetime.combine(eligible_start,time.min,NY)]).fetchall())
            approvals = market_approvals(settings,datetime.now(UTC))
            backlog = len(remaining)-hydrated
        sources_ready = {"latest_atom_form4","latest_atom_amendments",lookback[0]}<=ready and not budget.halted
        result = persist_decision(db,active,started,datetime.now(UTC),receipts,input_status=status,
                                  market_evidence=approvals,filing_date_floor=lookback[0] if operational else eligible_start,
                                  observed_clock=lambda: datetime.now(UTC),sources_ready=sources_ready,
                                  operational=operational,collection_only=bool(backfill_limit))
    return {**result,"actual_new_original_filings":hydrated,"replay_observations":0,"network":asdict(budget.counters),
            "original_document_backlog":backlog,"queue":queue_metrics,
            "issue_approvals_evaluated":len({r["security_id"] for r in approvals.values()}) if operational else len(approvals),
            "required_sources_ready":sources_ready,"provider_stopped":budget.halted.code if budget.halted else None,
            "missing_master_index_dates":sorted(set(lookback)-observed_indices),
            "source_receipts":receipts,"runtime_seconds":round(perf_counter()-timer,4),
            "peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
