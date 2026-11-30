"""Receipt-backed SEC discovery and separate fresh and backfill queues."""
from collections import Counter
from datetime import date, datetime
from hashlib import sha256
from xml.etree import ElementTree as ET
import gzip
import json
import re

from alpha_engine.insider.ledger import query, transaction
from alpha_engine.insider.rules import NY


def metadata(body, kind):
    from alpha_engine.insider.shadow import ATOM, ARCHIVE_ROOT, atom_rows, daily_index_rows, document_reference

    if kind.startswith("latest_atom"):
        atom_rows(body)
        result = []
        for entry in ET.fromstring(body).findall("a:entry",ATOM):
            category, link = entry.find("a:category",ATOM), entry.find("a:link",ATOM)
            if category is None or category.get("term") not in {"4","4/A"} or link is None or not link.get("href"):
                continue
            accession,url = document_reference(link.get("href"))
            raw = entry.findtext("a:updated",namespaces=ATOM)
            try:
                updated = datetime.fromisoformat(raw) if raw else None
                updated = updated if updated and updated.tzinfo else None
            except ValueError:
                updated = None
            title = entry.findtext("a:title",namespaces=ATOM) or ""
            issuer = re.search(r"\((\d+)\)\s*\(Issuer\)\s*$",title)
            result.append((accession,url,category.get("term"),updated,None,int(issuer[1]) if issuer else None))
        return result
    daily_index_rows(body)
    result = []
    for line in body.decode("latin-1").splitlines():
        fields = line.split("|")
        if len(fields)==5 and fields[2] in {"4","4/A"}:
            accession,url = document_reference(ARCHIVE_ROOT+fields[4])
            result.append((accession,url,fields[2],None,date.fromisoformat(fields[3]),None))
    return result


def index_participants(db,body,digest):
    from alpha_engine.insider.shadow import ARCHIVE_ROOT, document_reference

    values = set()
    for line in body.decode("latin-1").splitlines():
        fields = line.split("|")
        if len(fields)==5 and fields[0].isdigit() and fields[2] in {"4","4/A"}:
            accession,_ = document_reference(ARCHIVE_ROOT+fields[4])
            values.add((accession,int(fields[0]),digest))
    if values:
        db.executemany("INSERT INTO shadow_index_participants VALUES (?,?,?) ON CONFLICT DO NOTHING",sorted(values))


def save_receipt(db, body, kind, digest, seen):
    rows = metadata(body,kind)
    if kind=="prior_master_reconciliation":
        index_participants(db,body,digest)
    # Prefer the SEC entry explicitly labeled Issuer when an accession appears twice.
    chosen = {}
    for row in rows:
        if row[0] not in chosen or row[5] is not None:
            chosen[row[0]] = row
    if chosen:
        db.executemany("""INSERT INTO shadow_discovery_metadata VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT DO NOTHING""",
            [(*row,kind,digest) for row in chosen.values()])
    db.execute("""INSERT INTO shadow_queue_receipts VALUES (?,?,?,?,?) ON CONFLICT DO NOTHING""",
               [kind,digest,seen,len(rows),len(rows)-len(chosen)])
    return len(rows)-len(chosen)


def seed_saved_metadata(db, root):
    """Reuse previously retained feeds with their observed times and content hashes."""
    known = set(db.execute("SELECT kind,sha256 FROM shadow_queue_receipts").fetchall())
    indexed = {r[0] for r in db.execute("SELECT DISTINCT sha256 FROM shadow_index_participants").fetchall()}
    rows = db.execute("""SELECT source_receipts FROM shadow_runs WHERE mode='live'
                        ORDER BY recorded_at DESC LIMIT 30""").fetchall()
    for (raw,) in reversed(rows):
        for r in json.loads(raw):
            kind, digest = r["kind"], r.get("sha256")
            needs_participants = kind=="prior_master_reconciliation" and digest not in indexed
            if not digest or ((kind,digest) in known and not needs_participants) or not r.get("file"):
                continue
            path = root / (digest+".gz")
            if not path.is_file():
                continue
            with gzip.open(path,"rb") as payload:
                body = payload.read(5*1024**2+1)
            if len(body)>5*1024**2 or sha256(body).hexdigest()!=digest:
                raise ValueError("Stored SEC discovery receipt does not match its digest")
            with transaction(db):
                save_receipt(db,body,kind,digest,datetime.fromisoformat(r["retrieved_at"]))
            known.add((kind,digest))
            if kind=="prior_master_reconciliation":
                indexed.add(digest)


def inventory(db, fresh_floor, today, watched_issuers=(),*,research_issuers=(),carry_floor=None):
    rows = query(db,"""
      WITH metadata AS (
        SELECT accession,max(updated_at) AS updated_at,max(index_filing_date) AS filing_date,
          count(DISTINCT issuer_hint) AS issuer_hints,min(issuer_hint) AS issuer_hint,
          arg_max(url,CASE WHEN issuer_hint IS NULL THEN 0 ELSE 1 END) AS preferred_url
        FROM shadow_discovery_metadata GROUP BY accession
      ), index_matches AS (
        SELECT accession,bool_or(participant_cik IN (SELECT unnest(?::BIGINT[]))) AS watched_participant,
               bool_or(participant_cik IN (SELECT unnest(?::BIGINT[]))) AS research_participant
        FROM shadow_index_participants GROUP BY accession
      ), processed AS (
        SELECT accession, source_id, first_seen_at FROM filings WHERE starts_with(source_id,'live:')
        QUALIFY row_number() OVER(PARTITION BY accession ORDER BY first_seen_at DESC,source_id)=1
      ), traits AS (
        SELECT t.accession,
          count_if(t.classification='verified_open_market_purchase' AND t.direct_indirect='D'
                   AND NOT coalesce(t.equity_swap,false)) AS purchases
        FROM (SELECT * FROM transactions WHERE starts_with(source_id,'live:')) t
        JOIN processed p USING(accession,source_id) GROUP BY 1
      ), attempts AS (
        SELECT accession,count(*) AS attempts,max(attempted_at) AS last_attempt,
               arg_max(result,attempted_at) AS last_result
        FROM shadow_document_attempts GROUP BY accession
      )
      SELECT d.accession,coalesce(m.preferred_url,d.document_url) AS url,d.form,d.first_discovered_at,
             m.updated_at,m.filing_date,m.issuer_hints,m.issuer_hint,p.source_id,
             i.watched_participant,i.research_participant,coalesce(t.purchases,0) AS purchases,coalesce(a.attempts,0) AS attempts,a.last_attempt,a.last_result
      FROM shadow_discoveries d LEFT JOIN metadata m USING(accession) LEFT JOIN index_matches i USING(accession)
      LEFT JOIN processed p USING(accession) LEFT JOIN traits t USING(accession) LEFT JOIN attempts a USING(accession)
      ORDER BY d.accession
    """,[list(watched_issuers),list(research_issuers)])
    watched,research = set(watched_issuers),set(research_issuers)
    for row in rows:
        day = row["filing_date"] or (row["updated_at"].astimezone(NY).date() if row["updated_at"] else None)
        row["fresh"] = row["form"]=="4" and bool(day and fresh_floor<=day<=today)
        explicit = row["issuer_hints"]==1
        row["watched_issuer_hint"] = explicit and row["issuer_hint"] in watched
        row["watch_priority"] = row["watched_issuer_hint"] or (not explicit and bool(row["watched_participant"]))
        row["carry_review"] = bool(row["watch_priority"] and row["form"]=="4" and day and carry_floor
                                   and carry_floor<=day<fresh_floor)
        row["relevance"] = ("confirmed_watched_issuer" if row["watched_issuer_hint"]
                            else "confirmed_research_issuer" if explicit and row["issuer_hint"] in research
                            else "confirmed_issuer_outside_research" if explicit
                            else "possible_watched_participant" if row["watched_participant"]
                            else "possible_research_participant" if row["research_participant"]
                            else "issuer_unresolved")
        row["queue_state"] = ("processed_supported_purchase" if row["purchases"] else "processed_without_supported_purchase"
                              if row["source_id"] else "fresh_form4_pending" if row["fresh"]
                              else "amendment_pending" if row["form"]=="4/A"
                              else "historical_backfill_pending" if day and day<fresh_floor
                              else "publication_date_unresolved")
    return rows


def prioritize(rows, *, fresh_limit, backfill_limit, deadline_allows_backfill, index_dates=()):
    pending = [row for row in rows if row["source_id"] is None]
    relevance = {"confirmed_watched_issuer":0,"possible_watched_participant":1,
                 "confirmed_research_issuer":2,"possible_research_participant":3,
                 "issuer_unresolved":4,"confirmed_issuer_outside_research":5}
    def order(row):
        rank = relevance.get(row.get("relevance"),0 if row["watched_issuer_hint"] else 4)
        return (rank,row["attempts"],
                -(row["updated_at"] or row["first_discovered_at"]).timestamp(),row["accession"])
    fresh = sorted((row for row in pending if row["fresh"]),key=order)
    backfill = (row for row in pending if row["filing_date"] in index_dates) if index_dates else (
        row for row in pending if not row["fresh"])
    old = sorted(backfill,key=lambda row:(row["form"]!="4",*order(row)))
    # Limited collection-only recovery for an enrolled issuer across a missed morning.
    carry = [row for row in old if row.get("carry_review")]
    current_watch = sum(bool(r.get("watch_priority")) for r in fresh)
    carry_budget = min(2,len(carry),max(0,fresh_limit-current_watch))
    selected = [(row,"fresh") for row in fresh[:fresh_limit-carry_budget]]
    selected += [(row,"watched_carry") for row in carry[:carry_budget]]
    return selected or [(row,"backfill") for row in old[:backfill_limit] if deadline_allows_backfill]


def summary(rows):
    return {"unique_accessions":len(rows),"composition":dict(Counter(r["queue_state"] for r in rows)),
            "fresh_filing_candidates":sum(r["fresh"] for r in rows),
            "watched_issuer_hints":sum(r["watched_issuer_hint"] for r in rows),
            "fresh_unprocessed_relevance":dict(Counter(r["relevance"] for r in rows if r["fresh"] and not r["source_id"])),
            "fresh_confirmed_watch_total":sum(r["fresh"] and r["watched_issuer_hint"] for r in rows),
            "fresh_confirmed_watch_hydrated":sum(r["fresh"] and r["watched_issuer_hint"] and r["source_id"] is not None for r in rows),
            "fresh_possible_or_confirmed_watch_total":sum(r["fresh"] and r["watch_priority"] for r in rows),
            "fresh_possible_or_confirmed_watch_hydrated":sum(r["fresh"] and r["watch_priority"] and r["source_id"] is not None for r in rows),
            "previously_failed_unresolved":sum(not r["source_id"] and r["last_result"] is not None for r in rows)}
