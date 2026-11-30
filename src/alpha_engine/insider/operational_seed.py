"""Build a bounded, local operational seed after validation."""
from datetime import UTC, datetime
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory
import json

import exchange_calendars

from alpha_engine.data.providers.alpaca import ADJUSTMENT
from alpha_engine.data.storage import Store
from alpha_engine.insider.ledger import database, transaction
from alpha_engine.insider.prospective_market import BENCHMARK_ID, approval_path, enrollments, previous_session

LIVE_TABLES = ("shadow_discoveries","shadow_runs","shadow_candidates","shadow_candidate_evidence",
               "shadow_outcome_checks","shadow_discovery_metadata","shadow_queue_receipts","shadow_document_attempts",
               "shadow_index_participants",
               "shadow_recovered_documents","shadow_market_receipts","shadow_market_bars","shadow_event_states","shadow_followups",
               "shadow_followup_observations","shadow_failed_document_receipts")


def attach(db, path):
    escaped = str(path.resolve()).replace("'","''")
    db.execute(f"ATTACH '{escaped}' AS existing (READ_ONLY)")


def build_seed(settings,source,destination):
    destination = Path(destination)
    if destination.exists():
        raise ValueError("Use a new destination for an operational seed")
    destination.parent.mkdir(parents=True,exist_ok=True)
    now = datetime.now(UTC)
    ids = [BENCHMARK_ID,*[r["security_id"] for r in enrollments(settings,now)]]
    calendar = exchange_calendars.get_calendar("XNYS")
    prior = previous_session(now)
    position = calendar.sessions.searchsorted(prior.isoformat())
    days = [d.date() for d in calendar.sessions[position-59:position+1]]
    with TemporaryDirectory(prefix=".phase4c-",dir=destination.parent) as base:
        stage = Path(base)/"operational"
        live_db = stage/"event_intelligence/insider.duckdb"
        counts = {}
        with database(live_db,settings.storage) as db:
            attach(db,source)
            with transaction(db):
                db.execute("INSERT INTO sources SELECT * FROM existing.sources WHERE kind='live'")
                for table in ("filings","owners","footnotes","transactions"):
                    db.execute(f"INSERT INTO {table} SELECT * FROM existing.{table} WHERE starts_with(source_id,'live:')")
                    counts[table] = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                for table in LIVE_TABLES:
                    db.execute(f"INSERT INTO {table} SELECT * FROM existing.{table}")
                    counts[table] = db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                db.execute("""UPDATE sources SET file_path='raw/sec_insider_live/'||sha256||'.gz'""")
                db.execute("""UPDATE shadow_market_receipts
                              SET file_path='raw/phase4c_market/'||payload_sha256||'.gz'""")
                db.execute("""UPDATE shadow_failed_document_receipts
                              SET file_path='raw/sec_insider_live/'||payload_sha256||'.gz'""")
            if db.execute("SELECT count(*) FROM historical_transactions").fetchone()[0]:
                raise ValueError("Historical archives escaped the operational export")
            db.execute("CHECKPOINT")
        with Store(stage,settings.batch_size,resources=settings.storage) as st:
            attach(st.db,settings.data_dir/"processed/alpha.duckdb")
            with transaction(st.db):
                st.db.execute("""INSERT INTO securities_master SELECT * FROM existing.securities_master
                                WHERE security_id IN (SELECT unnest(?::VARCHAR[]))""",[ids])
                st.db.execute("""INSERT INTO daily_prices
                  SELECT security_id,provider,session,NULL,NULL,NULL,close,volume,NULL,currency,adjustment,
                         source_url,payload_sha256,retrieved_at,last_seen_at,ingested_at
                  FROM existing.daily_prices WHERE security_id IN (SELECT unnest(?::VARCHAR[]))
                   AND provider='alpaca' AND currency='USD' AND adjustment=? AND session IN (SELECT unnest(?::DATE[]))
                   AND greatest(retrieved_at,ingested_at)<?
                """,[ids,ADJUSTMENT,days,now])
                counts["market_predictor_baseline"]=st.db.execute("SELECT count(*) FROM daily_prices").fetchone()[0]
            st.db.execute("CHECKPOINT")
        for name in ("sec_insider_live","phase4c_market","phase4c_identity"):
            target = stage/"raw"/name
            target.mkdir(parents=True,exist_ok=True)
            for path in (settings.data_dir/"raw"/name).glob("*.gz"):
                copy2(path,target/path.name)
        if approval_path(settings).is_file():
            copy2(approval_path(settings),stage/"event_intelligence"/approval_path(settings).name)
        manifest = {"created_at":now.isoformat(),"security_ids":ids,"row_counts":counts,
                    "historical_transactions_included":0,"credentials_included":False,"cost_usd":0,
                    "payload_bytes":sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())}
        (stage/"seed_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        stage.rename(destination)
    return {**manifest,"directory":str(destination)}
