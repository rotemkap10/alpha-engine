"""Versioned SEC ownership evidence in a separate local DuckDB."""
from contextlib import contextmanager
from pathlib import Path
from datetime import date
import fcntl

import duckdb

VERSION = "sec.insider.ownership.v1"
NY = "America/New_York"
LOCK_DATE = date(2023, 1, 1)
TABLES = ("SUBMISSION", "REPORTINGOWNER", "NONDERIV_TRANS", "DERIV_TRANS", "FOOTNOTES")
SCHEMA = """
CREATE TABLE IF NOT EXISTS sources (
  source_id VARCHAR PRIMARY KEY, kind VARCHAR NOT NULL, source_url VARCHAR NOT NULL,
  sha256 VARCHAR NOT NULL, retrieved_at TIMESTAMPTZ NOT NULL, file_path VARCHAR NOT NULL,
  ledger_version VARCHAR NOT NULL, counts JSON NOT NULL
);
CREATE TABLE IF NOT EXISTS filings (
  source_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, form VARCHAR NOT NULL,
  issuer_cik BIGINT NOT NULL, issuer_name VARCHAR, ticker VARCHAR,
  filing_date DATE NOT NULL, period_end DATE, original_submission_date DATE,
  acceptance_at TIMESTAMPTZ, dissemination_at TIMESTAMPTZ, first_seen_at TIMESTAMPTZ,
  available_at TIMESTAMPTZ NOT NULL, availability_basis VARCHAR NOT NULL,
  plan_10b5_1 BOOLEAN, remarks VARCHAR,
  PRIMARY KEY (source_id, accession)
);
CREATE TABLE IF NOT EXISTS owners (
  source_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, owner_row BIGINT NOT NULL,
  owner_cik BIGINT, owner_name VARCHAR, relationship VARCHAR, officer_title VARCHAR,
  relationship_other VARCHAR, director BOOLEAN, officer BOOLEAN, ten_percent BOOLEAN,
  PRIMARY KEY (source_id, accession, owner_row)
);
CREATE TABLE IF NOT EXISTS footnotes (
  source_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, footnote_id VARCHAR NOT NULL,
  content VARCHAR NOT NULL, PRIMARY KEY (source_id, accession, footnote_id)
);
CREATE TABLE IF NOT EXISTS transactions (
  source_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, derivative BOOLEAN NOT NULL, source_row VARCHAR NOT NULL,
  security_title VARCHAR, transaction_date DATE, deemed_execution_date DATE, transaction_code VARCHAR,
  acquisition_disposition VARCHAR, shares DECIMAL(27,8), price DECIMAL(27,8),
  value DECIMAL(32,8), reported_total_value DECIMAL(32,8),
  shares_after DECIMAL(27,8), shares_before_inferred DECIMAL(27,8),
  direct_indirect VARCHAR, nature_of_ownership VARCHAR, underlying_title VARCHAR,
  underlying_shares DECIMAL(27,8), exercise_price DECIMAL(27,8), equity_swap BOOLEAN,
  evidence_footnote_ids VARCHAR[], classification VARCHAR NOT NULL,
  quality_flags VARCHAR[], economic_fingerprint VARCHAR,
  PRIMARY KEY (source_id, accession, derivative, source_row)
);
CREATE TABLE IF NOT EXISTS shadow_discoveries (
  accession VARCHAR PRIMARY KEY, document_url VARCHAR NOT NULL, form VARCHAR NOT NULL,
  first_discovered_at TIMESTAMPTZ NOT NULL, discovery_kind VARCHAR NOT NULL, discovery_sha256 VARCHAR NOT NULL
);
CREATE TABLE IF NOT EXISTS shadow_runs (
  run_id VARCHAR PRIMARY KEY, decision_session DATE NOT NULL, started_at TIMESTAMPTZ NOT NULL,
  recorded_at TIMESTAMPTZ NOT NULL, cutoff_at TIMESTAMPTZ NOT NULL,
  mode VARCHAR NOT NULL, status VARCHAR NOT NULL, input_hash VARCHAR NOT NULL, policy_hash VARCHAR NOT NULL,
  next_execution_session DATE, source_receipts JSON NOT NULL
);
CREATE TABLE IF NOT EXISTS shadow_candidates (
  run_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, input_source_id VARCHAR,
  first_seen_at TIMESTAMPTZ, eligible BOOLEAN NOT NULL, rank BIGINT, rule_value DECIMAL(32,8),
  reasons VARCHAR[], PRIMARY KEY (run_id, accession)
);
CREATE TABLE IF NOT EXISTS shadow_candidate_evidence (
  run_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, evidence JSON NOT NULL,
  PRIMARY KEY (run_id, accession)
);
CREATE TABLE IF NOT EXISTS shadow_outcome_checks (
  run_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, horizon_sessions INTEGER NOT NULL
    CHECK (horizon_sessions IN (20,60,90)),
  entry_session DATE NOT NULL, target_session DATE NOT NULL, first_review_session DATE NOT NULL,
  scheduled_at TIMESTAMPTZ NOT NULL,
  status VARCHAR NOT NULL CHECK (status IN ('awaiting_prospective_evidence')),
  PRIMARY KEY (run_id, accession, horizon_sessions)
);
CREATE TABLE IF NOT EXISTS shadow_discovery_metadata (
  accession VARCHAR NOT NULL, url VARCHAR NOT NULL, form VARCHAR NOT NULL, updated_at TIMESTAMPTZ,
  index_filing_date DATE, issuer_hint BIGINT, kind VARCHAR NOT NULL, sha256 VARCHAR NOT NULL,
  PRIMARY KEY (accession,kind,sha256)
);
CREATE TABLE IF NOT EXISTS shadow_queue_receipts (
  kind VARCHAR NOT NULL, sha256 VARCHAR NOT NULL, retrieved_at TIMESTAMPTZ NOT NULL,
  rows BIGINT NOT NULL, duplicates BIGINT NOT NULL, PRIMARY KEY (kind,sha256)
);
CREATE TABLE IF NOT EXISTS shadow_index_participants (
  accession VARCHAR NOT NULL, participant_cik BIGINT NOT NULL, sha256 VARCHAR NOT NULL,
  PRIMARY KEY (accession,participant_cik,sha256)
);
CREATE TABLE IF NOT EXISTS shadow_document_attempts (
  accession VARCHAR NOT NULL, attempted_at TIMESTAMPTZ NOT NULL, lane VARCHAR NOT NULL, result VARCHAR NOT NULL,
  PRIMARY KEY (accession,attempted_at)
);
CREATE TABLE IF NOT EXISTS shadow_failed_document_receipts (
  accession VARCHAR NOT NULL, retrieved_at TIMESTAMPTZ NOT NULL, source_url VARCHAR NOT NULL,
  payload_sha256 VARCHAR NOT NULL, file_path VARCHAR NOT NULL,
  PRIMARY KEY (accession,retrieved_at)
);
CREATE TABLE IF NOT EXISTS shadow_recovered_documents (
  source_id VARCHAR PRIMARY KEY, accession VARCHAR NOT NULL, parsed_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS shadow_market_receipts (
  receipt_id VARCHAR PRIMARY KEY, kind VARCHAR NOT NULL, session DATE NOT NULL, symbols VARCHAR[] NOT NULL,
  source_url VARCHAR NOT NULL, payload_sha256 VARCHAR NOT NULL, retrieved_at TIMESTAMPTZ NOT NULL, file_path VARCHAR NOT NULL,
  details JSON NOT NULL
);
CREATE TABLE IF NOT EXISTS shadow_market_bars (
  security_id VARCHAR NOT NULL, ticker VARCHAR NOT NULL, session DATE NOT NULL, receipt_id VARCHAR NOT NULL,
  open DOUBLE NOT NULL, close DOUBLE NOT NULL, volume DOUBLE NOT NULL,
  ingested_at TIMESTAMPTZ NOT NULL, PRIMARY KEY (security_id,session,receipt_id)
);
CREATE TABLE IF NOT EXISTS shadow_event_states (
  run_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, state VARCHAR NOT NULL,
  PRIMARY KEY (run_id,accession)
);
CREATE TABLE IF NOT EXISTS shadow_followups (
  run_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, horizon INTEGER NOT NULL CHECK(horizon IN (20,60,90)),
  cohort VARCHAR NOT NULL, security_id VARCHAR NOT NULL, ticker VARCHAR NOT NULL, benchmark_id VARCHAR NOT NULL,
  decision_at TIMESTAMPTZ NOT NULL, entry_session DATE NOT NULL, target_session DATE NOT NULL, review_session DATE NOT NULL,
  entry_eligible BOOLEAN NOT NULL, costs_bps INTEGER[] NOT NULL, decision_evidence JSON NOT NULL,
  PRIMARY KEY (run_id,accession,horizon)
);
CREATE TABLE IF NOT EXISTS shadow_followup_observations (
  run_id VARCHAR NOT NULL, accession VARCHAR NOT NULL, horizon INTEGER NOT NULL,
  observed_at TIMESTAMPTZ NOT NULL, status VARCHAR NOT NULL, evidence JSON NOT NULL,
  PRIMARY KEY (run_id,accession,horizon,status)
);
CREATE TABLE IF NOT EXISTS text_event_observations (
  event_id VARCHAR PRIMARY KEY, issuer_cik BIGINT NOT NULL, earlier_accession VARCHAR NOT NULL,
  later_accession VARCHAR NOT NULL, section VARCHAR NOT NULL, observed_at TIMESTAMPTZ NOT NULL,
  collection_scope VARCHAR NOT NULL, analysis_version VARCHAR NOT NULL, evidence JSON NOT NULL
);
CREATE VIEW IF NOT EXISTS historical_filings AS
SELECT f.* FROM filings f JOIN sources s USING (source_id)
WHERE s.kind='archive' AND f.filing_date<DATE '2023-01-01'
  AND f.available_at<TIMESTAMPTZ '2023-01-01 05:00:00+00';
CREATE VIEW IF NOT EXISTS historical_transactions AS
SELECT t.* FROM transactions t JOIN historical_filings f USING (source_id, accession)
WHERE t.transaction_date<DATE '2023-01-01';
"""


@contextmanager
def database(path, resources, *, read_only=False):
    path = Path(path)
    if read_only:
        db = duckdb.connect(str(path), read_only=True, config=resources.duckdb_config())
        try:
            db.execute("SET TimeZone='UTC'")
            yield db
        finally:
            db.close()
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix(".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = duckdb.connect(str(path), config=resources.duckdb_config())
        try:
            db.execute("SET TimeZone='UTC'")
            db.execute(SCHEMA)
            yield db
        finally:
            db.close()


@contextmanager
def transaction(db):
    db.execute("BEGIN")
    try:
        yield
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise


def query(db, sql, params=None):
    cursor = db.execute(sql, params or [])
    names = [column[0] for column in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]
