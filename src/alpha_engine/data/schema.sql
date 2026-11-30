CREATE TABLE schema_versions (version INTEGER PRIMARY KEY, installed_at TIMESTAMPTZ NOT NULL);
INSERT INTO schema_versions VALUES (1, current_timestamp);

CREATE TABLE securities_master (
    security_id VARCHAR PRIMARY KEY, ticker VARCHAR NOT NULL, name VARCHAR NOT NULL,
    exchange VARCHAR NOT NULL, cik BIGINT, sector VARCHAR, security_type VARCHAR NOT NULL,
    listing_status VARCHAR NOT NULL, benchmark BOOLEAN NOT NULL, yahoo_symbol VARCHAR,
    listing_date DATE, delisting_date DATE, source_url VARCHAR NOT NULL, observed_at TIMESTAMPTZ NOT NULL,
    source_as_of_raw VARCHAR
);
CREATE TABLE security_identifiers (
    security_id VARCHAR NOT NULL, scheme VARCHAR NOT NULL, identifier VARCHAR NOT NULL,
    venue VARCHAR NOT NULL, source_url VARCHAR NOT NULL, valid_from DATE, valid_to DATE,
    first_observed_at TIMESTAMPTZ NOT NULL, last_observed_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (security_id, scheme, identifier, venue, source_url)
);
CREATE TABLE security_reference_observations (
    observation_id VARCHAR PRIMARY KEY, security_id VARCHAR NOT NULL,
    snapshot JSON NOT NULL, observed_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE daily_prices (
    security_id VARCHAR NOT NULL, provider VARCHAR NOT NULL, session DATE NOT NULL,
    open DOUBLE, high DOUBLE, low DOUBLE, close DOUBLE, volume DOUBLE, adj_close DOUBLE,
    currency VARCHAR, adjustment VARCHAR NOT NULL, source_url VARCHAR NOT NULL, payload_sha256 VARCHAR,
    retrieved_at TIMESTAMPTZ NOT NULL, last_seen_at TIMESTAMPTZ NOT NULL, ingested_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (security_id, provider, session)
);
CREATE TABLE corporate_actions (
    security_id VARCHAR NOT NULL, provider VARCHAR NOT NULL, session DATE NOT NULL,
    action_type VARCHAR NOT NULL, value DOUBLE NOT NULL, currency VARCHAR, split_numerator DOUBLE, split_denominator DOUBLE,
    source_url VARCHAR NOT NULL, payload_sha256 VARCHAR, retrieved_at TIMESTAMPTZ NOT NULL,
    last_seen_at TIMESTAMPTZ NOT NULL, ingested_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (security_id, provider, session, action_type)
);
CREATE TABLE market_revisions (
    revision_id BIGINT PRIMARY KEY, dataset VARCHAR NOT NULL, security_id VARCHAR NOT NULL,
    provider VARCHAR NOT NULL, session DATE NOT NULL, reason VARCHAR NOT NULL,
    before_values JSON NOT NULL, after_values JSON NOT NULL, detected_at TIMESTAMPTZ NOT NULL,
    run_id VARCHAR NOT NULL
);
CREATE SEQUENCE revision_sequence;

CREATE TABLE filings (
    cik BIGINT NOT NULL, accession VARCHAR NOT NULL, provider VARCHAR NOT NULL,
    form VARCHAR NOT NULL, filed_date DATE NOT NULL, period_end DATE,
    acceptance_at TIMESTAMPTZ, acceptance_raw VARCHAR, items VARCHAR, document_url VARCHAR,
    availability_at TIMESTAMPTZ, availability_method VARCHAR, availability_confidence VARCHAR,
    source_url VARCHAR NOT NULL, payload_sha256 VARCHAR, retrieved_at TIMESTAMPTZ NOT NULL, ingested_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (cik, accession, provider)
);
CREATE TABLE fundamental_facts (
    observation_id VARCHAR PRIMARY KEY, cik BIGINT NOT NULL, provider VARCHAR NOT NULL,
    taxonomy VARCHAR NOT NULL, concept VARCHAR NOT NULL, unit VARCHAR NOT NULL, currency VARCHAR,
    value_raw VARCHAR, period_start DATE, period_end DATE,
    fiscal_year INTEGER, fiscal_period VARCHAR, form VARCHAR, accession VARCHAR,
    filed_date DATE, frame VARCHAR,
    availability_at TIMESTAMPTZ, availability_method VARCHAR, availability_confidence VARCHAR,
    source_url VARCHAR NOT NULL, payload_sha256 VARCHAR, retrieved_at TIMESTAMPTZ NOT NULL, ingested_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE verified_share_counts (
    observation_id VARCHAR PRIMARY KEY, security_id VARCHAR NOT NULL, measured_on DATE NOT NULL,
    shares DECIMAL(38,0) NOT NULL CHECK (shares > 0), availability_at TIMESTAMPTZ,
    source_url VARCHAR NOT NULL, evidence VARCHAR NOT NULL, ingested_at TIMESTAMPTZ NOT NULL
);
CREATE VIEW historical_security_market_cap AS
SELECT p.security_id, p.session, p.currency, p.close, q.shares,
       p.close * q.shares AS market_cap, q.availability_at AS shares_availability_at,
       q.observation_id AS shares_observation_id, p.provider AS price_provider,
       p.source_url AS price_source_url, q.source_url AS shares_source_url
FROM daily_prices p JOIN verified_share_counts q ON p.security_id = q.security_id AND p.session = q.measured_on
WHERE p.adjustment = 'unadjusted_verified' AND p.close > 0 AND isfinite(p.close)
  AND regexp_matches(p.currency, '^[A-Z]{3}$');
CREATE TABLE earnings_events (
    event_id VARCHAR PRIMARY KEY, cik BIGINT, security_id VARCHAR, accession VARCHAR,
    period_end DATE, announcement_at TIMESTAMPTZ, announcement_raw VARCHAR,
    announcement_precision VARCHAR, announcement_method VARCHAR, announcement_confidence VARCHAR,
    acceptance_at TIMESTAMPTZ, availability_at TIMESTAMPTZ,
    availability_method VARCHAR, availability_confidence VARCHAR, source_url VARCHAR NOT NULL,
    retrieved_at TIMESTAMPTZ NOT NULL, ingested_at TIMESTAMPTZ NOT NULL
);

CREATE TABLE ingestion_runs (
    run_id VARCHAR PRIMARY KEY, dataset VARCHAR NOT NULL, provider VARCHAR NOT NULL,
    started_at TIMESTAMPTZ NOT NULL, finished_at TIMESTAMPTZ, status VARCHAR NOT NULL, scope JSON NOT NULL,
    metrics JSON, detail VARCHAR
);
CREATE TABLE ingestion_checkpoints (
    dataset VARCHAR NOT NULL, provider VARCHAR NOT NULL, target VARCHAR NOT NULL,
    mode VARCHAR NOT NULL, requested_start DATE NOT NULL, requested_end DATE NOT NULL,
    actual_start DATE NOT NULL, actual_end DATE NOT NULL,
    status VARCHAR NOT NULL, code VARCHAR, detail VARCHAR, rows_seen BIGINT NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL, run_id VARCHAR NOT NULL,
    PRIMARY KEY (dataset, provider, target, mode, requested_start, requested_end)
);
CREATE TABLE data_quality_issues (
    issue_id BIGINT PRIMARY KEY, run_id VARCHAR NOT NULL, dataset VARCHAR NOT NULL,
    target VARCHAR NOT NULL, period DATE, severity VARCHAR NOT NULL,
    code VARCHAR NOT NULL, detail VARCHAR NOT NULL, detected_at TIMESTAMPTZ NOT NULL
);
CREATE SEQUENCE issue_sequence;
