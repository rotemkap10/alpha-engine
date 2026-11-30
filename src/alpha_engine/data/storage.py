from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import date, datetime
from hashlib import sha256
from importlib.resources import files
from itertools import batched
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4
import json
import re

import duckdb
import pyarrow as pa

from alpha_engine.config import StorageSettings
from alpha_engine.data.models import Fact, Filing, MarketBatch, Records, Security, Source, utc_now

SCHEMA_VERSION = 1


def encode(value) -> str:
    return json.dumps(value, default=str, sort_keys=True, separators=(",", ":"))


def stable_hash(value) -> str:
    return sha256(encode(value).encode()).hexdigest()


class Store:
    def __init__(self, data_dir: Path, batch_size: int = 5000, *,
                 resources: StorageSettings | None = None, read_only: bool = False):
        self.path = data_dir / "processed" / "alpha.duckdb"
        self.batch_size = batch_size
        self.resources = resources or StorageSettings()
        self.read_only = read_only

    def __enter__(self):
        if not self.read_only:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = duckdb.connect(str(self.path), read_only=self.read_only, config=self.resources.duckdb_config())
        try:
            self.db.execute("SET TimeZone = 'UTC'")
            self._initialize()
        except BaseException:
            self.db.close()
            raise
        return self

    def __exit__(self, *_):
        self.db.close()

    def _initialize(self) -> None:
        names = {row[0] for row in self.db.execute("SHOW TABLES").fetchall()}
        if "schema_versions" not in names:
            if self.read_only or names:
                raise ValueError("Refusing to initialize an existing unversioned database")
            with self.transaction():
                self.db.execute(files("alpha_engine.data").joinpath("schema.sql").read_text())
        version = self.db.execute("SELECT max(version) FROM schema_versions").fetchone()[0]
        if version != SCHEMA_VERSION:
            raise ValueError(f"Unsupported database schema version {version}; expected {SCHEMA_VERSION}")

    @contextmanager
    def transaction(self):
        self.db.begin()
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    @contextmanager
    def relation(self, name: str, rows):
        self.db.register(name, pa.Table.from_pylist(list(rows)))
        try:
            yield
        finally:
            self.db.unregister(name)

    def query(self, sql: str, parameters: list | None = None) -> list[dict]:
        cursor = self.db.execute(sql, parameters or [])
        columns = [col[0] for col in cursor.description]
        return [dict(zip(columns, row)) for row in cursor.fetchall()]

    def securities(self) -> list[Security]:
        return [Security(**row) for row in self.query("SELECT * FROM securities_master ORDER BY ticker, security_id")]

    def save_securities(self, candidates: list[Security], *, cik_source: Source | None = None) -> list[Security]:
        by_id = {row.security_id: row for row in self.securities()}
        by_listing: dict[tuple[str, str], list[Security]] = {}
        for row in by_id.values():
            by_listing.setdefault((row.exchange, row.ticker), []).append(row)
        saved = []
        identifiers = []
        observations = []
        for candidate in candidates:
            key = (candidate.exchange, candidate.ticker)
            old = by_id.get(candidate.security_id)
            if not candidate.security_id:
                options = [row for row in by_listing.get(key, []) if same_listing(row, candidate)]
                if len(options) == 1:
                    old = options[0]
                elif len(options) > 1:
                    raise ValueError(f"Ambiguous security identity for {candidate.ticker} on {candidate.exchange}")
            if old is not None and old.cik and candidate.cik and old.cik != candidate.cik:
                raise ValueError(f"Conflicting CIKs for {old.security_id}")
            row = replace(candidate, security_id=old.security_id if old else candidate.security_id or str(uuid4()))
            if old is not None:
                row = replace(
                    row, cik=row.cik or old.cik, sector=row.sector or old.sector,
                    listing_date=row.listing_date or old.listing_date,
                    delisting_date=row.delisting_date or old.delisting_date,
                    listing_status=old.listing_status if row.listing_status == "unknown" else row.listing_status,
                    security_type=old.security_type if row.security_type == "unknown" else row.security_type,
                    yahoo_symbol=row.yahoo_symbol or old.yahoo_symbol, benchmark=row.benchmark or old.benchmark,
                )
                directory_name = Path(urlsplit(candidate.source_url).path).name
                if (old.security_type == "fund" and candidate.security_type in {"common_stock", "unknown"}
                        and old.source_url.startswith("https://www.sec.gov/Archives/edgar/data/")
                        and directory_name in {"nasdaqlisted.txt", "otherlisted.txt"}):
                    row = replace(row, security_type="fund", source_url=old.source_url)
            identifiers.extend(self._identifiers(candidate, row.security_id, cik_source))
            snapshot = asdict(replace(candidate, security_id=row.security_id))
            snapshot.pop("observed_at")
            if cik_source is not None and candidate.cik is not None:
                snapshot["cik_source_url"] = cik_source.source_url
            observations.append(dict(observation_id=stable_hash(snapshot), security_id=row.security_id,
                                     snapshot=encode(snapshot), observed_at=row.observed_at))
            if old and (old.exchange, old.ticker) != key:
                old_key = (old.exchange, old.ticker)
                by_listing[old_key] = [entry for entry in by_listing[old_key] if entry.security_id != row.security_id]
            by_id[row.security_id] = row
            by_listing[key] = [entry for entry in by_listing.get(key, []) if entry.security_id != row.security_id] + [row]
            saved.append(row)
        master_rows = {row.security_id: vars(row) for row in saved}
        for chunk in batched(master_rows.values(), self.batch_size):
            with self.relation("incoming_securities", chunk):
                self.db.execute("INSERT OR REPLACE INTO securities_master BY NAME SELECT * FROM incoming_securities")
        unique_identifiers = {(r["security_id"], r["scheme"], r["identifier"], r["venue"], r["source_url"]): r for r in identifiers}
        for chunk in batched(unique_identifiers.values(), self.batch_size):
            with self.relation("incoming_identifiers", chunk):
                self.db.execute("""
                    INSERT INTO security_identifiers BY NAME SELECT * FROM incoming_identifiers
                    ON CONFLICT DO UPDATE SET last_observed_at = greatest(
                        security_identifiers.last_observed_at, excluded.last_observed_at)
                """)
        for chunk in batched(observations, self.batch_size):
            with self.relation("incoming_reference_observations", chunk):
                self.db.execute("INSERT OR IGNORE INTO security_reference_observations BY NAME SELECT * FROM incoming_reference_observations")
        return saved

    @staticmethod
    def _identifiers(row: Security, security_id: str, cik_source: Source | None):
        for scheme, value, venue in (
            ("ticker", row.ticker, row.exchange), ("yahoo", row.yahoo_symbol, row.exchange), ("cik", row.cik, ""),
        ):
            if value is None:
                continue
            url, at = row.source_url, row.observed_at
            if scheme == "cik" and cik_source is not None:
                url, at = cik_source.source_url, cik_source.retrieved_at
            yield dict(security_id=security_id, scheme=scheme, identifier=str(value), venue=venue, source_url=url,
                       first_observed_at=at, last_observed_at=at)

    def issue(self, run_id: str, dataset: str, target: str, severity: str, code: str, detail: str,
              period: date | None = None) -> None:
        self.db.execute("INSERT INTO data_quality_issues VALUES (nextval('issue_sequence'), ?, ?, ?, ?, ?, ?, ?, current_timestamp)",
                        [run_id, dataset, target, period, severity, code, detail])

    def bind_market_identifier(self, security_id: str, identifier: str, source: Source) -> bool:
        scheme = f"{source.provider}:symbol_id"
        conflict = self.db.execute("""
            SELECT 1 FROM security_identifiers WHERE scheme = ?
            AND ((security_id = ? AND identifier <> ?) OR (identifier = ? AND security_id <> ?)) LIMIT 1
        """, [scheme, security_id, identifier, identifier, security_id]).fetchone()
        if conflict:
            return False
        self.db.execute("""
            INSERT INTO security_identifiers VALUES (?, ?, ?, '', ?, NULL, NULL, ?, ?)
            ON CONFLICT DO UPDATE SET last_observed_at = greatest(
                security_identifiers.last_observed_at, excluded.last_observed_at)
        """, [security_id, scheme, identifier, source.source_url.split("?", 1)[0],
              source.retrieved_at, source.retrieved_at])
        return True

    def save_market(self, run_id: str, security_id: str, market: MarketBatch, start: date, end: date,
                    *, first_price_window: bool = False) -> tuple[int, int]:
        metrics = {"daily_prices": (market.prices, ("session",)),
                   "corporate_actions": (market.actions, ("session", "action_type"))}
        invalid = 0
        for dataset, (items, keys) in metrics.items():
            rows = {}
            conflicts = set()
            for item in items:
                row = asdict(item)
                if not start <= item.session < end:
                    invalid += 1
                    self.issue(run_id, dataset, security_id, "error", "out_of_window", "Source observation was outside the requested date window", item.session)
                    continue
                key = tuple(row[column] for column in keys)
                if key in rows:
                    self.issue(run_id, dataset, security_id, "warning", "duplicate_source_key", "Repeated date or action key in one payload", item.session)
                    if rows[key] != row:
                        self.issue(run_id, dataset, security_id, "error", "conflicting_source_values", encode([rows[key], row]), item.session)
                        conflicts.add(key)
                else:
                    rows[key] = row
            accepted = {key: row for key, row in rows.items() if key not in conflicts}
            invalid += len(conflicts)
            append_only = first_price_window and dataset == "daily_prices"
            if not append_only:
                self._flag_missing_market_rows(run_id, dataset, security_id, market, start, end, rows)
            for chunk in batched(accepted.values(), self.batch_size):
                at = utc_now()
                records = []
                for row in chunk:
                    source = market.price_sources.get(row["session"], market.source) if dataset == "daily_prices" else market.source
                    records.append({**row, **vars(source), "security_id": security_id, "ingested_at": at,
                                    "last_seen_at": source.retrieved_at})
                with self.relation("incoming_market", records):
                    if append_only:
                        self.db.execute("INSERT INTO daily_prices BY NAME SELECT * FROM incoming_market")
                    else:
                        self._merge_market(run_id, dataset, keys, tuple(chunk[0]))
        return len(market.prices) + len(market.actions), invalid

    def _flag_missing_market_rows(self, run_id, dataset, security_id, market, start, end, rows):
        if dataset == "corporate_actions" and not market.actions_complete:
            return
        if dataset == "daily_prices" and not market.prices:
            return  # The empty-response checkpoint records the failure.
        column = "session, action_type" if dataset == "corporate_actions" else "session"
        stored = self.db.execute(f"""
            SELECT {column} FROM {dataset}
            WHERE security_id = ? AND provider = ? AND session >= ? AND session < ? AND last_seen_at < ?
        """, [security_id, market.source.provider, start, end, market.source.retrieved_at]).fetchall()
        for key in set(stored) - rows.keys():
            self.issue(run_id, dataset, security_id, "warning", "missing_from_refresh",
                       f"Previously recorded observation {key} absent from a newer response; retained prior value", key[0])

    def _merge_market(self, run_id: str, dataset: str, keys: tuple[str, ...], data_columns: tuple[str, ...]) -> None:
        pk = ("security_id", "provider", *keys)
        values = tuple(column for column in data_columns if column not in keys)
        join = " AND ".join(f"old.{col} = new.{col}" for col in pk)
        changed = " OR ".join(f"old.{col} IS DISTINCT FROM new.{col}" for col in values)
        self.db.execute(f"""
            INSERT INTO market_revisions
            SELECT nextval('revision_sequence'), ?, new.security_id, new.provider, new.session,
                   'provider_values_changed', to_json(old), to_json(new), current_timestamp, ?
            FROM incoming_market new JOIN {dataset} old ON {join}
            WHERE new.retrieved_at > old.last_seen_at AND ({changed})
        """, [dataset, run_id])
        updates = ", ".join(f"{col} = new.{col}" for col in (*values, "retrieved_at", "source_url", "payload_sha256", "ingested_at", "last_seen_at"))
        self.db.execute(f"""
            MERGE INTO {dataset} old USING incoming_market new ON {join}
            WHEN MATCHED AND new.retrieved_at > old.last_seen_at AND ({changed}) THEN UPDATE SET {updates}
            WHEN MATCHED AND new.retrieved_at > old.last_seen_at THEN UPDATE SET last_seen_at = new.last_seen_at
            WHEN NOT MATCHED THEN INSERT BY NAME
        """)

    def save_filings(self, run_id: str, rows: Records[Filing]) -> int:
        records = self._sec_batches(run_id, "filings", rows)
        for chunk in records:
            with self.relation("incoming_filings", chunk):
                self.db.execute("""
                    INSERT INTO data_quality_issues
                    SELECT nextval('issue_sequence'), ?, 'filings', old.cik::VARCHAR, old.filed_date,
                           'warning', 'filing_metadata_changed',
                           concat(old.accession, ' had differing metadata; retained earlier populated values. ',
                                  to_json(old), ' newer payload ', to_json(new)), current_timestamp
                    FROM filings old JOIN incoming_filings new USING (cik, accession, provider)
                    WHERE new.retrieved_at > old.retrieved_at AND (
                        old.form <> new.form OR old.filed_date <> new.filed_date OR
                        (old.acceptance_raw IS NOT NULL AND new.acceptance_raw IS NOT NULL AND
                           old.acceptance_at IS DISTINCT FROM new.acceptance_at) OR
                        (old.period_end IS NOT NULL AND new.period_end IS NOT NULL AND old.period_end <> new.period_end) OR
                        (old.document_url IS NOT NULL AND new.document_url IS NOT NULL AND old.document_url <> new.document_url)
                    )
                """, [run_id])
                self.db.execute("""
                    MERGE INTO filings old USING incoming_filings new
                    ON old.cik = new.cik AND old.accession = new.accession AND old.provider = new.provider
                    WHEN MATCHED AND new.retrieved_at >= old.retrieved_at AND (
                        (old.acceptance_at IS NULL AND new.acceptance_at IS NOT NULL) OR
                        (old.document_url IS NULL AND new.document_url IS NOT NULL) OR
                        (old.items IS NULL AND new.items IS NOT NULL)
                    ) THEN UPDATE SET acceptance_at = coalesce(old.acceptance_at, new.acceptance_at),
                        acceptance_raw = CASE WHEN old.acceptance_at IS NULL AND new.acceptance_at IS NOT NULL
                                              THEN new.acceptance_raw ELSE coalesce(old.acceptance_raw, new.acceptance_raw) END,
                        document_url = coalesce(old.document_url, new.document_url),
                        items = coalesce(old.items, new.items), retrieved_at = new.retrieved_at,
                        source_url = new.source_url, payload_sha256 = new.payload_sha256, ingested_at = new.ingested_at
                    WHEN NOT MATCHED THEN INSERT BY NAME
                """)
        return len(rows.rows)

    def save_facts(self, run_id: str, rows: Records[Fact]) -> int:
        for chunk in self._sec_batches(run_id, "fundamental_facts", rows):
            with self.relation("incoming_facts", chunk):
                self.db.execute("INSERT OR IGNORE INTO fundamental_facts BY NAME SELECT * FROM incoming_facts")
        return len(rows.rows)

    def _sec_batches(self, run_id, dataset, records):
        seen = set()
        at = utc_now()
        for chunk in batched(records.rows, self.batch_size):
            batch = []
            for row, source in chunk:
                data = vars(row).copy()
                if isinstance(row, Fact):
                    key = stable_hash((source.provider, data))
                    data["observation_id"] = key
                else:
                    key = (source.provider, row.cik, row.accession)
                if key in seen:
                    self.issue(run_id, dataset, str(row.cik), "warning", "duplicate_source_key", f"Repeated source key {key}")
                    continue
                seen.add(key)
                batch.append({**data, **vars(source), "ingested_at": at})
            if batch:
                yield batch

    def facts_as_of(self, cutoff: datetime, *, allow_acceptance_proxy: bool = False,
                    cik: int | None = None) -> list[dict]:
        sql, parameters = self._fact_snapshot_query(cutoff, allow_acceptance_proxy, cik)
        return self.query(sql, parameters)

    @contextmanager
    def fact_batches_as_of(self, cutoff: datetime, *, allow_acceptance_proxy: bool = False,
                           cik: int | None = None):
        """Yield an Arrow reader on the current connection. Consume it before issuing another query."""
        sql, parameters = self._fact_snapshot_query(cutoff, allow_acceptance_proxy, cik)
        reader = self.db.execute(sql, parameters).fetch_record_batch(self.batch_size)
        try:
            yield reader
        finally:
            reader.close()

    @staticmethod
    def _fact_snapshot_query(cutoff, allow_acceptance_proxy, cik):
        if cutoff.tzinfo is None or cutoff.utcoffset() is None:
            raise ValueError("An aware cutoff timestamp is required")
        issuer_filter = "WHERE f.cik = ?" if cik is not None else ""
        parameters = [allow_acceptance_proxy] * 3
        if cik is not None:
            parameters.append(cik)
        return f"""
            WITH eligible AS (
                SELECT f.*, coalesce(f.availability_at, d.availability_at,
                    CASE WHEN ? THEN d.acceptance_at END) AS cutoff_timestamp,
                    CASE WHEN f.availability_at IS NOT NULL THEN f.availability_method
                         WHEN d.availability_at IS NOT NULL THEN d.availability_method
                         WHEN ? AND d.acceptance_at IS NOT NULL THEN 'sec_acceptance_proxy' END AS cutoff_method,
                    CASE WHEN f.availability_at IS NOT NULL THEN f.availability_confidence
                         WHEN d.availability_at IS NOT NULL THEN d.availability_confidence
                         WHEN ? AND d.acceptance_at IS NOT NULL THEN 'unverified_proxy' END AS cutoff_confidence
                FROM fundamental_facts f LEFT JOIN filings d USING (provider, cik, accession)
                {issuer_filter}
            ) SELECT * FROM eligible WHERE cutoff_timestamp < ?
            ORDER BY cik, taxonomy, concept, period_end, cutoff_timestamp, observation_id
        """, [*parameters, cutoff]


def same_listing(old: Security, new: Security) -> bool:
    if old.delisting_date or old.listing_status == "delisted":
        return False
    if old.cik is not None and new.cik is not None:
        return old.cik == new.cik
    # Only link a mapping without dual CIK evidence when the observed names strongly agree.
    def normalize(name: str) -> str:
        name = name.split(" - ", 1)[0].lower()
        name = re.sub(r"\s+\([a-z]{2}\)\s*$", "", name)
        name = re.sub(r"\s+(?:class [a-z]\s+)?common (?:stock|shares)\s*$", "", name)
        name = re.sub(r"^the\s+|\s+\(the\)\s*$", "", name)
        return "".join(re.findall(r"[a-z0-9]+", name.replace("incorporated", "inc").replace("corporation", "corp")))
    return normalize(old.name) == normalize(new.name)
