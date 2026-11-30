from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import polars as pl

from alpha_engine.data.calendar import sessions
from alpha_engine.data.ingestion import Window
from alpha_engine.data.models import Security, utc_now
from alpha_engine.data.storage import Store, encode


@contextmanager
def audit_scope(store: Store, securities: list[Security], window: Window):
    try:
        store.db.execute("""
            CREATE TEMP TABLE coverage_targets (security_id VARCHAR, ticker VARCHAR, cik BIGINT,
                sector VARCHAR, benchmark BOOLEAN, listing_date DATE, delisting_date DATE);
            CREATE TEMP TABLE coverage_sessions (session DATE, sequence BIGINT);
        """)
        if securities:
            with store.relation("targets_arrow", [
                {key: getattr(row, key) for key in ("security_id", "ticker", "cik", "sector", "benchmark", "listing_date", "delisting_date")}
                for row in securities
            ]):
                store.db.execute("INSERT INTO coverage_targets BY NAME SELECT * FROM targets_arrow")
        dates = sessions(window.start, window.end)
        if dates:
            with store.relation("sessions_arrow", [{"session": day, "sequence": index} for index, day in enumerate(dates)]):
                store.db.execute("INSERT INTO coverage_sessions SELECT * FROM sessions_arrow")
        store.db.execute("""
            CREATE TEMP VIEW expected_sessions AS
            SELECT t.security_id, t.ticker, t.sector, d.session
            FROM coverage_targets t CROSS JOIN coverage_sessions d
            WHERE (t.listing_date IS NULL OR d.session >= t.listing_date)
              AND (t.delisting_date IS NULL OR d.session <= t.delisting_date);
        """)
        yield
    finally:
        store.db.execute("DROP VIEW IF EXISTS expected_sessions; DROP TABLE IF EXISTS coverage_sessions; DROP TABLE IF EXISTS coverage_targets")


def coverage(store: Store, window: Window, provider: str) -> list[dict]:
    price_rows = store.query("""
        SELECT 'daily_prices' AS dataset, e.security_id, e.ticker, e.sector, year(e.session) AS year,
               count(p.session) AS observations, count(*) AS expected,
               count_if(p.session IS NOT NULL AND p.close IS NOT NULL AND isfinite(p.close) AND p.close > 0) AS with_positive_close,
               count_if(p.session IS NOT NULL AND (p.open IS NULL OR p.high IS NULL OR p.low IS NULL
                   OR p.close IS NULL OR p.volume IS NULL OR p.adj_close IS NULL)) AS missing_field_rows,
               round(100.0 * (1 - count(p.session)::DOUBLE / count(*)), 4) AS missing_pct,
               min(p.session) AS first_observation, max(p.session) AS last_observation
        FROM expected_sessions e LEFT JOIN daily_prices p ON e.security_id = p.security_id AND e.session = p.session AND p.provider = ?
        GROUP BY ALL ORDER BY e.ticker, e.security_id, year
    """, [provider])
    sqls = {
        "corporate_actions": ("corporate_actions", "security_id", "session", "AND d.provider = ?"),
        "filings": ("filings", "cik", "filed_date", ""),
        "fundamental_facts": ("fundamental_facts", "cik", "filed_date", ""),
        "earnings_events": ("earnings_events", "cik", "period_end", ""),
    }
    rows = list(price_rows)
    for dataset, (table, key, date_column, provider_sql) in sqls.items():
        params = [window.start, window.end]
        if provider_sql:
            params.append(provider)
        params.extend([window.start.year, (window.end - timedelta(days=1)).year + 1, dataset])
        rows.extend(store.query(f"""
            WITH observed AS (
                SELECT d.{key} AS target_key, year(d.{date_column}) AS year, count(*) AS observations,
                    min(d.{date_column}) AS first_observation, max(d.{date_column}) AS last_observation
                FROM {table} d WHERE d.{date_column} >= ? AND d.{date_column} < ? {provider_sql}
                GROUP BY ALL
            ), years AS (SELECT * FROM range(?, ?) AS r(year))
            SELECT ? AS dataset, t.security_id, t.ticker, t.sector, y.year,
                   CASE WHEN t.{key} IS NOT NULL THEN coalesce(o.observations, 0) END AS observations,
                   NULL AS expected, NULL AS with_positive_close, NULL AS missing_field_rows,
                   NULL AS missing_pct, o.first_observation, o.last_observation
            FROM coverage_targets t CROSS JOIN years y
            LEFT JOIN observed o ON o.target_key = t.{key} AND o.year = y.year
            WHERE NOT t.benchmark OR '{key}' = 'security_id'
            ORDER BY t.ticker, t.security_id, y.year
        """, params))
    return rows


def audit(store: Store, run_id: str, window: Window, provider: str, coverage_rows: list[dict]) -> list[dict]:
    for row in coverage_rows:
        if row["dataset"] == "daily_prices" and row["missing_pct"] > 0:
            missing = row["expected"] - row["observations"]
            store.issue(run_id, "daily_prices", row["security_id"], "warning", "missing_sessions",
                        f"{missing:,}/{row['expected']:,} XNYS sessions missing in {row['year']}")
    store.db.execute("""
        INSERT INTO data_quality_issues
        WITH gaps AS (
            SELECT e.security_id, max(e.session) AS last_expected, max(p.session) AS last_received
            FROM expected_sessions e LEFT JOIN daily_prices p ON p.security_id = e.security_id
                AND p.session = e.session AND p.provider = ? GROUP BY e.security_id
        ), trailing_gaps AS (
            SELECT g.security_id, g.last_expected, g.last_received, count(*) AS trailing_sessions
            FROM gaps g JOIN coverage_sessions s ON s.session <= g.last_expected AND s.session > g.last_received
            GROUP BY ALL HAVING count(*) >= 3
        ) SELECT nextval('issue_sequence'), ?, 'daily_prices', security_id, last_expected, 'warning',
                 'stale_prices', concat(trailing_sessions, ' trailing sessions after ', last_received), current_timestamp
          FROM trailing_gaps
    """, [provider, run_id])
    store.db.execute("""
        INSERT INTO data_quality_issues
        WITH p AS (
            SELECT d.*, lag(d.adj_close) OVER (PARTITION BY d.security_id ORDER BY d.session) AS prior_adj,
                   lag(d.session) OVER (PARTITION BY d.security_id ORDER BY d.session) AS prior_session
            FROM daily_prices d JOIN coverage_targets USING (security_id)
            WHERE d.provider = ? AND d.session >= ? AND d.session < ?
        ), anomalies AS (
            SELECT p.security_id, p.session, unnest(list_filter([
                CASE WHEN p.open IS NULL OR p.high IS NULL OR p.low IS NULL OR p.close IS NULL OR p.volume IS NULL THEN 'missing_ohlcv' END,
                CASE WHEN p.adj_close IS NULL THEN 'missing_adjusted_close' END,
                CASE WHEN p.currency IS NULL THEN 'missing_currency' END,
                CASE WHEN p.adjustment = 'unknown' THEN 'unknown_adjustment' END,
                CASE WHEN list_count(list_filter([p.open, p.high, p.low, p.close, p.adj_close], x -> x <= 0 OR NOT isfinite(x))) > 0 THEN 'invalid_price' END,
                CASE WHEN p.low > p.high OR p.open NOT BETWEEN p.low AND p.high OR p.close NOT BETWEEN p.low AND p.high THEN 'invalid_ohlc' END,
                CASE WHEN p.volume < 0 OR NOT isfinite(p.volume) OR p.volume <> trunc(p.volume) THEN 'invalid_volume' END,
                CASE WHEN p.prior_adj > 0 AND isfinite(p.prior_adj) AND p.adj_close > 0 AND isfinite(p.adj_close)
                     AND s.sequence = previous.sequence + 1 AND abs(p.adj_close / p.prior_adj - 1) >= 0.4
                     THEN 'large_adjusted_return' END,
                CASE WHEN s.session IS NULL THEN 'non_trading_date' END
            ], code -> code IS NOT NULL)) AS code
            FROM p LEFT JOIN coverage_sessions s USING (session)
            LEFT JOIN coverage_sessions previous ON previous.session = p.prior_session
        ) SELECT nextval('issue_sequence'), ?, 'daily_prices', security_id, min(session),
                 CASE WHEN code IN ('invalid_price', 'invalid_ohlc', 'invalid_volume') THEN 'error' ELSE 'warning' END,
                 code, concat(count(*), ' rows in ', year(session), '; last ', max(session)), current_timestamp
        FROM anomalies GROUP BY security_id, year(session), code
    """, [provider, window.start, window.end, run_id])
    store.db.execute("""
        INSERT INTO data_quality_issues
        SELECT nextval('issue_sequence'), ?, 'corporate_actions', a.security_id, a.session, 'warning',
               'action_inconsistency', concat(a.action_type, ' ', a.value, ' lacks a valid value, currency, session or corresponding price'), current_timestamp
        FROM corporate_actions a JOIN coverage_targets t USING (security_id)
        LEFT JOIN daily_prices p ON p.security_id = a.security_id AND p.session = a.session AND p.provider = a.provider
        LEFT JOIN coverage_sessions s ON s.session = a.session
        WHERE a.provider = ? AND a.session >= ? AND a.session < ? AND (
            NOT isfinite(a.value) OR a.value <= 0 OR (a.action_type = 'split' AND a.value = 1)
            OR (a.action_type IN ('dividend', 'capital_gain') AND (a.currency IS NULL OR a.currency IS DISTINCT FROM p.currency))
            OR p.session IS NULL OR s.session IS NULL)
    """, [run_id, provider, window.start, window.end])
    store.db.execute("""
        INSERT INTO data_quality_issues
        SELECT nextval('issue_sequence'), ?, 'securities_master', security_id, NULL, 'warning', 'missing_security_mapping',
               concat_ws('; ', CASE WHEN t.cik IS NULL AND NOT t.benchmark THEN 'Missing SEC CIK' END,
                              CASE WHEN s.yahoo_symbol IS NULL THEN 'Missing Yahoo symbol' END), current_timestamp
        FROM coverage_targets t JOIN securities_master s USING (security_id)
        WHERE (t.cik IS NULL AND NOT t.benchmark) OR s.yahoo_symbol IS NULL
    """, [run_id])
    _audit_sec(store, run_id, window)
    return store.query("""
        SELECT dataset, target, period, severity, code, detail FROM data_quality_issues
        WHERE run_id = ? ORDER BY dataset, target, period, code
    """, [run_id])


def _audit_sec(store: Store, run_id: str, window: Window) -> None:
    store.db.execute("""
        INSERT INTO data_quality_issues
        WITH observed AS (
            SELECT d.*, unnest(list_filter([
                CASE WHEN d.acceptance_at IS NULL THEN 'missing_acceptance_timestamp' END,
                CASE WHEN d.document_url IS NULL OR (d.period_end IS NULL AND d.form LIKE '10-%') THEN 'missing_filing_metadata' END,
                CASE WHEN d.period_end > d.filed_date THEN 'filing_date_inconsistency' END
            ], code -> code IS NOT NULL)) AS code
            FROM filings d WHERE d.cik IN (SELECT cik FROM coverage_targets) AND d.filed_date >= ? AND d.filed_date < ?
        ) SELECT nextval('issue_sequence'), ?, 'filings', cast(cik AS VARCHAR), min(filed_date), 'warning', code,
                 concat(count(*), ' filings in ', year(filed_date)), current_timestamp
        FROM observed GROUP BY cik, year(filed_date), code
    """, [window.start, window.end, run_id])
    store.db.execute("""
        INSERT INTO data_quality_issues
        WITH scoped AS (
            SELECT f.*, d.accession AS matched_accession, d.availability_at AS filing_availability
            FROM fundamental_facts f LEFT JOIN filings d USING (cik, accession, provider)
            WHERE f.cik IN (SELECT cik FROM coverage_targets)
              AND ((f.filed_date >= ? AND f.filed_date < ?) OR f.filed_date IS NULL)
        ), found AS (
            SELECT cik, filed_date, period_end, unnest(list_filter([
                CASE WHEN matched_accession IS NULL THEN 'missing_filing_match' END,
                CASE WHEN availability_at IS NULL AND filing_availability IS NULL THEN 'unknown_fact_availability' END,
                CASE WHEN value_raw IS NULL OR try_cast(value_raw AS DOUBLE) IS NULL OR NOT isfinite(try_cast(value_raw AS DOUBLE))
                    OR period_end IS NULL OR filed_date IS NULL THEN 'incomplete_fact' END,
                CASE WHEN period_start > period_end OR period_end > filed_date THEN 'inconsistent_fact_dates' END,
                CASE WHEN (regexp_matches(concept, 'EarningsPerShare') AND NOT regexp_matches(unit, '^[A-Z]{3}/shares$'))
                    OR (concept IN ('EntityCommonStockSharesOutstanding', 'WeightedAverageNumberOfSharesOutstandingBasic') AND unit <> 'shares') THEN 'unexpected_unit' END
            ], code -> code IS NOT NULL)) AS code
            FROM scoped
        ), variants AS (
            SELECT cik, min(filed_date) AS filed_date, period_end, 'multiple_units_for_concept_period' AS code
            FROM scoped GROUP BY cik, taxonomy, concept, period_start, period_end HAVING count(DISTINCT unit) > 1
            UNION ALL
            SELECT cik, min(filed_date), period_end, 'conflicting_values_within_accession' AS code
            FROM scoped WHERE accession IS NOT NULL
            GROUP BY cik, accession, taxonomy, concept, unit, period_start, period_end HAVING count(DISTINCT value_raw) > 1
        ), all_issues AS (SELECT * FROM found UNION ALL SELECT * FROM variants)
        SELECT nextval('issue_sequence'), ?, 'fundamental_facts', cast(cik AS VARCHAR), min(coalesce(filed_date, period_end)),
               CASE WHEN code = 'inconsistent_fact_dates' THEN 'error' ELSE 'warning' END,
               code, concat(count(*), ' observations or groups; filing year ', coalesce(year(filed_date)::VARCHAR, 'unknown')),
               current_timestamp
        FROM all_issues GROUP BY cik, year(filed_date), code
    """, [window.start, window.end, run_id])


def write_reports(path: Path, window: Window, rows: list[dict], issues: list[dict] | None = None, *, run_id: str | None = None) -> dict:
    path.mkdir(parents=True, exist_ok=True)
    dataset_totals: dict[str, int] = {}
    sector_totals: dict[str, dict] = {}
    expected = covered = with_close = 0
    for row in rows:
        dataset = row["dataset"]
        dataset_totals[dataset] = dataset_totals.get(dataset, 0) + (row["observations"] or 0)
        if dataset == "daily_prices":
            bucket = sector_totals.setdefault(row["sector"] or "Unknown", {"expected": 0, "covered": 0})
            bucket["expected"] += row["expected"]
            bucket["covered"] += row["observations"]
            expected += row["expected"]
            covered += row["observations"]
            with_close += row["with_positive_close"]
    for bucket in sector_totals.values():
        bucket["missing_pct"] = round(100 * (bucket["expected"] - bucket["covered"]) / bucket["expected"], 4)
    price_summary = {"expected": expected, "covered": covered, "with_positive_close": with_close,
                     "missing_pct": round(100 * (expected - covered) / expected, 4) if expected else None}
    issue_codes: dict[str, int] = {}
    for issue in issues or []:
        key = f"{issue['severity']} / {issue['code']}"
        issue_codes[key] = issue_codes.get(key, 0) + 1
    summary = {"run_id": run_id, "generated_at": utc_now(), "start": window.start, "end_exclusive": window.end,
               "observation_counts_by_security": dataset_totals, "prices": price_summary,
               "prices_by_sector": sector_totals, "quality_issue_groups": issue_codes}
    report = "audit" if issues is not None else "coverage"
    if rows:
        _atomic_text(path / f"{report}_coverage.csv", pl.DataFrame(rows, infer_schema_length=None).write_csv())
    else:
        _atomic_text(path / f"{report}_coverage.csv", "dataset,security_id,ticker,sector,year,observations,expected,with_positive_close,missing_field_rows,missing_pct,first_observation,last_observation\n")
    summary["coverage_csv"] = str(path / f"{report}_coverage.csv")
    if issues is not None:
        _atomic_text(path / "audit_issues.jsonl", "".join(encode(issue) + "\n" for issue in issues))
        summary["issues_jsonl"] = str(path / "audit_issues.jsonl")
    lines = [f"# {'Data quality audit' if issues is not None else 'Data coverage'}", "", f"Period from {window.start} through {window.end} (exclusive).", "",
             f"Price rows cover {covered:,} of {expected:,} modeled XNYS sessions. Positive closes cover {with_close:,} sessions.",
             "Unknown listing dates can make the expected-session count too high. Issuer counts may repeat across share classes.", "",
             "| Dataset | Observations counted by security |", "| --- | ---: |"]
    lines.extend(f"| {dataset} | {count:,} |" for dataset, count in sorted(dataset_totals.items()))
    if sector_totals:
        lines.extend(["", "| Sector | Observed | Expected | Missing % |", "| --- | ---: | ---: | ---: |"])
        lines.extend(f"| {sector.replace('|', '/')} | {values['covered']:,} | {values['expected']:,} | {values['missing_pct']:.2f} |"
                     for sector, values in sorted(sector_totals.items()))
    if issues is not None:
        lines.extend(["", "## Quality issue groups", ""])
        lines.extend(f"- {code} ({count:,})" for code, count in sorted(issue_codes.items()))
        if not issue_codes:
            lines.append("No issues in the selected scope.")
    lines.extend(["", "NYSE sessions are used as the baseline across US venues. SEC, action and event counts have no expected denominator."])
    _atomic_text(path / f"{report}.md", "\n".join(lines) + "\n")
    _atomic_text(path / f"{report}.json", encode(summary) + "\n")
    return summary


def _atomic_text(path: Path, data: str) -> None:
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        temp = Path(file.name)
        try:
            file.write(data)
            file.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
