"""Report historical data coverage and the separate information-availability limits."""

from collections import Counter
from datetime import date
import csv
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from alpha_engine.data.calendar import sessions
from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.normalization import METRICS
from alpha_engine.data.providers.sec import DATA
from alpha_engine.data.providers.transport import DiskCache, RequestBudget
from alpha_engine.data.storage import Store

ROOT = Path("data")
REPORTS = ROOT / "reports"
START, END = date(2016, 11, 25), date(2026, 11, 25)
SIC_GROUPS = (
    (1, 9, "Agriculture, forestry, and fishing"), (10, 14, "Mining"),
    (15, 17, "Construction"), (20, 39, "Manufacturing"),
    (40, 49, "Transportation, communications, and utilities"),
    (50, 51, "Wholesale trade"), (52, 59, "Retail trade"),
    (60, 67, "Finance, insurance, and real estate"), (70, 89, "Services"),
    (91, 97, "Public administration"),
)


def sector(sic):
    try:
        group = int(sic) // 100
    except (TypeError, ValueError):
        return None
    return next((name for low, high, name in SIC_GROUPS if low <= group <= high), None)


def assign_sectors(store):
    ciks = [row["cik"] for row in store.query("SELECT DISTINCT cik FROM securities_master WHERE cik IS NOT NULL")]
    path = ROOT / "raw" / "sec_bulk" / "filings.zip"
    cache = DiskCache(ROOT / "raw" / "sec", 3650, RequestBudget(1, 0))
    rows = []
    archive = ZipFile(path) if path.is_file() else None
    wanted = {f"CIK{cik:010}.json" for cik in ciks}
    members = {name: entry for entry in archive.infolist()
               if (name := entry.filename.rsplit("/",1)[-1]) in wanted} if archive else {}
    try:
        for cik in ciks:
            name = f"CIK{cik:010}.json"
            saved = cache.get(f"{DATA}/submissions/{name}")
            if saved:
                metadata = json.loads(saved[1])
            elif name in members and members[name].file_size <= 64 * 1024**2:
                metadata = json.loads(archive.read(members[name]))
            else:
                continue
            group = sector(metadata.get("sic"))
            if group:
                rows.append({"cik":cik,"sector_group":group,"sic":str(metadata["sic"])})
    finally:
        if archive:
            archive.close()
    store.db.execute("CREATE TEMP TABLE readiness_sectors (cik BIGINT, sector_group VARCHAR, sic VARCHAR)")
    if rows:
        with store.relation("readiness_sector_rows", rows):
            store.db.execute("INSERT INTO readiness_sectors BY NAME SELECT * FROM readiness_sector_rows")


def write_csv(path, rows):
    if rows:
        with path.open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def first_vintages(store, report):
    store.db.execute("""
        CREATE TEMP TABLE readiness_quarters AS
        SELECT cik,metric,fiscal_year,fiscal_quarter,period_end,method,vintage,verified_available_at
        FROM sec_normalized_v1
        WHERE period_kind='quarter' AND coalesce(verified_available_at,acceptance_proxy_at) IS NOT NULL
        QUALIFY row_number() OVER (
           PARTITION BY cik,metric,fiscal_year,fiscal_quarter
           ORDER BY coalesce(verified_available_at,acceptance_proxy_at), accession, version_id)=1
    """)
    cohort = json.loads((REPORTS/"phase1d_alpaca_cohort.json").read_text())
    store.db.execute("CREATE TEMP TABLE readiness_market_scope AS SELECT unnest(?::VARCHAR[]) AS security_id", [cohort])
    store.db.execute("""
        CREATE TEMP TABLE readiness_equities AS
        SELECT s.security_id,s.cik,s.ticker,s.exchange, coalesce(s.sector,k.sector_group,'Unknown') AS sector
        FROM securities_master s LEFT JOIN readiness_sectors k USING (cik)
        JOIN readiness_market_scope USING (security_id)
        JOIN (SELECT security_id FROM daily_prices WHERE provider='alpaca' AND close > 0
              GROUP BY security_id HAVING count(*)>=20) p USING (security_id)
        WHERE s.security_type='common_stock' AND NOT s.benchmark
    """)
    report["quarterly_metrics"] = store.query("""
        SELECT q.metric,count(*) AS issuer_quarters,count(DISTINCT q.cik) AS issuers,
               count_if(q.verified_available_at IS NOT NULL) AS verified_quarters,
               count_if(q.method='same_filing_ytd_difference') AS same_filing_differences,
               count_if(q.vintage='later_comparative') AS first_available_in_later_comparative,
               count_if(e.cik IS NOT NULL) AS issuer_quarters_with_usable_sip
        FROM readiness_quarters q LEFT JOIN (SELECT DISTINCT cik FROM readiness_equities) e USING (cik)
        GROUP BY q.metric ORDER BY q.metric
    """)
    report["overlap"] = store.query("""
        SELECT count(*) AS equities_with_usable_sip,count(e.cik) AS equities_with_mapped_cik,
          count(q.cik) AS equities_with_both,count(DISTINCT q.cik) AS issuers_with_both
        FROM readiness_equities e LEFT JOIN (SELECT DISTINCT cik FROM readiness_quarters) q USING (cik)
    """)[0]
    report["earnings_event_availability"] = store.query("""
        SELECT count(*) AS stored_events, count(announcement_at) AS timestamped_announcements,
               count(availability_at) AS verified_public_availability
        FROM earnings_events
    """)[0]
    report["eps_run_screen"] = store.query("""
        WITH sequenced AS (
          SELECT cik, fiscal_year*4+fiscal_quarter AS position, period_end,
              lag(fiscal_year*4+fiscal_quarter) OVER w AS previous_position,
              lag(period_end) OVER w AS previous_end
          FROM readiness_quarters WHERE metric='diluted_eps' AND method='reported_standalone'
          WINDOW w AS (PARTITION BY cik ORDER BY fiscal_year,fiscal_quarter)
        ), groups AS (
          SELECT cik,sum(CASE WHEN position=previous_position+1 AND period_end-previous_end BETWEEN 70 AND 110
                              THEN 0 ELSE 1 END) OVER (PARTITION BY cik ORDER BY position) AS series
          FROM sequenced
        ), run AS (SELECT cik, count(*) AS quarters FROM groups GROUP BY cik,series),
        best AS (SELECT cik,max(quarters) AS quarters FROM run GROUP BY cik)
        SELECT count_if(quarters>=12) AS issuers_12, count_if(quarters>=20) AS issuers_20,
               count_if(quarters>=12 AND e.cik IS NOT NULL) AS overlap_12,
               count_if(quarters>=20 AND e.cik IS NOT NULL) AS overlap_20
        FROM best LEFT JOIN (SELECT DISTINCT cik FROM readiness_equities) e USING (cik)
    """)[0]
    report["accounting_diagnostics"] = store.query("""
        SELECT reason,sum(observations) AS n,count(*) AS issuers
        FROM sec_normalization_diagnostics_v1 GROUP BY reason ORDER BY reason
    """)
    report["vintages"] = store.query("""
        SELECT period_kind, count(*) AS versioned_values, count_if(versions>1) AS repeated_vintages,
          count_if(value_count>1) AS changed_value, count_if(concept_count>1) AS changed_source_concepts
        FROM (SELECT cik, metric,fiscal_year,fiscal_quarter,period_kind,count(*) AS versions,
                      count(DISTINCT value) AS value_count,count(DISTINCT input_concepts) AS concept_count
              FROM sec_normalized_v1 GROUP BY cik,metric,fiscal_year,fiscal_quarter,period_kind)
        GROUP BY period_kind ORDER BY period_kind
    """)
    write_csv(REPORTS/"phase1d_quarters_by_issuer.csv", store.query("""
        SELECT q.cik,any_value(e.ticker ORDER BY e.ticker) AS ticker,q.metric,
               count(DISTINCT (q.fiscal_year,q.fiscal_quarter)) AS usable_quarters,
               min(q.period_end) AS first_period_end, max(q.period_end) AS last_period_end
        FROM readiness_quarters q LEFT JOIN readiness_equities e USING (cik)
        GROUP BY q.cik,q.metric ORDER BY q.cik,q.metric
    """))
    write_csv(REPORTS/"phase1d_quarters_by_fiscal_period.csv", store.query("""
        SELECT c.fiscal_year,c.fiscal_quarter,m.metric,count(*) AS issuers_with_calendar,
               count(q.cik) AS usable_issuers,count(q.verified_available_at) AS strict_issuers
        FROM sec_fiscal_calendar_v1 c CROSS JOIN (SELECT unnest(?::VARCHAR[]) AS metric) m
        LEFT JOIN readiness_quarters q USING (cik,fiscal_year,fiscal_quarter,metric)
        GROUP BY ALL ORDER BY 1,2,3
    """, [list(METRICS)]))
    sample = json.loads((REPORTS/"phase1b_sec_100_targets.json").read_text())
    baseline_ciks = store.query("""
        SELECT DISTINCT cik FROM securities_master
        WHERE security_type='common_stock' AND security_id IN (SELECT unnest(?::VARCHAR[])) AND cik IS NOT NULL
    """, [[row["security_id"] for row in sample]])
    after = {row["metric"]:row["quarters"] for row in store.query("""
        SELECT metric,count(*) AS quarters FROM readiness_quarters
        WHERE cik IN (SELECT unnest(?::BIGINT[])) GROUP BY metric
    """, [[row["cik"] for row in baseline_ciks]])}
    before = json.loads((REPORTS/"quarterly_coverage_summary.json").read_text())["metric_status"]
    report["seed_before_after"] = [{"metric":metric,"before_direct_or_derived":
                                    sum(before[metric].get(k,0) for k in ("direct","derived")) if metric in before else None,
                                    "after_policy_usable":after.get(metric,0)} for metric in METRICS]


def market(store, report):
    dates = sessions(START, END)
    report["market_history"] = store.query("""
        SELECT count(*) AS bars, count(DISTINCT security_id) AS securities,min(session) AS first,max(session) AS last,
               count_if(adj_close IS NOT NULL) AS adjusted_close_values,
               count_if(volume=0) AS zero_volume, count_if(s.benchmark) AS benchmark_bars,
               count_if(open<=0 OR low<=0 OR low>least(open,close) OR high<greatest(open,close) OR volume<0) AS invalid,
               count_if(session NOT IN (SELECT unnest(?::DATE[]))) AS off_calendar
        FROM daily_prices p JOIN securities_master s USING (security_id)
        JOIN readiness_market_scope USING (security_id) WHERE provider='alpaca'
    """, [list(dates)])[0]
    report["retained_raw_market"] = store.query("""
        SELECT count(*) AS bars,count(DISTINCT p.security_id) AS securities,
               count_if(cohort.security_id IS NULL) AS bars_outside_accepted_cohort
        FROM daily_prices p LEFT JOIN readiness_market_scope cohort USING (security_id)
        WHERE provider='alpaca'
    """)[0]
    directory_snapshot = ROOT / "raw" / "sec_validation_exchange" / "nasdaqlisted.txt"
    if directory_snapshot.is_file():
        capital_market = [fields[0] for line in directory_snapshot.read_text().splitlines()
                          if len(fields := line.split("|")) >= 3 and fields[2] == "S"]
        report["nasdaq_capital_market_observed"] = store.db.execute("""
            SELECT count(*) FROM readiness_equities WHERE ticker IN (SELECT unnest(?::VARCHAR[]))
        """, [capital_market]).fetchone()[0]
    report["historical_public_float_sample"] = store.query("""
        WITH reported AS (
         SELECT f.cik,f.period_end,try_cast(f.value_raw AS DOUBLE) AS float_usd
         FROM fundamental_facts f JOIN (SELECT DISTINCT cik FROM readiness_equities) e USING (cik)
         WHERE f.provider='sec' AND f.taxonomy='dei' AND f.concept='EntityPublicFloat' AND f.unit='USD'
           AND f.period_end BETWEEN DATE '2016-01-01' AND DATE '2023-12-31'
           AND try_cast(f.value_raw AS DOUBLE) > 0
         QUALIFY row_number() OVER (PARTITION BY f.cik ORDER BY period_end, filed_date, accession, observation_id)=1
        )
        SELECT count(*) AS issuers_with_public_float,
               count_if(float_usd<300000000) AS below_300m,
               count_if(float_usd BETWEEN 300000000 AND 2000000000) AS from_300m_to_2b,
               count_if(float_usd>2000000000 AND float_usd<=10000000000) AS over_2b_to_10b,
               count_if(float_usd>10000000000) AS over_10b FROM reported
    """)[0]
    report["market_depth"] = store.query("""
        SELECT count_if(bars>=?) AS full_window_bar_count, count_if(first<=?) AS present_at_window_start,
          count_if(last=?) AS present_at_end,count_if(bars<20) AS fewer_than_20,
          count_if(last<?) AS stale_more_than_five_sessions,median(bars) AS median_bars
        FROM (SELECT security_id,count(*) AS bars,min(session) AS first,max(session) AS last
              FROM daily_prices JOIN readiness_market_scope USING (security_id)
              WHERE provider='alpaca' GROUP BY security_id)
    """, [len(dates), dates[0], dates[-1], dates[-6]])[0]
    calendar_index = {day:index for index,day in enumerate(dates)}
    series = store.query("""
        SELECT ticker,count(*) AS bars,min(session) AS first,max(session) AS last
        FROM daily_prices JOIN securities_master USING (security_id)
        JOIN readiness_market_scope USING (security_id) WHERE provider='alpaca'
        GROUP BY security_id,ticker
    """)
    gaps = [{**row,"missing_between_first_last":calendar_index[row["last"]]-calendar_index[row["first"]]+1-row["bars"]}
            for row in series if row["first"] in calendar_index and row["last"] in calendar_index]
    report["market_interior_gaps"] = {
        "total_missing":sum(row["missing_between_first_last"] for row in gaps),
        "securities_with_gaps":sum(row["missing_between_first_last"]>0 for row in gaps),
        "largest":sorted((row for row in gaps if row["missing_between_first_last"]>0),
                         key=lambda row:(-row["missing_between_first_last"],row["ticker"]))[:12],
    }
    write_csv(REPORTS/"phase1d_market_by_year_sector.csv",store.query("""
        SELECT year(p.session) AS year,coalesce(e.sector,CASE WHEN s.benchmark THEN 'Benchmark' ELSE 'Unknown' END) AS sector,
               count(DISTINCT p.security_id) AS securities,count(*) AS bars
        FROM daily_prices p JOIN securities_master s USING (security_id)
        JOIN readiness_market_scope USING (security_id)
        LEFT JOIN readiness_equities e USING (security_id) WHERE p.provider='alpaca'
        GROUP BY ALL ORDER BY 1,2
    """))
    write_csv(REPORTS/"phase1d_sec_by_year_sector.csv",store.query("""
        SELECT q.fiscal_year, coalesce(k.sector_group,'Unknown') AS sector, q.metric,
               count(DISTINCT q.cik) AS issuers, count(*) AS fiscal_quarters,
               count_if(e.cik IS NOT NULL) AS quarterly_values_with_any_usable_sip
        FROM readiness_quarters q LEFT JOIN readiness_sectors k USING (cik)
        LEFT JOIN (SELECT DISTINCT cik FROM readiness_equities) e USING (cik)
        GROUP BY ALL ORDER BY 1,2,3
    """))
    write_csv(REPORTS/"phase1d_intersection_by_year_sector.csv",store.query("""
        WITH market_year AS (
           SELECT p.security_id, year(p.session) AS calendar_year,count(*) AS bars
           FROM daily_prices p WHERE p.provider='alpaca'
           GROUP BY ALL HAVING count(*)>=20
        ), reporting_year AS (
           SELECT cik,year(period_end) AS calendar_year,count(DISTINCT period_end) AS quarter_ends
           FROM readiness_quarters GROUP BY ALL
        )
        SELECT m.calendar_year,e.sector,count(*) AS securities_with_sip_and_sec,
               sum(m.bars) AS sip_bars,sum(q.quarter_ends) AS issuer_quarter_ends
        FROM market_year m JOIN readiness_equities e USING (security_id)
        JOIN reporting_year q USING (cik,calendar_year)
        GROUP BY ALL ORDER BY 1,2
    """))


def main():
    started = perf_counter()
    report = {"status_date":"2026-11-25", "availability_basis":"Earliest verified time or explicitly enabled SEC acceptance proxy.",
              "usable_sip_definition":"At least 20 persisted positive-close daily observations for a common-stock listing in the reviewed cohort.",
              "cost_usd":0}
    with Store(ROOT) as store:
        assign_sectors(store)
        first_vintages(store, report)
        market(store, report)
        report["sec_raw"] = store.query("""
            SELECT 'filings' AS dataset,count(*) AS rows,count(DISTINCT cik) AS issuers FROM filings WHERE provider='sec'
            UNION ALL SELECT 'fundamental_facts',count(*),count(DISTINCT cik) FROM fundamental_facts WHERE provider='sec'
            UNION ALL SELECT 'timed_normalized_quarters',count(*),count(DISTINCT cik) FROM readiness_quarters
        """)
        report["usable_fiscal_period_depth"] = store.query("""
            SELECT min(period_end) AS first_period_end, max(period_end) AS last_period_end,
                   min(fiscal_year) AS first_fiscal_year, max(fiscal_year) AS last_fiscal_year
            FROM readiness_quarters
        """)[0]
        report["sec_supported_facts_without_filing_metadata"] = store.query("""
            SELECT f.form, count(*) AS facts, count(DISTINCT f.cik) AS issuers
            FROM fundamental_facts f LEFT JOIN filings d USING (provider,cik,accession)
            WHERE f.provider='sec' AND f.form IN ('10-K','10-Q','10-K/A','10-Q/A')
              AND d.accession IS NULL GROUP BY f.form ORDER BY f.form
        """)
        report["unresolved_salesforce_facts"] = store.db.execute("""
            SELECT count(*) FROM fundamental_facts f LEFT JOIN filings d USING (provider,cik,accession)
            WHERE f.cik=1108524 AND f.accession='0001108524-21-000014' AND d.accession IS NULL
        """).fetchone()[0]
        report["downloaded_action_sample"] = {key:len(rows) for key,rows in json.loads(
            (REPORTS/"phase1d_alpaca_sessions.json").read_text())["corporate_actions"].get("records_by_type",{}).items()}
        exclude = REPORTS / "phase1d_alpaca_cohort_adjustments.json"
        if exclude.is_file():
            report["cohort_adjustments"] = json.loads(exclude.read_text())
        report["persistent_corporate_actions"] = store.query("""
            SELECT provider,action_type,count(*) AS events FROM corporate_actions GROUP BY ALL ORDER BY ALL
        """)
        report["normalized_versions"] = store.db.execute("SELECT count(*) FROM sec_normalized_v1").fetchone()[0]
        report["market_target_status"] = store.query("""
            SELECT status,count(*) AS targets FROM ingestion_checkpoints WHERE provider='alpaca' AND dataset='daily_prices'
            GROUP BY ALL ORDER BY 1
        """)
        report["ingestion_runs"] = store.query("""
            SELECT dataset,provider,started_at,finished_at,status,metrics,detail
            FROM ingestion_runs WHERE provider='alpaca' OR
              (provider='sec' AND started_at >= '2026-11-25 15:00:00+00') ORDER BY started_at
        """)
        for run in report["ingestion_runs"]:
            run["metrics"] = json.loads(run["metrics"]) if run["metrics"] else None
        report["resources"] = {"database_bytes":store.path.stat().st_size}
    files = [p for p in ROOT.rglob("*") if p.is_file()]
    report["resources"].update(
        raw_tree_bytes=sum(p.stat().st_size for p in (ROOT/"raw").rglob("*") if p.is_file()),
        official_sec_archives_bytes=sum(p.stat().st_size for p in (ROOT/"raw"/"sec_bulk").glob("*.zip")),
        raw_cache_without_full_archives_bytes=sum(p.stat().st_size for p in (ROOT/"raw").rglob("*")
                                                  if p.is_file() and "sec_bulk" not in p.parts),
        entire_data_tree_bytes=sum(p.stat().st_size for p in files),
        allocated_file_blocks_bytes=sum(p.stat().st_blocks * 512 for p in files),
        audit_peak_rss_bytes=peak_rss_bytes(),audit_runtime_seconds=round(perf_counter()-started,4))
    (REPORTS/"phase1d_readiness.json").write_text(json.dumps(report,indent=2,default=str)+"\n")


if __name__ == "__main__":
    main()
