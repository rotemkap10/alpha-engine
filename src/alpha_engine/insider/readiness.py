"""Predictor-only Phase 4A diagnostics with chronological ambiguity handling."""
from bisect import bisect_right
from collections import Counter, defaultdict
from datetime import date, datetime, time
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json
import math
import re

import pyarrow as pa

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.identity_ledger import resolve_dated_ticker
from alpha_engine.features.pead_evidence import digest, frozen_source
from alpha_engine.features.source import grid
from alpha_engine.insider.ledger import LOCK_DATE, database, query
from alpha_engine.insider.rules import NY, amendment_pairs, behavior, combine_purchases, senior_officer

CONFIG = Path("config/phase4a_insider_v1.json")
DEVELOPMENT = date(2016,1,1)
WARMUP = date(2013,1,1)
COMMON = re.compile(r"\bcommon (stock|shares?)\b",re.I)


def summarize(db):
    tables = ("filings","transactions","owners","footnotes")
    totals = {name:db.execute(f"SELECT count(*) FROM {name}").fetchone()[0] for name in tables}
    yearly = query(db,"""
      SELECT year(f.filing_date) AS filing_year,count(*) AS transaction_rows,
             count(DISTINCT f.issuer_cik) AS issuers,count_if(t.derivative) AS derivative,
             count_if(NOT t.derivative) AS non_derivative,
             count_if(t.transaction_date IS NOT NULL AND t.transaction_code IS NOT NULL) AS valid_date_and_code,
             count_if(t.transaction_date IS NOT NULL AND t.value IS NOT NULL) AS valid_date_and_positive_value,
             count_if(t.transaction_code='P' AND NOT t.derivative) AS code_p_non_derivative,
             count_if(t.classification='verified_open_market_purchase') AS verified_open_market_purchases,
             count_if(t.classification='ambiguous_purchase') AS ambiguous_purchases
      FROM transactions t JOIN filings f USING(source_id,accession)
      JOIN sources s USING(source_id) WHERE s.kind='archive' GROUP BY 1 ORDER BY 1
    """)
    classes = query(db,"""
      SELECT year(f.filing_date) AS filing_year,t.classification,count(*) AS transaction_rows
      FROM transactions t JOIN filings f USING(source_id,accession)
      JOIN sources s USING(source_id) WHERE s.kind='archive' GROUP BY ALL ORDER BY 1,2
    """)
    forms = query(db,"""
      SELECT year(filing_date) AS filing_year,form,count(*) AS filings,count_if(plan_10b5_1 IS NOT NULL) AS plan_disclosed
      FROM filings JOIN sources USING(source_id) WHERE kind='archive' GROUP BY ALL ORDER BY 1,2
    """)
    years_owners = query(db,"""
      SELECT year(f.filing_date) AS filing_year,count(DISTINCT o.owner_cik) AS reporting_owners
      FROM owners o JOIN filings f USING(source_id,accession) JOIN sources s USING(source_id)
      WHERE s.kind='archive' GROUP BY 1 ORDER BY 1
    """)
    history = query(db,"""
       SELECT count(DISTINCT f.issuer_cik) AS issuers,
              count(DISTINCT o.owner_cik) AS reporting_owners,
              count(DISTINCT f.accession) AS filings,count(*) AS owner_report_rows
       FROM historical_filings f JOIN owners o USING(source_id,accession)
       WHERE f.filing_date>=DATE '2013-01-01'
    """)[0]
    coverage = [row[0] for row in db.execute("SELECT split_part(source_id,':',2) FROM sources WHERE kind='archive' ORDER BY 1").fetchall()]
    return {"physical_rows":totals,"archive_quarters":coverage,"by_filing_year":yearly,
            "classifications_by_year":classes,"forms_by_year":forms,"owners_by_year":years_owners,
            "historical_filing_scope":history}


def build_filing_panels(db):
    db.execute("SET preserve_insertion_order=false")
    select = """
      WITH canonical AS (
        SELECT source_id,accession,form,issuer_cik,ticker,filing_date,original_submission_date,
               available_at,plan_10b5_1 FROM historical_filings
        WHERE form IN ('4','4/A') AND filing_date>=? AND filing_date<?
        QUALIFY row_number() OVER (PARTITION BY accession ORDER BY source_id)=1
      ), owners_panel AS (
        SELECT o.source_id,o.accession,count(DISTINCT owner_cik) AS n,count(*) AS report_rows,
          count_if(owner_cik IS NULL) AS unknown_owners,min(owner_cik) AS owner_cik,
          string_agg(DISTINCT owner_cik::VARCHAR,',' ORDER BY owner_cik::VARCHAR) AS owner_set,
          max(CASE WHEN officer THEN officer_title END) AS officer_title
        FROM owners o JOIN canonical f USING(source_id,accession) GROUP BY 1,2
      )
      SELECT f.*,o.n,o.report_rows,o.unknown_owners,o.owner_cik,o.owner_set,o.officer_title
      FROM canonical f LEFT JOIN owners_panel o USING (source_id,accession)
    """
    for year in range(2013,2023):
        statement = "CREATE TEMP TABLE panel_filings AS " if year==2013 else "INSERT INTO panel_filings "
        db.execute(statement+select,[date(year,1,1),date(year+1,1,1)])
    db.execute("""
      CREATE TEMP TABLE amendment_links AS
      SELECT a.accession,a.available_at,a.issuer_cik,a.owner_cik,a.owner_set,
             count(b.accession) AS original_candidates,
             CASE WHEN count(b.accession)=1 THEN min(b.accession) END AS original
      FROM panel_filings a LEFT JOIN panel_filings b
        ON a.issuer_cik=b.issuer_cik AND a.owner_set=b.owner_set AND b.form='4'
          AND a.original_submission_date=b.filing_date AND b.available_at<=a.available_at
      WHERE a.form='4/A' GROUP BY ALL
    """)
    db.execute("""
      CREATE TEMP TABLE panel_purchases_sales AS
      SELECT t.*,f.issuer_cik,f.ticker,f.form,f.filing_date,f.available_at,
             f.n,f.report_rows,f.unknown_owners,f.owner_cik,f.officer_title,f.plan_10b5_1
      FROM historical_transactions t JOIN panel_filings f USING(source_id,accession)
      WHERE t.transaction_code IN ('P','S') AND NOT t.derivative
    """)
    db.execute("""
      CREATE TEMP TABLE duplicate_flags AS
      SELECT economic_fingerprint,count(*) AS copies,
             list(available_at ORDER BY available_at,accession,source_row)[2] AS flag_available_at
      FROM panel_purchases_sales WHERE economic_fingerprint IS NOT NULL AND form='4'
      GROUP BY economic_fingerprint HAVING count(*)>1
    """)


def amendment_index(db):
    links = query(db,"SELECT * FROM amendment_links ORDER BY available_at,accession")
    relevant = {acc for row in links if row["original"] for acc in (row["accession"],row["original"])}
    rows = defaultdict(list)
    for row in query(db,"""
        SELECT accession,source_row,security_title AS title,derivative,transaction_date AS date,shares,price,
               acquisition_disposition AS direction,transaction_code AS code,direct_indirect AS ownership
        FROM historical_transactions JOIN panel_filings USING(source_id,accession)
        WHERE accession IN (SELECT unnest(?::VARCHAR[]))
    """,[sorted(relevant)]):
        rows[row["accession"]].append(row)
    invalidated, verified, quality = {},set(),Counter()
    active_versions = {}
    def key(accession,line):
        return accession,line["derivative"],line["source_row"]
    for row in links:
        original = row["original"]
        pairs = amendment_pairs(rows[original],rows[row["accession"]]) if original else None
        if pairs is not None:
            quality["single_line_correction" if len(rows[original])==len(rows[row["accession"]])==1
                    else "unique_line_correction"]+=1
            for old,new in pairs:
                original_key = key(original,rows[original][old])
                old_key = active_versions.get(original_key,original_key)
                new_key = key(row["accession"],rows[row["accession"]][new])
                invalidated.setdefault(old_key,(row["available_at"],False))
                active_versions[original_key] = new_key
                verified.add(new_key)
        elif original:
            quality["ambiguous_amendment"]+=1
            for line in rows[original]:
                original_key = key(original,line)
                invalidated.setdefault(active_versions.get(original_key,original_key),(row["available_at"],True))
        else:
            quality["original_unresolved" if row["original_candidates"]==0 else "original_ambiguous"]+=1
    return invalidated,verified,dict(quality)


def behavior_and_candidates(db, quarterly, sky):
    invalidated, corrections, amendment_counts = amendment_index(db)
    records = query(db,"""
       SELECT p.accession,p.source_row,p.issuer_cik,p.ticker,p.transaction_date,p.security_title,p.form,
              p.transaction_code,p.available_at,p.owner_cik,p.n,p.report_rows,p.unknown_owners,
              p.officer_title,p.plan_10b5_1,p.value,p.direct_indirect,p.equity_swap,p.classification,p.shares,
              d.flag_available_at AS duplicate_at
       FROM panel_purchases_sales p LEFT JOIN duplicate_flags d USING(economic_fingerprint)
       WHERE p.classification IN ('verified_open_market_purchase','verified_open_market_sale')
         AND p.transaction_date>=DATE '2013-01-01'
       ORDER BY p.available_at,p.accession,p.source_row
    """)
    full_years = {year for year in range(2013,2023)
                  if all(f"{year}q{q}" in quarterly for q in range(1,5))}
    histories, prospective = defaultdict(list),[]
    for row in records:
        key_version = row["accession"],False,row["source_row"]
        if row["form"]=="4/A" and key_version not in corrections:
            continue
        if row["n"]!=1 or row["unknown_owners"] or row["direct_indirect"]!="D" or row["equity_swap"]:
            continue
        if not COMMON.search(row["security_title"] or ""):
            continue
        if row["transaction_date"] > row["available_at"].astimezone(NY).date():
            continue
        key = row["issuer_cik"],row["owner_cik"]
        amendment, uncertain = invalidated.get(key_version,(None,False))
        expiries = [x for x in (amendment,row["duplicate_at"]) if x]
        expiry = min(expiries) if expiries else None
        histories[key].append({"date":row["transaction_date"],"available_at":row["available_at"],
                               "expires_at":expiry,"uncertain_expiry":uncertain or bool(row["duplicate_at"])})
        if row["classification"]=="verified_open_market_purchase" and row["transaction_date"]>=DEVELOPMENT:
            idx = bisect_right(sky,row["available_at"])
            if idx<len(sky) and (expiry is None or sky[idx]<expiry) and row["value"] is not None:
                prospective.append({**row,"session_index":idx,"owner":row["owner_cik"],"expires_at":expiry})
    behavior_counts = Counter()
    by_actor_year = {}
    for row in prospective:
        year = sky[row["session_index"]].astimezone(NY).year
        key = row["issuer_cik"],row["owner_cik"]
        year_at = datetime(year,1,1,tzinfo=NY)
        if (key,year) not in by_actor_year:
            usable = []
            for item in histories[key]:
                if item["expires_at"] and item["expires_at"]<year_at:
                    # Revisions with unresolved scope make the pattern ambiguous. We do not use stale old rows.
                    if item["uncertain_expiry"]:
                        usable.append({**item,"ambiguous":True})
                else:
                    usable.append(item)
            by_actor_year[key,year] = behavior(year,usable,archive_years_complete=full_years)
        row["behavior"] = by_actor_year[key,year]
        behavior_counts[row["behavior"]]+=1
    return prospective, {"behavior_purchase_rows":dict(behavior_counts),
                         "behavior_owner_issuer_years":dict(Counter(by_actor_year.values())),
                         "eligible_complete_archive_years":sorted(full_years),
                         "amendments":amendment_counts,
                         "possible_duplicate_economic_groups":db.execute("SELECT count(*) FROM duplicate_flags").fetchone()[0],
                         "repeated_or_joint_form4_reports":query(db,"""
                             SELECT count_if(n>1) AS joint_distinct_owner_filings,
                                    count_if(report_rows>n AND coalesce(unknown_owners,0)=0) AS repeated_owner_filings,
                                    count_if(n IS NULL OR n=0 OR coalesce(unknown_owners,0)>0) AS unresolved_owner_filings
                             FROM panel_filings
                         """)[0]}


def advisory_identity(store, data_dir, rows):
    cohort = json.loads((data_dir/"reports/phase1d_alpaca_cohort.json").read_bytes())
    catalog = store.query("""
        SELECT security_id,cik,ticker FROM securities_master WHERE security_type='common_stock'
          AND security_id IN (SELECT unnest(?::VARCHAR[])) AND NOT benchmark
    """,[cohort])
    by_identity = defaultdict(list)
    for r in catalog:
        by_identity[r["cik"],r["ticker"]].append(r["security_id"])
    evidence_path = data_dir/"reports/phase3f_ledger_v1/ledger.json"
    identity = json.loads(evidence_path.read_bytes()) if evidence_path.is_file() else {}
    tickers = {c["ticker"] for c in identity.get("ticker_claims",[]) if c["valid_from"] and c["valid_to_exclusive"]}
    dated = 0
    for row in rows:
        keys = by_identity[row["issuer_cik"],row["ticker"]]
        row["security_id"] = keys[0] if len(keys)==1 else None
        row["identity_status"] = "advisory" if len(keys)==1 else "ambiguous" if keys else "unresolved"
        if row["ticker"] in tickers:
            dated += any(resolve_dated_ticker(identity,row["ticker"],claim["venue"],row["transaction_date"],
                          row["available_at"].astimezone(NY).date()) for claim in identity["ticker_claims"]
                         if claim["ticker"]==row["ticker"] and row["transaction_date"]<=row["available_at"].date())
    return {"phase3f_dated_issue_hits":dated,"phase3f_ledger_sha256":digest(evidence_path) if identity else None}


def market_gates(store, rows, days, policy):
    """Predecision gates only. Stock prices and forward outcomes never leave DuckDB."""
    keys = sorted({row["security_id"] for row in rows if row["security_id"]})
    demand = sorted({(row["security_id"],days[row["session_index"]]) for row in rows if row["security_id"]})
    if not demand:
        return {}
    store.db.register("insider_dates",pa.table({"session":list(days)}))
    store.db.register("insider_demand",pa.table({"security_id":[x[0] for x in demand],"session":[x[1] for x in demand]}))
    window = int(policy["trailing_dollar_volume_sessions"])
    return {(r["security_id"],r["session"]):r for r in store.query(f"""
      WITH market AS (
         SELECT p.security_id,p.session,
           CASE WHEN p.close>0 AND isfinite(p.close) THEN p.close END AS usable_close,
           CASE WHEN p.close>0 AND isfinite(p.close) AND p.volume>0 AND isfinite(p.volume) THEN p.close*p.volume END AS value,
           greatest(p.retrieved_at,p.ingested_at) AS observed_at
         FROM daily_prices p WHERE p.provider='alpaca' AND p.session>=? AND p.session<?
          AND p.security_id IN (SELECT unnest(?::VARCHAR[])) AND p.currency='USD'
          AND p.adjustment='alpaca_sip_raw_ny_daily_vendor_volume'
      ), calc AS (
         SELECT n.security_id,d.session,lag(p.usable_close) OVER w AS prior_close,
             count(p.value) OVER prev AS past_count,median(p.value) OVER prev AS prior_median,
             max(p.observed_at) OVER prev AS last_window_observed_at
         FROM (SELECT unnest(?::VARCHAR[]) AS security_id) n CROSS JOIN insider_dates d
         LEFT JOIN market p ON p.security_id=n.security_id AND p.session=d.session
         WINDOW w AS (PARTITION BY n.security_id ORDER BY d.session),
         prev AS (PARTITION BY n.security_id ORDER BY d.session ROWS BETWEEN {window} PRECEDING AND 1 PRECEDING)
      )
      SELECT c.security_id,c.session,c.prior_close IS NOT NULL AS reference_present,c.past_count=? AS full_volume_window,
             c.last_window_observed_at < timezone('America/New_York', c.session + ?::TIME) AS window_observed_before_cutoff,
             coalesce(c.prior_close>=? AND c.past_count=? AND c.prior_median>=?,false) AS passed
      FROM calc c INNER JOIN insider_demand d USING(security_id,session)
    """,[days[0],LOCK_DATE,keys,keys,window,policy["historical_cutoff_et"],policy["prior_close_floor_usd"],window,
           policy["median_daily_dollar_volume_floor_usd"]])}


def rankable_counts(rows, days, cutoffs, gates, policy):
    for row in rows:
        row["decision_cutoff"] = cutoffs[row["session_index"]]
    mapped = [row for row in rows if row["security_id"]]
    opportunistic = [r for r in mapped if senior_officer(r["officer_title"]) and r["behavior"]=="opportunistic"]
    signals_a = combine_purchases(opportunistic,policy["senior_window_sessions"],1,
                                  Decimal(policy["senior_min_value_usd"]),by_owner=True)
    signals_b = combine_purchases(mapped,policy["cluster_window_sessions"],policy["cluster_distinct_owners"],
                                  Decimal(policy["cluster_min_value_usd"]))
    def summarize_signals(signals):
        events = {(r["security_id"],days[r["session_index"]]) for r in signals}
        prices = [key for key in events if gates.get(key,{}).get("passed")]
        ends = {day for _,day in prices}
        calendar_pos = {day:i for i,day in enumerate(days)}
        # Conservative next-session entry, 60-session exit and following-session maturity.
        mature = [key for key in prices if calendar_pos[key[1]]+policy["holding_sessions"]+2<len(days)]
        return {"unique_security_decisions_before_market_gates":len(events),"after_prior_price_and_liquidity":len(prices),
                "decision_dates_after_market_gates":len(ends),"mature_by_locked_boundary":len(mature),
                "occupied_60_session_blocks_of_mature_candidates":len({calendar_pos[day]//60 for _,day in mature}),
                "boundary_censored":len(prices)-len(mature),"strict_ready":0}
    return {"A_senior_opportunistic":summarize_signals(signals_a),
            "B_distinct_insider_clusters":summarize_signals(signals_b),
            "eligible_verified_direct_purchase_rows_before_identity":len(rows),
            "advisory_current_cik_ticker_links":len(mapped),
            "security_ids_with_advisory_links":len({r["security_id"] for r in mapped}),
            "eligible_row_gates_passed":sum(gates.get((r["security_id"],days[r["session_index"]]),{}).get("passed",False)
                                          for r in mapped),
            "mde_sensitivity_pct_points":{f"{blocks}_blocks_sd_{sd}pct":round(2.8016*sd/math.sqrt(blocks),2)
                                          for blocks in (10,20,28) for sd in (5,10)}}


def audit(settings,db_path):
    started = perf_counter()
    policy = json.loads(CONFIG.read_bytes())
    if policy["outcomes_enabled"] or policy["historical_holdout_start"]!=str(LOCK_DATE):
        raise ValueError("Historical outcome access remains locked")
    days,_,_ = grid(date(2015,7,1),LOCK_DATE)
    sky = [datetime.combine(d,time.fromisoformat(policy["historical_cutoff_et"]),NY) for d in days]
    with database(db_path,settings.storage,read_only=True) as db:
        brief = summarize(db)
        build_filing_panels(db)
        rows,behavior_metrics = behavior_and_candidates(db,brief["archive_quarters"],sky)
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        identity = advisory_identity(store,settings.data_dir,rows)
        gates = market_gates(store,rows,days,policy)
    thresholds = rankable_counts(rows,days,sky,gates,policy)
    return {**brief,**behavior_metrics,**identity,**thresholds,"numeric_outcomes_projected":False,
            "decision_policy_sha256":digest(CONFIG),"runtime_seconds":round(perf_counter()-started,4),
            "peak_rss_bytes":peak_rss_bytes(),"database_bytes":db_path.stat().st_size,"cost_usd":0}


def verify(settings,db_path):
    started = perf_counter()
    main = settings.data_dir/"processed/alpha.duckdb"
    reports = settings.data_dir/"reports"
    baseline = json.loads((reports/"phase3b_linear_v1/verification.json").read_bytes())
    if (main.stat().st_size,main.stat().st_mtime_ns)!=(baseline["database_bytes"],baseline["database_modified_at_ns"]):
        raise ValueError("Authoritative database changed")
    frozen_source(settings.data_dir)
    fchecks = {
        "config/phase3c_momentum_v1.json":json.loads((reports/"phase3c_momentum/report.json").read_bytes())["registration_sha256"],
        "config/phase3d_pead_v1.json":json.loads((reports/"phase3d_pead_v1/corrected_manifest.json").read_bytes())["phase3d_registration_sha256"],
        "src/alpha_engine/features/phase3a_protocol_v1.json":json.loads((reports/"phase3a_frozen_v1.manifest.json").read_bytes())["protocol_sha256"],
        "src/alpha_engine/features/phase3b_linear_v1.json":json.loads((reports/"phase3b_linear_v1/report.json").read_bytes())["registration_sha256"],
        str(reports/"phase3b_linear_v1/validation_predictions.parquet"):baseline["prediction_sha256"],
        str(reports/"phase3d_pead_v1/corrected_readiness.parquet"):json.loads(
             (reports/"phase3d_pead_v1/corrected_manifest.json").read_bytes())["corrected_dataset_sha256"],
    }
    if any(digest(path)!=expected for path,expected in fchecks.items()):
        raise ValueError("Prior frozen study changed")
    with database(db_path,settings.storage,read_only=True) as db:
        restricted = db.execute("""
            SELECT count(*) FROM historical_filings f JOIN sources s USING(source_id)
            WHERE s.kind<>'archive' OR filing_date>=DATE '2023-01-01'
              OR available_at>=TIMESTAMPTZ '2023-01-01 05:00:00+00'
        """).fetchone()[0]
        late_txs = db.execute("SELECT count(*) FROM historical_transactions WHERE transaction_date>=DATE '2023-01-01'").fetchone()[0]
        if restricted or late_txs:
            raise ValueError("Operational insider rows reached the historical view")
        current = db.execute("SELECT count(*) FROM filings WHERE filing_date>=DATE '2023-01-01'").fetchone()[0]
        receipts = query(db,"SELECT sha256,file_path,kind FROM sources ORDER BY source_id")
        expected = db.execute("""SELECT sum(CAST(counts->>'NONDERIV_TRANS' AS BIGINT)+CAST(counts->>'DERIV_TRANS' AS BIGINT))
                                 FROM sources WHERE kind='archive'""").fetchone()[0]
        actual = db.execute("""SELECT count(*) FROM transactions JOIN sources USING(source_id)
                                WHERE kind='archive'""").fetchone()[0]
        if expected!=actual:
            raise ValueError("Ownership archives do not reconcile with recorded source counts")
    import gzip
    for item in receipts:
        if item["kind"]=="archive":
            actual_digest = digest(item["file_path"])
        else:
            with gzip.open(item["file_path"],"rb") as handle:
                actual_digest = sha256(handle.read()).hexdigest()
        if actual_digest!=item["sha256"]:
            raise ValueError("Retained insider source payload changed")
    return {"passed":True,"authoritative_db_unchanged":True,"frozen_inputs_matched":True,
            "post_2022_operational_filings_isolated":current,"retained_sources_checked":len(receipts),
            "archive_transactions_reconciled":actual,"numeric_outcomes_projected":False,
            "runtime_seconds":round(perf_counter()-started,4),"peak_rss_bytes":peak_rss_bytes()}
