"""Outcome-blind evidence gates for a separate, bounded historical research tier."""
from collections import Counter
from datetime import date
from pathlib import Path
from time import perf_counter
import json

import pyarrow.parquet as pq

from alpha_engine.data.ingestion import peak_rss_bytes
from alpha_engine.data.storage import Store
from alpha_engine.features.pead_evidence import digest, frozen_source
from alpha_engine.insider.ledger import LOCK_DATE


REQUIREMENTS = (
    "dated_issue_identity", "eligible_historical_universe", "compatible_price_convention",
    "action_path_supported", "predictor_public_clock", "entry_and_exit_evidence",
    "terminal_path_resolved_or_explicitly_censored",
)


def vendor_history_reasons(evidence, decision, maturity):
    """Assessment only. No ranking values or investment outcomes enter this function."""
    if not decision<maturity<LOCK_DATE:
        return ["locked_or_invalid_maturity"]
    return [requirement for requirement in REQUIREMENTS if evidence.get(requirement) is not True]


def fundamental_coverage(store):
    # Inspect availability masks only. Snapshot values are never returned.
    return store.query("""
        WITH snapshots AS (
          SELECT mode,cik,fiscal_year,fiscal_quarter,
                 revenue_acceleration IS NOT NULL AS accel,
                 operating_margin_yoy_change IS NOT NULL AS margin,
                 quarterly_operating_cash_flow IS NOT NULL AND quarterly_capital_expenditure IS NOT NULL AS cash_flow,
                 coalesce(free_cash_flow_margin IS NOT NULL,false) AS flow_margin
          FROM fundamental_feature_snapshots
          WHERE period_end<? AND available_at<TIMESTAMPTZ '2023-01-01 05:00:00+00'
        ), cells AS (
          SELECT mode,cik,fiscal_year,fiscal_quarter,
                 bool_or(accel) AS acceleration, bool_or(margin) AS margin_improvement_input,
                 bool_or(cash_flow) AS cash_inputs, bool_or(flow_margin) AS flow_margin_input,
                 bool_or(accel AND margin AND cash_flow AND flow_margin) AS simultaneous
          FROM snapshots GROUP BY 1,2,3,4
        )
        SELECT mode,coalesce(fiscal_year::VARCHAR,'all') AS fiscal_year,count(*) AS issuer_quarters,
               count(DISTINCT cik) AS issuers,count_if(acceleration) AS revenue_acceleration_available,
               count_if(margin_improvement_input) AS margin_comparison_available,
               count_if(cash_inputs) AS operating_cash_flow_and_capex_available,
               count_if(flow_margin_input) AS fcf_margin_available,
               count_if(simultaneous) AS joint_same_snapshot,
               count(DISTINCT cik) FILTER(WHERE simultaneous) AS issuers_with_joint_snapshot
        FROM cells GROUP BY GROUPING SETS ((mode,fiscal_year),(mode)) ORDER BY mode,fiscal_year
    """,[LOCK_DATE])


def original_financial_cells(store):
    return store.query("""
      SELECT metric,count(*) AS original_cells,count(DISTINCT cik) AS issuers,
             count_if(verified_available_at IS NOT NULL) AS verified_clock_cells,
             count_if(verified_available_at IS NULL) AS acceptance_proxy_cells,
             count_if(starts_with(method,'same_filing_')) AS same_filing_derived
      FROM (
        SELECT * FROM sec_normalized_v1
        WHERE metric IN ('revenue','operating_income','operating_cash_flow','capital_expenditures','free_cash_flow')
          AND period_kind='quarter' AND vintage='current_period' AND accession=calendar_accession
          AND period_end<? AND coalesce(verified_available_at,acceptance_proxy_at)<TIMESTAMPTZ '2023-01-01 05:00:00+00'
        QUALIFY row_number() OVER(PARTITION BY cik,metric,fiscal_year,fiscal_quarter
            ORDER BY coalesce(verified_available_at,acceptance_proxy_at),version_id)=1
      ) GROUP BY 1 ORDER BY 1
    """,[LOCK_DATE])


def assess(settings):
    timer = perf_counter()
    reports = settings.data_dir/"reports"
    frozen_source(settings.data_dir)
    frozen_panel = reports/"phase3c_momentum/predictors_only.parquet"
    previous = json.loads((reports/"phase3f_ledger_v1/readiness.json").read_bytes())
    actions_path = reports/"phase3f_ledger_v1/ledger.json"
    if digest(actions_path)!=previous["ledger_sha256"]:
        raise ValueError("Phase 3F evidence failed hash verification")
    ledger = json.loads(actions_path.read_bytes())
    timings = previous["momentum_readiness"]
    records = pq.read_table(frozen_panel,columns=["security_id","decision_session"]).to_pylist()
    n_development = sum(r["decision_session"]>=date(2020,1,1) for r in records)
    if any(r["decision_session"]>=LOCK_DATE for r in records):
        raise ValueError("Prior momentum panel contains a held-out decision")
    instruments = {r["instrument_id"]:r for r in ledger["instruments"]}
    usable = []
    for c in ledger["ticker_claims"]:
        link = instruments[c["instrument_id"]]
        if (c["valid_from"] and c["valid_to_exclusive"] and c["eligible_universe_interval"]
                and link["stable_link_proves_historical_continuity"] and link["archive_link"]):
            usable.append(c)
    # This audited ledger contains no qualified security interval. Future verified
    # interval extensions require a new declared scope and path evidence.
    if usable:
        raise ValueError("New dated intervals require an explicit evidence review")
    with Store(settings.data_dir,settings.batch_size,resources=settings.storage,read_only=True) as store:
        financial = fundamental_coverage(store)
        originals = original_financial_cells(store)
        identity_counts = store.query("""
           SELECT count(DISTINCT security_id) AS issue_ids,
                  count(DISTINCT security_id) FILTER(WHERE valid_from IS NOT NULL AND valid_to IS NOT NULL)
                    AS ids_with_both_bounds
           FROM security_identifiers WHERE first_observed_at<TIMESTAMPTZ '2023-01-01 05:00:00+00'
        """)[0]
    insider = json.loads((reports/"phase4b/waterfall.json").read_bytes())
    keep = {s:{"advisory_mature":r["advisory_mature"],"strict":r["17"],"vendor_supported":0}
            for s,r in insider["event_stages"]["represented_issue"].items()}
    return {"version":"phase4d.vendor-supported-history.v1","historical_outcome_lock":str(LOCK_DATE),
            "numeric_market_outcomes_read":False,"provider_market_panel_columns":["security_id","decision_session"],
            "frozen_panel_sha256":digest(frozen_panel),"phase3f_ledger_sha256":digest(actions_path),
            "momentum":{"development_predictors":n_development,"prelock_predictor_rows_in_artifact":len(records),"calendar_cohorts":timings["calendar_cohorts"],
                        "exploratory_mature_cohorts":timings["cohorts_maturing_before_holdout"],
                        "exploratory_positive_volume_full_paths":timings["frozen_full_positive_volume_paths"],
                        "strict_cohorts":timings["strict_ready_cohorts"],"vendor_supported_cohorts":0,
                        "trusted_terminal_returns":previous["trusted_terminal_returns"],
                        "censored_by_boundary":timings["coverage_counts"]["locked_maturity_censored"],
                        "qualified_issue_intervals":len(usable),"primary_blocker":"dated_issue_and_historical_universe"},
            "prelock_security_identifier_observations":identity_counts,"insider":keep,
            "fundamentals":{"snapshot_support":financial,"original_normalized_cells":originals,
                            "price_nonconfirmation_outcomes_evaluated":False,
                            "note":"Inputs only. SEC acceptance proxies are explicit and joint counts require a common snapshot."},
            "pead":{"ready":False,"verified_new_analyst_vintages":0,"historically_valid_expectations_required":True},
            "runtime_seconds":round(perf_counter()-timer,3),"peak_rss_bytes":peak_rss_bytes(),"cost_usd":0}
