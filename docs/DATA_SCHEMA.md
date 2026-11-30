# Data schema

| Relation | Identity and meaning |
| --- | --- |
| `securities_master` | Local stable `security_id` for each security. Current name, ticker, venue, CIK, sector, class and listing observations. SEC CIK is an issuer ID and may be shared by several securities. |
| `security_identifiers` | Security, scheme, provider identifier, venue and source. First and last source observations allow a symbol change to be investigated. Effective boundaries remain null unless independently established. |
| `security_reference_observations` | Content-addressed listing/seed snapshots with source as-of text and observed timestamp. |
| `daily_prices` | Security, provider and exchange-local session. Delivered OHLCV and adjusted close, currency, adjustment label and payload/source timestamps. |
| `corporate_actions` | Security, provider, session and action type. Positive split ratios are new shares per old share. Numerator/denominator and dividend currency are retained when provided. |
| `market_revisions` | Old and new row snapshots for changed values, with run ID, detection time and reason. |
| `filings` | CIK, provider and accession. Filing date, period end, UTC acceptance time, original acceptance text, items, document and provenance. |
| `fundamental_facts` | Content hash of provider, issuer, taxonomy, concept, unit, value, period, fiscal tags, form, accession, filing date and frame. Repeated equivalent input is idempotent. Distinct reported observations remain available together. |
| `sec_fiscal_calendar_v1` | CIK, fiscal year and quarter annotated by exact report end and original calendar accession. |
| `sec_normalized_v1` | Versioned quarterly and annual SEC metric values, method, source vintage, precise unit, calendar dependencies, raw observation IDs, and two separate availability fields. |
| `sec_normalization_diagnostics_v1` | Issuer-level counts of rejected and missing fiscal slots, cumulative inputs, conflicts and other normalization conditions. |
| `earnings_events` | Reserved event schema with period end, announcement time and raw/precision fields, acceptance, availability, method, confidence and ingestion. Phase 1 has no event timestamp provider. |
| `verified_share_counts` | Security-specific shares measured on an exact date, with source, verification evidence and optional availability. Phase 1 providers do not populate this relation automatically. |
| `historical_security_market_cap` | Computes a share-class market cap only from a verified unadjusted close and verified same-session shares. Source rows and shares availability remain visible. |
| `ingestion_runs`, `ingestion_checkpoints` | Runs carry scope and metrics. Checkpoints include provider, dataset, target, mode, requested and actual windows, status and error details. |
| `data_quality_issues` | Severity and code, target, period and explanation. Key conflicts, exclusions and revisions are visible through audit, status or revision history. |

Exchange directories can describe registered investment company shares as common stock. The Phase 1D review used recent Form N-CEN filing metadata and preserved the reclassification source in the security master and reference snapshots. Routine directory refreshes retain the SEC-supported fund type, while source evidence and prior price data remain available.

## Time and original observations

Keep timestamps distinct from fiscal periods and filing dates. `TIMESTAMPTZ` is interpreted in UTC. The SEC acceptance string retains its original timezone/precision when available. A naïve or absent acceptance timestamp leaves normalized acceptance null. `retrieved_at` records the read time of a live response or local ZIP input. The download date of an externally supplied ZIP may be unknown. `ingested_at` records local persistence. Neither time represents historical availability.

`Store.facts_as_of(cutoff)` includes only rows with explicit availability strictly earlier than the time-zone-aware cutoff. `allow_acceptance_proxy=True` also allows rows with matching SEC acceptance timestamps and labels their cutoff basis `sec_acceptance_proxy`. Acceptance may precede public dissemination or follow the original earnings release. Retrieval is never used as historical availability. The query returns eligible observations together, including amendments eligible at the cutoff. Resolving facts into a single period and valuation is a downstream policy that must be applied after eligibility.

## Fundamentals normalization boundary

Company Facts preserves taxonomy, concept, unit and currency, fiscal tags, period dates and accession. Values are saved as strings to preserve integers beyond machine precision and decimal precision from JSON. Parse for analytics only after choosing a consistent unit and concept. SEC content can contain multiple as-filed and comparative values for one period. `frame`, `fy` and `fp` alone do not identify a standalone fiscal quarter.

Phase 1D materializes quality-screened observations through `alpha_engine.data.normalization.materialize`. The versioned derived tables are created when normalization runs. Rebuilding an issuer's derived rows is transactional. Version IDs are deterministic for the same raw observations and methodology. Raw facts remain available for joint lookup and full provenance.

`alpha_engine.data.normalization.as_of(store, cutoff)` applies an aware timestamp cutoff before version resolution. Pass `allow_acceptance_proxy=True` only when modeling the limitations of EDGAR acceptance as an information-time proxy. Same-filing derived values inherit the latest relevant input or calendar timestamp. Annual and quarterly versions are resolved separately. These relationships and the minute-level publication gaps are described in [Phase 1D evidence](DATA_PIPELINE.md).


## Phase 2 derived feature relations

| Relation | Identity and meaning |
| --- | --- |
| `feature_definitions` | Configuration version and feature name. Formulas, units, scope, source fields, numerical rules, eligibility, limitations and ordinal are stored with each definition. |
| `feature_computation_runs` | Run ID, research mode, start and finish clocks, scope, metrics, status and error detail. |
| `feature_checkpoints` | Mode, configuration version, family, target and inclusive start. Stores the exclusive end, source fingerprint and committed counts. |
| `feature_quality_issues` | Aggregated quality counts at the same target-scope key as the checkpoint. |
| `daily_market_features` | Derived market cache keyed operationally by mode, configuration version, stable security ID and XNYS session. Typed numeric columns, availability and computation clocks, flags, reason codes and recursive state. |
| `fundamental_feature_snapshots` | Content-addressed issuer-quarter changes, keyed by snapshot ID within a mode and configuration version. Columns in `changed` can explicitly clear earlier results. Provenance maps feature names to SEC normalized version IDs. |

Feature tables are installed on the first feature write. The wide and sparse cache keys are maintained by scoped writer transactions. The authoritative Phase 1 tables and schema version remain independent. An absent cached row can be calculated from source. Use [historical eligibility rules](RESEARCH_METHOD.md) before consuming materialized feature values.
