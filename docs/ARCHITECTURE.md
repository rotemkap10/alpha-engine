# Architecture and operations

Alpha Engine runs on a local Python process and uses DuckDB, Parquet and SQLite for distinct workloads. It stores original observations and their receipts before computing research inputs. Identifiers link issuers, dated security classes and source records. Typed providers expose receipt-checked input rather than normalized prices detached from their origin. [Provider protocols](../src/alpha_engine/data/models.py) · [Storage](../src/alpha_engine/data/storage.py)

## Event and daily workflows

| Stage | Implementation | Boundary |
|---|---|---|
| Continuous discovery | A real-time EDGAR Atom poll with a SQLite accession queue, incremental cursors, request ceilings and persisted backoff. | The preliminary lane retrieves public filing evidence and displays the latest verified daily price clock. |
| Original validation and event detection | SEC submission and exhibit parsing, fiscal periods, prior comparable guidance, RPO, agreements and Form 4 qualification. | Original facts, family dispositions and contradictory evidence remain separately inspectable. |
| Daily research | Reconcile public filings against the completed SEC master and completed market bars, evaluate economic and quantitative inputs and produce Markdown and TXT summaries. | Daily decisions have a fixed cutoff, and missing or stale sources hold or qualify analyses explicitly. |
| Evidence and packets | Materiality, compatible fiscal trajectories, guidance checkpoints, valuation scenarios and independent research packets. | The business, quantitative and hybrid review arms are isolated and bound by separate packet digests. |
| Prospective evaluation | Hash-linked registration and outcome journal plus incremental DuckDB projection. | A mature and eligible observation provides a label. Human review and research decisions stay separate. |

[Incremental collection](../src/alpha_engine/disclosures/continuous_discovery.py) · [Daily runner](../scripts/run_phase21_daily.py) · [Evidence projection](../src/alpha_engine/disclosures/learning_store.py)

The macOS dispatcher reuses one quarter-hour LaunchAgent. EDGAR windows use federal holidays and America/New_York. Market collection uses XNYS, including early closures. Network lanes run within configured bounds. A restart reads checkpoints, source receipts and completed attempts. It does not restamp an older observation as a new decision. A shared writer lock protects daily operations. SQLite prevents duplicate feed admissions and each provider route respects its own stop conditions. [Scheduler](../scripts/shadow_launchd.py) · [Readiness and lock guards](../src/alpha_engine/disclosures/daily_operations.py)

The repository contains portable calculation libraries and a synthetic run. Provider adapters, retained-data study runners and deployment templates are included as source. The macOS user LaunchAgent and account-specific runtime require local setup and authorization. Reproducing the historical audit requires appropriately licensed archives and their matching receipts. [Data pipeline](DATA_PIPELINE.md) · [Synthetic example](../examples/synthetic_research.py)
