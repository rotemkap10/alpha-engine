# Data pipeline

## Acquisition and integrity

- Typed adapters preserve each provider's source URL, retrieval timestamp, payload digest and units. Bounded requests, timeouts, checkpoints and retries support incremental acquisition. Writes for an input unit and its checkpoint commit together. [Provider protocol](../src/alpha_engine/data/models.py) · [Ingestion](../src/alpha_engine/data/ingestion.py)
- A stable security ID has a separate relationship to issuer CIK, share class, ticker and observation time. Ambiguous classes and unresolved actions block strict joins. Current listings can inform coverage checks and cannot establish historic membership. [Universe processing](../src/alpha_engine/data/universe.py) · [Dated identity](../src/alpha_engine/features/identity_ledger.py)
- SEC raw facts preserve reported units and distinct original or comparative vintages. Normalization chooses compatible intervals and accession lineage. Quarter cash flow can be a difference of compatible year-to-date observations. Unverified differences and incompatible fiscal bases stay missing. [Normalization](../src/alpha_engine/data/normalization.py) · [Adaptive evidence completion](../src/alpha_engine/disclosures/evidence_completion.py)
- Each daily price retains its vendor basis. Bar date, actual publication, receipt time and execution-time tradability are different concepts. Raw close returns can omit dividends, and unresolved terminal marks are censored. [Return labels](../src/alpha_engine/features/return_labels.py) · [Schema](DATA_SCHEMA.md)

## Measurement scope

One validated Alpaca cohort held 5,876,574 daily rows for 3,000 equities. The audited SEC normalization milestone had 406,727 filings, 36,447,887 raw XBRL observations, and 770,570 usable issuer-quarter metric cells across 2,799 issuers. A separate historical archive covered 2,512 entitled daily sessions. These figures are engineering and completeness counters from different local snapshots. They do not establish a continuous tradeable history for every issuer.

The local Phase 32 offline suite recorded 481 passes, 6.81 seconds wall-clock and 498 MB peak RSS. These are observations on the local verification host. The main database and provider archives are outside this publication. The synthetic example supplies its own statements, SEC-formatted input and market observations. [Example](../examples/synthetic_research.py)

## Rights and dependencies

The release includes implementation, experiment definitions, synthetic fixtures and selected aggregate research results. It contains no vendor market-data rows, downloaded original documents, trained artifacts or private runs. Any demonstration source URL in SEC form is fixture syntax. The linked local document was generated for the example.

Individual data entitlements do not provide general redistribution rights. Massive also cautions that redistribution of derived values depends on what they reveal. The portfolio separates aggregate engineering measurements and paired research scores from row-level provider material. A separate authorized data source is required for any reproduction on real inputs. [Massive redistribution guidance](https://massive.com/knowledge-base/article/how-can-i-redistribute-massives-market-data) · [Alpaca terms](https://files.alpaca.markets/disclosures/library/TermsAndConditions.pdf)

The application imports separately installed dependencies. The published tree contains none of their binaries or source. The checked core license families are MIT for DuckDB, Polars and PyYAML, Apache-2.0 for PyArrow and exchange calendars, and BSD-3-Clause and accompanying component notices for NumPy and pandas. The optional Yahoo library and XGBoost use Apache-2.0, SciPy uses a BSD license, and pytest uses MIT. Installation retains the upstream package notices. See the dependency manifests for scope and versions. The application has no project-level open-source license grant. [Dependencies](../pyproject.toml) · [Version constraints](../requirements-tested.txt) · [GitHub licensing guide](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
