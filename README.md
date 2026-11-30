# Alpha Engine

### Event-Driven Quantitative Research & Machine Learning Engine

Alpha Engine collects public business disclosures, checks when their evidence was available, and evaluates whether the events carry useful information for equity research. It combines deterministic filing analysis, financial statement reconstruction, market features, statistical models and a prospective feedback loop. The local system automates collection and evidence preparation. Researchers review business-only, quantitative-only and hybrid packets before a registered entry deadline.

The central engineering problem is making every result traceable to the data and decisions that existed at the time. A documented negative result, missing source or censored outcome is retained alongside successful computations. No experiment in this portfolio establishes profitable trading alpha.

## Engineering at scale

| Verified measure | What it represents |
|---|---|
| 3,000 equities and 5,876,574 daily bars | One completed SIP acquisition cohort |
| 406,727 filings and 36,447,887 XBRL observations | The original audited local SEC store |
| 770,570 normalized quarterly issuer-metric cells | Validated financial observations across 2,799 issuers |
| 2,512 daily archive sessions | A separate ten-year market archive with listing and corporate-action checks |
| 481 offline tests | Last measured application suite, with three opt-in provider tests excluded |
| 6.81 s and 498 MB peak process RSS | Application suite on one local machine |
| 0 routine paid LLM calls | Deterministic collection, financial calculations, packets and learning projection |

Counts describe validated local workloads. The licensed archives, reports, per-event predictions, fitted models and outcome records stay in the private environment. [Data pipeline and measurement scope](docs/DATA_PIPELINE.md)

## Architecture

```mermaid
flowchart LR
    SEC["SEC Latest Filings and EDGAR originals"] --> Q["Continuous discovery<br/>Accession queue, receipts, backoff"]
    V["Daily bars, SEC financials and dated identity"] --> S["Local DuckDB and Parquet<br/>Raw facts, revisions, checkpoints"]
    Q --> P["Point-in-time validation<br/>Identity, publication, units, accession"]
    S --> P
    P --> B["Business-event detection<br/>Agreements, guidance, RPO, insider purchases"]
    B --> E["Economic intelligence<br/>Materiality, cash conversion, comparable quarters"]
    E --> D["Daily research cycle<br/>Completed bars and reconciled evidence"]
    S --> D
    D --> M["Quantitative analysis<br/>Risk, analogue distributions, valuation"]
    M --> R["Research evaluation<br/>Separate manual evidence arms and frozen entry"]
    R --> L["Prospective learning dataset<br/>Maturity checks, labels and readiness gates"]
```

A bounded EDGAR scan can surface original filings before the market closes. The daily cycle uses completed bars, freezes independent review packets and records outcome eligibility. A hash-linked journal separates original decisions, later evidence, and matured results. [Architecture and operational boundaries](docs/ARCHITECTURE.md)

## Algorithms and mathematical methods

| Method | What it does | Evaluation and result |
|---|---|---|
| Ridge and Elastic Net | Estimate excess returns using fold-local transforms. The objective is squared loss plus L2 and optional L1 penalties. Ridge solves the regularized system, and Elastic Net uses coordinate descent with a convergence check. | Both fitted families underperformed the expanding training-mean baseline in the registered 30-session study. [Solver](src/alpha_engine/features/linear_models.py) |
| XGBoost | Fit nonlinear interactions with shallow, regularized boosted trees and fixed CPU configurations. Separate research branches use regression and classification objectives. | Matched walk-forward studies failed their promotion gates. The nonlinear return experiment worsened paired loss against combined Ridge in every fold. [Regression experiment](src/alpha_engine/features/phase6a_evaluation.py) · [Classifier](src/alpha_engine/features/classification.py) |
| Point-in-time features | Build rolling market features and standardized earnings surprises from compatible, available originals. Unavailable values carry reasons and lineage. | Source, time-window and vintage rules are tested with deterministic fixtures. Incremental returns from adding accounting features were inconclusive or negative in the registered studies. [Market features](src/alpha_engine/features/market.py) · [Earnings surprise](src/alpha_engine/features/fundamental_surprise.py) |
| Historical analogues and conditional distributions | Search standardized residual shock, relative momentum, volatility, volume and drawdown. A Gaussian distance kernel weights matured matches and shrinks the empirical CDF toward a volatility-conditioned reference. | Paired CRPS and Brier comparisons did not establish incremental forecasting skill. Analogues remain descriptive. [Analogue estimator](src/alpha_engine/features/analogue_forecast.py) |
| Volatility and tail risk | Calculate annualized realized and downside volatility, drawdown and benchmark beta. Fit an L2 logistic model for a 20-session path-breach probability. | Simple volatility remained the reference. The learned probability had a small aggregate Brier advantage with uncertainty spanning zero. [Market risk](src/alpha_engine/features/market.py) · [Tail-risk model](src/alpha_engine/features/probabilistic_risk.py) |
| Economic materiality and business state | Compare like-for-like guidance midpoints and RPO. Relate supported amounts to dated financial totals. Reconcile quarterly flows and flag changes in accounting scope before computing growth or cash-conversion trajectories. | Evidence-led reviews and synthetic tests verified calculations and suppression rules. Event-conditioned ML failed its sample and independence gate. [Materiality](src/alpha_engine/disclosures/economic_intelligence.py) · [State and evidence](src/alpha_engine/disclosures/business_state.py) |
| Reverse valuation | Solve for the revenue, operating margin or cash flow implied by a price under declared assumptions. Funding gaps and dilution constrain the scenario. | Arithmetic and source constraints were verified with fixtures. The computed values are conditional scenarios. [Valuation](src/alpha_engine/disclosures/valuation.py) |
| Economic networks and dependence-aware inference | Build dated peer links from business text, then test link coverage and effective sample size. Reweight calendar blocks and issuers jointly when comparing forecast losses. | The network branch stopped before opening outcomes. Dependence-aware intervals prevented several apparent gains from triggering promotion. [Graph construction](scripts/phase11_network.py) · [Statistical evaluation](src/alpha_engine/features/linear_metrics.py) |

[Formulas, implementation details and evaluation boundaries](docs/METHODS.md)

## Research methodology and selected results

Experiments use expanding chronological folds, training-only preprocessing, and purge or embargo rules that respect label maturity. Forecasts and selection rosters are frozen before scoring. Development comparisons use SPY or IWM and an explicit cost model. Statistical sensitivity uses date blocks and issuer effects, with multiplicity adjustments where specified. The January 2023 onward historical outcome holdout remained locked. Prospective observations are registered with fixed decision and entry clocks and matured separately. [Research protocol](docs/RESEARCH_METHOD.md)

| Experiment | Baseline and candidate | Research conclusion |
|---|---|---|
| Regularized excess-return regression | Fold-mean RMSE 15.301 pp. Ridge A and Elastic Net A both had RMSE 15.311 pp. | No significant paired incremental loss improvement |
| Historical analogue distribution | 20-session IWM-relative CRPS 6.100 pp unconditional, 5.944 pp volatility-conditioned, and 5.952 pp analogue | Both paired improvement intervals included zero |
| 20-session path risk | Stronger simple reference Brier 0.21494. Learned model 0.20905 | 2.74% relative improvement, below the 3% gate, with both uncertainty ranges crossing zero |
| Historical RPO and economic diffusion | 295 source-verified RPO increases and 172 complete feature rows at the documented expansion checkpoint. The separate diffusion study had 10 eligible quarters against a 20-quarter floor. | Feasibility did not clear the frozen gates. Hierarchical Bayesian and graph-learning return models were not fitted. |

The numerical entries above are aggregate internal research scores and completeness counters. [Results and limitations](docs/RESULTS.md)

## Run the synthetic demonstration

Use Python 3.12 from the root of a clean checkout.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements-tested.txt -e .
python examples/synthetic_research.py
```

The command creates a fictional SEC-formatted filing, verifies its hash, reconstructs synthetic financial features, computes volatility and cash valuation, and writes three isolated research packets with a frozen synthetic observation. Open the generated `research.md` under `data/portfolio-demo/`. The demonstration uses no credentials, archive downloads, provider requests or model fitting.

Run the offline test suite with the optional fixture dependencies.

```bash
python -m pip install -c requirements-tested.txt -e '.[test,yahoo]'
python -m pytest -q -m 'not live'
```

## Stack and project structure

The standard runtime uses Python, NumPy, pandas, Polars, DuckDB, PyArrow and exchange calendars. Historical experiments may require optional SciPy and XGBoost dependencies. SQLite tracks the incremental filing cursor. macOS LaunchAgent configuration, bounded SEC collectors, append-only journals and recovery code are inspectable. Pytest and a GitHub Actions workflow exercise the offline release.

| Path | Contents |
|---|---|
| [src/alpha_engine/data](src/alpha_engine/data) | Typed providers, ingestion, storage schema and financial normalization |
| [src/alpha_engine/features](src/alpha_engine/features) | Market features, chronological studies, numerical solvers and scoring |
| [src/alpha_engine/disclosures](src/alpha_engine/disclosures) | Business evidence, risk and valuation inputs, research packets and learning |
| [src/alpha_engine/insider](src/alpha_engine/insider) | Original ownership parsing, filing qualification and durable acquisition queues |
| [scripts](scripts) · [config](config) | Workflows, repository-relative settings and registered experiment specifications |
| [examples](examples) · [tests](tests) | Synthetic walkthrough and offline verification |
| [docs](docs/README.md) | Architecture, methods, data pipeline, evidence and results |

## Limitations and next steps

SEC acceptance can be a proxy for public availability, and a rolling filing feed can miss intervals when the page budget is exhausted. Historical identity, corporate actions, delisting proceeds and benchmark opens can censor outcomes. Current data coverage and repeated issuer observations constrain inference. A live prospective sample with independently reviewed events and verified execution evidence is needed before advancing any research method. [Evaluation and data limitations](docs/RESULTS.md)

The repository contains source for inspection. Dependency licenses apply to their respective packages. A project-level open-source license has not been granted. [Dependency and data terms](docs/DATA_PIPELINE.md#rights-and-dependencies)
