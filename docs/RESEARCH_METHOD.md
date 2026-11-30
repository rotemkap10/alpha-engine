# Research design and continuous learning

## Formation and scoring

1. Freeze the event definition, data scope, feature recipe, benchmark, horizon, unit of comparison and promotion gates before scoring. Keep exploratory variants identified as such.
2. Admit features using versioned source clocks and dated security classes. A later amendment cannot replace a fact in an earlier feature snapshot. Label SEC acceptance as a proxy when the initial public release time is unavailable.
3. Use expanding chronological training windows and blocked validation. Exclude training labels that fail to mature before validation and its embargo. Fit preprocessing and tuning inside the correct fold. Historical outcomes from January 2023 onward are held out of these experiments.
4. Compare matched forecasts and candidate panels against predeclared references such as the folded mean, simple momentum, volatility, IWM or SPY. Evaluate predictive error, ranking and cost sensitivity separately. The prospective primary horizon is 20 sessions, secondary 40, with round-trip cost scenarios of 40, 75 and 150 bp.
5. Quantify uncertainty with joint date-block and issuer sensitivity. Use dependence-aware minimum support and time coverage checks. Report failures, censored cases and improvements that miss their frozen gate.

[Historical policy](../src/alpha_engine/features/phase3a_protocol_v1.json) · [Linear experiment setup](../src/alpha_engine/features/linear_study.py) · [Prospective policy](../config/phase20_prospective_v1.json)

## Prospective records

Preliminary findings retain source and first local discovery clocks. A formal daily intake can register genuinely new events only before their frozen entry. Business-only, quantitative-only and hybrid reviewers have separate packets and pre-entry decisions. A hash-linked record joins the original packet, evidence and deadlines. Later data adds a new receipt instead of altering the original decision.

Only maturity-eligible, source-compatible marks can supply outcomes. Unresolved gaps, corporate actions and data timing can censor observations. The learning database projects journal entries incrementally into features, arm reviews, business results and price outcomes. Evidence quality and financial outcome labels stay separate. Learning readiness uses verified feature and outcome support, distinct issuers, calendar diversity and nonoverlapping windows. Shadow comparisons and model training are separately gated. The repository contains the implementation, while the synthetic example creates only a fictional ledger. [Journal](../src/alpha_engine/disclosures/journal.py) · [Packet isolation and settlement](../src/alpha_engine/disclosures/prospective_hybrid.py) · [Learning projection and readiness](../src/alpha_engine/disclosures/learning_store.py) · [Readiness rules](../src/alpha_engine/disclosures/continuous_learning.py)
