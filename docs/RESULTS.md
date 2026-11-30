# Selected results and limitations

These are aggregate development results from the documented local runs. All comparisons use the experiment's stated chronological and coverage rules. Negative and inconclusive results are retained because they establish which methods failed promotion.

| Study | Baseline | Candidate or gate | Interpretation |
|---|---|---|---|
| 30-session regularized return models | Training mean RMSE 15.301 pp | Ridge A and Elastic Net A each 15.311 pp | Paired uncertainty and multiplicity adjustment yielded no sufficient incremental loss improvement. |
| 60-session nonlinear return regression | Combined Ridge RMSE 20.96 pp | Combined XGBoost RMSE 22.38 pp | Matched loss deteriorated in all four folds. No promotion gate passed. |
| 20-session analogue distribution | Unconditional CRPS 6.100 pp. Volatility-conditioned CRPS 5.944 pp. | Analogue CRPS 5.952 pp | The paired uncertainty intervals included zero. The distribution remains a descriptive research input. |
| 20-session path risk | Stronger simple reference Brier 0.21494 | Learned tail probability Brier 0.20905 | Relative gain 2.74%, below the frozen 3% requirement. Both dependence-aware ranges included zero. |
| Historical RPO event-conditioned prediction | Frozen gate needed at least 300 complete feature rows | 295 original positive events and 172 complete rows at the documented expansion checkpoint | Below the gate. Later source corrections remained versioned. No historical hybrid forecast conclusion. |
| Economic diffusion | Coverage gate required 20 eligible quarters | Revised outcome-blind inventory had 10 eligible quarters | Temporal support and detectable-effect requirements failed. Return targets were not opened for this branch. |
| Hierarchical Bayesian event learning | Numerical and source gates had to pass before outcome access | Frozen feasibility checks failed | No fitted hierarchical model, posterior forecast, or scored returns. |

[Linear models](../src/alpha_engine/features/linear_study.py) · [Nonlinear comparison](../src/alpha_engine/features/phase6a_evaluation.py) · [Analogue design](../config/phase16b_distribution_v1.json) · [Risk design](../config/phase26_probabilistic_risk_v1.json) · [Historical hybrid gate](../config/phase19_event_hybrid_v1.json) · [Hierarchical feasibility design](../config/phase25_hierarchical_event_v1.json)

The local captures are large, while independent samples are much smaller. Many issuers share market exposures, report on clustered dates, or occur repeatedly. Long-overlap holds, changing regimes, incomplete corporate actions and delisting proceeds, benchmark pricing and SEC publication proxies narrow the interpretation. A source-quality correction also changes which real cases qualify. The same historical protocol and prior decisions remain available to the local evaluator.

The prospective system is implemented through scheduled ingestion, deterministic signal preparation and a maturity-gated learning projection. The Phase 32 activation verification recorded zero new Phase 20 registrations and no live scan from the new lane. The current evidence supports operational and scientific diligence without a claim of executable alpha. [Architecture](ARCHITECTURE.md) · [Prospective protocol](RESEARCH_METHOD.md)
