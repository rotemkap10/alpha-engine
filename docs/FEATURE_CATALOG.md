# Phase 2 feature catalog

The default configuration defines 84 market fields and 27 SEC fundamental fields, including standardized unexpected earnings (SUE). The catalog stored in DuckDB records each field's name, version, required inputs, units, history, eligibility, and limitations. The source code defines the names and formulas used by the CLI. [Market catalog](../src/alpha_engine/features/market.py) · [Fundamental catalog](../src/alpha_engine/features/fundamentals.py)

## Daily market features

Let `P_t` be the close, `H_t` and `L_t` the high and low, and `V_t` the vendor daily volume on XNYS session `t`. An offset of one means one scheduled trading session. Windows require a contiguous run of eligible observations on one price basis. Weekend and holiday closures fall outside the axis. Missing scheduled sessions and unresolved action, identity, and price breaks interrupt continuity.

### Returns and benchmark differences

| Fields | Formula | History and units |
| --- | --- | --- |
| `simple_return_{n}` | `P_t / P_(t-n) - 1` | `n+1` closes. Fraction. |
| `log_return_{n}` | `ln(P_t) - ln(P_(t-n))` | `n+1` closes. Log fraction. |
| `relative_return_{b}_{n}` | Stock simple return minus benchmark simple return | `n+1` aligned closes for both series. Fraction difference. |

The lag `n` takes values 1, 5, 10, 20, 60, 120 and 252. Benchmark suffixes `b` are `spy` and `iwm`. Relative performance uses subtraction.

### Anomalies and vendor daily volume

For each configured history window `w`, the prior baseline consists of sessions `t-w, …, t-1`. The default windows are 20 and 60. Standard deviations use the sample convention with `w-1` degrees of freedom. Return baselines require the earlier close that produces the first daily log return. A Z-score or relative-volume reading also requires the current eligible observation.

| Fields | Input and formula | Units |
| --- | --- | --- |
| `return_mean_{w}`, `return_std_{w}` | Sample mean and sample standard deviation of prior one-session log returns | Log fraction |
| `return_zscore_{w}` | Current one-session log return minus prior mean, divided by prior sample standard deviation | Standard deviations |
| `market_relative_mean_{b}_{w}`, `market_relative_std_{b}_{w}`, `market_relative_zscore_{b}_{w}` | The same three statistics for aligned stock minus benchmark one-session log returns | Log fraction differences for mean and standard deviation. Standard deviations for Z-score. |
| `vendor_daily_volume` | Provider daily reported `V_t` | Reported shares |
| `vendor_volume_mean_{w}`, `vendor_volume_std_{w}` | Sample mean and sample standard deviation of prior vendor daily volumes | Reported shares |
| `vendor_relative_volume_{w}` | Current `V_t` divided by the prior vendor volume mean | Ratio |
| `vendor_volume_zscore_{w}` | Current `V_t` minus prior vendor volume mean, divided by prior sample standard deviation | Standard deviations |

Alpaca daily SIP volume uses the vendor aggregate. Its regular-session interpretation is unverified, and sampled observations can exceed minute totals. One eligible vendor volume reading can be retained while a split discontinuity blocks its use in a comparison window. [Alpaca session audit](DATA_PIPELINE.md)

### Trend and drawdown

The trailing trend windows include session `t`.

| Fields | Formula | History and units |
| --- | --- | --- |
| `moving_average_{w}` | Arithmetic mean of closes over the last `w` sessions | `w = 20, 50, 200`. Price currency. |
| `distance_moving_average_{w}` | `P_t / SMA_w(t) - 1` | Same windows. Fraction. |
| `distance_trailing_high_{w}`, `distance_trailing_low_{w}` | `P_t` divided by the maximum or minimum close in the trailing window, minus 1 | `w = 20, 252`. Fraction. |
| `historical_high` | Highest closing price since the start of the comparable segment | Entire current segment. Price currency. |
| `historical_drawdown` | `P_t / historical_high_t - 1` | Entire current segment. Fraction. |

Segment boundaries reset the high-water mark.

### Risk and volatility

Trailing risk windows include session `t`. The default windows are 20 and 60 sessions, with all observations required. A configurable smaller minimum allows shorter windows near the start of a new comparable segment. Benchmark statistics use eligible aligned pairs within the current common segment.

| Fields | Formula | History and units |
| --- | --- | --- |
| `true_range` | `max(H_t - L_t, abs(H_t - P_(t-1)), abs(L_t - P_(t-1)))` | Current eligible range and previous comparable close. Price currency. |
| `wilder_atr_{p}` | Arithmetic mean of the first `p` contiguous true ranges, then `((p-1) * ATR_(t-1) + TR_t) / p` | `p = 14` by default. Price currency. |
| `atr_pct_{p}` | `ATR_t / P_t` | Same history as ATR. Fraction. |
| `realized_volatility_{w}` | Sample standard deviation of one-session log returns multiplied by `sqrt(252)` | Annualized log fraction. |
| `downside_volatility_{w}` | `sqrt(mean(min(r, 0)^2)) * sqrt(252)`, where `r` is the one-session log return | Annualized log fraction with zero as the downside reference. |
| `beta_{b}_{w}` | Sample covariance of stock and benchmark log returns divided by benchmark sample variance | Ratio. |
| `correlation_{b}_{w}` | Sample covariance of stock and benchmark log returns divided by the product of stock and benchmark sample standard deviations | Pearson correlation. |
| `rolling_max_drawdown_{w}` | Minimum of `P_i / max(P_j for j <= i) - 1` with `i, j` inside the eligible trailing price window | Fraction. Peak precedes or coincides with the trough. |

Volatility annualization uses the 252-session convention and assumes scaling variance with time. A gap or discontinuity requires a new ATR initialization, unless a validated earlier state supplies the recursion. Constant returns can yield zero realized volatility, while a zero or unstable denominator leaves Z-scores, beta, and correlation null where applicable.

### Market eligibility and numerical rules

- The market calculator distinguishes raw, split-adjusted, and dividend-adjusted total-return price bases. The local Alpha Engine source is Alpaca's raw daily SIP series. Raw multi-session returns omit dividend reinvestment and can carry unresolved action effects.
- Like-basis benchmark inputs are aligned by date. An unresolved action, halt quarantine, historical identity break, or missing observation can make a dependent window unavailable. The default 1.5× symmetric close-jump threshold flags a potential discontinuity without classifying its cause or inferring a split ratio.
- Strict market eligibility requires verified historical availability and compatible comparison inputs. The current daily source supports exploratory next-XNYS-open availability only. Complete daily bars are ineligible for a same-session closing-auction decision.
- Prices must be finite and positive. An OHLC range requires valid high and low surrounding the close. Vendor volume may be zero. An unusable denominator produces null, using a floor of `1e-12` times the greater of 1 and the absolute reference scale where applicable. The engine preserves the null reason and quality flags.
- Sector-relative metrics are deferred until historical classifications are supported. Fixed SPY and IWM comparisons use the two separate benchmark series. Historical selection and observed segment coverage remain biased by the present-day cohort.

## Quarterly fundamental features

Here `t` denotes a normalized issuer fiscal quarter. `t-4` denotes the same fiscal quarter one fiscal year earlier. Year-over-year comparisons require compatible concepts and units and a 350–385-day separation between period ends. Adjacent duration quarters require a matching fiscal boundary and a 70–110-day interval. Every source clock and compared period must satisfy the requested mode.

### Growth and profitability

| Fields | Formula | Required normalized inputs |
| --- | --- | --- |
| `revenue_yoy_growth`, `net_income_yoy_growth`, `diluted_eps_yoy_growth`, `free_cash_flow_yoy_growth` | `(X_t - X_(t-4)) / X_(t-4)` | Two compatible same-quarter values with a positive prior base and a nonnegative current value. Ratio. |
| `revenue_yoy_change`, `diluted_eps_yoy_change` | `X_t - X_(t-4)` | Two compatible same-quarter values. USD or USD/share. |
| `revenue_acceleration` | Current year-over-year revenue growth minus the preceding quarter's year-over-year revenue growth | Four comparable revenues with adjacent current and previous seasonal quarter pairs. Ratio difference. |
| `earnings_acceleration` | Current year-over-year diluted EPS change minus the preceding quarter's year-over-year diluted EPS change | Four comparable quarterly EPS values. USD/share. |
| `operating_margin`, `net_margin`, `free_cash_flow_margin` | Operating income, net income, or free cash flow divided by same-quarter revenue | Matching normalized period and unit. Positive revenue base. Ratio. |
| `operating_margin_yoy_change`, `net_margin_yoy_change` | Current margin less the same fiscal quarter's prior-year margin | Matched numerator and revenue at both quarters and consistent accounting concepts. Ratio difference. |

A margin can remain negative. Year-over-year percent growth leaves negative-base and negative-current cases null. Absolute EPS change permits losses when comparison requirements hold.

### Cash flow, balance sheet, and trailing totals

| Fields | Formula and basis | History and units |
| --- | --- | --- |
| `quarterly_operating_cash_flow`, `quarterly_capital_expenditure`, `quarterly_free_cash_flow` | Eligible normalized standalone operating cash flow, cash paid for property, plant and equipment, and same-filing operating cash flow less those cash payments | One quarter. USD. |
| `cash`, `debt` | Eligible quarter-end cash and cash equivalents, and the covered long-term debt basis in the SEC tag | One quarter. USD. Debt coverage depends on tag scope. |
| `net_debt`, `debt_to_equity` | Debt less cash, and debt divided by positive stockholders' equity | Same-filing and same-date inputs. USD or ratio. |
| `ttm_revenue`, `ttm_net_income`, `ttm_operating_cash_flow`, `ttm_capital_expenditures`, `ttm_free_cash_flow` | Sum of the last four standalone normalized quarters on a compatible accounting basis | Four consecutive quarters. USD. |
| `trailing_four_quarter_diluted_eps_sum` | Sum of the last four reported standalone diluted EPS values on a compatible basis | Four consecutive quarters. USD/share. Each quarter can use different weighted shares, so the sum has an approximation basis. |

The engine uses the normalization's same-filing inputs for additive cash-flow differences. EPS requires the reported standalone diluted US GAAP observation in USD per share. A missing or nonstandard quarter can leave a trailing amount null. Currency conversion, inferred EPS, and other debt scopes require separate definitions. [Quarterly normalization](DATA_PIPELINE.md)

### Standardized unexpected earnings

`sue` uses a seasonal random-walk expectation. Let `delta_q = EPS_q - EPS_(q-4)`. For a window `w`, SUE is `delta_t / sample_std(delta_(t-w), …, delta_(t-1))`. The default `w = 8` requires 13 consecutive quarters including the current quarter. The expected EPS and all scale inputs come from normalized versions available strictly before the earnings clock. The current EPS enters only the numerator. The uncentered surprise and sample variance conventions are part of the feature definition. An analyst-consensus forecast would require separate data and a separate definition.

An initial SUE requires a current-period filing and the relevant earnings clock. Strict mode requires a verified timed public release and comparable EPS history. Exploratory mode can use the SEC filing acceptance proxy and records the assumption. Later changed EPS vintages can produce a separately dated revised SUE. Later fiscal comparatives alone cannot create an initial observation. A missing quarter, an unstable scale, a filing clock with unknown eligibility, or materially incompatible EPS bases yields a null with a reason.

Known split evidence enters when it becomes available. A relevant split can occur between the fiscal period end and the publication of later comparative results. An EPS comparison can also be flagged when at least two comparative EPS observations in one filing change by at least 1.8× in a common direction, with the ratios agreeing within 2%. Both values must have the same sign and absolute magnitude of at least 0.10. The heuristic defines a possible reporting scale discontinuity at the filing evidence clock. Mixed-epoch comparisons are excluded and retain evidence version IDs. The heuristic records only a possible change in EPS reporting basis. Histories with incomplete action coverage remain explicitly exploratory.

### Fundamental availability and numerical rules

- Snapshots store the changed fields and relevant normalized version IDs at each new information clock. Those IDs trace to original observations, filing accessions, units and derivation inputs. Inspect with a strict-before cutoff to resolve each field's historical version.
- Ratio denominators must be positive and above the configured numerical floor. SUE sample scale must also exceed it. The default is `1e-9`. Nonfinite calculations are null. Floating-point feature results preserve the original exact observations through provenance.
- Each clock remains separately classified. A proxy in any required input makes that feature proxy-based. A snapshot can hold a mix of fields with different clocks or classifications, while historical availability and actual computation time remain separate.

## Valuation eligibility

The valuation reference functions cover historical market cap `P_t * S_t`, P/E `market_cap / TTM_net_income` on positive earnings, P/S `market_cap / TTM_revenue` on positive revenue, earnings yield `TTM_net_income / market_cap`, free cash flow yield `TTM_free_cash_flow / market_cap`, and net debt divided by market cap. Eligible inputs require verified unadjusted price and actual security-specific shares observed on the same date, verified availability strictly before the decision cutoff, and compatible denominators. Issuer financial amounts require a suitable share-class aggregation policy for multi-class equity valuations. The current source coverage is zero for every valuation field. [Valuation eligibility reference](../src/alpha_engine/features/valuation.py)
