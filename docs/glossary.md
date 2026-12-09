# Quantitative Finance & Project Glossary

A plain-English reference for every financial, statistical, and backtesting term used in this repository, with short concrete examples.

---

## 1. Futures & Market Data (`LSEG / Refinitiv`)

- **Futures Contract** — An exchange-traded agreement to buy or sell an underlying asset (oil, gold, S&P 500 index, currency, Treasury bond) on a specific future date at a price agreed upon today. Unlike stocks, futures expire.
- **Expiration (Last Trading Day)** — The final date on which a specific futures contract trades before settlement or delivery.
- **`c1`, `c2` (Continuation RICs)** — Rolling LSEG identifiers:
  - **`c1`** always points to the **front-month** (nearest-to-expiry) contract;
  - **`c2`** always points to the **second-nearest** contract.
- **Contract Roll / Handoff** — Closing a position in an expiring front contract (`c1`) and opening it in the next contract (`c2`) to maintain continuous market exposure without physical delivery.
- **Roll-Stitching (Roll Adjustment)** — Computing true tradable daily returns across contract expirations (using `P_c1[t] / P_c2[t-1] - 1` on switch days) so that price gaps between old and new contracts are not booked as fake profits or losses.
- **`SETTLE` (Settlement Price)** — The official end-of-day closing price published by the exchange for daily mark-to-market accounting.
- **`ACVOL_UNS` (Volume)** — Total number of contracts traded during the day; used to track where market liquidity resides.
- **Contango** — Market structure where the deferred contract (`c2`) trades **higher** than the front contract (`c1`), typically due to storage and financing costs (common in natural gas, corn, wheat). Holding long positions over time incurs a steady negative drift (*contango drag*) as higher-priced contracts converge down toward spot.
- **Backwardation** — Opposite structure where `c2` trades **lower** than `c1` (common in tight physical supply or Treasury bonds due to coupon carry). Holding long positions earns a positive roll drift.
- **Roll Yield** — The return component earned or lost purely from rolling between contracts along the futures curve (contango vs. backwardation), even if the spot price does not move.
- **Bad Tick / Spike** — A database error (e.g., a missing decimal point or a stray typo on a single contract for one day) that does not reflect real market trading.

---

## 2. Positions, Sizing & Execution

- **Long** — A position betting the price will **rise** (buy first, sell later).
- **Short** — A position betting the price will **fall** (sell first, buy back later; as cheap and liquid as going long in futures).
- **Signal** — The model's numeric forecast: positive = buy (long), negative = sell (short), magnitude = conviction.
- **Position Weight ($w_{a, t}$)** — Capital allocation to asset $a$ relative to account equity (e.g., `+0.25` = 25% long, `-0.15` = 15% short).
- **Notional Exposure & Leverage** — Total contract value relative to account equity. Because low-risk assets like 5Y Treasury futures move only ~3.6% per year, scaling them to contribute meaningfully to a 20% volatility target requires `5x–8x` notional leverage, even though actual dollar risk remains controlled.
- **Inverse-Volatility Sizing (Risk Parity)** — Sizing positions inversely to each asset's volatility (`signal / vol`) so low-volatility bonds and high-volatility natural gas contribute comparable risk.
- **Volatility Targeting** — Dynamically scaling overall portfolio weights using lagged portfolio volatility so total portfolio risk stays near a constant annual target (`20%` here), enabling fair apples-to-apples comparison across strategies.
- **Execution Latency (`latency_days: 2`)** — Delaying trade execution by 2 trading days after signal generation to verify that alpha is not an artifact of unrealistic instant close-price execution.
- **Turnover** — Total dollar volume traded (both buys and sells) over a period relative to capital ($\sum |w_t - w_{t-1}|$). Higher turnover means higher trading costs.
- **Basis Point (`bps`)** — One hundredth of one percent: `1 bps = 0.01% = 0.0001`. For example, `2.0 bps` = `0.02%` cost per unit traded.
- **Transaction Costs (`tcost`)** — Trading fees and slippage incurred when changing weights (`Turnover × bps`).
- **Gross vs. Net** — Strategy performance **before** subtracting transaction costs (*Gross*) vs. **after** subtracting costs (*Net*).

---

## 3. Return, Risk & Performance Metrics

- **Return (`ret`)** — Daily percentage price change: `(P_t / P_{t-1}) - 1`.
- **Volatility (`vol`, $\sigma$)** — Standard deviation of returns, measuring how violently an asset fluctuates day-to-day.
- **EWMA Volatility** — Exponentially Weighted Moving Average standard deviation, giving higher weight to recent days so risk estimates adapt quickly during market shocks.
- **`vol_scaled_ret`** — Daily return divided by lagged daily volatility (`ret / vol`), expressing each move in standard-deviation ($\sigma$) units to normalize all 21 markets onto the same scale.
- **Mean Drift (Unconditional Mean)** — An asset's long-run average return (e.g., equities drifting up over decades, gas drifting down due to contango). Subtracting it (*demeaning*) ensures the model learns calendar timing rather than passively buying equities or shorting gas all year.
- **Equity Curve** — Cumulative growth of `$1` invested in the strategy from start to finish: $\prod (1 + R_t)$.
- **Sharpe Ratio** — Risk-adjusted return: annualized mean return divided by annualized volatility ($\frac{\mu_{\text{ann}}}{\sigma_{\text{ann}}}$). Over 25+ years of multi-asset OOS testing, `0.5` is solid and `0.8–1.0+` is very strong.
- **Sortino Ratio** — Similar to Sharpe, but penalizes only **downside** volatility (negative-return days) rather than upside swings.
- **Maximum Drawdown (`MaxDD`)** — Worst peak-to-trough percentage drop in the equity curve over the entire test period (always negative, e.g., `-34.4%`).
- **Calmar Ratio** — Annualized return divided by `|MaxDD|`, measuring how quickly the strategy recovers from its worst drawdown.
- **Correlation** — A value from `-1` to `+1` measuring how two return streams move together (`+1` = identical timing, `0` = unrelated, `-1` = opposite). **Near-zero correlation between two profitable strategies is ideal**: combining them keeps average return intact while slashing portfolio volatility and drawdowns.
- **Skewness & Fat Tails** — Measures of asymmetry (whether large moves occur mostly to the upside or downside) and extreme-event frequency relative to a normal bell curve.

---

## 4. Quantitative Factors & Models

- **Factor** — A systematic, economically or statistically grounded return driver that earns a risk premium across many markets over time.
- **Seasonality** — Recurring calendar-driven return patterns caused by harvests, heating/cooling demand, institutional quarter/year-end rebalancing, and tax flows.
- **Ensemble** — Averaging predictions across multiple distinct models (here: day-of-month, day-of-quarter, day-of-half-year, day-of-year) to cancel out model-specific noise and improve risk-adjusted stability.
- **Alpha ($\alpha$)** — Excess return earned by a strategy that cannot be explained by passive exposure to market beta or established benchmark factors.
- **`t-stat` (*t-statistic*)** — Statistical significance test measuring whether an estimated alpha or mean return is distinguishable from random luck (`|t-stat| > 2.0` is the standard threshold for significance).
- **Benchmarks** — Well-known baseline quant strategies run on the exact same universe and cost engine for fair comparison:
  - **Time-Series Momentum (Trend)** — Going long assets with positive trailing 1–12 month returns and short assets with negative trailing returns.
  - **Carry** — Going long assets in backwardation (`c1 > c2`) and short assets in contango (`c1 < c2`).
  - **Systematic Skewness** — Going long assets with negative trailing return skewness (crash-risk premium) and short positively skewed "lottery-like" assets.
- **Buy & Hold** — Passively holding a long position without timing or shorting.

---

## 5. Backtesting & ML Hygiene

- **Backtest** — Historical simulation of a trading strategy incorporating realistic execution delays, volatility targeting, and transaction costs.
- **In-Sample vs. Out-of-Sample (OOS)** — Evaluating on data the model was trained on (*in-sample*, optimistically biased) vs. evaluating strictly on unseen future data (*out-of-sample*).
- **Expanding Walk-Forward** — Realistic time-series testing where on every day $t$, the model trains **only on historical data strictly prior to $t$** and updates incrementally as time moves forward.
- **Warmup / `is_eligible`** — Initial minimum history window (`10` years) required before trading an asset so the model never fits calendar patterns on just 1–2 noisy years.
- **Look-Ahead Bias** — Any accidental use of future information when making a past trading decision—the #1 source of fake backtest profits.
- **Embargo** — A mandatory gap (`m + 1` days) between the end of the training labels (`fwd_ret_m`) and evaluation day $t$ so multi-day forward targets never overlap with the test day.
- **Overfitting** — Fitting random historical noise instead of a persistent signal, leading to poor live/OOS performance.
- **Nadaraya–Watson Kernel Regression** — A non-parametric smoothing estimator that predicts expected return on calendar day $x^*$ as a weighted average of historical returns, giving higher weight to dates closer to $x^*$.
- **Bandwidth ($h$)** — Smoothing width of the Gaussian kernel (`0.50` radians here): too small overfits single calendar days; too large washes out seasonal peaks.
- **Circular Distance** — Measuring shortest wrap-around distance on a cycle (e.g., Dec 31 and Jan 1 are `1` day apart, not `364` days apart).
