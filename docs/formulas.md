# Mathematical Formulas & Methodology

Implementation reference for **"Global Seasonality Factor Investing"** ([arXiv:2611.15657](https://arxiv.org/abs/2611.15657)). Every equation in Sections 1–6 matches the exact code in `src/`; Section 7 documents intentional deviations from the paper.

---

## 1. Futures Roll Stitching & Risk Scaling (`src/data/cleaner.py`)

### 1.1. Rolled Return Series
Let $P_{t}^{(1)}$ and $P_{t}^{(2)}$ be the settlement prices of the front (`c1`) and second (`c2`) continuation contracts on trading day $t$. Contract switch dates are computed from each exchange's historical expiration calendar (including historical schedule changes: CBOT `FV` switched from 7 business days before month-end to month-end after March 2006; CME FX futures rolled quarterly in LSEG through March 2017 and monthly from April 2017 onward; `URO` starts on `1999-01-04`).

$$
r_t =
\begin{cases}
\dfrac{P_{t}^{(1)}}{P_{t-1}^{(2)}} - 1, & \text{if } t \text{ is a contract switch day of } c1 \text{ (roll / handoff)}, \\[8pt]
\dfrac{P_{t}^{(2)}}{P_{t-1}^{(2)}} - 1, & \text{if holding } c2 \text{ in the 1–5 day pre-roll window}, \\[8pt]
\dfrac{P_{t}^{(1)}}{P_{t-1}^{(1)}} - 1, & \text{otherwise (holding } c1 \text{)}.
\end{cases}
$$

### 1.2. Bad-Tick Filtering (Before Returns)
- Weekend artifacts dropped (`dayofweek < 5`).
- Non-positive prices: $P_t \le 0 \implies \text{NaN}$.
- Extreme / multi-day spikes against 31-day centered rolling median $\tilde{P}_t^{(31)}$:
  $$\left|\ln\!\left(\frac{P_t}{\tilde{P}_t^{(31)}}\right)\right| > 1.0 \implies P_t := \text{NaN}$$
- Single-leg 1-day V-spikes: $>6\sigma$ jump in and out on one contract while diverging from the other leg by $>6\sigma$ (using 61-day centered rolling MAD scale $\times 1.4826$) and reverting at least 60% next day $\implies$ set only the affected leg to $\text{NaN}$.

### 1.3. Volatility Estimate & Volatility-Scaled Return
40-day EWMA standard deviation lagged by 1 day (strictly causal):

$$
\sigma_t = \text{EWMA\_STD}_{40}(r)_{t-1}, \qquad \alpha = \frac{2}{40 + 1}
$$

Volatility-scaled daily return, clipped to $[-10, 10]$:

$$
\tilde{r}_t = \operatorname{clip}\!\left(\frac{r_t}{\sigma_t},\; -10,\; 10\right)
$$

### 1.4. Eligibility Filter
An asset enters the out-of-sample universe after 10 years from its first valid return date $t_0$:

$$
\text{is\_eligible}_t = \mathbf{1}\!\left(t \ge t_0 + 10\text{ years}\right)
$$

---

## 2. Calendar Features & Forward Targets (`src/data/features.py`)

### 2.1. Five Cyclic Calendar Coordinates
For each trading date $t$:

| Feature | Definition | Cycle Period $P$ |
| :--- | :--- | :---: |
| `day_of_week` | Weekday index $0 \dots 4$ (Mon–Fri) | $5$ |
| `day_of_month` | Day of month $1 \dots 31$ | $31$ |
| `day_of_quarter` | Days since quarter start $1 \dots 92$ | $92$ |
| `day_of_half_year` | Days since Jan 1 (H1) or Jul 1 (H2) $1 \dots 184$ | $184$ |
| `day_of_year` | Day of year $1 \dots 366$ | $366$ |

### 2.2. Multi-Horizon Forward Target
For horizons $m \in [1, 5, 21, 42, 63, 84, 105, 126]$, the forward target at date $t$ is the mean of available daily volatility-scaled returns over the next $m$ trading rows (requiring at least $\max(1, \lfloor 0.8 m \rfloor)$ non-missing observations):

$$
y_{t, m} = \frac{1}{|\mathcal{V}_{t,m}|} \sum_{k \in \mathcal{V}_{t,m}} \tilde{r}_{t+k}, \qquad \mathcal{V}_{t,m} \subseteq [1, \dots, m]
$$

Valid horizons for a feature with cycle period $P$ satisfy $m < P$.

---

## 3. Circular Nadaraya–Watson Kernel Regression (`src/models/nw_regressor.py`)

### 3.1. Circular Angular Distance
Given query calendar coordinate $x^*$ and historical coordinate $x_i$ on a cycle of period $P$:

$$
\Delta_{\text{days}}(x^*, x_i) = \min\!\left(|x^* - x_i| \bmod P,\; P - (|x^* - x_i| \bmod P)\right)
$$

$$
\Delta\theta_i = \frac{2\pi}{P} \cdot \Delta_{\text{days}}(x^*, x_i) \in [0, \pi]
$$

### 3.2. Gaussian Kernel Weights
With bandwidth $h = 0.50$ radians ($\approx 8\%$ of the cycle period):

$$
w_i(x^*) = \exp\!\left(-\frac{1}{2} \left(\frac{\Delta\theta_i}{h}\right)^2\right)
$$

### 3.3. Drift-Demeaned Nadaraya–Watson Estimator
Subtracting the training-window mean $\bar{y}_{\text{train}} = \frac{1}{|\mathcal{T}|}\sum_{i \in \mathcal{T}} y_{i, m}$ isolates calendar seasonality from unconditional drift:

$$
\hat{y}_m(x^*) = \frac{\sum_{i \in \mathcal{T}} w_i(x^*) \cdot (y_{i, m} - \bar{y}_{\text{train}})}{\sum_{i \in \mathcal{T}} w_i(x^*)} = \frac{\sum_{i \in \mathcal{T}} w_i(x^*) \, y_{i, m}}{\sum_{i \in \mathcal{T}} w_i(x^*)} - \bar{y}_{\text{train}}
$$

---

## 4. Walk-Forward Validation, Embargo & Ensemble (`src/backtest/walk_forward.py`)

### 4.1. Strict Embargo & Latency-Aligned Query
For each evaluation row $t$ (with `is_eligible == True`) and horizon $m$, training observations $i$ satisfy the strict embargo:

$$
\text{index}(i) \le \text{index}(t) - (m + 1)
$$

so every training label $y_{i, m}$ ends strictly before day $t$. Because execution is lagged by $L = 2$ trading days in `portfolio.py` (position computed at $t$ earns $r_{t+L}$), the model queries the known calendar coordinate $x_{t + L - 1, f}$ ($L - 1 = 1$ trading day ahead, which introduces zero price look-ahead) so the forecast aligns with the exact day it is traded.

### 4.2. Multi-Horizon Signal & Feature Ensemble
Averaging across all valid horizons $m < P_f$ yields the per-feature signal $s_{a, f}(t)$:

$$
s_{a, f}(t) = \frac{1}{|\mathcal{M}_f|} \sum_{m \in \mathcal{M}_f} \hat{y}_{a, f, m}\!\left(x_{t + L - 1, f}\right)
$$

The ensemble signal $S_a(t)$ is computed in `walk_forward.py` as an equal-weight average across all valid `(feature, horizon)` pairs for features flagged `in_ensemble: true` (all features except `day_of_week`), matching Section 3.6 of the paper. Equivalently, each per-feature signal is weighted by its horizon count $|\mathcal{M}_f|$ (`3 : 6 : 8 : 8` for month, quarter, half-year, year):

$$
S_a(t) = \frac{\sum_{f \in \mathcal{F}_{\text{ens}}} |\mathcal{M}_f| \, s_{a, f}(t)}{\sum_{f \in \mathcal{F}_{\text{ens}}} |\mathcal{M}_f|} = \frac{1}{\sum_{f \in \mathcal{F}_{\text{ens}}} |\mathcal{M}_f|} \sum_{f \in \mathcal{F}_{\text{ens}}} \sum_{m \in \mathcal{M}_f} \hat{y}_{a, f, m}\!\left(x_{t + L - 1, f}\right)
$$

---

## 5. Portfolio Construction & Transaction Costs (`src/backtest/portfolio.py`)

### 5.1. Risk-Adjusted Weights & Volatility Targeting
For any signal matrix $S_{a, t}$ (zeroed where not eligible and forward-filled across single-exchange holidays), raw inverse-volatility weights are:

$$
\tilde{w}_{a, t} = \frac{S_{a, t}}{\sigma_{a, t} \cdot \sqrt{252}}
$$

Let $R_t^{\text{unscaled}} = \sum_a \tilde{w}_{a, t - L} \cdot r_{a, t}$ restricted to $t \ge t_{\text{OOS}}$ (first date with any eligible asset). Portfolio annualized volatility is estimated causally via 60-day lagged EWMA:

$$
\hat{\sigma}_{p, t} = \text{EWMA\_STD}_{60}(R^{\text{unscaled}})_{t-1} \cdot \sqrt{252}
$$

Target-volatility weights ($\sigma_{\text{target}} = 0.20$) are scaled with a leverage cap of $20$:

$$
w_{a, t} = \tilde{w}_{a, t} \cdot \min\!\left(20,\; \frac{\sigma_{\text{target}}}{\hat{\sigma}_{p, t}}\right)
$$

### 5.2. Execution Latency, Gross Return, Turnover & Net Return
The entire weight vector is lagged by $L = 2$ trading days so held positions on day $t$ are:

$$
h_{a, t} = w_{a, t - L}
$$

One-way transaction costs $c_{a, t}$ (`tcost_frac`, computed daily in `src/data/cleaner.py`) follow **Table A1** of the paper, combining exchange tick slippage and per-contract USD brokerage commissions as a fraction of active contract notional (using daily `URO` and `BP` prices as $\text{FX}_{a, t}$ for EUR- and GBP-denominated contracts, and $1.0$ for USD contracts):

$$
c_{a, t} = \frac{\text{slippage\_ticks}_a \cdot \text{tick\_size}_a}{P_{a, t}} + \frac{\text{commission\_usd}_a}{P_{a, t} \cdot \text{point\_value}_a \cdot \text{FX}_{a, t}}
$$

Daily gross return, rebalancing transaction cost, and net return on day $t$ are:

$$
R_t^{\text{gross}} = \sum_{a} h_{a, t} \cdot r_{a, t}
$$

$$
\text{TC}_t = \sum_{a} \left|h_{a, t} - h_{a, t-1}\right| \cdot c_{a, t}
$$

$$
R_t^{\text{net}} = R_t^{\text{gross}} - \text{TC}_t
$$

---

## 6. Benchmarks & Evaluation Metrics (`src/models/benchmarks.py`, `src/evaluation/analytics.py`)

### 6.1. Implemented Benchmark Signals (Backtested on the Same Engine)
- **Time-Series Momentum (`sig_momentum`):** average trailing risk-adjusted $t$-statistic across windows $w \in [21, 63, 126, 252]$, clipped to $[-2, 2]$:
  $$S_{a, t}^{\text{mom}} = \operatorname{clip}\!\left(\frac{1}{4}\sum_{w \in [21,63,126,252]} \left(\frac{1}{w}\sum_{k=0}^{w-1} \tilde{r}_{a, t-k}\right)\sqrt{w},\; -2,\; 2\right)$$
- **Carry (`sig_carry`):** front-to-second spread divided by annualized asset volatility, clipped to $[-3, 3]$, and smoothed with a 5-day EWMA:
  $$S_{a, t}^{\text{carry}} = \text{EWMA}_5\!\left(\operatorname{clip}\!\left(\frac{(P_{a,t}^{(1)} - P_{a,t}^{(2)}) / P_{a,t}^{(1)}}{\sigma_{a,t}\sqrt{252}},\; -3,\; 3\right)\right)$$
- **Systematic Skewness (`sig_skewness`):** negative 252-day rolling skewness of daily returns (`min_periods = 126`), clipped to $[-3, 3]$:
  $$S_{a, t}^{\text{skew}} = -\operatorname{clip}\!\left(\operatorname{skew}_{252}(r_{a, t}),\; -3,\; 3\right)$$

### 6.2. Performance & Factor Spanning Metrics
- **Annualized Return:** $\mu_{\text{ann}} = \bar{R} \cdot 252$
- **Annualized Volatility:** $\sigma_{\text{ann}} = \operatorname{std}(R) \cdot \sqrt{252}$
- **Sharpe Ratio:** $\text{SR} = \mu_{\text{ann}} / \sigma_{\text{ann}}$
- **Sortino Ratio:** $\mu_{\text{ann}} / \left(\sqrt{\operatorname{mean}(\min(R_t, 0)^2)} \cdot \sqrt{252}\right)$
- **Maximum Drawdown & Calmar:** $\text{MDD} = \min_t (E_t / \max_{s \le t} E_s - 1)$, $\text{Calmar} = \mu_{\text{ann}} / |\text{MDD}|$
- **Factor Spanning Regression:** OLS of `seasonality` net returns on `[1, momentum, carry, skewness]` yielding annualized $\alpha_{\text{ann}} = 252 \hat{\alpha}$, its $t$-statistic, $R^2$, and factor betas.

---

## 7. Deviations from the Original Paper (`arXiv:2611.15657`)

1. **Universe & Data Source:** 21 liquid global futures sourced from LSEG (`1990–2026`, stitched from `c1`/`c2` settlements) vs. 50 global futures from Commodity Systems Inc. (`1950–2026`).
2. **Forward Target Normalization & Latency:** Forward targets use `1/m` mean daily volatility-scaled returns starting at $t+1$ (requiring $\ge 80\%$ valid days), with execution latency $L=2$ applied at the portfolio weight level and calendar queries aligned to $x_{t+L-1}$ (vs. paper Eq. 1 scaling by `1/\sqrt{m}` and shifting inside the target).
3. **Circular Distance Kernel:** Uses shortest circular angular distance in radians so cycle boundaries wrap smoothly (e.g., Dec 31 adjacent to Jan 1), rather than a plain linear difference.
4. **Horizons & Smoothing:** Valid horizons use $m < P$ comparing trading-day horizons to calendar-day periods (so `day_of_month` includes $m=21$ in addition to 1 and 5). Like Section 3.6 of the paper, the ensemble weights all valid `(feature, horizon)` pairs equally (`3 : 6 : 8 : 8`), but omits the paper's additional $m$-day moving-average smoothing on forecasts before sizing.
5. **Benchmarks & Transaction Costs:** `Carry` uses the `c1`/`c2` spread (rather than the full 1–12 month term structure) and `Momentum` averages four lookback windows (rather than a single 252-day window). Transaction costs implement Table A1 tick slippage and per-contract USD commissions dynamically from daily prices (`NQc2`, which is absent from Table A1, uses CME E-mini NQ specs with ES commission `$5.50` and `2.0` slippage ticks). Daily rebalancing turnover `|h_t - h_{t-1}| * c_{a,t}` is charged without a separate contract-roll spread fee.
