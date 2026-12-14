<div align="center">

<h1>📈 Global Seasonality Factor Investing</h1>
<p><em>Out-of-sample replication and walk-forward backtest of circular Nadaraya–Watson seasonality across 21 global futures markets</em></p>

  <p>
    <a href="https://arxiv.org/abs/2611.15657"><img src="https://img.shields.io/badge/Paper-arXiv%3A2611.15657-b31b1b.svg" alt="arXiv Paper"></a>
    <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.12+-3776AB.svg?logo=python&logoColor=white" alt="Python 3.12+"></a>
    <a href="https://github.com/m000gg/quant-seasonality-strategy/issues"><img src="https://img.shields.io/github/issues/m000gg/quant-seasonality-strategy.svg" alt="Issues"></a>
    <a href="https://github.com/m000gg/quant-seasonality-strategy/network/members"><img src="https://img.shields.io/github/forks/m000gg/quant-seasonality-strategy.svg" alt="Forks"></a>
    <a href="https://github.com/m000gg/quant-seasonality-strategy/blob/main/LICENSE"><img src="https://img.shields.io/github/license/m000gg/quant-seasonality-strategy.svg" alt="License"></a>
  </p>

</div>

---

## Contents
* *[About this project](#about-this-project)*
* *[Research Basis](#research-basis)*
* *[Key Results & Visuals](#key-results--visuals)*
* *[Methodology & Pipeline](#methodology--pipeline)*
* *[Asset Universe](#asset-universe)*
* *[Limitations & Empirical Caveats](#limitations--empirical-caveats)*
* *[Project Structure](#project-structure)*
* *[Technology Stack](#technology-stack)*
* *[Research Principles](#research-principles)*
* *[Getting Started](#-getting-started)*
* *[Configuration](#configuration)*
* *[Documentation](#-documentation)*
* *[Author](#-author)*
* *[Questions?](#questions)*
* *[License](#license)*

---

## About this project
This repository is a clean, reproducible quantitative research implementation of a **global futures seasonality factor strategy**. It uses non-parametric **circular Gaussian Nadaraya–Watson kernel regression** across five calendar cycles (*day-of-week*, *day-of-month*, *day-of-quarter*, *day-of-half-year*, and *day-of-year*) to forecast multi-horizon risk-adjusted returns on **21 liquid global futures** spanning 6 asset classes (`1990–2026`, evaluated out-of-sample over `2000–2026`).

Every backtest enforces strict expanding-window walk-forward validation with horizon-matched embargoes, 2-day execution latency, 20% volatility targeting, and realistic dynamic transaction costs (tick slippage + USD per-contract commissions). Seasonality is then benchmarked against classic **Time-Series Momentum**, **Carry**, and **Systematic Skewness** factors built on the exact same engine.

---

## Research Basis
This project is an independent replication and empirical test of:

> **Andrew Butler, Adam Butler, Maciej Zawadzki (2026).** *Global Seasonality Factor Investing.* ReSolve Asset Management.
> [arXiv:2611.15657 [q-fin.MF]](https://arxiv.org/abs/2611.15657)

Core findings replicated on LSEG daily futures data (`2000–2026` OOS):
* **Fast calendar cycles fail net of costs:** *day-of-week* (`1943x/yr` turnover) and *day-of-month* (`609x/yr`) generate positive gross alpha (`+0.23` and `+0.77` Sharpe), but realistic tick slippage and commissions erase their edge (`-2.46` and `+0.03` net Sharpe).
* **Slower cycles & horizon-weighted ensemble survive:** weighting valid `(feature, horizon)` pairs equally (`3 : 6 : 8 : 8`, excluding *day-of-week*, per Section 3.6 of the paper) brings turnover down to `161x/yr` (in line with Momentum) and delivers **`0.58` net Sharpe** (`0.62` in the paper's 50-market universe).
* **Orthogonal diversification:** daily net returns have near-zero correlation (`0.01–0.08`) to Momentum, Carry, and Skewness, producing **`+11.00%/yr` annualized alpha** (`t-stat = 2.78`, `R² = 0.008`) and lifting an equal-weight classic factor portfolio from **`0.65` to `0.79` net Sharpe** (+22%) at a `25%` seasonality allocation.

---

## Key Results & Visuals

All metrics below are **out-of-sample (`2000–2026`, 10-year warm-up)**, volatility-targeted to `20%` annualized risk, lagged by `2` trading days, and **net of Table A1 tick slippage and USD brokerage commissions**.

### 1. Seasonality Strategies vs. Classic Benchmarks (2000–2026 OOS)

| Strategy | Gross Sharpe | Net Sharpe | Sortino | Calmar | Ann. Return (Net) | Ann. Vol | Max Drawdown | Positive Years | Ann. Turnover |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `day_of_week` | `0.23` | `-2.46` | `-3.09` | `-0.51` | `-50.8%` | `20.7%` | `-100.0%` | `3.7%` | `1943.4x` |
| `day_of_month` | `0.77` | `0.03` | `0.04` | `0.01` | `0.5%` | `21.0%` | `-60.8%` | `48.1%` | `609.3x` |
| `day_of_quarter` | `0.30` | `0.03` | `0.04` | `0.01` | `0.6%` | `21.1%` | `-76.9%` | `40.7%` | `199.9x` |
| `day_of_half_year` | `0.44` | `0.31` | `0.45` | `0.14` | `6.4%` | `20.6%` | `-46.2%` | `63.0%` | `95.9x` |
| `day_of_year` | `0.59` | `0.51` | `0.76` | `0.23` | `10.7%` | `20.8%` | `-46.7%` | `66.7%` | `65.9x` |
| **`ensemble` (`3:6:8:8`)** | **`0.78`** | **`0.58`** | **`0.84`** | **`0.27`** | **`11.9%`** | **`20.7%`** | **`-44.9%`** | **`74.1%`** | **`161.4x`** |
| `momentum` | `0.65` | `0.42` | `0.60` | `0.15` | `9.0%` | `21.2%` | `-59.6%` | `66.7%` | `169.5x` |
| `carry` | `0.51` | `0.40` | `0.57` | `0.12` | `8.4%` | `20.8%` | `-68.4%` | `59.3%` | `83.3x` |
| `skewness` | `0.53` | `0.44` | `0.60` | `0.18` | `9.3%` | `21.3%` | `-52.5%` | `70.4%` | `66.6x` |

![Seasonality Net Equity Curves and Gross vs Net Sharpe](reports/figures/01_seasonality_strategies.png)

---

### 2. Portfolio Diversification Impact (20% Target Vol, Net)

| Portfolio Blend | Net Sharpe | Sortino | Calmar | Ann. Return | Ann. Vol | Max Drawdown | Positive Years |
|:---|---:|---:|---:|---:|---:|---:|---:|
| `classic_only (Mom + Carry + Skew)` | `0.65` | `0.91` | `0.38` | `13.4%` | `20.5%` | `-35.7%` | `66.7%` |
| `seasonality_only` | `0.58` | `0.84` | `0.27` | `11.9%` | `20.7%` | `-44.9%` | `74.1%` |
| **`classic + 25% seasonality`** | **`0.79`** | **`1.11`** | **`0.50`** | **`16.2%`** | **`20.5%`** | **`-32.5%`** | **`77.8%`** |
| `classic + 50% seasonality` | `0.76` | `1.09` | `0.48` | `15.6%` | `20.6%` | `-32.7%` | `70.4%` |

![Portfolio Impact: Classic Factors vs Adding Seasonality](reports/figures/02_portfolio_impact.png)

---

### 3. Factor Spanning & Orthogonality

Regressing daily net `seasonality` ensemble returns on `Momentum`, `Carry`, and `Skewness`:
* **Annualized Alpha:** **`+11.00%`** (`t-stat = 2.78`, statistically significant at the 1% level)
* **R²:** **`0.0076`** (classic factors explain less than 1% of variance)
* **Factor Betas:** Momentum `0.078`, Carry `-0.003`, Skewness `0.028`

![Daily Net Return Factor Correlations](reports/figures/03_factor_correlations.png)

---

## Methodology & Pipeline

The end-to-end research pipeline runs in 6 stages via `main.py`:

1. **Data Cleaning & Expiry-Calendar Stitching (`src/data/cleaner.py`)**
   * Drops weekend junk rows and non-positive prices (e.g., April 2020 negative WTI settlement), filters multi-day data spikes against a 31-day rolling median, and removes single-leg `6σ` MAD V-spikes using cross-leg (`c1` vs `c2`) verification.
   * Stitches `c1` and `c2` returns using exact historical exchange expiry schedules (including CBOT 5Y Note schedule change in 2006 and CME FX quarterly-to-monthly transition in 2017) so contract roll gaps never leak into returns.
   * Computes causal 40-day lagged EWMA volatility, clipped volatility-scaled returns, 10-year eligibility flags, and daily dynamic transaction costs (`tcost_frac`) from Table A1 tick slippage + USD commissions (converting EUR/GBP contracts via daily `URO`/`BP` rates).
2. **Calendar Features & Multi-Horizon Targets (`src/data/features.py`)**
   * Builds 5 cyclic coordinates (`day_of_week`, `day_of_month`, `day_of_quarter`, `day_of_half_year`, `day_of_year`) and 8 forward volatility-scaled return targets (`m ∈ [1, 5, 21, 42, 63, 84, 105, 126]`).
3. **Expanding Walk-Forward Kernel Regression (`src/models/nw_regressor.py`, `src/backtest/walk_forward.py`)**
   * Uses circular angular distance in radians with Gaussian kernel bandwidth `h = 0.50` and training-window drift demeaning.
   * Enforces a strict horizon embargo (`i ≤ t - m - 1`) and latency-aligned calendar querying (`x_{t + L - 1}`), accelerated via exact cumulative cycle histograms (~17s end-to-end).
   * Combines valid `(feature, horizon)` forecasts equally (`3 : 6 : 8 : 8` weights across month, quarter, half-year, year).
4. **Portfolio Engine (`src/backtest/portfolio.py`)**
   * Inverse-volatility asset sizing, causal 60-day EWMA portfolio volatility targeting (`20%` target, `20x` leverage cap), `2`-day execution latency, and daily Table A1 turnover costs.
5. **Factor Benchmarks (`src/models/benchmarks.py`)**
   * Evaluates **Momentum** (21/63/126/252d risk-adjusted t-stat), **Carry** (vol-scaled `c1/c2` spread, 5d EWMA), and **Skewness** (negative 252d return skewness) on the exact same portfolio engine.
6. **Analytics & Report Generation (`src/evaluation/analytics.py`)**
   * Computes Sharpe, Sortino, Calmar, drawdowns, factor correlations, OLS spanning regression, volatility-targeted portfolio blends, and saves all summary figures to `reports/figures/`.

---

## Asset Universe

21 global futures across 6 sectors sourced via LSEG (`c1` front-month and `c2` second-month continuous contracts, `1990-01-01` to `2026-06-30`), paired with Table A1 transaction cost assumptions:

| Sector | Markets (Base RICs) | Count |
|:---|:---|---:|
| **Agriculture** | Corn (`C`), Soybeans (`S`), Wheat (`W`) | 3 |
| **Bond** | US 5Y Note (`FV`), US 10Y Note (`TY`), US 30Y Bond (`US`), Euro-Bund (`FGBL`) | 4 |
| **Currency** | EUR/USD (`URO`), JPY/USD (`JY`), GBP/USD (`BP`), AUD/USD (`AD`) | 4 |
| **Energy** | WTI Crude Oil (`CL`), Natural Gas (`NG`), Heating Oil (`HO`) | 3 |
| **Equity** | S&P 500 (`ES`), Nasdaq 100 (`NQ`*), DAX (`FDX`), FTSE 100 (`FFI`) | 4 |
| **Metal** | Gold (`GC`), Silver (`SI`), Copper (`HG`) | 3 |

*\*`NQ` is not listed in Table A1 of the paper and uses standard CME E-mini NQ specifications (`tick = 0.25`, `$20/pt`) with `2.0` slippage ticks and the ES commission (`$5.50`).*

---

## Limitations & Empirical Caveats

Transparent research requires highlighting where results are sensitive or weaker than headline metrics:
* **Universe breadth & metals liquidity:** This replication covers `21` LSEG futures (`1990–2026`) versus `50` CSI markets (`1950–2026`) in the paper. LSEG `c1`/`c2` metal chains (`GC`, `SI`, `HG`) include thinly traded non-active delivery months.
* **Sector concentration:** Roughly half of net ensemble P&L is driven by the four correlated bond futures; agriculture and metals are slightly negative net of Table A1 transaction costs.
* **Regime dependence & drawdown length:** The ensemble's longest underwater period spans ~4.6 years (`Dec 2014 – May 2019`), and the portfolio Sharpe lift from adding 25% seasonality is strongest in the recent `2018–2026` period (with borderline statistical significance over the full 26-year sample).
* **Explicit contract-roll fees:** Rebalancing turnover (`|h_t - h_{t-1}|`) is charged daily at full Table A1 costs, while explicit quarterly/monthly contract-roll spreads are not separately deducted (charging full two-leg roll spreads reduces ensemble net Sharpe from `0.58` to roughly `0.50`).
* **Paper deviations:** Documented line-by-line in [docs/formulas.md](docs/formulas.md#7-deviations-from-the-original-paper-arxiv261115657).

---

## Project Structure

```text
quant-seasonality-strategy/
├─ config/
│  └─ universe.yaml                         ← universe, model hyperparameters & Table A1 cost specs
├─ data/                                    ← ignored in git (raw LSEG & processed parquet files)
│  ├─ raw/                                  ← futures_daily.parquet (c1), futures_daily_2.parquet (c2)
│  └─ processed/                            ← rolled futures, features, signals & backtest returns
├─ docs/
│  ├─ formulas.md                           ← full mathematical specification & deviations from paper
│  └─ glossary.md                           ← plain-English quant & futures terminology guide
├─ notebooks/
│  └─ 01_eda_and_checks.ipynb               ← data quality checks, roll audit & seasonality heatmaps
├─ reports/
│  └─ figures/                              ← publication-ready PNG charts generated by main.py
│     ├─ 01_seasonality_strategies.png
│     ├─ 02_portfolio_impact.png
│     └─ 03_factor_correlations.png
├─ src/
│  ├─ config.py                             ← YAML config loader & valid-horizon mapper
│  ├─ data/
│  │  ├─ lseg_loader.py                     ← LSEG Workspace / Refinitiv historical data downloader
│  │  ├─ cleaner.py                         ← bad-tick filters, expiry-calendar roller & Table A1 costs
│  │  └─ features.py                        ← circular calendar coordinates & multi-horizon targets
│  ├─ models/
│  │  ├─ nw_regressor.py                    ← circular angular distance & Nadaraya–Watson estimator
│  │  └─ benchmarks.py                      ← Time-Series Momentum, Carry & Systematic Skewness
│  ├─ backtest/
│  │  ├─ walk_forward.py                    ← strict-embargo expanding walk-forward & 3:6:8:8 ensemble
│  │  └─ portfolio.py                       ← vol targeting, 2-day latency & dynamic transaction costs
│  └─ evaluation/
│     └─ analytics.py                       ← metrics, factor spanning OLS, portfolio blends & plots
├─ main.py                                  ← 6-step end-to-end pipeline runner (~17s)
├─ pyproject.toml                           ← project metadata and Python dependencies
├─ LICENSE                                  ← MIT License
└─ README.md                                ← project overview and empirical results
```

---

## Technology Stack

| Category | Technologies |
|:---|:---|
| Core Language | Python 3.12+ |
| Data & Numerical Computing | NumPy, Pandas, PyArrow (Parquet) |
| Market Data Provider | LSEG Data Library (`lseg-data` / Refinitiv Workspace) |
| Visualization | Matplotlib, Seaborn |
| Configuration | PyYAML (`config/universe.yaml`) |
| Interactive Analysis | Jupyter Notebook |

---

## Research Principles

| Principle | Implementation |
|:---|:---|
| Zero Look-Ahead | Strict horizon embargo (`i ≤ t - m - 1`), 1-day lagged asset volatility, causal 60-day portfolio vol targeting, and 2-day execution latency (verified via post-2015 price-scramble test). |
| Clean Continuous Series | Exchange-calendar contract stitching eliminates artificial expiry jumps that would otherwise be learned as fake seasonality. |
| Realistic Friction | Dynamic daily slippage (ticks) + USD brokerage commissions calibrated directly to Table A1 of `arXiv:2611.15657`. |
| Reproducibility | Single YAML configuration (`config/universe.yaml`) and one-command deterministic pipeline (`python main.py`). |

---

## ⚡ Getting Started

### 1) Clone the repo
```bash
git clone https://github.com/m000gg/quant-seasonality-strategy.git
cd quant-seasonality-strategy
```

### 2) Requirements
* Python `3.12+`
* An active **LSEG Workspace / Refinitiv** desktop session (only required if downloading raw futures data from scratch)

### 3) Installation
Create a virtual environment (or Conda environment) and install dependencies:
```bash
python -m venv .venv
source .venv/bin/activate
pip install numpy pandas pyarrow pyyaml matplotlib seaborn lseg-data
```

### 4) Data Acquisition (LSEG Workspace)
With LSEG Workspace running locally, download `c1` and `c2` daily settlement histories into `data/raw/`:
```bash
python -m src.data.lseg_loader
```

### 5) Run the Full Pipeline
Execute all 6 stages (cleaning, rolling, features, walk-forward NW regression, portfolio & benchmark backtests, analytics tables, and figures):
```bash
python main.py
```

---

## Configuration

All universe tickers, model hyperparameters (`bandwidth`, `latency_days`, `vol_ema_span`, `target_portfolio_vol`, `horizons`, `in_ensemble`), and Table A1 contract cost specifications (`tick_size`, `slippage_ticks`, `commission_usd`, `point_value`, `currency`) are centralized in [config/universe.yaml](config/universe.yaml).

---

## 📚 Documentation

* 📐 **[Mathematical Formulas & Methodology](docs/formulas.md)** — exact equations matching every module in `src/` plus a line-by-line list of deviations from `arXiv:2611.15657`.
* 📖 **[Quantitative Finance Glossary](docs/glossary.md)** — plain-English guide to every futures, statistics, and backtesting concept used in this repository.
* 📓 **[EDA & Data Quality Notebook](notebooks/01_eda_and_checks.ipynb)** — visual checks on roll continuity, outliers, and calendar return patterns.

---

## 👤 Author

* **Vladyslav Livandovskyi (`m000gg`)** — [GitHub](https://github.com/m000gg)

---

## Questions?

Open an [Issue](https://github.com/m000gg/quant-seasonality-strategy/issues) in this repository with a short description or question. For general inquiries or networking, see contact links on my GitHub [profile](https://github.com/m000gg "m000gg profile").

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

> *Disclaimer: This repository is strictly for educational and quantitative research purposes and does not constitute investment advice.*
