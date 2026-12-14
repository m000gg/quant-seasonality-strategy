from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import PROJECT_ROOT, load_config


def compute_metrics(net: pd.Series, gross: pd.Series | None = None, turnover: pd.Series | None = None) -> dict[str, float]:
    """Compute annualized performance, risk and drawdown metrics from a daily net return series."""
    r = net.dropna()
    ann_ret = float(r.mean() *252)
    ann_vol = float(r.std() * np.sqrt(252))
    net_sharpe = ann_ret / ann_vol if ann_vol > 0 else np.nan


    # Sortino
    downside_dev = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)) * np.sqrt(252))
    sortino = ann_ret / downside_dev if downside_dev > 0 else np.nan

    equity = (1.0 + r).cumprod()
    max_dd = float((equity / equity.cummax() - 1.0).min())
    calmar =  ann_ret / abs(max_dd) if max_dd < 0 else np.nan

    # Stability by years
    yearly_ret = (1.0 + r).groupby(r.index.year).prod() - 1.0
    pos_years = float((yearly_ret > 0).mean())

    out = {
        "net_sharpe": net_sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "ann_ret": ann_ret,
        "ann_vol": ann_vol,
        "max_dd": max_dd,
        "pos_years": pos_years,
    }
    if gross is not None:
        g = gross.dropna()
        out["gross_sharpe"] = float(g.mean() / g.std() * np.sqrt(252))
    if turnover is not None:
        out["ann_turnover"] = float(turnover.dropna().mean() * 252)
    return out

def summarize_strategies(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Build a summary metrics table from a long (date, strategy, gross, net, turnover) DataFrame."""
    rows = []
    for strat, g in returns_df.groupby("strategy", sort=False):
        g = g.sort_values("date").set_index("date")
        m = compute_metrics(g["net"], gross=g["gross"], turnover=g["turnover"])
        m["strategy"] = strat
        rows.append(m)

    cols = [
        "strategy", "gross_sharpe", "net_sharpe", "sortino", "calmar",
        "ann_ret", "ann_vol", "max_dd", "pos_years", "ann_turnover",
    ]
    return pd.DataFrame(rows)[cols]

def factor_spanning_regression(
        net_matrix: pd.DataFrame,
        target_col: str = "seasonality",
        factor_cols: tuple[str, ...] = ("momentum", "carry", "skewness"),
) -> dict[str, float]:
    """Regress target strategy returns on benchmark factors to test for orthogonal
    alpha."""
    df = net_matrix[[target_col, *factor_cols]].dropna()
    y = df[target_col].to_numpy(dtype=np.float64)
    X = np.column_stack([np.ones(len(df)),
                         df[list(factor_cols)].to_numpy(dtype=np.float64)])

    beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    dof = len(df) - X.shape[1]
    s2 = float((resid @ resid) / dof)
    se = np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))
    t_stats = beta / se

    tss = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(resid @ resid) / tss if tss > 0 else np.nan

    res = {
        "alpha_ann": float(beta[0] * 252),
        "alpha_tstat": float(t_stats[0]),
        "r2": r2,
    }
    for i, col in enumerate(factor_cols, start=1):
        res[f"beta_{col}"] = float(beta[i])
    return res

def _vol_target_series(r: pd.Series, target_vol: float) -> pd.Series:
    """Scale a return series dynamically to `target_vol` using lagged 60d EWMA volatility."""
    # Ignore leading warmup zeros before the underlying strategies start trading
    active = r.where(r.ne(0.0).cummax())
    ann_vol = active.ewm(span=60, min_periods=20).std().shift(1) * np.sqrt(252)
    scale = (target_vol / ann_vol.replace(0.0, np.nan)).clip(upper=10.0).fillna(0.0)
    return r * scale

def evaluate_all(
        port_df: pd.DataFrame,
        bm_df: pd.DataFrame,
        cfg: dict,
) -> dict[str, pd.DataFrame | dict[str, float]]:
    """Run full comparative evaluation: single factors, correlations, alpha test,
    and portfolio blends."""
    target_vol = float(cfg["model"]["target_portfolio_vol"])

    all_summary = summarize_strategies(pd.concat([port_df, bm_df],
                                                 ignore_index=True))

    seas = port_df[port_df["strategy"] ==
                   "ensemble"].set_index("date")["net"].rename("seasonality")
    bms = bm_df.pivot(index="date", columns="strategy", values="net")[["momentum",
                                                                       "carry", "skewness"]]
    net_mat = bms.join(seas).dropna()

    corr = net_mat.corr()
    alpha_test = factor_spanning_regression(net_mat)

    # Сравниваем портфели при одинаковом целевом риске 20%
    classic_raw = net_mat[["momentum", "carry", "skewness"]].mean(axis=1)
    blend_25_raw = 0.75 * classic_raw + 0.25 * net_mat["seasonality"]
    blend_50_raw = 0.50 * classic_raw + 0.50 * net_mat["seasonality"]

    blends = {
        "classic_only (Mom+Carry+Skew)": _vol_target_series(classic_raw,
                                                            target_vol),
        "seasonality_only": net_mat["seasonality"],
        "classic + 25% seasonality": _vol_target_series(blend_25_raw, target_vol),
        "classic + 50% seasonality": _vol_target_series(blend_50_raw, target_vol),
    }

    blend_rows = []
    for name, s in blends.items():
        m = compute_metrics(s)
        m["portfolio"] = name
        blend_rows.append(m)
    blend_table = pd.DataFrame(blend_rows)[
        ["portfolio", "net_sharpe", "sortino", "calmar", "ann_ret", "ann_vol",
         "max_dd", "pos_years"]
    ]

    return {
        "summary": all_summary,
        "corr": corr,
        "alpha": alpha_test,
        "blends": blend_table,
        "net_matrix": net_mat,
        "blend_series": blends,
    }

def print_report(res: dict[str, pd.DataFrame | dict[str, float]]) -> None:
    """Print formatted summary tables, factor correlations, alpha regression, and blend impact."""
    print("=== 1. ALL STRATEGIES & BENCHMARKS (2000-2026 OOS, NET) ===")
    fmt_sum = res["summary"].copy()
    for c in ("ann_ret", "ann_vol", "max_dd", "pos_years"):
        fmt_sum[c] = fmt_sum[c].map(lambda x: f"{x:.1%}")
    for c in ("gross_sharpe", "net_sharpe", "sortino", "calmar"):
        fmt_sum[c] = fmt_sum[c].round(2)
    fmt_sum["ann_turnover"] = fmt_sum["ann_turnover"].map(lambda x: f"{x:.1f}x")
    print(fmt_sum.to_string(index=False))

    print("\n=== 2. FACTOR CORRELATIONS ===")
    print(res["corr"].round(3))

    print("\n=== 3. FACTOR SPANNING REGRESSION (Seasonality ~ Mom + Carry + Skew) ===")
    a = res["alpha"]
    print(
        f"Alpha (ann): {a['alpha_ann']:+.2%} | t-stat: {a['alpha_tstat']:.2f} | R^2: {a['r2']:.4f} | "
        f"Betas: Mom={a['beta_momentum']:.3f}, Carry={a['beta_carry']:.3f}, Skew={a['beta_skewness']:.3f}"
    )

    print("\n=== 4. PORTFOLIO IMPACT (Vol-Targeted ~20%) ===")
    fmt_bl = res["blends"].copy()
    for c in ("ann_ret", "ann_vol", "max_dd", "pos_years"):
        fmt_bl[c] = fmt_bl[c].map(lambda x: f"{x:.1%}")
    for c in ("net_sharpe", "sortino", "calmar"):
        fmt_bl[c] = fmt_bl[c].round(2)
    print(fmt_bl.to_string(index=False))


def plot_report_figures(
    port_df: pd.DataFrame,
    res: dict[str, pd.DataFrame | dict[str, float]],
    output_dir: str | Path | None = None,
) -> list[Path]:
    """Generate and save publication-ready summary figures for reports and README."""
    out_dir = Path(output_dir) if output_dir is not None else PROJECT_ROOT / "reports" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Seasonality cycles: Net equity curves (log) + Gross vs Net Sharpe bar chart
    seas_order = [
        "day_of_week", "day_of_month", "day_of_quarter",
        "day_of_half_year", "day_of_year", "ensemble",
    ]
    seas_summary = res["summary"].set_index("strategy").loc[seas_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.45, 1.0]})
    for strat in seas_order:
        g = port_df[port_df["strategy"] == strat].sort_values("date")
        eq = (1.0 + g["net"]).cumprod()
        lw = 2.4 if strat == "ensemble" else 1.25
        alpha = 1.0 if strat == "ensemble" else 0.85
        ls = "--" if strat == "day_of_week" else "-"
        ax1.plot(g["date"], eq, label=strat, linewidth=lw, alpha=alpha, linestyle=ls)

    ax1.axhline(1.0, color="gray", linestyle=":", linewidth=0.9)
    ax1.set_yscale("log")
    ax1.set_title("Seasonality Net Equity Curves (2000–2026 OOS, Log Scale)", fontsize=12)
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Growth of $1")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=9, loc="lower left")

    y_pos = np.arange(len(seas_order))
    bar_h = 0.36
    ax2.barh(y_pos + bar_h / 2, seas_summary["gross_sharpe"], height=bar_h, label="Gross Sharpe", color="#4c72b0")
    ax2.barh(y_pos - bar_h / 2, seas_summary["net_sharpe"], height=bar_h, label="Net Sharpe", color="#dd8452")
    ax2.axvline(0.0, color="black", linewidth=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(seas_order)
    ax2.set_title("Gross vs. Net Sharpe (Cost Impact by Cycle Speed)", fontsize=12)
    ax2.set_xlabel("Annualized Sharpe Ratio")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=9, loc="lower right")

    plt.tight_layout()
    p1 = out_dir / "01_seasonality_strategies.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1)

    # 2. Classic vs Classic + Seasonality: Equity curves & Underwater drawdowns
    blends = res["blend_series"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.5), sharex=True, gridspec_kw={"height_ratios": [1.5, 1.0]})

    styles = {
        "classic_only (Mom+Carry+Skew)": {"color": "#4c72b0", "lw": 1.6, "ls": "--"},
        "seasonality_only": {"color": "#55a868", "lw": 1.5, "ls": ":"},
        "classic + 25% seasonality": {"color": "#dd8452", "lw": 1.9, "ls": "-"},
        "classic + 50% seasonality": {"color": "#c44e52", "lw": 2.3, "ls": "-"},
    }
    for name, s in blends.items():
        eq = (1.0 + s).cumprod()
        sr = s.mean() / s.std() * np.sqrt(252)
        st = styles[name]
        ax1.plot(eq.index, eq, label=f"{name} (SR={sr:.2f})", color=st["color"], linewidth=st["lw"], linestyle=st["ls"])

    ax1.set_yscale("log")
    ax1.set_title("Portfolio Impact: Classic Factors vs. Adding Seasonality (20% Target Vol, Net)", fontsize=13)
    ax1.set_ylabel("Growth of $1 (Log)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=9, loc="upper left")

    for name in ("classic_only (Mom+Carry+Skew)", "classic + 50% seasonality"):
        s = blends[name]
        eq = (1.0 + s).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        st = styles[name]
        ax2.plot(dd.index, dd, label=name, color=st["color"], linewidth=st["lw"], linestyle=st["ls"])
        ax2.fill_between(dd.index, dd, 0.0, color=st["color"], alpha=0.12)

    ax2.set_title("Underwater Drawdowns (%)", fontsize=11)
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Drawdown (%)")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=9, loc="lower left")

    plt.tight_layout()
    p2 = out_dir / "02_portfolio_impact.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    saved.append(p2)

    # 3. Factor Correlation Heatmap + Alpha Spanning Annotation
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        res["corr"],
        ax=ax,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
    )
    a = res["alpha"]
    ax.set_title(
        f"Daily Net Return Correlations\n"
        f"(Seasonality Alpha = {a['alpha_ann']:+.1%}/yr, t-stat = {a['alpha_tstat']:.2f}, R² = {a['r2']:.3f})",
        fontsize=11,
    )
    plt.tight_layout()
    p3 = out_dir / "03_factor_correlations.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved.append(p3)

    return saved


if __name__ == "__main__":
    cfg = load_config()
    proc = PROJECT_ROOT / "data" / "processed"
    port_df = pd.read_parquet(proc / "portfolio_returns.parquet")
    bm_df = pd.read_parquet(proc / "benchmark_returns.parquet")

    res = evaluate_all(port_df, bm_df, cfg)
    print_report(res)
    figs = plot_report_figures(port_df, res)
    print("\nSaved figures:")
    for p in figs:
        print(" -", p)