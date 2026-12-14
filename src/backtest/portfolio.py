import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config


def prepare_market_matrices(signals_df: pd.DataFrame) -> dict[str, pd.DataFrame | pd.Series]:
    """Pivot long signals table into aligned (date x asset) matrices for backtesting."""
    df = signals_df.sort_values(["date", "base_ric"]).copy()
    assets = sorted(df["base_ric"].unique())

    # Real returns: for a given exchange's holidays (NaN), we set the value to 0.0 (no trading -> P&L = 0)
    ret_mat = df.pivot(index="date", columns="base_ric", values="ret")[assets].fillna(0.0)
    # Volatility and 10-year lookback window: forward-fill (.ffill) across holidays, to prevent the portfolio from closing and reopening positions for every US/European holiday
    vol_mat = df.pivot(index="date", columns="base_ric", values="vol")[assets].ffill()

    elig_mat = (df.pivot(index="date", columns="base_ric", values="is_eligible")[assets].astype("boolean").ffill().fillna(False))

    # Commission in bps (1 bps = 0.0001)
    # Dynamic daily one-way transaction cost fraction (slippage ticks + USD commission from Table A1)
    tcost_mat = (
        df.pivot(index="date", columns="base_ric", values="tcost_frac")[assets]
        .ffill()
        .bfill()
        .fillna(0.0)
    )

    return {"assets": assets, "ret": ret_mat, "vol": vol_mat, "eligible": elig_mat, "tcost": tcost_mat}

def backtest_signal(signals_df: pd.DataFrame,markets: dict[str, pd.DataFrame | pd.Series],signal_col: str,cfg: dict,) -> dict[str, pd.DataFrame | pd.Series]:
    """Convert one signal column into volatility-targeted Gross and Net portfolio returns."""
    assets = markets["assets"]
    ret_mat = markets["ret"]
    vol_mat = markets["vol"]
    elig_mat = markets["eligible"]
    tcost_mat = markets["tcost"]

    latency = int(cfg["model"]["latency_days"])
    target_vol = float(cfg["model"]["target_portfolio_vol"])

    # Signal Matrix
    sig_mat = signals_df.pivot(index="date", columns="base_ric", values=signal_col)[assets].ffill()
    sig_mat = sig_mat.where(elig_mat, 0.0).fillna(0.0)

    # Risk-adjusted base weights (signal / asset’s annualized volatility)
    w_raw = sig_mat / (vol_mat * np.sqrt(252))
    w_raw = w_raw.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # Preliminary yield, excluding overall scale, is intended solely for assessing portfolio risk.
    oos_start = elig_mat.any(axis=1).idxmax()
    gross_unscaled = (w_raw.shift(latency).fillna(0.0) * ret_mat).sum(axis=1)
    gross_active = gross_unscaled.where(gross_unscaled.index >= oos_start)
    p_vol_ann = gross_active.ewm(span=60, min_periods=20).std().shift(1) * np.sqrt(252)

    scale = (target_vol / p_vol_ann.replace(0.0, np.nan)).clip(upper=20.0).fillna(0.0)

    # We scale the entire portfolio to a target annual risk of 20% (by placing an upper limit on leverage).
    weights = w_raw.mul(scale, axis=0)

    # Actual positions for day t (accounting for a delay of latency_days = 2)
    w_held = weights.shift(latency).fillna(0.0)

    gross = (w_held * ret_mat).sum(axis=1)
    turnover = w_held.diff().abs().fillna(0.0)
    tcost = (turnover * tcost_mat).sum(axis=1)
    net = gross - tcost

    daily = pd.DataFrame({
        "gross": gross,
        "net": net,
        "tcost": tcost,
        "turnover": turnover.sum(axis=1),
    }).loc[oos_start:]

    return {"daily": daily, "weights": w_held.loc[oos_start:]}

def run_all_portfolios(
        signals_df: pd.DataFrame,
        cfg: dict,
        output_filename: str | None = "portfolio_returns.parquet",
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run backtests for all individual calendar features and the ensemble."""
    markets = prepare_market_matrices(signals_df)
    sig_cols = [c for c in signals_df.columns if c.startswith("sig_")]

    daily_frames = []
    weights_by_strategy = {}

    for col in sig_cols:
        strategy = col.removeprefix("sig_")
        res = backtest_signal(signals_df, markets, col, cfg)

        daily = res["daily"].copy()
        daily["strategy"] = strategy
        daily_frames.append(daily.reset_index())
        weights_by_strategy[strategy] = res["weights"]

    all_daily = pd.concat(daily_frames, ignore_index=True)

    if output_filename is not None:
        out_dir = PROJECT_ROOT / "data" / "processed"
        out_dir.mkdir(parents=True, exist_ok=True)
        all_daily.to_parquet(out_dir / output_filename, index=False)

    return all_daily, weights_by_strategy

if __name__ == "__main__":
    cfg = load_config()
    signals = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "signals.parquet")
    all_daily, _ = run_all_portfolios(signals, cfg)

    rows = []
    for strat, g in all_daily.groupby("strategy", sort=False):
        g = g.sort_values("date")
        gross, net = g["gross"], g["net"]

        sr_gross = gross.mean() / gross.std() * np.sqrt(252)
        sr_net = net.mean() / net.std() * np.sqrt(252)
        ann_ret_net = net.mean() * 252
        ann_vol = net.std() * np.sqrt(252)
        equity = (1.0 + net).cumprod()
        max_dd = (equity / equity.cummax() - 1.0).min()
        ann_to = g["turnover"].mean() * 252

        rows.append({
            "strategy": strat,
            "gross_sharpe": round(sr_gross, 2),
            "net_sharpe": round(sr_net, 2),
            "ann_ret_net": f"{ann_ret_net:.1%}",
            "ann_vol": f"{ann_vol:.1%}",
            "max_dd_net": f"{max_dd:.1%}",
            "ann_turnover": f"{ann_to:.1f}x",
        })

    print(pd.DataFrame(rows).to_string(index=False))