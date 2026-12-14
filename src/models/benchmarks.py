import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, load_config
from src.backtest.portfolio import backtest_signal, prepare_market_matrices

def build_benchmark_signals(rolled_df: pd.DataFrame) -> pd.DataFrame:
    """Build classic Momentum, Carry, and Skewness signals on rolled futures."""
    df = rolled_df.sort_values(["base_ric", "date"], ascending=[True, True]).reset_index(drop=True)

    # 1. Momentum
    mom_cols = []
    for w in (21, 63, 126, 252):
        col = f"_mom_{w}"
        df[col] = df.groupby("base_ric")["vol_scaled_ret"].transform(
            lambda s, win=w: s.rolling(win, min_periods=int(0.8 * win)).mean() * np.sqrt(win)
        )
        mom_cols.append(col)
    df["sig_momentum"] = df[mom_cols].mean(axis=1).clip(-2.0, 2.0)
    df = df.drop(columns=mom_cols)

    # 2. Carry
    raw_carry = (df["settle_c1"] - df["settle_c2"]) / df["settle_c1"]
    carry_z = (raw_carry / (df["vol"] * np.sqrt(252))).clip(-3.0, 3.0)
    df["sig_carry"] = carry_z.groupby(df["base_ric"]).transform(
        lambda s: s.ewm(span=5, min_periods=1).mean()
    )

    # 3. Skewness
    df["sig_skewness"] = -df.groupby("base_ric")["ret"].transform(
        lambda s: s.rolling(252, min_periods=126).skew()
    ).clip(-3.0, 3.0)

    return df

def run_benchmarks(
        rolled_df: pd.DataFrame,
        cfg: dict,
        output_filename: str | None = "benchmark_returns.parquet",
) -> pd.DataFrame:
    """Compute Momentum, Carry, Skewness signals and backtest them on the same engine."""
    bm_df = build_benchmark_signals(rolled_df)
    markets = prepare_market_matrices(bm_df)

    daily_frames = []
    for col in ("sig_momentum", "sig_carry", "sig_skewness"):
        res = backtest_signal(bm_df, markets, col, cfg)
        daily = res["daily"].copy()
        daily["strategy"] = col.removeprefix("sig_")
        daily_frames.append(daily.reset_index())

    all_bm = pd.concat(daily_frames, ignore_index=True)

    if output_filename is not None:
        out_dir = PROJECT_ROOT / "data" / "processed"
        out_dir.mkdir(parents=True, exist_ok=True)
        all_bm.to_parquet(out_dir / output_filename, index=False)

    return all_bm



if __name__ == "__main__":
    cfg = load_config()
    rolled = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "futures_rolled.parquet")
    bm_daily = run_benchmarks(rolled, cfg)

    rows = []
    for strat, g in bm_daily.groupby("strategy", sort=False):
        g = g.sort_values("date")
        gross, net = g["gross"], g["net"]

        equity = (1.0 + net).cumprod()
        rows.append({
            "strategy": strat,
            "gross_sharpe": round(gross.mean() / gross.std() * np.sqrt(252), 2),
            "net_sharpe": round(net.mean() / net.std() * np.sqrt(252), 2),
            "ann_ret_net": f"{net.mean() * 252:.1%}",
            "ann_vol": f"{net.std() * np.sqrt(252):.1%}",
            "max_dd_net": f"{(equity / equity.cummax() - 1.0).min():.1%}",
            "ann_turnover": f"{g['turnover'].mean() * 252:.1f}x",
        })

    print(pd.DataFrame(rows).to_string(index=False))