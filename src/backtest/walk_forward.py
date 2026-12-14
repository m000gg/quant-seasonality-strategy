import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, get_valid_feature_horizons, load_config
from src.models.nw_regressor import circular_angular_distance



def _walk_forward_asset_feature(
    x_all: np.ndarray,
    y_by_horizon: dict[int, np.ndarray],
    eligible: np.ndarray,
    period: float,
    bandwidth: float = 0.5,
    min_train_obs: int = 252,
    latency_days: int = 2,
) -> np.ndarray:
    """Compute expanding walk-forward NW signals for one asset and one calendar feature."""
    n = len(x_all) # market days of futures contract
    size = int(period) + 1
    grid = np.arange(size, dtype=np.float64)
    kernel = np.exp(-0.5 * (circular_angular_distance(grid, grid, period=period) / bandwidth)**2) # table of weights size x size

    sum_preds = np.zeros(n, dtype=np.float64) #  sum of all possible predictions
    cnt_preds = np.zeros(n, dtype=np.float64) # count of horizons
    query_shift = max(0, int(latency_days) - 1)

    for m, y_arr in y_by_horizon.items():
        hist_count = np.zeros(size, dtype=np.float64) # How many times in the past did day k occur?
        hist_sum_y = np.zeros(size, dtype=np.float64) # sum of all past returns y on this particular day k
        total_count = 0.0 # total count of observations
        total_sum_y = 0.0 # total sum of observations

        for t in range(n): # expanding window
            add_idx = t - m - 1 # index of the last day who left embargo, add to memory
            if add_idx >= 0:
                xi = x_all[add_idx]
                yi = y_arr[add_idx]
                if np.isfinite(xi) and np.isfinite(yi):
                    idx = int(xi)
                    hist_count[idx] += 1.0
                    hist_sum_y[idx] += yi
                    total_count += 1.0
                    total_sum_y += yi

            # Calendar coordinate (latency - 1) trading days ahead is known in advance; aligns forecast with execution day
            q_idx = t + query_shift
            if eligible[t] and total_count >= min_train_obs and q_idx < n and np.isfinite(x_all[q_idx]):
                xq = int(x_all[q_idx])
                k_row = kernel[xq]
                denom = k_row @ hist_count # scalar product
                pred = (k_row @ hist_sum_y) / denom - (total_sum_y / total_count) if denom > 1e-12 else 0.0
                sum_preds[t] += pred
                cnt_preds[t] += 1.0

    out = np.full(n, np.nan, dtype=np.float64)
    np.divide(sum_preds, cnt_preds, out=out, where=cnt_preds > 0) # sum_preds / cnt_preds
    return out # return signals


def run_walk_forward(feats: pd.DataFrame, cfg: dict, output_filename: str | None = "signals.parquet") -> pd.DataFrame:
    """Run expanding walk-forward Nadaraya-Watson predictions across all assets and
            calendar features."""

    df = feats.sort_values(["base_ric","date"],ascending=[True,True]).reset_index(drop=True)
    valid_horizons = get_valid_feature_horizons(cfg)
    bandwidth = float(cfg["model"]["bandwidth"])
    latency_days = int(cfg["model"]["latency_days"])
    features_cfg = cfg["model"]["features"]

    for feat_name in features_cfg: # prepare table for every period:  sig_day_of_week, sig_day_of_month, sig_day_of_quarter, sig_day_of_half_year, sig_day_of_year
        df[f"sig_{feat_name}"] = np.nan

    for _, idx in df.groupby("base_ric",sort=False).groups.items(): # for every future contract x 5 periods

        pos = np.asarray(idx)
        elig = df.loc[pos, "is_eligible"].to_numpy(dtype=bool) # check 10-years warmup

        for feat_name, meta in features_cfg.items(): # take 1 future contract & 1 period
            horizons = valid_horizons[feat_name]
            x_all = df.loc[pos, feat_name].to_numpy(dtype=np.float64)
            y_by_h = {m: df.loc[pos, f"fwd_ret_{m}"].to_numpy(dtype=np.float64) for m
                      in horizons}

            df.loc[pos, f"sig_{feat_name}"] = _walk_forward_asset_feature(
                x_all=x_all,
                y_by_horizon=y_by_h,
                eligible=elig,
                period=float(meta["period_days"]),
                bandwidth=bandwidth,
                latency_days=latency_days,
            )
            # one ready-made column of trading signals

    # Paper Section 3.6: equal-weight across all (feature, horizon) pairs -> weights proportional to horizon count (3:6:8:8)
    ens_feats = [name for name, meta in features_cfg.items() if meta.get("in_ensemble", False)]
    ens_weights = np.array([len(valid_horizons[name]) for name in ens_feats], dtype=np.float64)
    ens_cols = [f"sig_{name}" for name in ens_feats]
    ens_vals = df[ens_cols].to_numpy(dtype=np.float64)
    valid_mask = np.isfinite(ens_vals)
    w_sum = valid_mask @ ens_weights
    ens_num = np.nan_to_num(ens_vals) @ ens_weights
    df["sig_ensemble"] = np.divide(ens_num, w_sum, out=np.full(len(df), np.nan), where=w_sum > 0)

    keep_cols = [
        "date", "base_ric", "name", "sector", "tcost_frac",
        "ret", "vol", "vol_scaled_ret", "is_eligible",
        *[f"sig_{name}" for name in features_cfg],
        "sig_ensemble",
    ]
    out = df[keep_cols].copy()

    if output_filename is not None:
        out_dir = PROJECT_ROOT / "data" / "processed"
        out_dir.mkdir(parents=True, exist_ok=True)
        out.to_parquet(out_dir / output_filename, index=False)

    return out


if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    cfg = load_config()
    feats = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
    signals = run_walk_forward(feats, cfg)
    elapsed = time.perf_counter() - t0

    print(f"Done in {elapsed:.2f}s | Shape: {signals.shape}")
    sig_cols = [c for c in signals.columns if c.startswith("sig_")]
    print("\nEligible signal coverage & summary:")
    print(signals.loc[signals["is_eligible"], sig_cols].describe().T[["count", "mean",
    "std", "min", "max"]])

