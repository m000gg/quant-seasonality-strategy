import numpy as np


def circular_angular_distance(x_query: np.ndarray, x_train: np.ndarray, period: float) -> np.ndarray:
    """Compute shortest circular distance in radians [0, pi] between query (Q,) and train (N,) points."""
    diff = np.abs(x_query[:, None] - x_train[None, :]) % period
    circ_days = np.minimum(diff, period - diff)
    return (2.0 * np.pi / period) * circ_days

def predict_nw(
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_query: np.ndarray | float,
        period: float,
        bandwidth: float = 0.50,
        demean: bool = True,
) -> np.ndarray:
    """Predict expected values using circular Gaussian Nadaraya-Watson kernel regression."""
    x_tr = np.asarray(x_train, dtype=np.float64)
    y_tr = np.asarray(y_train, dtype=np.float64)
    x_q = np.atleast_1d(np.asarray(x_query, dtype=np.float64))

    valid = np.isfinite(x_tr) & np.isfinite(y_tr)
    x_tr, y_tr = x_tr[valid], y_tr[valid]
    if len(y_tr) == 0:
        return np.full(len(x_q), np.nan)

    if demean:
        y_tr = y_tr - np.mean(y_tr)

    theta = circular_angular_distance(x_q, x_tr, period=period)
    weights = np.exp(-0.5 * (theta / bandwidth) ** 2)

    denom = weights.sum(axis=1)
    numer = weights @ y_tr
    return np.where(denom > 1e-12, numer / denom, 0.0)

def predict_multi_horizon(
        x_all: np.ndarray,
        y_by_horizon: dict[int, np.ndarray],
        t_idx: int,
        period: float,
        bandwidth: float = 0.50,
        min_train_obs: int = 252,
) -> float:
    """Average Nadaraya-Watson predictions across valid horizons at index `t_idx` with strict embargo."""
    x_query = x_all[t_idx]
    if not np.isfinite(x_query):
        return np.nan

    preds = []
    for m, y_arr in y_by_horizon.items():
        cutoff = t_idx - m
        if cutoff <= 0:
            continue

        x_tr = x_all[:cutoff]
        y_tr = y_arr[:cutoff]
        if np.sum(np.isfinite(y_tr)) < min_train_obs:
            continue

        pred = predict_nw(x_tr, y_tr, x_query, period=period, bandwidth=bandwidth, demean=True)[0]
        if np.isfinite(pred):
            preds.append(pred)

    return float(np.mean(preds)) if preds else np.nan




if __name__ == "__main__":
    import pandas as pd
    from src.config import PROJECT_ROOT, get_valid_feature_horizons, load_config

    cfg = load_config()
    feats = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "features.parquet")
    ng = feats[feats["base_ric"] == "NG"].sort_values("date").reset_index(drop=True)

    feat_name = "day_of_year"
    period = cfg["model"]["features"][feat_name]["period_days"]
    horizons = get_valid_feature_horizons(cfg)[feat_name]

    x_all = ng[feat_name].to_numpy()
    y_by_h = {m: ng[f"fwd_ret_{m}"].to_numpy() for m in horizons}

    for dt_str in ["2024-09-03", "2024-12-10"]:
        idx = int(ng.index[ng["date"] >= dt_str][0])
        sig = predict_multi_horizon(x_all, y_by_h, idx, period=period, bandwidth=cfg["model"]["bandwidth"])
        print(f"NG {ng.loc[idx, 'date'].strftime('%Y-%m-%d')} ({feat_name}={int(x_all[idx])}): signal = {sig:+.4f}")