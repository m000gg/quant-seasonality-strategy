import numpy as np
import pandas as pd


from src.config import PROJECT_ROOT, get_valid_feature_horizons, load_config



def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    dt = out['date'].dt
    out["day_of_week"] = dt.dayofweek.clip(upper=4) # num of the day of the week
    out["day_of_month"] = dt.day  # num of the day of the month
    quarter_start = dt.to_period("Q").dt.start_time
    out["day_of_quarter"] = (out["date"] - quarter_start).dt.days + 1 # num of the day of the quarter
    half_start_month = np.where(dt.month <= 6, 1, 7)
    half_start = pd.to_datetime({"year": dt.year, "month": half_start_month, "day": 1})
    out["day_of_half_year"] = (out["date"] - half_start).dt.days + 1 # num of the day of the half year
    out["day_of_year"] = dt.dayofyear # num of the day of the year

    return out

def add_forward_returns(df: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    out = df.sort_values(["base_ric", "date"], ascending=[True, True]).copy()

    for m in horizons:
        min_obs = max(1, int(0.8 * m))
        out[f"fwd_ret_{m}"] = out.groupby("base_ric")["vol_scaled_ret"].transform(
            lambda s, w=m, mo=min_obs: s.rolling(window=w, min_periods=mo).mean().shift(-w)
        )

    return out

def build_features(df: pd.DataFrame,cfg: dict,output_filename: str | None = "features.parquet",) -> pd.DataFrame:
    out = add_calendar_features(df)
    out = add_forward_returns(out, cfg["model"]["horizons"])

    if output_filename is not None:
        output_dir = PROJECT_ROOT / "data" / "processed"
        output_dir.mkdir(parents=True, exist_ok=True)
        out.to_parquet(output_dir / output_filename, index=False)

    return out



if __name__ == "__main__":
    cfg = load_config()
    rolled = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "futures_rolled.parquet")
    feats = build_features(rolled, cfg)

    print("Shape:", feats.shape)
    print("Valid horizons per feature:", get_valid_feature_horizons(cfg))

    feat_cols = list(cfg["model"]["features"].keys())
    fwd_cols = [f"fwd_ret_{m}" for m in cfg["model"]["horizons"]]

    print("\nCalendar ranges:")
    print(feats[feat_cols].agg(["min", "max"]))

    print("\nMissing forward returns (tail + gaps):")
    print(feats[fwd_cols].isna().sum())