import lseg.data as ld
from src.config import load_config, get_instruments_df
import pandas as pd
from pathlib import Path
from src.config import PROJECT_ROOT

output_dir = PROJECT_ROOT / "data" / "raw"

def fetch_raw_history(rics: list[str], fields: list[str], start: str, end: str) -> pd.DataFrame:
    try:
        ld.open_session()
        return ld.get_history(
            universe=rics,
            fields=fields,
            start=start,
            end=end)
    finally:
        ld.close_session()


def normalize_and_save(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.stack(level=0, future_stack=True).reset_index()

    df = df.rename(columns={"Date": "date", "level_1": "ric", "SETTLE": "settle", "ACVOL_UNS": "volume"})

    df["date"] = pd.to_datetime(df["date"])
    df["settle"] = pd.to_numeric(df["settle"], errors="coerce").astype("float64")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce").astype("float64")

    df = df.dropna(subset=["settle"])

    df = df.sort_values(by=["ric", "date"], ascending=[True, True], ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_parquet(output_dir / "futures_daily_2.parquet", index=False)
    return df



if __name__ == "__main__":
    cfg = load_config()
    instruments_df = get_instruments_df(cfg)
    rics = instruments_df["ric"].tolist()

    raw_df = fetch_raw_history(
        rics=rics,
        fields=cfg["data"]["fields"],
        start=cfg["data"]["start_date"],
        end=cfg["data"]["end_date"])
    df = normalize_and_save(raw_df)
    print(df.shape)
    print(df.dtypes)
    print(df.head())
