import calendar
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, get_instruments_df, load_config

def audit_raw_data(df: pd.DataFrame):
    summary = df.groupby("ric").agg(
        start=("date", "min"),
        end=("date", "max"),
        rows=("date", "count"))

    summary["years"] = ((summary["end"] - summary["start"]).dt.days / 365.25).round(2)
    summary["eligible_from"] = summary["start"] + pd.DateOffset(years=10)

    print(summary.to_string())

    print("\nNon-positive settle:")
    print(df[df["settle"] <= 0])

    tmp = df.copy()
    tmp["prev_settle"] = tmp.groupby("ric")["settle"].shift(1)
    tmp["ret"] = tmp.groupby("ric")["settle"].pct_change(fill_method=None)
    top_idx = tmp["ret"].abs().nlargest(10).index
    print("\nTop 10 daily moves:")
    print(tmp.loc[top_idx, ["date", "ric", "prev_settle", "settle", "ret"]])

# Clean non-positive prices and isolated/multi-day bad ticks before return calculation
def clean_futures_data(df: pd.DataFrame, cfg: dict, output_filename: str | None = None,) -> pd.DataFrame:
    clean = df.sort_values(["ric", "date"], ascending=[True, True]).copy()
    clean = clean[clean["date"].dt.dayofweek < 5].copy()
    clean.loc[clean["settle"] <= 0, "settle"] = np.nan

    med31 = clean.groupby("ric")["settle"].transform(
        lambda s: s.rolling(31, center=True, min_periods=5).median()
    )
    bad_price = np.log(clean["settle"] / med31).abs() > 1.0
    clean.loc[bad_price, "settle"] = np.nan

    clean["ret"] = clean.groupby("ric")["settle"].pct_change(fill_method=None)

    span = cfg["data"]["vol_ema_span"]
    clean["vol"] = clean.groupby("ric")["ret"].transform(
        lambda s: s.ewm(span=span, min_periods=20).std().shift(1)
    )
    clean.loc[clean["vol"] <= 1e-8, "vol"] = np.nan

    clean["vol_scaled_ret"] = (clean["ret"] / clean["vol"]).clip(-10.0, 10.0)

    min_years = cfg["data"]["min_history_years"]
    valid_dates = clean["date"].where(clean["settle"].notna())
    first_valid_date = valid_dates.groupby(clean["ric"]).transform("min")
    clean["is_eligible"] = clean["date"] >= (
            first_valid_date + pd.DateOffset(years=min_years)
    )

    if output_filename is not None:
        output_dir = PROJECT_ROOT / "data" / "processed"
        output_dir.mkdir(parents=True, exist_ok=True)
        clean.to_parquet(output_dir / output_filename, index=False)

    return clean

_ROLL_RULES = {
    "ES": "eq_idx_q",
    "NQ": "eq_idx_q",
    "FDX": "eq_idx_q",
    "FFI": "eq_idx_q",
    "AD": "fx_m",
    "BP": "fx_m",
    "JY": "fx_m",
    "URO": "fx_m",
    "FGBL": "fgbl_q",
    "TY": "tbond_q",
    "US": "tbond_q",
    "FV": "fv_q",
    "HO": "ho_m",
    "NG": "ng_m",
    "CL": "cl_m",
    "C": "cw_m",
    "W": "cw_m",
    "S": "s_m",
    "GC": "metal_m",
    "SI": "metal_m",
    "HG": "metal_m",
}


def _third_weekday(year: int, month: int, weekday: int) -> pd.Timestamp:
    """Return the 3rd occurrence of `weekday` in the given year/month."""
    cal = calendar.monthcalendar(year, month)
    days = [week[weekday] for week in cal if week[weekday] != 0]
    return pd.Timestamp(year, month, days[2])


def _get_switch_dates(dates_idx: pd.Series, rule: str) -> set[pd.Timestamp]:
    """Compute first trading days where LSEG c1 switches to the next contract."""
    dates = pd.DatetimeIndex(dates_idx).sort_values().unique()
    ym = pd.DataFrame({"date": dates, "y": dates.year, "m": dates.month})
    switches: list[pd.Timestamp] = []

    def first_after(dt: pd.Timestamp) -> pd.Timestamp | None:
        pos = dates.searchsorted(dt, side="right")
        return dates[pos] if pos < len(dates) else None

    for (y, mo), g in ym.groupby(["y", "m"]):
        mdates = g["date"].sort_values().to_numpy()
        if rule == "eq_idx_q" and mo in (3, 6, 9, 12):
            s = first_after(_third_weekday(y, mo, calendar.FRIDAY))
            if s is not None:
                switches.append(s)
        elif rule == "fx_m":
            # CME FX rolled quarterly in LSEG through Mar 2017; monthly serials start Apr 2017
            if (y, mo) >= (2017, 4) or mo in (3, 6, 9, 12):
                before = dates[dates < _third_weekday(y, mo, calendar.WEDNESDAY)]
                if len(before) >= 2:
                    switches.append(before[-1])
        elif rule == "fgbl_q" and mo in (3, 6, 9, 12):
            before = dates[dates < pd.Timestamp(y, mo, 10)]
            if len(before) >= 1:
                switches.append(before[-1])
        elif rule == "tbond_q" and mo in (3, 6, 9, 12) and len(mdates) >= 7:
            switches.append(pd.Timestamp(mdates[-7]))
        elif rule == "fv_q" and mo in (3, 6, 9, 12):
            # CBOT 5Y Note used the 7-biz-day-before-month-end rule through Mar 2006, then month-end
            if (y, mo) <= (2006, 3):
                if len(mdates) >= 7:
                    switches.append(pd.Timestamp(mdates[-7]))
            else:
                s = first_after(pd.Timestamp(mdates[-1]))
                if s is not None:
                    switches.append(s)
        elif rule == "ho_m":
            s = first_after(pd.Timestamp(mdates[-1]))
            if s is not None:
                switches.append(s)
        elif rule == "ng_m" and len(mdates) >= 3:
            switches.append(pd.Timestamp(mdates[-2]))
        elif rule == "cl_m":
            b25 = dates[dates <= pd.Timestamp(y, mo, 25)]
            if len(b25) >= 3:
                switches.append(b25[-3])
        elif rule == "cw_m" and mo in (3, 5, 7, 9, 12):
            s = first_after(pd.Timestamp(y, mo, 14))
            if s is not None:
                switches.append(s)
        elif rule == "s_m" and mo in (1, 3, 5, 7, 8, 9, 11):
            s = first_after(pd.Timestamp(y, mo, 14))
            if s is not None:
                switches.append(s)
        elif rule == "metal_m" and len(mdates) >= 3:
            switches.append(pd.Timestamp(mdates[-2]))

    return set(pd.DatetimeIndex(switches).unique())


def _roll_single_asset(g: pd.DataFrame, switch_dates: set[pd.Timestamp]) -> pd.DataFrame:
    """Stitch c1 and c2 returns using exact contract switch dates and a short pre-roll window."""
    dates = g["date"].to_numpy()
    p1 = g["settle_c1"].to_numpy()
    p2 = g["settle_c2"].to_numpy()
    v1 = g["volume_c1"].to_numpy()
    v2 = g["volume_c2"].to_numpy()
    n = len(g)

    is_sw = np.array([pd.Timestamp(d) in switch_dates for d in dates], dtype=bool)
    days_to_sw = np.full(n, 999)
    next_sw = 999
    for t in range(n - 1, -1, -1):
        if is_sw[t]:
            next_sw = 0
        elif next_sw < 999:
            next_sw += 1
        days_to_sw[t] = next_sw

    ret = np.full(n, np.nan)
    leg_used = np.empty(n, dtype=object)

    leg = "c1"
    leg_used[0] = leg

    for t in range(1, n):
        if is_sw[t]:
            # c1 switched contracts today: bridge p1[t] / p2[t-1] - 1 regardless of active leg
            if np.isfinite(p1[t]) and np.isfinite(p2[t - 1]) and p2[t - 1] > 0:
                ret[t] = p1[t] / p2[t - 1] - 1.0
            leg_used[t] = "c2->c1" if leg == "c2" else "roll"
            leg = "c1"
        elif leg == "c1":
            if np.isfinite(p1[t]) and np.isfinite(p1[t - 1]) and p1[t - 1] > 0:
                ret[t] = p1[t] / p1[t - 1] - 1.0
            leg_used[t] = "c1"

            # Pre-roll to c2 only inside 5 trading days before expiry (avoids spurious flips)
            if 1 <= days_to_sw[t] <= 5 and np.isfinite(p2[t]):
                if days_to_sw[t] <= 3 or (
                    np.isfinite(v1[t]) and np.isfinite(v2[t]) and v2[t] > v1[t]
                ):
                    leg = "c2"
        else:
            if np.isfinite(p2[t]) and np.isfinite(p2[t - 1]) and p2[t - 1] > 0:
                ret[t] = p2[t] / p2[t - 1] - 1.0
            leg_used[t] = "c2"

    out = g.copy()
    out["ret"] = ret
    out["leg"] = leg_used
    return out


def build_rolled_futures(df_c1, df_c2, cfg: dict, output_filename: str | None = "futures_rolled.parquet"):
    c1 = df_c1[["date", "ric", "settle", "volume"]].copy()
    c2 = df_c2[["date", "ric", "settle", "volume"]].copy()

    c1["base_ric"] = c1["ric"].str.replace(r"c1$", "", regex=True)
    c2["base_ric"] = c2["ric"].str.replace(r"c2$", "", regex=True)

    merged = pd.merge(
        c1.drop(columns=["ric"]),
        c2.drop(columns=["ric"]),
        on=["date", "base_ric"],
        how="outer",
        suffixes=("_c1", "_c2"),
    ).sort_values(["base_ric", "date"], ignore_index=True)

    # Euro FX futures launched on 1999-01-04; earlier rows have zero volume and stale prices
    merged = merged[~((merged["base_ric"] == "URO") & (merged["date"] < "1999-01-04"))].reset_index(drop=True)

    # Catch subtle single-leg bad ticks (e.g. USc1 2011-09-26, NGc1 2004-03-18) by cross-checking c1 vs c2
    for col, other in [("settle_c1", "settle_c2"), ("settle_c2", "settle_c1")]:
        p = merged[col]
        prev_p = p.groupby(merged["base_ric"]).shift(1)
        next_p = p.groupby(merged["base_ric"]).shift(-1)
        ji = np.log(p / prev_p)
        jo = np.log(next_p / p)
        s2 = np.log(next_p / prev_p)
        scale = (
            ji.groupby(merged["base_ric"])
            .transform(lambda s: s.abs().rolling(61, center=True, min_periods=20).median() * 1.4826)
            .clip(lower=1e-4)
        )
        sp = np.log(merged[col] / merged[other])
        sp_in = sp - sp.groupby(merged["base_ric"]).shift(1)
        sp_out = sp.groupby(merged["base_ric"]).shift(-1) - sp
        bad_leg_tick = (
            (ji.abs() / scale > 6.0)
            & (jo.abs() / scale > 6.0)
            & ((ji * jo) < 0)
            & (s2.abs() < 0.4 * ji.abs())
            & (sp_in.abs() / scale > 6.0)
            & (sp_out.abs() / scale > 6.0)
            & ((sp_in * sp_out) < 0)
        )
        merged.loc[bad_leg_tick, col] = np.nan

    rolled = pd.concat(
        [
            _roll_single_asset(g, _get_switch_dates(g["date"], _ROLL_RULES[base]))
            for base, g in merged.groupby("base_ric", sort=False)
        ],
        ignore_index=True,
    )

    span = cfg["data"]["vol_ema_span"]
    rolled["vol"] = rolled.groupby("base_ric")["ret"].transform(lambda s: s.ewm(span=span, min_periods=20).std().shift(1))
    rolled.loc[rolled["vol"] <= 1e-8, "vol"] = np.nan
    rolled["vol_scaled_ret"] = (rolled["ret"] / rolled["vol"]).clip(-10.0, 10.0)

    min_years = cfg["data"]["min_history_years"]
    valid_dates = rolled["date"].where(rolled["ret"].notna())
    first_valid = valid_dates.groupby(rolled["base_ric"]).transform("min")
    rolled["is_eligible"] = rolled["date"] >= (first_valid + pd.DateOffset(years=min_years))

    inst = get_instruments_df(cfg).copy()
    inst["base_ric"] = inst["ric"].str.replace(r"c[12]$", "", regex=True)
    rolled = rolled.merge(
        inst[
            ["base_ric", "name", "sector", "tick_size", "slippage_ticks", "commission_usd", "point_value", "currency"]],
        on="base_ric",
        how="left",
    )

    # Dynamic one-way transaction cost fraction from Table A1 (slippage in ticks + commission in USD)
    active_price = np.where(rolled["leg"] == 2, rolled["settle_c2"], rolled["settle_c1"])
    active_price = pd.Series(active_price, index=rolled.index).fillna(rolled["settle_c1"])

    all_dates = pd.Index(sorted(rolled["date"].unique()))
    eur_usd = (
        rolled.loc[rolled["base_ric"] == "URO", ["date", "settle_c1"]]
        .drop_duplicates("date").set_index("date")["settle_c1"]
        .reindex(all_dates).ffill().bfill()
    )
    gbp_usd = (
        rolled.loc[rolled["base_ric"] == "BP", ["date", "settle_c1"]]
        .drop_duplicates("date").set_index("date")["settle_c1"]
        .reindex(all_dates).ffill().bfill()
    )
    fx_to_usd = pd.Series(1.0, index=rolled.index, dtype=np.float64)
    fx_to_usd.loc[rolled["currency"] == "EUR"] = rolled.loc[rolled["currency"] == "EUR", "date"].map(eur_usd)
    fx_to_usd.loc[rolled["currency"] == "GBP"] = rolled.loc[rolled["currency"] == "GBP", "date"].map(gbp_usd)

    notional_usd = active_price * rolled["point_value"] * fx_to_usd
    slippage_frac = (rolled["slippage_ticks"] * rolled["tick_size"]) / active_price
    commission_frac = rolled["commission_usd"] / notional_usd
    rolled["tcost_frac"] = (slippage_frac + commission_frac).replace([np.inf, -np.inf], np.nan)
    rolled = rolled.drop(columns=["tick_size", "slippage_ticks", "commission_usd", "point_value", "currency"])

    if output_filename is not None:
        output_dir = PROJECT_ROOT / "data" / "processed"
        output_dir.mkdir(parents=True, exist_ok=True)
        rolled.to_parquet(output_dir / output_filename, index=False)

    return rolled



if __name__ == "__main__":
    cfg = load_config()
    raw_dir = PROJECT_ROOT / "data" / "raw"

    raw_c1 = pd.read_parquet(raw_dir / "futures_daily.parquet")
    clean_c1 = clean_futures_data(raw_c1, cfg, output_filename="futures_c1_clean.parquet")

    raw_c2 = pd.read_parquet(raw_dir / "futures_daily_2.parquet")
    clean_c2 = clean_futures_data(raw_c2, cfg, output_filename="futures_c2_clean.parquet")

    for name, df_clean in [("c1", clean_c1), ("c2", clean_c2)]:
        print(f"=== {name} ===")
        print(df_clean["vol_scaled_ret"].describe())
        print("inf count:", np.isinf(df_clean["vol_scaled_ret"]).sum())

    print("\nAnomaly check:")
    print(clean_c1[(clean_c1["ric"] == "CLc1")
            & (clean_c1["date"].between("2020-04-17", "2020-04-22"))
        ][["date", "ric", "settle", "ret", "vol_scaled_ret"]])
    print(clean_c2[(clean_c2["ric"] == "HGc2")
            & (clean_c2["date"].between("1992-11-03", "1992-11-06"))
        ][["date", "ric", "settle", "ret", "vol_scaled_ret"]])

    rolled = build_rolled_futures(clean_c1, clean_c2, cfg)
    print("\n=== rolled ===")
    print(rolled["vol_scaled_ret"].describe())
    print("Top 10 abs ret:\n", rolled.loc[rolled["ret"].abs().nlargest(10).index, ["date", "base_ric", "leg", "ret"]])


