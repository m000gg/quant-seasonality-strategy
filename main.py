"""End-to-end runner for the Global Seasonality Factor Investing pipeline."""

import time
import pandas as pd

from src.backtest.portfolio import run_all_portfolios
from src.backtest.walk_forward import run_walk_forward
from src.config import PROJECT_ROOT, load_config
from src.data.cleaner import build_rolled_futures, clean_futures_data
from src.data.features import build_features
from src.evaluation.analytics import evaluate_all, plot_report_figures, print_report
from src.models.benchmarks import run_benchmarks


def main() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    raw_dir = PROJECT_ROOT / "data" / "raw"

    print("[1/6] Cleaning c1/c2 prices and building roll-stitched returns...")
    raw_c1 = pd.read_parquet(raw_dir / "futures_daily.parquet")
    raw_c2 = pd.read_parquet(raw_dir / "futures_daily_2.parquet")
    clean_c1 = clean_futures_data(raw_c1, cfg, output_filename="futures_c1_clean.parquet")
    clean_c2 = clean_futures_data(raw_c2, cfg, output_filename="futures_c2_clean.parquet")
    rolled = build_rolled_futures(clean_c1, clean_c2, cfg, output_filename="futures_rolled.parquet")

    print("[2/6] Building circular calendar features and multi-horizon targets...")
    feats = build_features(rolled, cfg, output_filename="features.parquet")

    print("[3/6] Running expanding walk-forward Nadaraya-Watson regressor...")
    signals = run_walk_forward(feats, cfg, output_filename="signals.parquet")

    print("[4/6] Backtesting seasonality strategies (Gross vs. Net)...")
    port_df, _ = run_all_portfolios(signals, cfg, output_filename="portfolio_returns.parquet")

    print("[5/6] Backtesting Momentum, Carry, and Skewness benchmarks...")
    bm_df = run_benchmarks(rolled, cfg, output_filename="benchmark_returns.parquet")

    print("[6/6] Evaluating performance and generating report figures...\n")
    res = evaluate_all(port_df, bm_df, cfg)
    print_report(res)
    saved_figs = plot_report_figures(port_df, res)

    elapsed = time.perf_counter() - t0
    print(f"\nPipeline completed in {elapsed:.1f}s. Saved figures:")
    for path in saved_figs:
        print(f"  - {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
