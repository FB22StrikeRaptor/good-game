"""Cycle 0 Data Ingestion & Automated QA Script."""

from __future__ import annotations

import json
import sys
import time

from good_game.config import CLEAN_DATA_DIR, load_universe_df
from good_game.data.download_edgar import ingest_edgar_all
from good_game.data.download_fred import ingest_fred_all
from good_game.data.download_yfinance import ingest_yfinance_all
from good_game.data.qa_checks import run_all_data_qa_checks
from good_game.features.pipeline import CORE_FEATURE_COLS, save_core_feature_panels


def main() -> int:
    t0 = time.time()
    print("[Cycle 0] 1/5 Ingesting Yahoo Finance equities (71) & benchmarks (8)...")
    prices_daily, benchmarks_daily = ingest_yfinance_all(force=False)
    nyse_dates = benchmarks_daily.index
    print(f"  -> prices_daily shape={prices_daily.shape}, NYSE sessions={len(nyse_dates)} ({nyse_dates[0].date()} -> {nyse_dates[-1].date()})")

    print("[Cycle 0] 2/5 Ingesting & +1d NYSE aligning 9 FRED series...")
    macro_fred_daily = ingest_fred_all(nyse_dates=nyse_dates, force=False)
    print(f"  -> macro_fred_daily shape={macro_fred_daily.shape}")

    print("[Cycle 0] 3/5 Ingesting paginated & predecessor-stitched SEC EDGAR filings...")
    edgar_pit = ingest_edgar_all(nyse_dates=nyse_dates, force=False)
    print(f"  -> edgar_pit_events rows={len(edgar_pit)}")

    uni_56 = load_universe_df(include_stress=False)["ticker"].tolist()
    uni_71 = load_universe_df(include_stress=True)["ticker"].tolist()

    print("[Cycle 0] 4/5 Computing panel_core_features_v1.parquet (56 primary) & 71-stock stress panel...")
    panel_56, panel_71 = save_core_feature_panels(
        prices_daily=prices_daily,
        benchmarks_daily=benchmarks_daily,
        macro_fred_daily=macro_fred_daily,
        edgar_pit_events=edgar_pit,
        primary_tickers=uni_56,
        all_71_tickers=uni_71,
    )
    print(f"  -> panel_56 shape={panel_56.shape}, panel_71 shape={panel_71.shape}")

    print("[Cycle 0] 5/5 Running strict automated Data QA assertions...")
    qa_56 = run_all_data_qa_checks(
        prices_daily=prices_daily,
        macro_fred_daily=macro_fred_daily,
        edgar_pit_events=edgar_pit,
        core_features_panel=panel_56,
        feature_cols=CORE_FEATURE_COLS,
    )
    qa_71 = run_all_data_qa_checks(
        prices_daily=prices_daily,
        macro_fred_daily=macro_fred_daily,
        edgar_pit_events=edgar_pit,
        core_features_panel=panel_71,
        feature_cols=CORE_FEATURE_COLS,
    )
    summary = {
        "elapsed_sec": round(time.time() - t0, 2),
        "qa_56": qa_56,
        "qa_71_features": qa_71["features_qa"],
    }
    (CLEAN_DATA_DIR / "cycle0_data_qa_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[Cycle 0] ALL DATA QA CHECKS PASSED:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
