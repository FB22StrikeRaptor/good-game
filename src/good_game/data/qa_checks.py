from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from good_game.config import FRED_SERIES, PREDECESSOR_SEC_CIKS


def run_all_data_qa_checks(
    prices_daily: pd.DataFrame,
    macro_fred_daily: pd.DataFrame,
    edgar_pit_events: pd.DataFrame,
    core_features_panel: pd.DataFrame | None = None,
    feature_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Run strict automated QA assertions on ingested clean datasets and core feature panel."""
    # 1. Monotonic US trading dates & zero duplicates per (date, ticker)
    assert isinstance(prices_daily.index, pd.MultiIndex), "prices_daily must have (date, ticker) MultiIndex"
    assert not prices_daily.index.duplicated().any(), "Duplicate (date, ticker) rows in prices_daily"
    dates = prices_daily.index.get_level_values("date").unique().sort_values()
    assert dates.dtype == "datetime64[ns]", f"Expected datetime64[ns], got {dates.dtype}"
    assert dates.is_monotonic_increasing, "Trading dates are not strictly monotonic"

    # 2. Strict OHLC & Volume invariants
    o = prices_daily["open"].to_numpy()
    h = prices_daily["high"].to_numpy()
    l = prices_daily["low"].to_numpy()
    c = prices_daily["close"].to_numpy()
    v = prices_daily["volume"].to_numpy()
    ac = prices_daily["adj_close"].to_numpy()

    assert np.all(c > 0) and np.all(ac > 0), "Non-positive Close or Adj Close detected"
    assert np.all(l <= np.minimum(o, c) + 1e-6), "OHLC Low > min(Open, Close) violation"
    assert np.all(h >= np.maximum(o, c) - 1e-6), "OHLC High < max(Open, Close) violation"
    assert np.all(v >= 0), "Negative Volume violation"

    # 3. FRED strict +1d publication-lag verification
    nyse_dates = macro_fred_daily.index
    assert nyse_dates.equals(dates), "macro_fred_daily index does not match canonical NYSE dates"
    prev_nyse = pd.Series(nyse_dates, index=nyse_dates).shift(1)
    for sid in FRED_SERIES:
        assert not macro_fred_daily[sid].isna().any(), f"NaN in aligned FRED series {sid}"
        src = macro_fred_daily[f"{sid}__source_date"]
        assert (src.iloc[1:] <= prev_nyse.iloc[1:]).all(), f"FRED look-ahead leak in {sid}"
        assert src.iloc[0] < nyse_dates[0], f"FRED initial row leak in {sid}"

    # 4. SEC EDGAR predecessor CIK stitching & filingDate + 1 NYSE trading day verification
    date_to_pos = pd.Series(np.arange(len(nyse_dates)), index=nyse_dates)
    pit_pos = date_to_pos.reindex(edgar_pit_events["pit_date"]).to_numpy()
    assert np.all(pit_pos >= 1), "EDGAR pit_date occurred on or before first NYSE day without +1d lag"
    prev_nyse_for_pit = nyse_dates.to_numpy()[pit_pos - 1]
    filing_arr = edgar_pit_events["filing_date"].to_numpy()
    assert np.all(filing_arr <= prev_nyse_for_pit), "EDGAR filing_date > previous_nyse_trading_day(pit_date)"

    for sym in PREDECESSOR_SEC_CIKS:
        sym_min = edgar_pit_events.loc[edgar_pit_events["ticker"] == sym, "filing_date"].min()
        assert pd.notna(sym_min) and sym_min < pd.Timestamp("1999-06-01"), (
            f"Predecessor CIK stitching incomplete for {sym}: earliest={sym_min}"
        )

    # 5. Core feature panel zero-NaN / zero-inf check on/after 2000-01-03
    feature_summary: dict[str, Any] = {}
    if core_features_panel is not None and feature_cols is not None:
        post_2000 = core_features_panel.loc[
            core_features_panel.index.get_level_values("date") >= pd.Timestamp("2000-01-03"),
            feature_cols,
        ]
        arr = post_2000.to_numpy(dtype=np.float64)
        nan_cnt = int(np.isnan(arr).sum())
        inf_cnt = int(np.isinf(arr).sum())
        assert nan_cnt == 0, f"Found {nan_cnt} NaNs in panel_core_features_v1 >= 2000-01-03"
        assert inf_cnt == 0, f"Found {inf_cnt} infs in panel_core_features_v1 >= 2000-01-03"
        feature_summary = {
            "rows_post_2000": int(len(post_2000)),
            "feature_count": len(feature_cols),
            "nan_count": nan_cnt,
            "inf_count": inf_cnt,
        }

    return {
        "ok": True,
        "nyse_sessions": int(len(dates)),
        "tickers_count": int(prices_daily.index.get_level_values("ticker").nunique()),
        "edgar_events_count": int(len(edgar_pit_events)),
        "features_qa": feature_summary,
    }
