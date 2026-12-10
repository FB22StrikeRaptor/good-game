from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from good_game.config import CLEAN_DATA_DIR, FRED_SERIES, RAW_DATA_DIR, to_ns_naive_index


FRED_RAW_DIR = RAW_DATA_DIR / "fred"


def fetch_single_fred_raw(series_id: str, raw_dir: Path = FRED_RAW_DIR, force: bool = False) -> pd.Series:
    raw_dir.mkdir(parents=True, exist_ok=True)
    csv_path = raw_dir / f"{series_id}.csv"

    if not csv_path.exists() or force:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        csv_path.write_text(resp.text, encoding="utf-8")

    df = pd.read_csv(StringIO(csv_path.read_text(encoding="utf-8")))
    date_col = df.columns[0]
    val_col = df.columns[1]
    dt_idx = to_ns_naive_index(pd.to_datetime(df[date_col], errors="coerce"))
    vals = pd.to_numeric(df[val_col].replace(".", np.nan), errors="coerce").astype("float64")
    s = pd.Series(vals.to_numpy(), index=dt_idx, name=series_id)
    s = s[~s.index.isna()]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def align_single_fred_series(raw_series: pd.Series, nyse_dates: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """
    Exact leak-free FRED alignment pipeline:
      1. Replace "." -> NaN (done in fetch) and apply raw calendar ffill(limit=5) on values & source_date.
      2. Reindex onto SPY's canonical NYSE trading calendar and apply ffill(limit=5).
      3. Shift values and source_date by +1 NYSE trading day (.shift(1)), populating the initial
         NYSE row from the latest raw observation strictly prior to nyse_dates[0].
    """
    nyse_dates = to_ns_naive_index(nyse_dates)

    # Track source timestamp in integer nanoseconds so ffill(limit=5) works identically
    valid_mask = raw_series.notna()
    src_ns = pd.Series(
        np.where(valid_mask, raw_series.index.asi8, np.nan),
        index=raw_series.index,
        dtype="float64",
    )

    val_ff1 = raw_series.ffill(limit=5)
    src_ff1 = src_ns.ffill(limit=5)

    val_nyse = val_ff1.reindex(nyse_dates).ffill(limit=5)
    src_nyse = src_ff1.reindex(nyse_dates).ffill(limit=5)

    # Rare extended closure fallback (e.g., Sept 2001 4-trading-day NYSE halt) strictly causal <= t
    if val_nyse.isna().any():
        val_nyse = val_nyse.ffill()
        src_nyse = src_nyse.ffill()

    val_shifted = val_nyse.shift(1)
    src_shifted = src_nyse.shift(1)

    # Populate row 0 (1995-01-03) strictly from raw observations < nyse_dates[0]
    prior_raw = val_ff1.loc[val_ff1.index < nyse_dates[0]].dropna()
    prior_src = src_ff1.loc[src_ff1.index < nyse_dates[0]].dropna()
    if not prior_raw.empty:
        val_shifted.iloc[0] = float(prior_raw.iloc[-1])
        src_shifted.iloc[0] = float(prior_src.iloc[-1])

    source_dates = pd.DatetimeIndex(pd.to_datetime(src_shifted.to_numpy(dtype="int64"), unit="ns")).as_unit("ns")
    source_series = pd.Series(source_dates, index=nyse_dates, name=f"{raw_series.name}__source_date")
    val_shifted.name = raw_series.name
    return val_shifted, source_series


def ingest_fred_all(nyse_dates: pd.DatetimeIndex, force: bool = False) -> pd.DataFrame:
    nyse_dates = to_ns_naive_index(nyse_dates)
    cols: dict[str, pd.Series] = {}

    for sid in FRED_SERIES:
        raw_s = fetch_single_fred_raw(sid, force=force)
        aligned_val, aligned_src = align_single_fred_series(raw_s, nyse_dates)
        cols[sid] = aligned_val
        cols[f"{sid}__source_date"] = aligned_src

    macro_df = pd.DataFrame(cols, index=nyse_dates)
    macro_df.index.name = "date"
    # Canonical daily idle-cash yield: DTB3 is already lagged by +1 NYSE trading day
    macro_df["rf_daily"] = np.maximum(0.0, macro_df["DTB3"] / 100.0) / 252.0

    CLEAN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    macro_df.to_parquet(CLEAN_DATA_DIR / "macro_fred_daily.parquet")
    return macro_df
