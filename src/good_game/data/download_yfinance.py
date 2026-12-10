from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

from good_game.config import (
    BENCHMARK_TICKERS,
    CLEAN_DATA_DIR,
    RAW_DATA_DIR,
    load_splits_config,
    load_universe_df,
    to_ns_naive_index,
)


YF_RAW_DIR = RAW_DATA_DIR / "yfinance"


def _safe_filename(ticker: str) -> str:
    return ticker.replace("^", "_").replace("/", "_") + ".parquet"


def fetch_single_ticker_raw(
    ticker: str,
    start: str,
    end_exclusive: str,
    raw_dir: Path = YF_RAW_DIR,
    force: bool = False,
) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    cache_path = raw_dir / _safe_filename(ticker)

    if cache_path.exists() and not force:
        cached = pd.read_parquet(cache_path)
        cached.index = to_ns_naive_index(cached.index)
        if len(cached) >= 1000:
            return cached

    last_err: Exception | None = None
    for attempt in range(4):
        try:
            if attempt > 0:
                time.sleep(1.5 * attempt)
            hist = yf.Ticker(ticker).history(
                start=start,
                end=end_exclusive,
                auto_adjust=False,
                actions=True,
            )
            if hist is None or hist.empty:
                raise RuntimeError(f"Empty history returned for {ticker}")
            hist = hist.copy()
            hist.index = to_ns_naive_index(hist.index)
            hist.index.name = "date"
            hist = hist[~hist.index.duplicated(keep="last")].sort_index()
            for col in ["Dividends", "Stock Splits"]:
                if col not in hist.columns:
                    hist[col] = 0.0
            keep_cols = [
                c
                for c in [
                    "Open",
                    "High",
                    "Low",
                    "Close",
                    "Adj Close",
                    "Volume",
                    "Dividends",
                    "Stock Splits",
                ]
                if c in hist.columns
            ]
            hist = hist[keep_cols]
            hist.to_parquet(cache_path)
            return hist
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Failed downloading {ticker} after retries: {last_err}")


def ingest_yfinance_all(force: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    splits_cfg = load_splits_config()
    dl_start = splits_cfg["download"]["start"]
    dl_end = splits_cfg["download"]["end_exclusive"]
    canonical_first = pd.Timestamp(splits_cfg["download"]["canonical_first_date"])
    canonical_last = pd.Timestamp(splits_cfg["download"]["canonical_last_date"])

    uni_df = load_universe_df(include_stress=True)
    equity_tickers = uni_df["ticker"].tolist()
    all_tickers = equity_tickers + BENCHMARK_TICKERS

    raw_frames: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        fut_map = {
            pool.submit(fetch_single_ticker_raw, sym, dl_start, dl_end, YF_RAW_DIR, force): sym
            for sym in all_tickers
        }
        for fut in as_completed(fut_map):
            sym = fut_map[fut]
            raw_frames[sym] = fut.result()

    spy_df = raw_frames["SPY"]
    nyse_dates = spy_df.loc[canonical_first:canonical_last].index
    nyse_dates = to_ns_naive_index(nyse_dates)

    # 1. Build benchmarks_daily.parquet aligned strictly to SPY NYSE calendar
    bench_records: dict[str, pd.Series] = {}
    for bsym in BENCHMARK_TICKERS:
        bdf = raw_frames[bsym].reindex(nyse_dates)
        tag = bsym.replace("^", "IDX_")
        bench_records[f"{tag}_open"] = bdf["Open"].astype("float64")
        bench_records[f"{tag}_high"] = bdf["High"].astype("float64")
        bench_records[f"{tag}_low"] = bdf["Low"].astype("float64")
        bench_records[f"{tag}_close"] = bdf["Close"].astype("float64")
        bench_records[f"{tag}_adj_close"] = bdf["Adj Close"].astype("float64")
        bench_records[f"{tag}_volume"] = bdf["Volume"].astype("float64")
        bench_records[f"{tag}_div"] = bdf["Dividends"].fillna(0.0).astype("float64")
        adj_f = bdf["Adj Close"] / bdf["Close"]
        bench_records[f"{tag}_adj_open"] = (bdf["Open"] * adj_f).astype("float64")
    benchmarks_daily = pd.DataFrame(bench_records, index=nyse_dates)
    benchmarks_daily.index.name = "date"

    # 2. Build prices_daily.parquet across all 71 equities (56 primary + 15 stress)
    meta_map = uni_df.set_index("ticker").to_dict(orient="index")
    panel_parts: list[pd.DataFrame] = []

    for sym in equity_tickers:
        df = raw_frames[sym].reindex(nyse_dates).copy()
        # Handle any isolated missing historical bar prior to 2000 via causal forward-fill
        price_cols = ["Open", "High", "Low", "Close", "Adj Close"]
        if df[price_cols].isna().any().any():
            df[price_cols] = df[price_cols].ffill()
        df["Volume"] = df["Volume"].fillna(0.0).clip(lower=0.0)
        df["Dividends"] = df["Dividends"].fillna(0.0)
        df["Stock Splits"] = df["Stock Splits"].fillna(0.0)

        o = df["Open"].to_numpy(dtype=np.float64)
        h = df["High"].to_numpy(dtype=np.float64)
        l = df["Low"].to_numpy(dtype=np.float64)
        c = df["Close"].to_numpy(dtype=np.float64)
        ac = df["Adj Close"].to_numpy(dtype=np.float64)
        vol = df["Volume"].to_numpy(dtype=np.float64)
        div = df["Dividends"].to_numpy(dtype=np.float64)
        splits = df["Stock Splits"].to_numpy(dtype=np.float64)

        # Enforce exact OHLC envelope consistency (guards sub-cent historical split rounding)
        h = np.maximum(h, np.maximum(o, c))
        l = np.minimum(l, np.minimum(o, c))

        adj_factor = ac / c
        adj_o = o * adj_factor
        adj_h = h * adj_factor
        adj_l = l * adj_factor
        adj_c = ac

        # Reconstruct true historical unadjusted trading prices from future Stock Splits:
        # RawClose_t = Close_t * prod_{s > t} Split_s (where Split_s = 1 if Stock Splits == 0)
        split_mult = np.where((splits > 0.0) & np.isfinite(splits), splits, 1.0)
        rev_cum = np.cumprod(split_mult[::-1])[::-1]
        future_split_cum = np.ones_like(split_mult)
        future_split_cum[:-1] = rev_cum[1:]

        raw_open = o * future_split_cum
        raw_close = c * future_split_cum
        raw_div = div * future_split_cum

        # Spinoff-coded-as-dividend guard: Div_t / Close_{t-1} > 0.05
        prev_c = np.empty_like(c)
        prev_c[0] = c[0]
        prev_c[1:] = c[:-1]
        div_ratio = np.where(prev_c > 0.0, div / prev_c, 0.0)
        is_spinoff_div = (div > 0.0) & (div_ratio > 0.05)
        regular_div = np.where(is_spinoff_div, 0.0, div)
        raw_regular_div = regular_div * future_split_cum

        m = meta_map[sym]
        part = pd.DataFrame(
            {
                "date": nyse_dates,
                "ticker": sym,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "adj_open": adj_o,
                "adj_high": adj_h,
                "adj_low": adj_l,
                "adj_close": adj_c,
                "volume": vol,
                "dividends": div,
                "regular_div": regular_div,
                "is_spinoff_div": is_spinoff_div,
                "stock_splits": splits,
                "future_split_factor": future_split_cum,
                "raw_open": raw_open,
                "raw_close": raw_close,
                "raw_div": raw_div,
                "raw_regular_div": raw_regular_div,
                "gics_sector": m["gics_sector"],
                "peer_cluster": m["peer_cluster"],
                "universe_group": m["universe_group"],
            }
        )
        panel_parts.append(part)

    prices_daily = pd.concat(panel_parts, ignore_index=True)
    prices_daily = prices_daily.sort_values(["date", "ticker"]).set_index(["date", "ticker"])

    CLEAN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    benchmarks_daily.to_parquet(CLEAN_DATA_DIR / "benchmarks_daily.parquet")
    prices_daily.to_parquet(CLEAN_DATA_DIR / "prices_daily.parquet")
    return prices_daily, benchmarks_daily
