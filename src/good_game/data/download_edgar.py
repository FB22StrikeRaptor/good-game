from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from good_game.config import (
    CLEAN_DATA_DIR,
    PREDECESSOR_SEC_CIKS,
    RAW_DATA_DIR,
    SEC_HEADERS,
    load_universe_df,
    to_ns_naive_index,
)


EDGAR_RAW_DIR = RAW_DATA_DIR / "edgar"
SUBMISSIONS_DIR = EDGAR_RAW_DIR / "submissions"


def _polite_get_json(url: str, cache_path: Path, force: bool = False) -> dict[str, Any]:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force:
        return json.loads(cache_path.read_text(encoding="utf-8"))

    last_err: Exception | None = None
    for attempt in range(4):
        try:
            time.sleep(0.22 if attempt == 0 else 1.2 * attempt)
            resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
            resp.raise_for_status()
            cache_path.write_text(resp.text, encoding="utf-8")
            return resp.json()
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"SEC EDGAR fetch failed for {url}: {last_err}")


def fetch_company_ticker_cik_map(force: bool = False) -> dict[str, str]:
    payload = _polite_get_json(
        "https://www.sec.gov/files/company_tickers.json",
        EDGAR_RAW_DIR / "company_tickers.json",
        force=force,
    )
    mapping: dict[str, str] = {}
    for entry in payload.values():
        tkr = str(entry["ticker"]).strip().upper()
        cik = str(entry["cik_str"]).strip().zfill(10)
        mapping[tkr] = cik
    return mapping


def _extract_tabular_filings(block: dict[str, list[Any]], cik: str) -> pd.DataFrame:
    if not block or "accessionNumber" not in block or len(block["accessionNumber"]) == 0:
        return pd.DataFrame()
    n = len(block["accessionNumber"])

    def _col(key: str, default: Any = "") -> list[Any]:
        vals = block.get(key)
        if vals is None or len(vals) != n:
            return [default] * n
        return vals

    return pd.DataFrame(
        {
            "cik": cik,
            "accession_number": _col("accessionNumber", ""),
            "filing_date": _col("filingDate", ""),
            "report_date": _col("reportDate", ""),
            "form": _col("form", ""),
            "primary_document": _col("primaryDocument", ""),
            "items": [str(x) if x is not None else "" for x in _col("items", "")],
            "size": np.nan_to_num(pd.to_numeric(_col("size", 0), errors="coerce"), nan=0.0).astype("int64"),
        }
    )


def fetch_stitched_submissions_for_ticker(
    ticker: str,
    primary_cik: str,
    predecessor_ciks: list[str],
    force: bool = False,
) -> pd.DataFrame:
    ciks = [primary_cik] + [c for c in predecessor_ciks if c != primary_cik]
    frames: list[pd.DataFrame] = []

    for cik in ciks:
        main_json = _polite_get_json(
            f"https://data.sec.gov/submissions/CIK{cik}.json",
            SUBMISSIONS_DIR / f"CIK{cik}.json",
            force=force,
        )
        filings_obj = main_json.get("filings", {})
        rec_df = _extract_tabular_filings(filings_obj.get("recent", {}), cik)
        if not rec_df.empty:
            frames.append(rec_df)

        # Paginate ALL archive files beyond the 1,000-row recent cap
        for file_meta in filings_obj.get("files", []):
            fname = file_meta.get("name")
            if not fname:
                continue
            arch_json = _polite_get_json(
                f"https://data.sec.gov/submissions/{fname}",
                SUBMISSIONS_DIR / fname,
                force=force,
            )
            arch_df = _extract_tabular_filings(arch_json, cik)
            if not arch_df.empty:
                frames.append(arch_df)

    if not frames:
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True)
    combined["ticker"] = ticker
    combined["filing_date"] = to_ns_naive_index(pd.to_datetime(combined["filing_date"], errors="coerce"))
    combined = combined[combined["filing_date"].notna()].copy()
    combined = combined.drop_duplicates(subset=["ticker", "accession_number"], keep="first")
    combined = combined.sort_values(["filing_date", "accession_number"]).reset_index(drop=True)
    return combined


def compute_pit_available_dates(filing_dates: pd.Series, nyse_dates: pd.DatetimeIndex) -> pd.Series:
    """
    Index every SEC filing by `filingDate + 1 NYSE trading day`:
      - If filingDate is an NYSE session nyse_dates[k], available on nyse_dates[k + 1].
      - If filingDate falls on a weekend/holiday between nyse_dates[k - 1] and nyse_dates[k],
        treat arrival as session nyse_dates[k] + 1 NYSE trading day -> nyse_dates[k + 1].
      - Returns NaT if pit_idx >= len(nyse_dates) (filed on/after last trading day in sample).
    """
    nyse_arr = to_ns_naive_index(nyse_dates).to_numpy()
    f_arr = to_ns_naive_index(filing_dates).to_numpy()
    idx = np.searchsorted(nyse_arr, f_arr, side="left")
    pit_idx = idx + 1

    out = np.full(len(f_arr), np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    valid = pit_idx < len(nyse_arr)
    out[valid] = nyse_arr[pit_idx[valid]]
    return pd.Series(out, index=filing_dates.index, dtype="datetime64[ns]")


def ingest_edgar_all(nyse_dates: pd.DatetimeIndex, force: bool = False) -> pd.DataFrame:
    nyse_dates = to_ns_naive_index(nyse_dates)
    cik_map = fetch_company_ticker_cik_map(force=force)
    uni_df = load_universe_df(include_stress=True)
    tickers = uni_df["ticker"].tolist()

    all_events: list[pd.DataFrame] = []
    for sym in tickers:
        key = sym.upper()
        alt_key = key.replace("-", ".")
        cik = cik_map.get(key) or cik_map.get(alt_key)
        if not cik:
            raise KeyError(f"Ticker {sym} missing from SEC company_tickers.json")
        preds = PREDECESSOR_SEC_CIKS.get(sym, [])
        df_sym = fetch_stitched_submissions_for_ticker(sym, cik, preds, force=force)
        if df_sym.empty:
            raise RuntimeError(f"Zero SEC EDGAR submissions found for {sym} (CIK {cik})")
        df_sym["pit_date"] = compute_pit_available_dates(df_sym["filing_date"], nyse_dates)
        # Keep filings within sample window where pit_date exists
        df_sym = df_sym[df_sym["pit_date"].notna()].copy()
        all_events.append(df_sym)

    edgar_pit = pd.concat(all_events, ignore_index=True)
    edgar_pit = edgar_pit.sort_values(["pit_date", "ticker", "filing_date"]).reset_index(drop=True)

    CLEAN_DATA_DIR.mkdir(parents=True, exist_ok=True)
    edgar_pit.to_parquet(CLEAN_DATA_DIR / "edgar_pit_events.parquet", index=False)
    return edgar_pit
