"""
Phase 1 Environment, Hardware, and Free Data Source Verification Script.

Run strictly inside the isolated `good-game` Conda environment:
    C:\\Users\\Saulius\\anaconda3\\Scripts\\conda.exe run -n good-game python research/verify_data_and_env.py

Exits with code 0 ONLY if:
  1. Python executes strictly from inside the `good-game` Conda environment.
  2. Local hardware (GPU/VRAM/CUDA driver, CPU, RAM) is detected accurately.
  3. 100% of tickers in research/universe.csv (56) and research/survivorship_stress_universe.csv (15),
     all 8 benchmark/reference tickers, all 9 FRED macro/T-bill series, and SEC EDGAR API endpoints
     are live, reachable, and pass basic data integrity checks.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import requests
import yfinance as yf


REPO_ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = REPO_ROOT / "research"
UNIVERSE_CSV = RESEARCH_DIR / "universe.csv"
STRESS_CSV = RESEARCH_DIR / "survivorship_stress_universe.csv"
REPORT_JSON = RESEARCH_DIR / "verification_report.json"

BENCHMARK_TICKERS = ["SPY", "NOBL", "XLP", "XLV", "XLU", "TLT", "SHV", "^VIX"]
FRED_SERIES = [
    "DTB3",
    "DGS3MO",
    "DGS10",
    "DGS2",
    "T10Y2Y",
    "T10Y3M",
    "BAA10Y",
    "VIXCLS",
    "USEPUINDXD",
]
ACTION_AUDIT_TICKERS = ["KO", "PEP", "JNJ", "MMM", "GE"]
PREDECESSOR_SEC_CIKS = {
    "XOM": "0000034088",
    "MDT": "0000064670",
    "DUK": "0000030371",
    "XRX": "0000108772",
}
SEC_HEADERS = {"User-Agent": "GoodGameQuantResearch research@good-game.local"}


def inspect_environment() -> dict[str, Any]:
    exe_path = str(Path(sys.executable).resolve())
    prefix_path = str(Path(sys.prefix).resolve())
    in_good_game = ("good-game" in exe_path.lower()) and ("good-game" in prefix_path.lower())

    gpu_info: dict[str, Any] = {"detected": False}
    try:
        q = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        line = q.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        cuda_ver = None
        full = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10, check=True)
        for token_line in full.stdout.splitlines():
            if "CUDA" in token_line and "Version:" in token_line:
                cuda_ver = token_line.split("Version:")[-1].strip().split()[0]
                break
        gpu_info = {
            "detected": True,
            "name": parts[0],
            "vram_mib": int(float(parts[1])),
            "vram_gb": round(float(parts[1]) / 1024.0, 2),
            "driver_version": parts[2],
            "cuda_driver_version": cuda_ver,
        }
    except Exception as exc:
        gpu_info = {"detected": False, "error": str(exc)}

    vm = psutil.virtual_memory()
    return {
        "in_good_game_env": in_good_game,
        "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "python_executable": exe_path,
        "sys_prefix": prefix_path,
        "python_version": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} ({platform.version()})",
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "cpu_logical_threads": psutil.cpu_count(logical=True),
        "ram_total_gb": round(vm.total / (1024**3), 2),
        "gpu": gpu_info,
        "installed_key_packages": {
            "yfinance": getattr(yf, "__version__", "unknown"),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "requests": requests.__version__,
            "psutil": psutil.__version__,
        },
    }


def verify_equities(primary: list[str], stress: list[str], benchmarks: list[str]) -> dict[str, Any]:
    all_syms = primary + stress + benchmarks
    # Cap at last completed US EOD close (end is exclusive in yfinance) to avoid partial intraday bars
    raw = yf.download(
        all_syms,
        start="1995-01-01",
        end="2026-12-09",
        auto_adjust=False,
        progress=False,
        threads=4,
    )

    close = raw["Close"].copy()
    open_ = raw["Open"].copy()
    high = raw["High"].copy()
    low = raw["Low"].copy()
    adj_close = raw["Adj Close"].copy()
    volume = raw["Volume"].copy()

    # Transient Yahoo rate-limit retry fallback for any symbol dropped during parallel bulk download
    for sym in all_syms:
        needs_retry = (sym not in close.columns) or close[sym].dropna().empty
        if needs_retry:
            for attempt in range(3):
                time.sleep(1.5 * (attempt + 1))
                hist = yf.Ticker(sym).history(
                    start="1995-01-01",
                    end="2026-12-09",
                    auto_adjust=False,
                    actions=False,
                )
                if not hist.empty:
                    hist.index = pd.DatetimeIndex(hist.index).tz_localize(None)
                    close[sym] = hist["Close"].reindex(close.index)
                    open_[sym] = hist["Open"].reindex(open_.index)
                    high[sym] = hist["High"].reindex(high.index)
                    low[sym] = hist["Low"].reindex(low.index)
                    adj_close[sym] = hist["Adj Close"].reindex(adj_close.index)
                    volume[sym] = hist["Volume"].reindex(volume.index)
                    break

    nyse_cal = close["SPY"].dropna().index
    nyse_post_2000 = nyse_cal[nyse_cal >= "2000-01-03"]

    results: dict[str, dict[str, Any]] = {"primary": {}, "stress": {}, "benchmarks": {}}
    failures: list[str] = []

    for group, syms in [("primary", primary), ("stress", stress), ("benchmarks", benchmarks)]:
        for sym in syms:
            if sym not in close.columns:
                failures.append(f"{group}:{sym}:missing_column")
                results[group][sym] = {"ok": False, "error": "missing_column"}
                continue

            c = close[sym].dropna()
            ac = adj_close[sym].dropna()
            if c.empty or ac.empty:
                failures.append(f"{group}:{sym}:empty_series")
                results[group][sym] = {"ok": False, "error": "empty_series"}
                continue

            idx = c.index
            o = open_[sym].reindex(idx)
            h = high[sym].reindex(idx)
            l = low[sym].reindex(idx)
            v = volume[sym].reindex(idx)

            first_date = str(idx[0].date())
            last_date = str(idx[-1].date())
            rows = int(len(idx))
            neg_prices = int((c <= 0).sum() + (ac.reindex(idx) <= 0).sum())
            ohlc_violations = int(((l > np.minimum(o, c) + 1e-6) | (h < np.maximum(o, c) - 1e-6)).sum())
            missing_post_2000 = int(close[sym].reindex(nyse_post_2000).isna().sum())

            ok = True
            if group in ("primary", "stress"):
                if first_date > "1995-01-10" or rows < 7500 or neg_prices > 0:
                    ok = False
                    failures.append(f"{group}:{sym}:insufficient_history_or_bad_prices({first_date},{rows})")
            else:
                if rows < 1000 or neg_prices > 0:
                    ok = False
                    failures.append(f"{group}:{sym}:benchmark_insufficient_rows({rows})")

            results[group][sym] = {
                "ok": ok,
                "first_date": first_date,
                "last_date": last_date,
                "rows": rows,
                "missing_post_2000": missing_post_2000,
                "non_positive_prices": neg_prices,
                "ohlc_integrity_flags": ohlc_violations,
                "median_daily_volume_last_252d": float(v.tail(252).median()) if not v.tail(252).dropna().empty else 0.0,
            }

    # Spot-check explicit Dividends & Stock Splits columns and verify split-adjusted dual-ledger reconciliation (<5 bps/yr)
    corporate_actions_audit: dict[str, Any] = {}
    for sym in ACTION_AUDIT_TICKERS:
        hist = yf.Ticker(sym).history(start="1995-01-01", end="2026-12-09", auto_adjust=False, actions=True)
        hist.index = pd.DatetimeIndex(hist.index).tz_localize(None).as_unit("ns")
        sub = hist.loc["2000-01-03":"2026-12-08"]
        div_events = int((hist["Dividends"] > 0).sum()) if "Dividends" in hist.columns else 0
        split_events = int((hist["Stock Splits"] != 0).sum()) if "Stock Splits" in hist.columns else 0
        years = (sub.index[-1] - sub.index[0]).days / 365.25
        cagr_adj = float((sub["Adj Close"].iloc[-1] / sub["Adj Close"].iloc[0]) ** (1.0 / years) - 1.0)
        tr_div_mult = float(((sub["Close"] + sub["Dividends"]) / sub["Close"].shift(1)).iloc[1:].prod())
        cagr_div = float(tr_div_mult ** (1.0 / years) - 1.0)
        reconcile_diff_bps_yr = round((cagr_adj - cagr_div) * 10000.0, 2)
        ok_act = div_events > 50 and "Adj Close" in hist.columns and abs(reconcile_diff_bps_yr) < 5.0
        if not ok_act:
            failures.append(f"actions:{sym}:reconcile_or_missing_div(diff_bps={reconcile_diff_bps_yr})")
        corporate_actions_audit[sym] = {
            "ok": ok_act,
            "rows": int(len(hist)),
            "dividend_events": div_events,
            "split_events": split_events,
            "dual_ledger_diff_bps_yr": reconcile_diff_bps_yr,
        }

    return {
        "counts": {
            "primary_expected": len(primary),
            "primary_ok": sum(1 for v in results["primary"].values() if v.get("ok")),
            "stress_expected": len(stress),
            "stress_ok": sum(1 for v in results["stress"].values() if v.get("ok")),
            "benchmarks_expected": len(benchmarks),
            "benchmarks_ok": sum(1 for v in results["benchmarks"].values() if v.get("ok")),
        },
        "global_date_min": str(close.index.min().date()),
        "global_date_max": str(close.index.max().date()),
        "corporate_actions_audit": corporate_actions_audit,
        "tickers": results,
        "failures": failures,
    }


def verify_fred() -> dict[str, Any]:
    series_results: dict[str, Any] = {}
    failures: list[str] = []
    for sid in FRED_SERIES:
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            resp = requests.get(url, timeout=20)
            lines = [ln for ln in resp.text.strip().splitlines() if ln]
            valid_rows = [ln for ln in lines[1:] if "," in ln and ln.split(",", 1)[1].strip() not in ("", ".")]
            first_dt = valid_rows[0].split(",", 1)[0] if valid_rows else None
            last_dt = valid_rows[-1].split(",", 1)[0] if valid_rows else None
            last_val = valid_rows[-1].split(",", 1)[1] if valid_rows else None
            ok = resp.status_code == 200 and len(valid_rows) > 5000 and (first_dt is not None and first_dt <= "1995-01-10")
            if not ok:
                failures.append(f"fred:{sid}:status={resp.status_code},rows={len(valid_rows)},first={first_dt}")
            series_results[sid] = {
                "ok": ok,
                "status_code": resp.status_code,
                "valid_rows": len(valid_rows),
                "first_valid_date": first_dt,
                "last_valid_date": last_dt,
                "last_value": last_val,
            }
        except Exception as exc:
            failures.append(f"fred:{sid}:exception:{exc}")
            series_results[sid] = {"ok": False, "error": str(exc)}
    return {
        "expected": len(FRED_SERIES),
        "ok_count": sum(1 for v in series_results.values() if v.get("ok")),
        "series": series_results,
        "failures": failures,
    }


def verify_sec_edgar(all_universe_tickers: list[str]) -> dict[str, Any]:
    failures: list[str] = []
    out: dict[str, Any] = {}
    endpoints = {
        "company_tickers": "https://www.sec.gov/files/company_tickers.json",
        "ko_submissions": "https://data.sec.gov/submissions/CIK0000021344.json",
        "ko_companyfacts": "https://data.sec.gov/api/xbrl/companyfacts/CIK0000021344.json",
    }
    sec_ticker_map: dict[str, str] = {}
    for name, url in endpoints.items():
        try:
            r = requests.get(url, headers=SEC_HEADERS, timeout=25)
            ok = r.status_code == 200 and len(r.content) > 10000
            extra: dict[str, Any] = {}
            if ok and name == "ko_companyfacts":
                payload = r.json()
                us_gaap = payload.get("facts", {}).get("us-gaap", {})
                sample_tag = next(iter(us_gaap.keys()), None)
                has_filed_date = False
                if sample_tag:
                    units = us_gaap[sample_tag].get("units", {})
                    first_unit = next(iter(units.values()), [])
                    has_filed_date = any("filed" in item for item in first_unit)
                extra = {
                    "entity_name": payload.get("entityName"),
                    "us_gaap_tag_count": len(us_gaap),
                    "point_in_time_filed_field_present": has_filed_date,
                }
                if not has_filed_date:
                    ok = False
                    failures.append("edgar:ko_companyfacts:missing_filed_date")
            elif ok and name == "ko_submissions":
                payload = r.json()
                recent = payload.get("filings", {}).get("recent", {})
                forms = recent.get("form", [])
                dates = recent.get("filingDate", [])
                archive_files = payload.get("filings", {}).get("files", [])
                extra = {
                    "entity_name": payload.get("name"),
                    "recent_filings_count": len(forms),
                    "archive_files_count": len(archive_files),
                    "latest_filing_date": dates[0] if dates else None,
                    "latest_form": forms[0] if forms else None,
                }
            elif ok and name == "company_tickers":
                payload = r.json()
                sec_ticker_map = {v["ticker"].upper(): str(v["cik_str"]).zfill(10) for v in payload.values()}
                unmapped = [
                    t for t in all_universe_tickers
                    if t.upper() not in sec_ticker_map and t.upper().replace("-", ".") not in sec_ticker_map
                ]
                extra = {
                    "mapped_entities_count": len(payload),
                    "universe_71_mapped_count": len(all_universe_tickers) - len(unmapped),
                    "unmapped_tickers": unmapped,
                }
                if unmapped:
                    ok = False
                    failures.append(f"edgar:unmapped_universe_tickers:{unmapped}")

            if not ok:
                failures.append(f"edgar:{name}:status={r.status_code}")
            out[name] = {"ok": ok, "status_code": r.status_code, "bytes": len(r.content), **extra}
            time.sleep(0.2)
        except Exception as exc:
            failures.append(f"edgar:{name}:exception:{exc}")
            out[name] = {"ok": False, "error": str(exc)}

    predecessor_checks: dict[str, Any] = {}
    for sym, cik in PREDECESSOR_SEC_CIKS.items():
        try:
            r = requests.get(f"https://data.sec.gov/submissions/CIK{cik}.json", headers=SEC_HEADERS, timeout=25)
            ok_p = r.status_code == 200
            oldest = None
            entity_name = None
            if ok_p:
                j = r.json()
                entity_name = j.get("name")
                files = j.get("filings", {}).get("files", [])
                rec_dates = j.get("filings", {}).get("recent", {}).get("filingDate", [])
                oldest = files[-1]["filingFrom"] if files else (rec_dates[-1] if rec_dates else None)
                ok_p = oldest is not None and oldest <= "1995-06-01"
            if not ok_p:
                failures.append(f"edgar:predecessor_cik:{sym}:{cik}:oldest={oldest}")
            predecessor_checks[sym] = {"ok": ok_p, "predecessor_cik": cik, "entity_name": entity_name, "oldest_filing": oldest}
            time.sleep(0.2)
        except Exception as exc:
            failures.append(f"edgar:predecessor_cik:{sym}:{exc}")
            predecessor_checks[sym] = {"ok": False, "predecessor_cik": cik, "error": str(exc)}

    return {
        "ok": len(failures) == 0,
        "endpoints": out,
        "predecessor_cik_stitching": predecessor_checks,
        "failures": failures,
    }


def main() -> int:
    env_info = inspect_environment()
    primary_df = pd.read_csv(UNIVERSE_CSV)
    stress_df = pd.read_csv(STRESS_CSV)

    primary_tickers = primary_df["ticker"].astype(str).str.strip().tolist()
    stress_tickers = stress_df["ticker"].astype(str).str.strip().tolist()

    assert len(primary_tickers) == len(set(primary_tickers)), "Duplicate tickers in universe.csv"
    assert len(stress_tickers) == len(set(stress_tickers)), "Duplicate tickers in survivorship_stress_universe.csv"
    assert set(primary_tickers).isdisjoint(set(stress_tickers)), "Overlap between primary and stress universes"

    equities_info = verify_equities(primary_tickers, stress_tickers, BENCHMARK_TICKERS)
    fred_info = verify_fred()
    edgar_info = verify_sec_edgar(primary_tickers + stress_tickers)

    all_failures: list[str] = []
    if not env_info["in_good_game_env"]:
        all_failures.append(f"env:not_in_good_game({env_info['python_executable']})")
    if not env_info["gpu"].get("detected"):
        all_failures.append("env:gpu_not_detected")
    all_failures.extend(equities_info["failures"])
    all_failures.extend(fred_info["failures"])
    all_failures.extend(edgar_info["failures"])

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "overall_status": "PASS" if len(all_failures) == 0 else "FAIL",
        "failure_count": len(all_failures),
        "failures": all_failures,
        "environment": env_info,
        "universe_metadata": {
            "primary_count": len(primary_tickers),
            "primary_peer_clusters": int(primary_df["peer_cluster"].nunique()),
            "primary_gics_sectors": int(primary_df["gics_sector"].nunique()),
            "stress_count": len(stress_tickers),
            "combined_pooled_count": len(primary_tickers) + len(stress_tickers),
        },
        "equities_yfinance": equities_info,
        "macro_fred": fred_info,
        "sec_edgar": edgar_info,
    }

    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"STATUS: {report['overall_status']} | FAILURES: {report['failure_count']}")
    print(f"ENV: {env_info['python_executable']} (in_good_game={env_info['in_good_game_env']})")
    print(f"GPU: {env_info['gpu'].get('name')} | VRAM: {env_info['gpu'].get('vram_mib')} MiB | CUDA Driver: {env_info['gpu'].get('cuda_driver_version')}")
    print(
        "EQUITIES: "
        f"primary={equities_info['counts']['primary_ok']}/{equities_info['counts']['primary_expected']}, "
        f"stress={equities_info['counts']['stress_ok']}/{equities_info['counts']['stress_expected']}, "
        f"benchmarks={equities_info['counts']['benchmarks_ok']}/{equities_info['counts']['benchmarks_expected']} "
        f"({equities_info['global_date_min']} -> {equities_info['global_date_max']})"
    )
    print(f"FRED: {fred_info['ok_count']}/{fred_info['expected']} series OK")
    print(f"SEC EDGAR: ok={edgar_info['ok']} (company_tickers, submissions, companyfacts)")
    if all_failures:
        print("FAILURES:", all_failures)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
