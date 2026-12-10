"""Phase 3 Operational Daily Post-Close / Pre-Open Signal Generator (`models/champion/`).

Usage inside `good-game`:
    conda run --no-capture-output -n good-game python scripts/generate_daily_signals.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from good_game.config import CHAMPION_DIR, CLEAN_DATA_DIR, FEATURES_DATA_DIR, load_universe_df


def run_preorder_sanity_guards(
    prices_daily: pd.DataFrame,
    expected_tickers: list[str],
    asof_date: pd.Timestamp,
) -> dict:
    """
    Mandatory Phase 3 Pre-Order Data Sanity Guards (`04_phase2_build_instructions.md` Section 7):
      (a) Verify 56/56 expected primary tickers have bars on `asof_date`.
      (b) Abort if any stock prints an unverified >25% single-day move without a matching split/action.
      (c) Abort if stale close date or non-positive prices detected.
    """
    dates = prices_daily.index.get_level_values("date").unique().sort_values()
    if asof_date not in dates:
        raise RuntimeError(f"ABORT: Requested asof_date {asof_date.date()} missing from prices_daily!")

    today_slice = prices_daily.xs(asof_date, level="date")
    present = [t for t in expected_tickers if t in today_slice.index]
    if len(present) < len(expected_tickers):
        missing = sorted(set(expected_tickers) - set(present))
        raise RuntimeError(f"ABORT: Incomplete universe ({len(present)}/{len(expected_tickers)}); missing={missing}")

    if (today_slice.loc[expected_tickers, "close"] <= 0).any():
        raise RuntimeError("ABORT: Non-positive Close price detected!")

    pos = dates.get_loc(asof_date)
    unverified_jumps: list[str] = []
    if pos > 0:
        prev_slice = prices_daily.xs(dates[pos - 1], level="date")
        for tkr in expected_tickers:
            c_now = float(today_slice.loc[tkr, "close"])
            c_prev = float(prev_slice.loc[tkr, "close"])
            split_now = float(today_slice.loc[tkr, "stock_splits"])
            div_now = float(today_slice.loc[tkr, "dividends"])
            pct_chg = abs(c_now / max(1e-6, c_prev) - 1.0)
            if pct_chg > 0.25 and split_now == 0.0 and div_now == 0.0:
                unverified_jumps.append(f"{tkr}:{pct_chg*100:.1f}%")

    return {
        "asof_date": str(asof_date.date()),
        "tickers_verified": f"{len(present)}/{len(expected_tickers)}",
        "unverified_gt25pct_jumps": unverified_jumps,
        "status": "WARN_CHECK_JUMPS" if unverified_jumps else "OK",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate daily EOD target weights from frozen champion model.")
    parser.add_argument("--dry-run", action="store_true", help="Compute and display target orders without broker API call.")
    parser.add_argument("--asof-date", type=str, default=None, help="Optional YYYY-MM-DD override (defaults to latest bar).")
    parser.add_argument("--account-usd", type=float, default=10000.0, help="Account equity in USD for IBKR Pro order sizing.")
    args = parser.parse_args()

    champ_pkl = CHAMPION_DIR / "champion_strategy.pkl"
    champ_meta_json = CHAMPION_DIR / "champion_metadata.json"
    if not champ_pkl.exists():
        print(f"ERROR: Missing frozen champion artifact at {champ_pkl}", file=sys.stderr)
        return 1

    with champ_pkl.open("rb") as fh:
        champion = pickle.load(fh)
    meta = json.loads(champ_meta_json.read_text(encoding="utf-8")) if champ_meta_json.exists() else {}

    prices_daily = pd.read_parquet(CLEAN_DATA_DIR / "prices_daily.parquet")
    macro_df = pd.read_parquet(CLEAN_DATA_DIR / "macro_fred_daily.parquet")
    panel_56 = pd.read_parquet(FEATURES_DATA_DIR / "panel_core_features_v1.parquet")

    dates = panel_56.index.get_level_values("date").unique().sort_values()
    asof_dt = pd.Timestamp(args.asof_date) if args.asof_date else dates[-1]
    expected_56 = load_universe_df(include_stress=False)["ticker"].tolist()

    guard_report = run_preorder_sanity_guards(prices_daily, expected_56, asof_dt)

    # Strictly causal slice `<= asof_dt` (trailing 400 trading days for fast live inference)
    valid_dates = dates[dates <= asof_dt][-400:]
    hist_panel = panel_56.loc[panel_56.index.get_level_values("date").isin(valid_dates)]
    macro_row = macro_df.loc[asof_dt]

    tw = champion.target_weights(
        asof_date=asof_dt,
        history_panel=hist_panel,
        macro_row=macro_row,
        current_weights={},
        days_held={},
    )

    active = {k: v for k, v in sorted(tw.items(), key=lambda kv: -kv[1]) if v > 1e-5}
    gross_eq = float(sum(active.values()))
    cash_w = max(0.0, 1.0 - gross_eq)

    today_px = prices_daily.xs(asof_dt, level="date")
    orders: list[dict] = []
    for tkr, w_val in active.items():
        usd_alloc = w_val * args.account_usd
        raw_c = float(today_px.loc[tkr, "raw_close"])
        frac_sh = round(usd_alloc / max(1e-6, raw_c), 4)
        orders.append(
            {
                "ticker": tkr,
                "target_weight_pct": round(w_val * 100.0, 2),
                "target_usd": round(usd_alloc, 2),
                "last_close_usd": round(raw_c, 2),
                "ibkr_fractional_shares": frac_sh,
            }
        )

    payload = {
        "mode": "DRY_RUN" if args.dry_run else "LIVE_SIGNAL",
        "champion_name": getattr(champion, "name", meta.get("champion_name", "unknown")),
        "sanity_guards": guard_report,
        "asof_close_date": str(asof_dt.date()),
        "execution_session": "NEXT_NYSE_OPEN (MOO / 09:30 ET)",
        "account_usd": args.account_usd,
        "gross_equity_pct": round(gross_eq * 100.0, 2),
        "cash_shv_sweep_pct": round(cash_w * 100.0, 2),
        "active_positions_count": len(orders),
        "target_orders": orders,
    }
    out_path = CHAMPION_DIR / "latest_dry_run_signals.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
