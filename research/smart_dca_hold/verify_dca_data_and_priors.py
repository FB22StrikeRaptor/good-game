"""Pre-OOS (1995-2021) Data, Dividend-Event, SEC EDGAR XBRL & IBKR Fee Audit for Track B (`smart_dca_hold`).

STRICT ANTI-SNOOPING HYGIENE:
  - Hard-caps ALL market, benchmark, macro, and SEC EDGAR point-in-time data at `2021-12-31`.
  - Zero `2022-01-03 -> 2026-12-08` Final-OOS bars or events are ever inspected, summarized, or used
    for threshold/prior selection.
  - All forward-horizon empirical priors on `Dev (2000-2017)` strictly purge the final `H` trading days
    prior to `2018-01-02` so zero `Val (2018-2021)` outcomes leak into `Dev` priors.

Execute exclusively inside Conda `good-game`:
    C:\\Users\\Saulius\\anaconda3\\envs\\good-game\\python.exe research/smart_dca_hold/verify_dca_data_and_priors.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from scipy import optimize
import torch

# Ensure `src/` is importable without mutating environment packages
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from good_game.config import (
    CLEAN_DATA_DIR,
    PREDECESSOR_SEC_CIKS,
    RAW_DATA_DIR,
    SEC_HEADERS,
    SIX_STOCK_ANCHOR,
    load_universe_df,
    to_ns_naive_index,
)
from good_game.data.download_edgar import compute_pit_available_dates, fetch_company_ticker_cik_map

PRE_OOS_MAX_DATE = pd.Timestamp("2021-12-31")
DEV_START_DATE = pd.Timestamp("2000-01-03")
DEV_END_DATE = pd.Timestamp("2017-12-29")
VAL_START_DATE = pd.Timestamp("2018-01-02")
VAL_END_DATE = pd.Timestamp("2021-12-31")

OUT_DIR = REPO_ROOT / "research" / "smart_dca_hold"
COMPANYFACTS_DIR = RAW_DATA_DIR / "edgar" / "companyfacts"

# Focused 20-stock Ultra-Stable Dividend Kings / Compounders subset selected strictly on pre-2000 business longevity
CORE_KINGS_20 = [
    "KO", "PEP",          # Beverages
    "PG", "CL", "KMB",    # Household & Personal Care
    "WMT", "COST", "MCD", "HD", "LOW",  # Defensive Retail, QSR & Home Duopoly
    "JNJ", "ABT", "BDX",  # Healthcare & MedTech
    "ITW", "EMR", "GPC", "GWW",  # Multi-Industrial & MRO Distribution
    "SHW",                # Coatings
    "ADP",                # Payroll & Enterprise Services
    "AFL",                # Insurance
]


def compute_xirr(dates: list[pd.Timestamp] | np.ndarray, cashflows: list[float] | np.ndarray) -> float:
    """
    Exact dated Money-Weighted Internal Rate of Return (XIRR):
       Cash contributions INTO the account are NEGATIVE; terminal liquidation value is POSITIVE.
       Solves sum_k CF_k / (1 + r)^((t_k - t_0)/365.25) = 0.
    """
    dt_arr = pd.to_datetime(dates)
    cf_arr = np.asarray(cashflows, dtype=np.float64)
    if len(cf_arr) < 2 or not (np.any(cf_arr < 0) and np.any(cf_arr > 0)):
        return float("nan")
    years = (dt_arr - dt_arr[0]).days.to_numpy(dtype=np.float64) / 365.25

    def npv(rate: float) -> float:
        if rate <= -0.9999:
            return 1e18
        return float(np.sum(cf_arr / np.power(1.0 + rate, years)))

    try:
        return float(optimize.brentq(npv, -0.95, 10.0, xtol=1e-10, maxiter=300))
    except Exception:
        return float("nan")


def ibkr_order_fee_and_slip(
    trade_usd: float,
    share_price: float = 100.0,
    plan: str = "tiered",
    slippage_bps: float = 2.5,
    apply_one_pct_cap: bool = True,
) -> tuple[float, float]:
    """Compute exact IBKR Pro commission and slippage for a single equity/ETF order."""
    if trade_usd <= 1e-9:
        return 0.0, 0.0
    shares = trade_usd / max(share_price, 1e-6)
    if plan == "tiered":
        raw_comm = max(0.35, 0.0035 * shares) + max(0.01, 0.0020 * shares)
    elif plan == "fixed":
        raw_comm = max(1.00, 0.0050 * shares)
    elif plan == "uncapped_min35":
        raw_comm = max(0.35, 0.0035 * shares)
    else:
        raise ValueError(f"Unknown plan: {plan}")

    comm = min(0.01 * trade_usd, raw_comm) if apply_one_pct_cap else raw_comm
    slip = trade_usd * (slippage_bps / 10000.0)
    return float(comm), float(slip)


def audit_environment_and_repo_preservation() -> dict[str, Any]:
    assert "good-game" in sys.executable.lower(), (
        f"Must execute inside Conda `good-game`, got: {sys.executable}"
    )
    assert torch.cuda.is_available() and "+cu" in torch.__version__, (
        f"CUDA wheel missing or unavailable: {torch.__version__}"
    )
    x = torch.randn(512, 512, device="cuda", dtype=torch.float32)
    y_sum = float((x @ x).sum().item())

    required_intact = [
        REPO_ROOT / "research" / "00_master_blueprint.md",
        REPO_ROOT / "research" / "04_phase2_build_instructions.md",
        REPO_ROOT / "reports" / "final_phase2_evaluation.md",
        REPO_ROOT / "experiments" / "registry.jsonl",
        REPO_ROOT / "models" / "champion" / "champion_metadata.json",
    ]
    missing = [str(p) for p in required_intact if not p.exists()]
    assert not missing, f"Phase 1/2 files missing: {missing}"

    return {
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu_capability": list(torch.cuda.get_device_capability(0)),
        "gpu_vram_mib": int(torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)),
        "cuda_matmul_checksum": round(y_sum, 3),
        "phase1_phase2_artifacts_intact": True,
    }


def load_strict_pre_oos_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    prices = pd.read_parquet(CLEAN_DATA_DIR / "prices_daily.parquet")
    prices = prices.loc[prices.index.get_level_values("date") <= PRE_OOS_MAX_DATE].copy()

    benchmarks = pd.read_parquet(CLEAN_DATA_DIR / "benchmarks_daily.parquet")
    benchmarks = benchmarks.loc[benchmarks.index <= PRE_OOS_MAX_DATE].copy()

    macro = pd.read_parquet(CLEAN_DATA_DIR / "macro_fred_daily.parquet")
    macro = macro.loc[macro.index <= PRE_OOS_MAX_DATE].copy()

    edgar = pd.read_parquet(CLEAN_DATA_DIR / "edgar_pit_events.parquet")
    edgar = edgar.loc[
        (edgar["pit_date"] <= PRE_OOS_MAX_DATE) & (edgar["filing_date"] <= PRE_OOS_MAX_DATE)
    ].copy()

    assert prices.index.get_level_values("date").max() == PRE_OOS_MAX_DATE
    assert benchmarks.index.max() == PRE_OOS_MAX_DATE
    assert macro.index.max() == PRE_OOS_MAX_DATE
    assert edgar["pit_date"].max() <= PRE_OOS_MAX_DATE
    return prices, benchmarks, macro, edgar


def audit_ibkr_ticket_drag_and_shv_sweep() -> dict[str, Any]:
    """
    Verify IBKR `$0.35` commission drag across monthly ticket counts (1, 2, 3, 6, 20, 56 orders/mo)
    on `$500.00/month` deposits + `SHV` cash-sweep round-trip break-even math.
    """
    monthly_deposit = 500.0
    ticket_counts = [1, 2, 3, 6, 20, 56]
    rows: list[dict[str, Any]] = []

    # Also compute 20-year (240 months, $120,000 paid-in) terminal wealth erosion at 9.5% gross annual return
    n_months = 240
    gross_m_ret = (1.0 + 0.095) ** (1.0 / 12.0) - 1.0
    wealth_zero_fee = sum(monthly_deposit * ((1.0 + gross_m_ret) ** (n_months - m)) for m in range(n_months))

    for k in ticket_counts:
        per_order_usd = monthly_deposit / k
        # 1. Pure $0.35 minimum ticket math (un-capped reference)
        uncapped_35_fee = sum(ibkr_order_fee_and_slip(per_order_usd, plan="uncapped_min35", apply_one_pct_cap=False)[0] for _ in range(k))
        # 2. Exact IBKR Pro Tiered (with 1% max trade value cap + passthrough + 2.5 bps half-spread)
        tiered_comm, tiered_slip = 0.0, 0.0
        fixed_comm = 0.0
        for _ in range(k):
            c_t, s_t = ibkr_order_fee_and_slip(per_order_usd, share_price=100.0, plan="tiered", apply_one_pct_cap=True)
            c_f, _ = ibkr_order_fee_and_slip(per_order_usd, share_price=100.0, plan="fixed", apply_one_pct_cap=True)
            tiered_comm += c_t
            tiered_slip += s_t
            fixed_comm += c_f

        tiered_total_friction = tiered_comm + tiered_slip
        net_invested_tiered = monthly_deposit - tiered_total_friction
        net_invested_uncapped35 = monthly_deposit - (uncapped_35_fee + tiered_slip)

        wealth_tiered = sum(net_invested_tiered * ((1.0 + gross_m_ret) ** (n_months - m)) for m in range(n_months))
        wealth_uncapped35 = sum(net_invested_uncapped35 * ((1.0 + gross_m_ret) ** (n_months - m)) for m in range(n_months))

        rows.append(
            {
                "monthly_orders_k": k,
                "order_size_usd": round(per_order_usd, 2),
                "uncapped_min35_fee_usd": round(uncapped_35_fee, 2),
                "uncapped_min35_pct_of_500": round(uncapped_35_fee / monthly_deposit * 100.0, 3),
                "ibkr_tiered_capped_comm_usd": round(tiered_comm, 2),
                "ibkr_slippage_2_5bps_usd": round(tiered_slip, 3),
                "ibkr_tiered_total_entry_friction_usd": round(tiered_total_friction, 3),
                "ibkr_tiered_total_entry_friction_pct": round(tiered_total_friction / monthly_deposit * 100.0, 3),
                "ibkr_fixed_capped_comm_usd": round(fixed_comm, 2),
                "compounded_20yr_wealth_lost_tiered_usd": round(wealth_zero_fee - wealth_tiered, 2),
                "compounded_20yr_wealth_lost_uncapped35_usd": round(wealth_zero_fee - wealth_uncapped35, 2),
            }
        )

    # SHV round-trip sweep breakeven holding days on $500 vs $2,000 across T-bill regimes
    shv_breakeven: list[dict[str, Any]] = []
    for tranche_usd in (500.0, 1000.0, 2500.0):
        c_in, s_in = ibkr_order_fee_and_slip(tranche_usd, share_price=110.0, plan="tiered", slippage_bps=1.0)
        rt_cost = 2.0 * (c_in + s_in)
        for dtb3_pct in (0.15, 1.00, 2.50, 5.00):
            net_ann_rate = max(0.0, (dtb3_pct - 0.09) / 100.0)
            daily_int = tranche_usd * net_ann_rate / 252.0
            be_days = float("inf") if daily_int <= 1e-9 else float(np.ceil(rt_cost / daily_int))
            shv_breakeven.append(
                {
                    "tranche_usd": tranche_usd,
                    "dtb3_pct": dtb3_pct,
                    "shv_roundtrip_ticket_and_spread_usd": round(rt_cost, 3),
                    "daily_net_interest_usd": round(daily_int, 4),
                    "breakeven_trading_days": be_days if np.isfinite(be_days) else None,
                }
            )

    return {
        "monthly_500_ticket_sweep": rows,
        "zero_fee_20yr_reference_wealth_usd": round(wealth_zero_fee, 2),
        "shv_sweep_breakeven_matrix": shv_breakeven,
    }


def audit_dividend_cuts_freezes_and_jitter(prices: pd.DataFrame, uni_71: pd.DataFrame) -> dict[str, Any]:
    """
    Audit pre-2022 (`1995-2021`) dividend cuts, omissions, stealth freezes, and rolling-252d calendar jitter
    across all 56 primary and 15 fallen/stress blue-chips.
    """
    reg_div = prices["regular_div"].unstack("ticker").sort_index()
    close = prices["close"].unstack("ticker").sort_index()
    adj_close = prices["adj_close"].unstack("ticker").sort_index()
    splits = prices["stock_splits"].unstack("ticker").sort_index()
    spinoff_flag = prices["is_spinoff_div"].unstack("ticker").sort_index()

    eval_mask = reg_div.index >= DEV_START_DATE

    # 1. Demonstrate why naive `rolling(252).sum()` produces false dividend-cut alarms due to ex-date jitter
    roll252 = reg_div.rolling(252, min_periods=252).sum()
    yoy_roll252 = roll252 / roll252.shift(252) - 1.0
    naive_false_alarms_anchor6: dict[str, int] = {}
    for sym in SIX_STOCK_ANCHOR:
        # Count days in 2000-2021 where naive rolling-252d sum dropped > 18% YoY on Anchor6 Kings!
        drops = int((yoy_roll252.loc[eval_mask, sym] < -0.18).sum())
        naive_false_alarms_anchor6[sym] = drops

    # 2. Event-based Point-in-Time Regular Dividend State Machine per ticker
    group_map = uni_71.set_index("ticker")["universe_group"].to_dict()
    cut_events: list[dict[str, Any]] = []
    omission_events: list[dict[str, Any]] = []
    freeze_events: list[dict[str, Any]] = []

    dates = reg_div.index
    for sym in uni_71["ticker"].tolist():
        s_div = reg_div[sym].to_numpy(dtype=np.float64)
        s_cl = close[sym].to_numpy(dtype=np.float64)
        s_ac = adj_close[sym].to_numpy(dtype=np.float64)
        s_sp = splits[sym].to_numpy(dtype=np.float64)
        s_spin = spinoff_flag[sym].to_numpy(dtype=bool)

        sma200 = pd.Series(s_ac, index=dates).rolling(200, min_periods=200).mean().to_numpy()
        high756 = pd.Series(s_ac, index=dates).rolling(756, min_periods=252).max().to_numpy()

        # Consolidate sub-payments within 5 trading days into single declaration events
        events: list[tuple[int, float]] = []
        last_ev_idx = -999
        in_omission = False
        in_freeze = False
        last_hike_idx = -1
        running_max_div = 0.0

        for t in range(len(dates)):
            d_val = s_div[t]
            if d_val > 0.0:
                if events and (t - events[-1][0] <= 5):
                    # Same week split-record adjustment: accumulate
                    events[-1] = (t, events[-1][1] + d_val)
                else:
                    events.append((t, d_val))
                    if len(events) >= 5:
                        prev_1 = events[-2][1]
                        prev_4 = events[-5][1]
                        ref_div = min(prev_1, prev_4)  # Robust against one-off special <5% bumps!
                        # Check if a corporate spinoff/split occurred between prev_1 and t
                        had_recent_spinoff = bool(
                            np.any(s_spin[max(0, events[-2][0]) : t + 1])
                            or np.any((s_sp[max(0, events[-2][0]) : t + 1] > 0) & (s_sp[max(0, events[-2][0]) : t + 1] != 1.0))
                        )
                        if dates[t] >= DEV_START_DATE and ref_div > 1e-6 and (d_val < 0.85 * ref_div):
                            cut_events.append(
                                {
                                    "ticker": sym,
                                    "group": group_map[sym],
                                    "date": str(dates[t].date()),
                                    "new_div": round(float(d_val), 5),
                                    "prior_ref_div": round(float(ref_div), 5),
                                    "pct_change": round((d_val / ref_div - 1.0) * 100.0, 2),
                                    "recent_spinoff_or_split": had_recent_spinoff,
                                    "below_sma200": bool(s_ac[t] < sma200[t]) if np.isfinite(sma200[t]) else False,
                                    "dd_756d_pct": round((s_ac[t] / high756[t] - 1.0) * 100.0, 2) if high756[t] > 0 else 0.0,
                                }
                            )
                    if d_val > running_max_div * 1.005:
                        running_max_div = d_val
                        last_hike_idx = t
                        in_freeze = False
                last_ev_idx = t
                in_omission = False

            # Check Dividend Omission (> 140 trading days without regular div after >= 4 regular payments)
            if dates[t] >= DEV_START_DATE and len(events) >= 4 and not in_omission:
                if (t - last_ev_idx) > 140:
                    in_omission = True
                    omission_events.append(
                        {
                            "ticker": sym,
                            "group": group_map[sym],
                            "pit_trigger_date": str(dates[t].date()),
                            "days_since_last_div": int(t - last_ev_idx),
                            "below_sma200": bool(s_ac[t] < sma200[t]) if np.isfinite(sma200[t]) else False,
                            "dd_756d_pct": round((s_ac[t] / high756[t] - 1.0) * 100.0, 2) if high756[t] > 0 else 0.0,
                        }
                    )

            # Check Extended Dividend Freeze (> 380 trading days = ~6 quarters since last hike)
            if dates[t] >= DEV_START_DATE and last_hike_idx >= 0 and not in_freeze and not in_omission:
                if (t - last_hike_idx) == 380:
                    in_freeze = True
                    freeze_events.append(
                        {
                            "ticker": sym,
                            "group": group_map[sym],
                            "pit_freeze_date": str(dates[t].date()),
                            "below_sma200": bool(s_ac[t] < sma200[t]) if np.isfinite(sma200[t]) else False,
                            "dd_756d_pct": round((s_ac[t] / high756[t] - 1.0) * 100.0, 2) if high756[t] > 0 else 0.0,
                        }
                    )

    prim_cuts_non_spin = [c for c in cut_events if c["group"] == "primary" and not c["recent_spinoff_or_split"]]
    stress_cuts = [c for c in cut_events if c["group"] == "stress"]
    stress_omissions = [o for o in omission_events if o["group"] == "stress"]

    # 3. Cadence-Adaptive & Stub-Cleaned Point-in-Time Dividend Cut / Omission Detector
    #    Solves: (a) rights-redemption penny stubs (`MDT $0.001`, `XOM $0.01`),
    #            (b) Annual/Semi-Annual -> Quarterly cadence upgrades (`MCD 2008`, `CTAS 2021`, `FAST 2013`),
    #            (c) One-off <5% supplemental specials (`FAST 2012`), and
    #            (d) Spinoff split re-basings (`ABT 2013`, `SPGI 2005`).
    clean_pit_cuts: list[dict[str, Any]] = []
    clean_pit_omissions: list[dict[str, Any]] = []

    for sym in uni_71["ticker"].tolist():
        s_div = reg_div[sym].to_numpy(dtype=np.float64)
        s_ac = adj_close[sym].to_numpy(dtype=np.float64)
        s_sp = splits[sym].to_numpy(dtype=np.float64)
        s_spin = spinoff_flag[sym].to_numpy(dtype=bool)
        sma200 = pd.Series(s_ac, index=dates).rolling(200, min_periods=200).mean().to_numpy()
        high756 = pd.Series(s_ac, index=dates).rolling(756, min_periods=252).max().to_numpy()

        reg_events: list[tuple[int, float]] = []
        omission_active = False

        for t in range(len(dates)):
            d_val = s_div[t]
            if d_val > 0.0:
                # Filter rights-redemption / micro-stub (< 12% of trailing median regular payment)
                if len(reg_events) >= 3:
                    recent_med = float(np.median([x[1] for x in reg_events[-4:]]))
                    if d_val < 0.12 * recent_med:
                        continue
                if reg_events and (t - reg_events[-1][0] <= 5):
                    reg_events[-1] = (t, reg_events[-1][1] + d_val)
                else:
                    reg_events.append((t, d_val))
                    if len(reg_events) >= 4 and dates[t] >= DEV_START_DATE:
                        # Infer current spacing vs historical spacing to detect Annual/Semi -> Quarterly upgrades
                        dt_cur = t - reg_events[-2][0]
                        prev_gaps = [reg_events[k][0] - reg_events[k - 1][0] for k in range(max(1, len(reg_events) - 4), len(reg_events) - 1)]
                        med_prev_gap = float(np.median(prev_gaps)) if prev_gaps else float(dt_cur)

                        def _freq_mult(gap_days: float) -> float:
                            if gap_days <= 85:
                                return 4.0
                            if gap_days <= 165:
                                return 2.0
                            return 1.0

                        m_now = _freq_mult(float(dt_cur))
                        m_prev = _freq_mult(med_prev_gap)
                        ann_now = d_val * m_now
                        # Use median of prior 3 annualized regular payments so a 1-time supplemental special doesn't fake a cut
                        prior_anns = []
                        for k_idx in range(len(reg_events) - 4, len(reg_events) - 1):
                            g_k = (reg_events[k_idx][0] - reg_events[k_idx - 1][0]) if k_idx >= 1 else med_prev_gap
                            prior_anns.append(reg_events[k_idx][1] * _freq_mult(float(g_k)))
                        ref_ann = float(np.median(prior_anns)) if prior_anns else (reg_events[-2][1] * m_prev)

                        # Check corporate split/spinoff in trailing 90 trading days
                        win_start = max(0, t - 90)
                        had_corp_action = bool(
                            np.any(s_spin[win_start : t + 1])
                            or np.any((s_sp[win_start : t + 1] > 0) & (s_sp[win_start : t + 1] != 1.0))
                        )

                        if not had_corp_action and ref_ann > 1e-6 and (ann_now < 0.85 * ref_ann):
                            clean_pit_cuts.append(
                                {
                                    "ticker": sym,
                                    "group": group_map[sym],
                                    "date": str(dates[t].date()),
                                    "ann_div_now": round(ann_now, 4),
                                    "ann_div_ref": round(ref_ann, 4),
                                    "pct_change_ann": round((ann_now / ref_ann - 1.0) * 100.0, 2),
                                    "below_sma200": bool(s_ac[t] < sma200[t]) if np.isfinite(sma200[t]) else False,
                                    "dd_756d_pct": round((s_ac[t] / high756[t] - 1.0) * 100.0, 2) if high756[t] > 0 else 0.0,
                                }
                            )
                omission_active = False

            # Cadence-adaptive omission detector: trigger when elapsed days > 1.85 * median_gap + 25
            if dates[t] >= DEV_START_DATE and len(reg_events) >= 4 and not omission_active:
                gaps = [reg_events[k][0] - reg_events[k - 1][0] for k in range(max(1, len(reg_events) - 4), len(reg_events))]
                med_gap = float(np.median(gaps))
                omission_thresh = int(max(135.0, 1.85 * med_gap + 25.0))
                if (t - reg_events[-1][0]) > omission_thresh:
                    omission_active = True
                    clean_pit_omissions.append(
                        {
                            "ticker": sym,
                            "group": group_map[sym],
                            "pit_trigger_date": str(dates[t].date()),
                            "days_since_last_div": int(t - reg_events[-1][0]),
                            "expected_med_gap_days": round(med_gap, 1),
                            "below_sma200": bool(s_ac[t] < sma200[t]) if np.isfinite(sma200[t]) else False,
                            "dd_756d_pct": round((s_ac[t] / high756[t] - 1.0) * 100.0, 2) if high756[t] > 0 else 0.0,
                        }
                    )

    return {
        "naive_rolling252_false_cut_days_on_anchor6_2000_2021": naive_false_alarms_anchor6,
        "raw_uncleaned_event_cuts_count": len(cut_events),
        "cadence_and_stub_cleaned_pit_cuts_2000_2021": clean_pit_cuts,
        "cadence_and_stub_cleaned_primary_cuts_2000_2021": [c for c in clean_pit_cuts if c["group"] == "primary"],
        "cadence_and_stub_cleaned_stress_cuts_2000_2021": [c for c in clean_pit_cuts if c["group"] == "stress"],
        "cadence_adaptive_pit_omissions_2000_2021": clean_pit_omissions,
        "freeze_events_380d_sample_count": len(freeze_events),
        "freeze_with_severe_dd_lt_minus25_and_below_sma200": [
            f for f in freeze_events if f["below_sma200"] and f["dd_756d_pct"] <= -25.0
        ],
    }


def _fetch_or_load_companyfacts(cik: str) -> dict[str, Any] | None:
    COMPANYFACTS_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = COMPANYFACTS_DIR / f"CIK{cik}.json"
    if cache_file.exists():
        txt = cache_file.read_text(encoding="utf-8")
        if txt == "__HTTP_404__":
            return None
        return json.loads(txt)

    url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik}.json"
    for attempt in range(4):
        try:
            time.sleep(0.21 if attempt == 0 else 1.0 * attempt)
            resp = requests.get(url, headers=SEC_HEADERS, timeout=30)
            if resp.status_code == 404:
                cache_file.write_text("__HTTP_404__", encoding="utf-8")
                return None
            resp.raise_for_status()
            cache_file.write_text(resp.text, encoding="utf-8")
            return resp.json()
        except Exception:
            if attempt == 3:
                return None
    return None


def _extract_annual_concept_pit_series(
    facts_list: list[dict[str, Any]],
    concepts: list[str],
    unit_keys: list[str],
    nyse_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Extract strictly pre-OOS (`pit_date <= 2021-12-31`) 10-K / annual full-year facts across stitched CIKs.
    """
    rows: list[dict[str, Any]] = []
    for fjson in facts_list:
        tax_map = fjson.get("facts", {})
        for tax_name in ("us-gaap", "ifrs-full"):
            tblock = tax_map.get(tax_name, {})
            for concept in concepts:
                c_obj = tblock.get(concept)
                if not c_obj:
                    continue
                units = c_obj.get("units", {})
                for u_key in unit_keys:
                    if u_key not in units:
                        continue
                    for item in units[u_key]:
                        form = str(item.get("form", ""))
                        if form not in ("10-K", "10-K/A", "20-F", "40-F"):
                            continue
                        filed = item.get("filed")
                        end_dt = item.get("end")
                        start_dt = item.get("start")
                        val = item.get("val")
                        if not filed or not end_dt or val is None:
                            continue
                        if filed > "2021-12-31":
                            continue
                        # For flow items with start_dt, keep ~annual spans (330..380 calendar days)
                        if start_dt is not None:
                            span_days = (pd.Timestamp(end_dt) - pd.Timestamp(start_dt)).days
                            if not (320 <= span_days <= 385):
                                continue
                        rows.append(
                            {
                                "filed": pd.Timestamp(filed),
                                "end": pd.Timestamp(end_dt),
                                "val": float(val),
                                "concept_rank": concepts.index(concept),
                            }
                        )
    if not rows:
        return pd.DataFrame(columns=["pit_date", "end", "val"])

    df = pd.DataFrame(rows)
    df["pit_date"] = compute_pit_available_dates(df["filed"], nyse_dates)
    df = df.loc[df["pit_date"].notna() & (df["pit_date"] <= PRE_OOS_MAX_DATE)].copy()
    if df.empty:
        return pd.DataFrame(columns=["pit_date", "end", "val"])

    # Deduplicate by (pit_date, end) preferring highest-priority concept and latest end period
    df = df.sort_values(["pit_date", "end", "concept_rank"], ascending=[True, False, True])
    df = df.drop_duplicates(subset=["pit_date"], keep="first").sort_values("pit_date").reset_index(drop=True)
    return df[["pit_date", "end", "val"]]


def audit_edgar_companyfacts_pre_oos(
    nyse_dates: pd.DatetimeIndex,
    uni_71: pd.DataFrame,
) -> dict[str, Any]:
    """
    Audit free point-in-time SEC EDGAR `companyfacts` XBRL fundamentals (`2009-07 -> 2021-12-31`,
    strictly `filingDate + 1 NYSE trading day`) across all 71 tickers.
    """
    cik_map = fetch_company_ticker_cik_map(force=False)

    eps_concepts = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]
    ocf_concepts = [
        "NetCashProvidedByUsedInOperatingActivities",
        "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
    ]
    capex_concepts = [
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
        "AdditionsToPropertyPlantAndEquipment",
    ]
    div_concepts = [
        "PaymentsOfDividendsCommonStock",
        "PaymentsOfDividends",
        "DividendsCommonStockCash",
    ]
    debt_concepts = [
        "LongTermDebtAndCapitalLeaseObligations",
        "LongTermDebtNoncurrent",
        "LongTermDebt",
        "DebtAndCapitalLeaseObligations",
    ]

    check_dates = [pd.Timestamp(f"{yr}-12-31") for yr in (2008, 2009, 2010, 2011, 2013, 2015, 2018, 2021)]
    # Map check_dates to last NYSE date <= check_date
    check_nyse = [nyse_dates[nyse_dates <= d][-1] for d in check_dates]

    cov_by_year: dict[str, dict[str, int]] = {
        str(d.year): {"eps": 0, "ocf": 0, "capex_fcf": 0, "div_paid": 0, "debt": 0}
        for d in check_nyse
    }

    utility_fcf_audit: list[dict[str, Any]] = []
    missing_2021_detail: dict[str, list[str]] = {"eps": [], "ocf": [], "capex_fcf": [], "div_paid": [], "debt": []}
    payout_summary_rows: list[dict[str, Any]] = []

    for _, urow in uni_71.iterrows():
        sym = str(urow["ticker"])
        sector = str(urow["gics_sector"])
        group = str(urow["universe_group"])
        key = sym.upper()
        cik = cik_map.get(key) or cik_map.get(key.replace("-", "."))
        ciks = [cik] + [c for c in PREDECESSOR_SEC_CIKS.get(sym, []) if c != cik]
        facts_payloads = [p for c in ciks if c for p in [_fetch_or_load_companyfacts(c)] if p is not None]

        eps_df = _extract_annual_concept_pit_series(facts_payloads, eps_concepts, ["USD/shares"], nyse_dates)
        ocf_df = _extract_annual_concept_pit_series(facts_payloads, ocf_concepts, ["USD"], nyse_dates)
        cap_df = _extract_annual_concept_pit_series(facts_payloads, capex_concepts, ["USD"], nyse_dates)
        div_df = _extract_annual_concept_pit_series(facts_payloads, div_concepts, ["USD"], nyse_dates)
        dbt_df = _extract_annual_concept_pit_series(facts_payloads, debt_concepts, ["USD"], nyse_dates)

        for d_chk in check_nyse:
            yr_k = str(d_chk.year)
            # Active PIT record within trailing 420 calendar days of check date (not stale >2y)
            def _has_recent(sub: pd.DataFrame) -> tuple[bool, float]:
                s = sub.loc[sub["pit_date"] <= d_chk]
                if s.empty:
                    return False, float("nan")
                last_r = s.iloc[-1]
                if (d_chk - pd.Timestamp(last_r["end"])).days > 550:
                    return False, float("nan")
                return True, float(last_r["val"])

            ok_eps, v_eps = _has_recent(eps_df)
            ok_ocf, v_ocf = _has_recent(ocf_df)
            ok_cap, v_cap = _has_recent(cap_df)
            ok_div, v_div = _has_recent(div_df)
            ok_dbt, v_dbt = _has_recent(dbt_df)

            if ok_eps:
                cov_by_year[yr_k]["eps"] += 1
            elif yr_k == "2021":
                missing_2021_detail["eps"].append(sym)

            if ok_ocf:
                cov_by_year[yr_k]["ocf"] += 1
            elif yr_k == "2021":
                missing_2021_detail["ocf"].append(sym)

            if ok_ocf and ok_cap:
                cov_by_year[yr_k]["capex_fcf"] += 1
            elif yr_k == "2021":
                missing_2021_detail["capex_fcf"].append(sym)

            if ok_div:
                cov_by_year[yr_k]["div_paid"] += 1
            elif yr_k == "2021":
                missing_2021_detail["div_paid"].append(sym)

            if ok_dbt:
                cov_by_year[yr_k]["debt"] += 1
            elif yr_k == "2021":
                missing_2021_detail["debt"].append(sym)

            if yr_k == "2021" and ok_ocf and ok_div:
                fcf_val = (v_ocf - abs(v_cap)) if ok_cap else float("nan")
                ocf_cov = v_ocf / max(abs(v_div), 1.0)
                fcf_cov = fcf_val / max(abs(v_div), 1.0) if np.isfinite(fcf_val) else float("nan")
                payout_summary_rows.append(
                    {
                        "ticker": sym,
                        "group": group,
                        "sector": sector,
                        "ocf_div_coverage_2021": round(ocf_cov, 2),
                        "fcf_div_coverage_2021": round(fcf_cov, 2) if np.isfinite(fcf_cov) else None,
                    }
                )
                if sector == "Utilities":
                    utility_fcf_audit.append(
                        {
                            "ticker": sym,
                            "ocf_usd_m": round(v_ocf / 1e6, 1),
                            "capex_usd_m": round(abs(v_cap) / 1e6, 1) if ok_cap else None,
                            "fcf_usd_m": round(fcf_val / 1e6, 1) if np.isfinite(fcf_val) else None,
                            "div_paid_usd_m": round(abs(v_div) / 1e6, 1),
                            "ocf_covers_div": bool(v_ocf > abs(v_div)),
                            "naive_fcf_covers_div": bool(fcf_val > abs(v_div)) if np.isfinite(fcf_val) else False,
                        }
                    )

    pay_df = pd.DataFrame(payout_summary_rows)
    prim_ocf_med = float(pay_df.loc[pay_df["group"] == "primary", "ocf_div_coverage_2021"].median()) if not pay_df.empty else 0.0
    stress_ocf_med = float(pay_df.loc[pay_df["group"] == "stress", "ocf_div_coverage_2021"].median()) if not pay_df.empty else 0.0

    return {
        "total_tickers_audited": len(uni_71),
        "pit_xbrl_coverage_count_by_year_out_of_71": cov_by_year,
        "missing_in_2021_by_concept": missing_2021_detail,
        "regulated_utilities_fcf_vs_ocf_trap_2021": utility_fcf_audit,
        "median_ocf_dividend_coverage_2021_primary_vs_stress": {
            "primary_median_x": round(prim_ocf_med, 2),
            "stress_median_x": round(stress_ocf_med, 2),
        },
    }


def audit_pre_oos_cohorts_and_dev_priors(
    prices: pd.DataFrame,
    benchmarks: pd.DataFrame,
    macro: pd.DataFrame,
    uni_71: pd.DataFrame,
) -> dict[str, Any]:
    """
    1. Rolling 5-year (60m) and 10-year (120m) Monthly DCA Cohort audit on `2000-2021`
       comparing Blind `SPY` DCA, `Anchor6` DCA, `CoreKings_20` DCA, `EW_56` DCA, `EW_71` DCA,
       and Naive `Save Cash & Wait for -15% SPY Dip` (quantifying cash-drag loss!).
    2. Track B (`$10k + $500/mo`) Day-1 Lump Sum vs 12-Month DCA win rate across rolling 5y/10y cohorts (`2000-2021`).
    3. Strictly purged `Dev (2000-2017)` empirical priors for 3-year (`756d`) forward excess compounding
       conditioned on self-yield percentile, rate spread (`div_yield - DGS10`), dividend health, and stabilization.
    """
    dates = benchmarks.loc[DEV_START_DATE:PRE_OOS_MAX_DATE].index
    spy_tr = benchmarks.loc[dates, "SPY_adj_close"]
    rf_daily = macro.loc[dates, "rf_daily"]

    adj_close = prices["adj_close"].unstack("ticker").reindex(dates)
    close_all = prices["close"].unstack("ticker").sort_index()
    reg_div_all = prices["regular_div"].unstack("ticker").sort_index()
    ac_all = prices["adj_close"].unstack("ticker").sort_index()

    prim_56 = uni_71.loc[uni_71["universe_group"] == "primary", "ticker"].tolist()
    all_71 = uni_71["ticker"].tolist()

    def _basket_tr_index(syms: list[str]) -> pd.Series:
        # Equal-dollar purchase basket index (daily equal-weight total return series for monthly slice purchases)
        rets = adj_close[syms].pct_change().fillna(0.0).mean(axis=1)
        return (1.0 + rets).cumprod() * 100.0

    idx_map = {
        "SPY": spy_tr,
        "Anchor6": _basket_tr_index(SIX_STOCK_ANCHOR),
        "CoreKings_20": _basket_tr_index(CORE_KINGS_20),
        "EW_56": _basket_tr_index(prim_56),
        "EW_71": _basket_tr_index(all_71),
    }

    # First NYSE trading day of each month in 2000-01 .. 2021-12 (264 months)
    ym = pd.Series(dates, index=dates).groupby([dates.year, dates.month]).first().to_numpy()
    month_first_dates = pd.DatetimeIndex(ym)
    assert len(month_first_dates) == 264, f"Expected 264 monthly dates in 2000-2021, got {len(month_first_dates)}"

    spy_dd_full = spy_tr / spy_tr.cummax() - 1.0
    rf_cum = (1.0 + rf_daily).cumprod()

    def _eval_track_a_cohorts(horizon_months: int) -> dict[str, Any]:
        n_cohorts = len(month_first_dates) - horizon_months
        end_wealth: dict[str, list[float]] = {k: [] for k in list(idx_map.keys()) + ["Naive_Wait15PctDip_SPY"]}
        xirrs: dict[str, list[float]] = {k: [] for k in end_wealth}
        dip_avg_cash_pcts: list[float] = []

        for start_m in range(n_cohorts):
            dep_dates = month_first_dates[start_m : start_m + horizon_months]
            # Cohort ends on last NYSE day prior to the (start_m + horizon_months)-th deposit date
            end_dt_bound = month_first_dates[start_m + horizon_months]
            sub_dates = dates[(dates >= dep_dates[0]) & (dates < end_dt_bound)]
            t_end = sub_dates[-1]

            cf_dates = list(dep_dates) + [t_end]
            cf_base = [-500.0] * horizon_months

            for name, s_tr in idx_map.items():
                # Each $500 buys units at dep_date close (less $0.36 1-ticket or 6-ticket proportional fee ignored in pure prior check,
                # wait: include realistic 1-ticket $0.36 on SPY vs 2-ticket $0.72 on baskets for clean realism!)
                fee = 0.36 if name == "SPY" else 0.72
                units = np.sum((500.0 - fee) / s_tr.loc[dep_dates].to_numpy())
                val_end = float(units * s_tr.loc[t_end])
                end_wealth[name].append(val_end)
                xirrs[name].append(compute_xirr(cf_dates, cf_base + [val_end]))

            # Naive "Save Cash in T-Bills & Only Buy SPY When SPY Drawdown <= -15%"
            dep_set = set(dep_dates)
            cash_bal = 0.0
            spy_units = 0.0
            cash_fracs: list[float] = []
            s_arr = spy_tr.loc[sub_dates].to_numpy()
            dd_arr = spy_dd_full.loc[sub_dates].to_numpy()
            rf_arr = rf_daily.loc[sub_dates].to_numpy()

            for k_d, dt_cur in enumerate(sub_dates):
                if k_d > 0:
                    cash_bal *= 1.0 + rf_arr[k_d]
                if dt_cur in dep_set:
                    cash_bal += 500.0
                if dd_arr[k_d] <= -0.15 and cash_bal >= 100.0:
                    invest_amt = max(0.0, cash_bal - 0.36)
                    spy_units += invest_amt / s_arr[k_d]
                    cash_bal = 0.0
                tot_v = cash_bal + spy_units * s_arr[k_d]
                if tot_v > 0:
                    cash_fracs.append(cash_bal / tot_v)

            v_dip = float(cash_bal + spy_units * s_arr[-1])
            end_wealth["Naive_Wait15PctDip_SPY"].append(v_dip)
            xirrs["Naive_Wait15PctDip_SPY"].append(compute_xirr(cf_dates, cf_base + [v_dip]))
            dip_avg_cash_pcts.append(float(np.mean(cash_fracs) * 100.0))

        paid_in = 500.0 * horizon_months
        spy_w = np.array(end_wealth["SPY"])
        summary: dict[str, Any] = {
            "horizon_months": horizon_months,
            "num_cohorts": n_cohorts,
            "paid_in_usd": paid_in,
            "naive_dip_avg_cash_weight_pct": round(float(np.mean(dip_avg_cash_pcts)), 2),
            "strategies": {},
        }
        for k in end_wealth:
            w_arr = np.array(end_wealth[k])
            r_arr = np.array(xirrs[k])
            summary["strategies"][k] = {
                "median_terminal_usd": round(float(np.median(w_arr)), 2),
                "p10_terminal_usd": round(float(np.percentile(w_arr, 10)), 2),
                "median_tvpi": round(float(np.median(w_arr) / paid_in), 3),
                "median_xirr_pct": round(float(np.nanmedian(r_arr) * 100.0), 2),
                "p10_xirr_pct": round(float(np.nanpercentile(r_arr, 10) * 100.0), 2),
                "win_rate_vs_spy_dca_pct": round(float(np.mean(w_arr > spy_w) * 100.0), 2) if k != "SPY" else None,
            }
        return summary

    cohorts_5y = _eval_track_a_cohorts(60)
    cohorts_10y = _eval_track_a_cohorts(120)

    # Track B ($10,000 initial + $500/mo): Day-1 $10k Lump Sum vs 12-Month $10k DCA into SPY across 60m cohorts
    ls_wins = 0
    n_tb = len(month_first_dates) - 60
    for start_m in range(n_tb):
        dep_dates = month_first_dates[start_m : start_m + 60]
        t_end = dates[(dates >= dep_dates[0]) & (dates < month_first_dates[start_m + 60])][-1]
        # Lump Sum: $10,500 on month 0, $500 on months 1..59
        u_ls = (10500.0 - 0.36) / spy_tr.loc[dep_dates[0]] + np.sum(
            (500.0 - 0.36) / spy_tr.loc[dep_dates[1:]].to_numpy()
        )
        w_ls = float(u_ls * spy_tr.loc[t_end])

        # 12m DCA of $10k ($833.33/mo + $500/mo = $1,333.33/mo for first 12m, remaining $10k reserve earning DTB3)
        sub_d = dates[(dates >= dep_dates[0]) & (dates <= t_end)]
        dep_idx_map = {dt: m_i for m_i, dt in enumerate(dep_dates)}
        reserve = 10000.0
        u_12m = 0.0
        s_sub = spy_tr.loc[sub_d].to_numpy()
        rf_sub = rf_daily.loc[sub_d].to_numpy()
        for k_d, dt_cur in enumerate(sub_d):
            if k_d > 0 and reserve > 0:
                reserve *= 1.0 + rf_sub[k_d]
            if dt_cur in dep_idx_map:
                m_i = dep_idx_map[dt_cur]
                tranche = 0.0
                if m_i < 11:
                    tranche = min(reserve, 10000.0 / 12.0)
                    reserve -= tranche
                elif m_i == 11:
                    tranche = reserve
                    reserve = 0.0
                buy_tot = 500.0 + tranche - 0.36
                u_12m += buy_tot / s_sub[k_d]
        w_12m = float(reserve + u_12m * s_sub[-1])
        if w_ls > w_12m:
            ls_wins += 1

    # 3. Strictly Purged `Dev (2000-01-03 -> 2017-12-29)` Long-Horizon Feature Priors (H = 756d -> last train date ~2014-12-30!)
    # Compute 265-day cadence-safe regular dividend yield (`div_yield_clean`), 5y (1260d) rolling yield percentile,
    # DGS10 rate spread, 3y dividend growth, and stabilization on 1995..2017 ONLY!
    dev_slice_all = ac_all.loc[:"2017-12-29"]
    dev_dates_all = dev_slice_all.index
    c_dev = close_all.loc[dev_dates_all, all_71]
    rd_dev = reg_div_all.loc[dev_dates_all, all_71]
    ac_dev = ac_all.loc[dev_dates_all, all_71]
    spy_dev = benchmarks.loc[dev_dates_all, "SPY_adj_close"]
    dgs10_dev = macro.loc[dev_dates_all, "DGS10"] / 100.0

    # 260-day sum capped cleanly vs 252d jitter: use 256-day rolling sum smoothed by 21d median to eliminate 3-vs-5 payment glitches!
    div_ann = rd_dev.rolling(256, min_periods=240).sum().rolling(21, min_periods=1).median()
    div_yield = div_ann / c_dev.clip(lower=1e-4)

    # Rolling 5-year (1260d) empirical percentile of each stock's own dividend yield
    yield_pct_5y = div_yield.rolling(1260, min_periods=504).rank(pct=True)
    # Rate-adjusted equity yield spread over 10Y Treasury
    rate_spread_10y = div_yield.sub(dgs10_dev, axis=0)
    rate_spread_5y_pct = rate_spread_10y.rolling(1260, min_periods=504).rank(pct=True)

    # 3-year dividend growth & cut-free health
    div_3y_growth = div_ann / div_ann.shift(756).replace(0.0, np.nan) - 1.0
    sma20 = ac_dev.rolling(20, min_periods=20).mean()
    sma200 = ac_dev.rolling(200, min_periods=200).mean()
    dd252 = ac_dev / ac_dev.rolling(252, min_periods=200).max() - 1.0
    stabilized = (ac_dev > sma20) & (dd252 <= -0.10) & (dd252 >= -0.45)

    # Forward 3-year (756d) excess total return vs SPY AND vs EW_71 in-universe cross-section,
    # STRICTLY PURGED so t + 756 <= 2017-12-29!
    fwd_3y_stock = ac_dev.shift(-756) / ac_dev - 1.0
    fwd_3y_spy = spy_dev.shift(-756) / spy_dev - 1.0
    fwd_3y_ew71 = fwd_3y_stock.mean(axis=1)
    fwd_3y_excess = fwd_3y_stock.sub(fwd_3y_spy, axis=0)
    fwd_3y_cs_excess = fwd_3y_stock.sub(fwd_3y_ew71, axis=0)
    fwd_3y_impair = (fwd_3y_stock <= -0.30).astype(float)

    valid_eval_dates = dev_dates_all[(dev_dates_all >= DEV_START_DATE) & fwd_3y_spy.notna()]
    assert valid_eval_dates.max() < pd.Timestamp("2015-01-15"), "756d purge prior to 2018-01-02 failed!"

    # Sample monthly dates inside purged Dev window across all 71 stocks (including fallen blue-chips!)
    sample_m_dates = [d for d in month_first_dates if d in set(valid_eval_dates)]
    y_pct_m = yield_pct_5y.loc[sample_m_dates, all_71].to_numpy().ravel()
    rs_pct_m = rate_spread_5y_pct.loc[sample_m_dates, all_71].to_numpy().ravel()
    dg_m = div_3y_growth.loc[sample_m_dates, all_71].to_numpy().ravel()
    stab_m = stabilized.loc[sample_m_dates, all_71].to_numpy().ravel()
    abv200_m = (ac_dev.loc[sample_m_dates, all_71] > sma200.loc[sample_m_dates, all_71]).to_numpy().ravel()
    exc_m = fwd_3y_excess.loc[sample_m_dates, all_71].to_numpy().ravel()
    cs_exc_m = fwd_3y_cs_excess.loc[sample_m_dates, all_71].to_numpy().ravel()
    imp_m = fwd_3y_impair.loc[sample_m_dates, all_71].to_numpy().ravel()

    valid_mask = np.isfinite(y_pct_m) & np.isfinite(rs_pct_m) & np.isfinite(exc_m)

    def _bucket_stats(mask: np.ndarray) -> dict[str, Any]:
        m = mask & valid_mask
        if int(m.sum()) == 0:
            return {"n_obs": 0}
        return {
            "n_obs": int(m.sum()),
            "mean_3y_excess_vs_spy_pct": round(float(np.mean(exc_m[m]) * 100.0), 2),
            "median_3y_excess_vs_spy_pct": round(float(np.median(exc_m[m]) * 100.0), 2),
            "mean_3y_cs_excess_vs_ew71_pct": round(float(np.mean(cs_exc_m[m]) * 100.0), 2),
            "win_rate_vs_spy_3y_pct": round(float(np.mean(exc_m[m] > 0.0) * 100.0), 2),
            "impairment_3y_lt_minus30_pct": round(float(np.mean(imp_m[m]) * 100.0), 2),
        }

    healthy_div = np.isfinite(dg_m) & (dg_m > 0.03)
    broken_or_frozen_div = np.isfinite(dg_m) & (dg_m <= 0.0)

    dev_priors = {
        "purged_dev_train_window": f"{valid_eval_dates.min().date()} -> {valid_eval_dates.max().date()}",
        "unconditional_all71": _bucket_stats(np.ones_like(valid_mask, dtype=bool)),
        "high_self_yield_gt80pct_unfiltered": _bucket_stats(y_pct_m >= 0.80),
        "high_self_yield_gt80pct_WITH_frozen_or_cut_div_TRAP": _bucket_stats((y_pct_m >= 0.80) & broken_or_frozen_div & (~abv200_m)),
        "high_self_and_rate_yield_gt75pct_PLUS_div_growth_PLUS_stabilization": _bucket_stats(
            (y_pct_m >= 0.75) & (rs_pct_m >= 0.65) & healthy_div & stab_m
        ),
        "expensive_low_yield_lt20pct": _bucket_stats(y_pct_m <= 0.20),
    }

    return {
        "track_a_rolling_60m_cohorts_2000_2021": cohorts_5y,
        "track_a_rolling_120m_cohorts_2000_2021": cohorts_10y,
        "track_b_10k_lumpsum_vs_12m_dca_spy_60m_win_rate_pct": round(ls_wins / max(1, n_tb) * 100.0, 2),
        "purged_dev_2000_2014_3y_forward_priors_all71": dev_priors,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    print("[1/5] Auditing Conda `good-game` environment, RTX 5090 CUDA, and Phase 1/2 artifact preservation...")
    env_summary = audit_environment_and_repo_preservation()

    print("[2/5] Loading strictly pre-OOS (`1995-01-03 -> 2021-12-31`) market, macro, and SEC EDGAR datasets...")
    prices, benchmarks, macro, edgar = load_strict_pre_oos_datasets()
    uni_71 = load_universe_df(include_stress=True)
    nyse_dates = to_ns_naive_index(benchmarks.index)

    data_summary = {
        "strict_pre_oos_cutoff_enforced": str(PRE_OOS_MAX_DATE.date()),
        "final_oos_2022_2026_touched": False,
        "nyse_sessions_1995_2021": int(len(nyse_dates)),
        "warmup_sessions_1995_1999": int((nyse_dates < DEV_START_DATE).sum()),
        "dev_sessions_2000_2017": int(((nyse_dates >= DEV_START_DATE) & (nyse_dates <= DEV_END_DATE)).sum()),
        "val_sessions_2018_2021": int(((nyse_dates >= VAL_START_DATE) & (nyse_dates <= VAL_END_DATE)).sum()),
        "primary_tickers_count": int((uni_71["universe_group"] == "primary").sum()),
        "stress_tickers_count": int((uni_71["universe_group"] == "stress").sum()),
        "core_kings_20_tickers": CORE_KINGS_20,
        "anchor_6_tickers": SIX_STOCK_ANCHOR,
        "shv_first_valid_date": str(benchmarks["SHV_close"].first_valid_index().date()),
        "nobl_first_valid_date": str(benchmarks["NOBL_close"].first_valid_index().date()),
        "edgar_pit_filings_le_2021": int(len(edgar)),
    }

    print("[3/5] Auditing IBKR Pro `$0.35` ticket drag across `[1, 2, 3, 6, 20, 56]` monthly orders & SHV sweep...")
    ibkr_audit = audit_ibkr_ticket_drag_and_shv_sweep()

    print("[4/5] Auditing pre-2022 dividend cuts, omissions, stealth freezes, and rolling-252d jitter across 71 stocks...")
    div_audit = audit_dividend_cuts_freezes_and_jitter(prices, uni_71)

    print("[5/5] Auditing point-in-time SEC EDGAR `companyfacts` XBRL (`2009-2021`) & purged Dev cohort priors...")
    xbrl_audit = audit_edgar_companyfacts_pre_oos(nyse_dates, uni_71)
    cohorts_and_priors = audit_pre_oos_cohorts_and_dev_priors(prices, benchmarks, macro, uni_71)

    elapsed_s = round(time.perf_counter() - t0, 2)
    full_report = {
        "audit_script": "research/smart_dca_hold/verify_dca_data_and_priors.py",
        "elapsed_seconds": elapsed_s,
        "environment_and_preservation": env_summary,
        "pre_oos_dataset_summary": data_summary,
        "ibkr_commission_and_shv_sweep_audit": ibkr_audit,
        "dividend_cut_freeze_and_jitter_audit_1995_2021": div_audit,
        "sec_edgar_companyfacts_xbrl_audit_2008_2021": xbrl_audit,
        "pre_oos_rolling_cohorts_and_purged_dev_priors": cohorts_and_priors,
    }

    out_json = OUT_DIR / "verification_summary.json"
    out_json.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"SUCCESS: Wrote {out_json} in {elapsed_s}s (exit code 0).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
