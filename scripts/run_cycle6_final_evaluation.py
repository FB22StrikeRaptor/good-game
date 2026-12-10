"""Cycle 6: Tier 5 Constrained Risk-Budget Ensemble, Full Stress & $10k IBKR Suite, Visual Charts, and ONE-SHOT Final-OOS Unlock.

Strict Scientific Integrity Rule:
  1. Select surviving Sleeve A / B / C winners and estimate constrained inverse-volatility weights
     STRICTLY on `<= 2021-12-31` (`val_2018_2021` & `stitched_2008_2021`).
  2. Freeze ALL hyperparameters & sleeve weights permanently in `models/champion/` BEFORE touching
     a single row of `Final-OOS (2022-01-03 -> 2026-12-08)`.
  3. Unlock `Final-OOS (2022-01-03 -> 2026-12-08)` and `Full WFO (2008-01-02 -> 2026-12-08)` ONCE,
     run the complete stress/tax/$10k-IBKR/anti-overfitting suite, save all PNG figures, and score
     every binding Go / Iterate / Reject gate honestly without post-hoc retuning.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from good_game.backtest.accounting import simulate_integer_share_discretization
from good_game.backtest.engine import BacktestEngine, BacktestResult
from good_game.backtest.ibkr_account_sim import simulate_ibkr_10k_account
from good_game.config import (
    CHAMPION_DIR,
    CLEAN_DATA_DIR,
    CONFIGS_DIR,
    FEATURES_DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
)
from good_game.strategies.base import BaseStrategy
from good_game.strategies.tier0_benchmarks import (
    B0_BuyHold_SingleETF,
    B0_SixStock_BuyHold,
    B1_EW_Rebalanced,
    B2_VT_EW,
    make_single_etf_panel,
)
from good_game.strategies.tier1_classic import (
    T1A_MR_TrendFilter,
    T1B_PeerCluster_RV,
    T1C_DualMom_VolTarget,
    T1D_ResidMom_LowVol,
)
from good_game.strategies.tier2_gbdt import (
    T2A_GBDT_CSRank,
    T2B_MetaLabel_Filter,
    WalkForwardStrategyContainer,
)
from good_game.strategies.tier3_pytorch import (
    ENSEMBLE_SEEDS,
    SequenceWalkForwardContainer,
    T3A_Compact_TCN_GRU,
    T3B_CrossStock_PeerAttn,
)
from good_game.strategies.tier4_ai_nlp_tsfm import (
    T4A_FinBERT_FilingOverlay,
    T4B_Chronos_VolSizer,
)
from good_game.strategies.tier5_ensemble import (
    T5_Orthogonal_Ensemble,
    estimate_constrained_risk_budget_weights,
)
from good_game.validation.overfitting import (
    compute_bootstrap_and_hansen_spa,
    compute_deflated_sharpe_ratio,
    compute_pbo_cscv,
)
from good_game.validation.plotting import (
    plot_10k_ibkr_account_growth,
    plot_cost_and_delay_sensitivity,
    plot_equity_curves_vs_buy_and_hold,
    plot_parameter_stability_heatmaps,
    plot_sleeve_correlation_matrix,
    plot_underwater_drawdowns,
)
from good_game.validation.purged_cv import generate_annual_wfo_splits
from good_game.validation.regimes import compute_six_regime_attribution
from good_game.validation.stress_tests import (
    run_adversarial_delisting_stress,
    run_cost_sensitivity_sweep,
)


def _slice(panel: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    d = panel.index.get_level_values("date")
    return panel.loc[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]


def _extend_tier2_tier3_wfo_2022_2026(
    full_panel_56: pd.DataFrame,
    macro_df: pd.DataFrame,
    t2_2021: dict[str, WalkForwardStrategyContainer],
    t3_2021: dict[str, SequenceWalkForwardContainer],
    best_t2: dict[str, Any],
    best_t3: dict[str, Any],
) -> tuple[dict[str, WalkForwardStrategyContainer], dict[str, SequenceWalkForwardContainer]]:
    """
    Extend frozen Tier 2 & Tier 3 WFO containers to 2022..2026 using strictly expanding pre-Jan-1
    purged training splits and 100% frozen pre-2022 hyperparameters!
    """
    dates = full_panel_56.index.get_level_values("date").unique().sort_values()
    splits_60 = generate_annual_wfo_splits(dates, start_oos_year=2022, end_oos_year=2026, horizon_days=60, allow_final_oos=True)
    splits_20 = generate_annual_wfo_splits(dates, start_oos_year=2022, end_oos_year=2026, horizon_days=20, allow_final_oos=True)

    kw_t2a = {k: v for k, v in best_t2["T2A"].items() if k != "best_cv_sharpe"}
    kw_t2a["seed"] = 42
    kw_t2b = {k: v for k, v in best_t2["T2B"].items() if k != "best_cv_sharpe"}
    kw_t2b["seed"] = 42

    m_ens = dict(t2_2021["T2A_GBDT_CSRank"].models_by_year)
    m_cat = dict(t2_2021["T2A_CatBoost"].models_by_year)
    m_t2b = dict(t2_2021["T2B_MetaLabel_Filter"].models_by_year)

    for wf in splits_60:
        yr = int(wf.test_dates[0].year)
        tr_p = full_panel_56.loc[full_panel_56.index.get_level_values("date").isin(wf.train_dates)]
        mdl_e = T2A_GBDT_CSRank(name="T2A_GBDT_CSRank", **{**kw_t2a, "backend": "ensemble"})
        mdl_e.fit(tr_p, macro_df)
        m_ens[yr] = mdl_e

        mdl_c = T2A_GBDT_CSRank(name="T2A_CatBoost", **{**kw_t2a, "backend": "cat"})
        mdl_c.fit(tr_p, macro_df)
        m_cat[yr] = mdl_c
        print(f"  -> Refit frozen Tier 2A (Ensemble & CatBoost) for OOS year {yr}", flush=True)

    for wf in splits_20:
        yr = int(wf.test_dates[0].year)
        tr_p = full_panel_56.loc[full_panel_56.index.get_level_values("date").isin(wf.train_dates)]
        mdl_b = T2B_MetaLabel_Filter(name="T2B_MetaLabel_Filter", **kw_t2b)
        mdl_b.fit(tr_p, macro_df)
        m_t2b[yr] = mdl_b

    kw_3a = {k: v for k, v in best_t3["T3A"].items() if k != "best_cv_sharpe"}
    kw_3a["seeds"] = ENSEMBLE_SEEDS
    kw_3b = {k: v for k, v in best_t3["T3B"].items() if k != "best_cv_sharpe"}
    kw_3b["seeds"] = ENSEMBLE_SEEDS

    m_3a = dict(t3_2021["T3A_Compact_TCN_GRU"].models_by_year)
    m_3b = dict(t3_2021["T3B_CrossStock_PeerAttn"].models_by_year)
    for wf in splits_20:
        yr = int(wf.test_dates[0].year)
        tr_p = full_panel_56.loc[full_panel_56.index.get_level_values("date").isin(wf.train_dates)]
        s3a = T3A_Compact_TCN_GRU(name="T3A_Compact_TCN_GRU", **kw_3a)
        s3a.fit(tr_p, macro_df)
        m_3a[yr] = s3a

        s3b = T3B_CrossStock_PeerAttn(name="T3B_CrossStock_PeerAttn", **kw_3b)
        s3b.fit(tr_p, macro_df)
        m_3b[yr] = s3b
        print(f"  -> Refit frozen 5-seed Tier 3A & 3B PyTorch models for OOS year {yr}", flush=True)

    t2_full = {
        "T2A_GBDT_CSRank": WalkForwardStrategyContainer("T2A_GBDT_CSRank", "Tier2", "ml_gbdt", m_ens, {**kw_t2a, "backend": "ensemble"}),
        "T2A_CatBoost": WalkForwardStrategyContainer("T2A_CatBoost", "Tier2", "ml_gbdt", m_cat, {**kw_t2a, "backend": "cat"}),
        "T2B_MetaLabel_Filter": WalkForwardStrategyContainer("T2B_MetaLabel_Filter", "Tier2", "mean_reversion", m_t2b, kw_t2b),
    }
    t3_full = {
        "T3A_Compact_TCN_GRU": SequenceWalkForwardContainer("T3A_Compact_TCN_GRU", "Tier3", "dl_pytorch", m_3a, kw_3a),
        "T3B_CrossStock_PeerAttn": SequenceWalkForwardContainer("T3B_CrossStock_PeerAttn", "Tier3", "dl_pytorch", m_3b, kw_3b),
    }
    return t2_full, t3_full


def evaluate_go_nogo_gates(
    t5_oos: dict[str, Any],
    t5_wfo: dict[str, Any],
    ew_oos: dict[str, Any],
    ew_wfo: dict[str, Any],
    vt_oos: dict[str, Any],
    vt_wfo: dict[str, Any],
    spy_oos: dict[str, Any],
    spy_wfo: dict[str, Any],
    delay_res: dict[str, float],
    cost_oos: dict[str, Any],
    cost_wfo: dict[str, Any],
    surv_res: dict[str, Any],
    delist_wfo: dict[str, Any],
    dsr_wfo: dict[str, Any],
    pbo_res: dict[str, Any],
    boot_wfo: dict[str, Any],
) -> tuple[str, list[dict[str, Any]]]:
    """
    Evaluate every binding gate from `research/03_validation_and_success_criteria.md` Section 5
    with 100% honesty—never weakening thresholds post-hoc!
    """
    gates: list[dict[str, Any]] = []

    # 1. In-Universe Alpha (Net Sharpe vs EW_56 & B2_VT_EW56)
    d_ew_oos = t5_oos["sharpe"] - ew_oos["sharpe"]
    d_vt_oos = t5_oos["sharpe"] - vt_oos["sharpe"]
    d_ew_wfo = t5_wfo["sharpe"] - ew_wfo["sharpe"]
    d_vt_wfo = t5_wfo["sharpe"] - vt_wfo["sharpe"]
    if d_ew_oos >= 0.15 and d_vt_oos >= 0.05 and d_ew_wfo >= 0.15 and d_vt_wfo >= 0.05 and t5_wfo["sharpe"] >= 0.80 and t5_oos["sharpe"] >= 0.60:
        st1 = "GO"
    elif (d_ew_oos >= 0.05 or d_ew_wfo >= 0.05) and t5_oos["sharpe"] >= 0.48:
        st1 = "ITERATE"
    else:
        st1 = "REJECT"
    gates.append(
        {
            "dimension": "1. In-Universe Sharpe Alpha",
            "observed": f"OOS SR={t5_oos['sharpe']:.3f} (vs EW56 {ew_oos['sharpe']:.3f}, VT {vt_oos['sharpe']:.3f}); WFO SR={t5_wfo['sharpe']:.3f} (vs EW56 {ew_wfo['sharpe']:.3f}, VT {vt_wfo['sharpe']:.3f})",
            "go_requirement": "Beats EW56 by >=+0.15 & VT_EW56 by >=+0.05; WFO SR>=0.80; OOS SR>=0.60",
            "status": st1,
        }
    )

    # 2. Downside & Market Efficiency (Sortino, Calmar, UPI)
    d_sort_oos = t5_oos["sortino"] - ew_oos["sortino"]
    cal_ok = (t5_oos["calmar"] > max(ew_oos["calmar"], spy_oos["calmar"])) and (t5_wfo["calmar"] > max(ew_wfo["calmar"], spy_wfo["calmar"]))
    upi_ok = (t5_oos["upi"] > max(ew_oos["upi"], spy_oos["upi"])) and (t5_wfo["upi"] > max(ew_wfo["upi"], spy_wfo["upi"]))
    wins_2 = int(d_sort_oos >= 0.20) + int(cal_ok) + int(upi_ok)
    st2 = "GO" if wins_2 == 3 else ("ITERATE" if wins_2 >= 1 and t5_wfo["upi"] > ew_wfo["upi"] else "REJECT")
    gates.append(
        {
            "dimension": "2. Sortino, Calmar & UPI Efficiency",
            "observed": f"OOS Sortino={t5_oos['sortino']:.3f} (EW56={ew_oos['sortino']:.3f}), Calmar={t5_oos['calmar']:.2f} (EW56={ew_oos['calmar']:.2f}, SPY={spy_oos['calmar']:.2f}), UPI={t5_oos['upi']:.2f} (EW56={ew_oos['upi']:.2f})",
            "go_requirement": "Sortino >= +0.20 vs EW56; Calmar & UPI > BOTH EW56 & SPY",
            "status": st2,
        }
    )

    # 3. Drawdown Protection & Downside Capture
    deeper_oos = min(ew_oos["max_drawdown"], spy_oos["max_drawdown"])  # negative numbers
    deeper_wfo = min(ew_wfo["max_drawdown"], spy_wfo["max_drawdown"])
    dd_cut_oos = 1.0 - abs(t5_oos["max_drawdown"]) / max(1e-6, abs(deeper_oos))
    dd_cut_wfo = 1.0 - abs(t5_wfo["max_drawdown"]) / max(1e-6, abs(deeper_wfo))
    dcap_max = max(t5_oos["downside_capture_ew56"], t5_oos["downside_capture_spy"], t5_wfo["downside_capture_ew56"], t5_wfo["downside_capture_spy"])
    if dd_cut_oos >= 0.25 and dd_cut_wfo >= 0.25 and abs(t5_oos["max_drawdown"]) < 0.18 and abs(t5_wfo["max_drawdown"]) < 0.25 and dcap_max <= 0.70:
        st3 = "GO"
    elif dd_cut_oos >= 0.10 and dd_cut_wfo >= 0.10 and dcap_max <= 0.85:
        st3 = "ITERATE"
    else:
        st3 = "REJECT"
    gates.append(
        {
            "dimension": "3. Drawdown & Downside Capture",
            "observed": f"OOS MaxDD={t5_oos['max_drawdown']*100:.2f}% ({dd_cut_oos*100:.0f}% shallower), WFO MaxDD={t5_wfo['max_drawdown']*100:.2f}% ({dd_cut_wfo*100:.0f}% shallower), Max Downside Capture={dcap_max:.2f}",
            "go_requirement": "MaxDD >=25% shallower (<18% OOS, <25% WFO) & Downside Capture <= 0.70",
            "status": st3,
        }
    )

    # 4. Return & After-Tax Viability
    vol_cut_wfo = 1.0 - (t5_wfo["ann_vol"] / max(1e-6, ew_wfo["ann_vol"]))
    vol_cut_oos = 1.0 - (t5_oos["ann_vol"] / max(1e-6, ew_oos["ann_vol"]))
    cagr_gap_wfo = t5_wfo["cagr"] - ew_wfo["cagr"]
    cagr_gap_oos = t5_oos["cagr"] - ew_oos["cagr"]
    cagr_ok_wfo = (cagr_gap_wfo >= 0.0) or (cagr_gap_wfo >= -0.010 and vol_cut_wfo >= 0.35)
    cagr_ok_oos = (cagr_gap_oos >= 0.0) or (cagr_gap_oos >= -0.010 and vol_cut_oos >= 0.35)
    tax_sr_ok = t5_oos["after_tax"]["after_tax_sharpe"] > ew_oos["after_tax"]["after_tax_sharpe"]
    if cagr_ok_wfo and cagr_ok_oos and tax_sr_ok:
        st4 = "GO"
    elif cagr_gap_oos >= -0.025 or vol_cut_wfo >= 0.25:
        st4 = "ITERATE"
    else:
        st4 = "REJECT"
    gates.append(
        {
            "dimension": "4. Pre-Tax CAGR & Taxable Viability",
            "observed": f"OOS CAGR={t5_oos['cagr']*100:.2f}% (EW56={ew_oos['cagr']*100:.2f}%, Vol cut={vol_cut_oos*100:.0f}%); WFO CAGR={t5_wfo['cagr']*100:.2f}% (EW56={ew_wfo['cagr']*100:.2f}%, Vol cut={vol_cut_wfo*100:.0f}%); OOS Tax SR={t5_oos['after_tax']['after_tax_sharpe']:.3f} vs {ew_oos['after_tax']['after_tax_sharpe']:.3f}",
            "go_requirement": "CAGR >= EW56 (or within 100 bps if vol >=35% lower) & After-Tax SR > EW56",
            "status": st4,
        }
    )

    # 5. Anti-Scalping / Horizon Compliance
    med_ok = t5_wfo["median_hold_days"] >= 5.0 and t5_oos["median_hold_days"] >= 5.0
    mean_ok = t5_wfo["mean_hold_days"] >= 10.0 and t5_oos["mean_hold_days"] >= 10.0
    turn_wfo = t5_wfo["annual_one_way_turnover"]
    turn_oos = t5_oos["annual_one_way_turnover"]
    pf_ok = t5_wfo["profit_factor"] >= 1.25 and t5_wfo["expectancy_bps"] >= 30.0
    if med_ok and mean_ok and turn_wfo <= 4.0 and turn_oos <= 4.0 and pf_ok:
        st5 = "GO"
    elif med_ok and turn_wfo <= 6.0 and turn_oos <= 6.0:
        st5 = "ITERATE"
    else:
        st5 = "REJECT"
    gates.append(
        {
            "dimension": "5. Anti-Scalping & Horizon Rules",
            "observed": f"WFO Med/Mean Hold={t5_wfo['median_hold_days']:.0f}d/{t5_wfo['mean_hold_days']:.1f}d, Turn={turn_wfo*100:.0f}%, PF={t5_wfo['profit_factor']:.2f}, Exp={t5_wfo['expectancy_bps']:.0f} bps",
            "go_requirement": "Med Hold >=5d, Mean >=10d, Tier 5 Turnover <=400%, PF>=1.25, Exp>=+30 bps",
            "status": st5,
        }
    )

    # 6. Latency Insensitivity (`t+2` Open Delay)
    ret_wfo = delay_res["wfo_retention"]
    ret_oos = delay_res["oos_retention"]
    min_ret = min(ret_wfo, ret_oos)
    st6 = "GO" if min_ret >= 0.75 else ("ITERATE" if min_ret >= 0.60 else "REJECT")
    gates.append(
        {
            "dimension": "6. `t+2` Full-Day Delay Insensitivity",
            "observed": f"WFO Retention={ret_wfo*100:.1f}% ({delay_res['wfo_t2_sharpe']:.3f}/{delay_res['wfo_t1_sharpe']:.3f}); OOS Retention={ret_oos*100:.1f}% ({delay_res['oos_t2_sharpe']:.3f}/{delay_res['oos_t1_sharpe']:.3f})",
            "go_requirement": "Retains >= 75% of baseline Net Sharpe under t+2 open fill",
            "status": st6,
        }
    )

    # 7. Cost Resilience (25 bps RT)
    sr25_oos = cost_oos["grid"][-1]["sharpe"]
    sr25_wfo = cost_wfo["grid"][-1]["sharpe"]
    if sr25_oos >= 0.55 and sr25_wfo >= 0.65 and sr25_oos > ew_oos["sharpe"] and sr25_wfo > ew_wfo["sharpe"]:
        st7 = "GO"
    elif sr25_oos >= 0.40 and sr25_wfo >= 0.55:
        st7 = "ITERATE"
    else:
        st7 = "REJECT"
    gates.append(
        {
            "dimension": "7. 25 bps Round-Trip Cost Stress",
            "observed": f"25 bps OOS SR={sr25_oos:.3f} (EW56={ew_oos['sharpe']:.3f}); WFO SR={sr25_wfo:.3f} (EW56={ew_wfo['sharpe']:.3f})",
            "go_requirement": "25 bps SR >=0.55 OOS / >=0.65 WFO and beats EW56",
            "status": st7,
        }
    )

    # 8. Survivorship & Adversarial Delisting Resilience
    drop_71 = surv_res["wfo_rel_sharpe_drop"]
    beats_ew71 = surv_res["t5_71_wfo_sharpe"] > surv_res["ew71_wfo_sharpe"] and abs(surv_res["t5_71_wfo_max_dd"]) < abs(surv_res["ew71_wfo_max_dd"])
    mc_ret = delist_wfo["sharpe_retention_ratio"]
    mc_p95_dd = abs(delist_wfo["mc_p95_worst_max_dd"])
    if drop_71 <= 0.25 and beats_ew71 and mc_ret >= 0.80 and mc_p95_dd < 0.25:
        st8 = "GO"
    elif drop_71 <= 0.35 and mc_ret >= 0.70:
        st8 = "ITERATE"
    else:
        st8 = "REJECT"
    gates.append(
        {
            "dimension": "8. Survivorship (71-Stock + 1,000 Delisting MC)",
            "observed": f"71-Stock WFO SR={surv_res['t5_71_wfo_sharpe']:.3f} (drop={drop_71*100:.1f}%, EW71={surv_res['ew71_wfo_sharpe']:.3f}); MC Retention={mc_ret*100:.1f}%, p95 MaxDD=-{mc_p95_dd*100:.1f}%",
            "go_requirement": "71-stock drop <=25% & beats EW71; Delisting MC med retention >=80% & p95 MaxDD <25%",
            "status": st8,
        }
    )

    # 9. Anti-Overfitting & Breadth (DSR, PBO, SPA, Episode Count, Top-1 Cap)
    dsr_v = dsr_wfo["dsr"]
    pbo_v = pbo_res["pbo"]
    spa_p = boot_wfo["hansen_spa_pvalue"]
    ep_ok = t5_wfo["closed_episodes"] >= 150 and t5_oos["closed_episodes"] >= 35 and t5_wfo["distinct_tickers_traded"] >= 25
    top1_ok = t5_wfo["top1_positive_pnl_share"] <= 0.15
    if dsr_v >= 0.95 and pbo_v <= 0.30 and spa_p <= 0.05 and ep_ok and top1_ok:
        st9 = "GO"
    elif dsr_v >= 0.85 and pbo_v <= 0.45 and ep_ok and top1_ok:
        st9 = "ITERATE"
    else:
        st9 = "REJECT"
    gates.append(
        {
            "dimension": "9. Overfitting & Statistical Power (DSR/PBO/SPA)",
            "observed": f"DSR={dsr_v:.3f}, PBO={pbo_v:.3f}, SPA p={spa_p:.4f}, Episodes={t5_wfo['closed_episodes']} WFO / {t5_oos['closed_episodes']} OOS ({t5_wfo['distinct_tickers_traded']} tickers), Top-1 P&L={t5_wfo['top1_positive_pnl_share']*100:.1f}% ({t5_wfo['top1_pnl_ticker']})",
            "go_requirement": "DSR>=0.95, PBO<=0.30, SPA p<=0.05, >=150 WFO / >=35 OOS episodes, >=25 tickers, Top-1<=15%",
            "status": st9,
        }
    )

    statuses = [g["status"] for g in gates]
    if all(s == "GO" for s in statuses):
        overall = "GO"
    elif statuses.count("REJECT") >= 3:
        overall = "REJECT"
    else:
        overall = "ITERATE"
    return overall, gates


def main() -> int:
    t0 = time.time()
    benchmarks_df = pd.read_parquet(CLEAN_DATA_DIR / "benchmarks_daily.parquet")
    macro_df = pd.read_parquet(CLEAN_DATA_DIR / "macro_fred_daily.parquet")
    full_panel_56 = pd.read_parquet(FEATURES_DATA_DIR / "panel_core_features_v1.parquet")
    full_panel_71 = pd.read_parquet(FEATURES_DATA_DIR / "panel_core_features_71_v1.parquet")
    tier4_panel = pd.read_parquet(FEATURES_DATA_DIR / "panel_tier4_features_v1.parquet")

    engine = BacktestEngine(macro_fred_daily=macro_df, benchmarks_daily=benchmarks_df)

    # =========================================================================
    # PHASE A: STRICT PRE-2022 SLEEVE SELECTION & RISK-BUDGET WEIGHT FREEZING
    # =========================================================================
    print("[Cycle 6] PHASE A: Selecting sleeves & freezing ensemble weights strictly on <= 2021-12-31...", flush=True)
    panel_pre2022 = _slice(full_panel_56, "2000-01-03", "2021-12-31")
    stitched_panel = _slice(panel_pre2022, "2008-01-02", "2021-12-31")
    val_panel = _slice(panel_pre2022, "2018-01-02", "2021-12-31")

    with (MODELS_DIR / "tier2" / "wfo_2008_2021_containers.pkl").open("rb") as fh:
        t2_2021 = pickle.load(fh)
    with (MODELS_DIR / "tier3" / "wfo_2008_2021_containers.pkl").open("rb") as fh:
        t3_2021 = pickle.load(fh)
    best_t2 = json.loads((MODELS_DIR / "tier2" / "best_params_tier2.json").read_text(encoding="utf-8"))
    best_t3 = json.loads((MODELS_DIR / "tier3" / "best_params_tier3.json").read_text(encoding="utf-8"))

    # Evaluate candidate pool across stitched 2008-2021 & val 2018-2021 (`allow_final_oos=False`!)
    cand_pool_2021: dict[str, BaseStrategy] = {
        "T1A_MR_TrendFilter": T1A_MR_TrendFilter(),
        "T1B_PeerCluster_RV": T1B_PeerCluster_RV(),
        "T1C_DualMom_VolTarget": T1C_DualMom_VolTarget(),
        "T1D_ResidMom_LowVol": T1D_ResidMom_LowVol(),
        "T2A_CatBoost": t2_2021["T2A_CatBoost"],
        "T2A_GBDT_CSRank": t2_2021["T2A_GBDT_CSRank"],
        "T2B_MetaLabel_Filter": t2_2021["T2B_MetaLabel_Filter"],
        "T3A_Compact_TCN_GRU": t3_2021["T3A_Compact_TCN_GRU"],
        "T3B_CrossStock_PeerAttn": t3_2021["T3B_CrossStock_PeerAttn"],
    }

    stitched_ctx_2007 = _slice(panel_pre2022, "2007-09-01", "2021-12-31")
    stitched_excess_cols: dict[str, pd.Series] = {}
    stitched_net_cols: dict[str, pd.Series] = {}
    val_metrics_pool: dict[str, dict[str, Any]] = {}
    stitched_metrics_pool: dict[str, dict[str, Any]] = {}

    rf_stitched = macro_df["rf_daily"].reindex(stitched_panel.index.get_level_values("date").unique().sort_values()).fillna(0.0)

    for cname, cstrat in cand_pool_2021.items():
        raw_full_21 = cstrat.precompute_signals(stitched_ctx_2007, macro_df)
        r_st = engine.run(
            cstrat,
            stitched_panel,
            "stitched_sel",
            allow_final_oos=False,
            persist=False,
            precomputed_raw_signals=raw_full_21.loc["2008-01-02":"2021-12-31"],
        )
        r_vl = engine.run(
            cstrat,
            val_panel,
            "val_sel",
            allow_final_oos=False,
            persist=False,
            precomputed_raw_signals=raw_full_21.loc["2018-01-02":"2021-12-31"],
        )
        stitched_net_cols[cname] = r_st.equity_daily["net_return"]
        stitched_excess_cols[cname] = r_st.equity_daily["net_return"] - rf_stitched
        val_metrics_pool[cname] = r_vl.metrics
        stitched_metrics_pool[cname] = r_st.metrics

    stitched_excess_df = pd.DataFrame(stitched_excess_cols)
    stitched_net_df = pd.DataFrame(stitched_net_cols)

    # Select best winner per orthogonal family strictly using Val + Stitched OOS (`<= 2021-12-31`)
    def _sel_score(nm: str) -> float:
        # Balanced pre-2022 selection score (60% Val Sharpe + 40% Stitched 2008-2021 Sharpe) requiring >=4.5% CAGR
        if stitched_metrics_pool[nm]["cagr"] < 0.045:
            return -9.0
        return 0.60 * val_metrics_pool[nm]["sharpe"] + 0.40 * stitched_metrics_pool[nm]["sharpe"]

    sleeve_a_winner = max(["T1C_DualMom_VolTarget", "T1D_ResidMom_LowVol"], key=_sel_score)
    sleeve_b_winner = max(["T1A_MR_TrendFilter", "T1B_PeerCluster_RV", "T2B_MetaLabel_Filter"], key=_sel_score)
    sleeve_c_winner = max(["T2A_CatBoost", "T2A_GBDT_CSRank", "T3A_Compact_TCN_GRU", "T3B_CrossStock_PeerAttn"], key=_sel_score)

    frozen_weights = estimate_constrained_risk_budget_weights(
        stitched_returns_df=stitched_excess_df,
        bounds_by_sleeve={
            sleeve_a_winner: (0.40, 0.50),
            sleeve_b_winner: (0.25, 0.30),
            sleeve_c_winner: (0.20, 0.30),
        },
    )
    print(f"  -> Frozen Sleeve A (Trend/Mom): {sleeve_a_winner} ({frozen_weights[sleeve_a_winner]*100:.2f}%)", flush=True)
    print(f"  -> Frozen Sleeve B (MR/PeerRV): {sleeve_b_winner} ({frozen_weights[sleeve_b_winner]*100:.2f}%)", flush=True)
    print(f"  -> Frozen Sleeve C (GPU ML/DL): {sleeve_c_winner} ({frozen_weights[sleeve_c_winner]*100:.2f}%)", flush=True)

    # Verify Tier 5 ensemble on pre-2022 Val & Stitched WFO BEFORE touching Final-OOS
    t5_pre2022 = T5_Orthogonal_Ensemble(
        sleeves={
            sleeve_a_winner: cand_pool_2021[sleeve_a_winner],
            sleeve_b_winner: cand_pool_2021[sleeve_b_winner],
            sleeve_c_winner: cand_pool_2021[sleeve_c_winner],
        },
        sleeve_weights=frozen_weights,
        target_vol=0.12,
        rebalance_mode="monthly",
        name="T5_Orthogonal_Ensemble",
    )
    ew_val = engine.run(B1_EW_Rebalanced(), val_panel, "val_2018_2021", persist=False).equity_daily["net_return"]
    ew_st = engine.run(B1_EW_Rebalanced(), stitched_panel, "stitched_2008_2021", persist=False).equity_daily["net_return"]

    raw_t5_2021 = t5_pre2022.precompute_signals(stitched_ctx_2007, macro_df)
    res_t5_val = engine.run(
        t5_pre2022,
        val_panel,
        "val_2018_2021",
        role="candidate",
        allow_final_oos=False,
        persist=True,
        ew56_benchmark_returns=ew_val,
        precomputed_raw_signals=raw_t5_2021.loc["2018-01-02":"2021-12-31"],
        notes=f"Pre-frozen Tier 5 Orthogonal Ensemble ({frozen_weights}) evaluated on Val (2018-2021) prior to Final-OOS unlock.",
    )
    res_t5_stitched = engine.run(
        t5_pre2022,
        stitched_panel,
        "stitched_2008_2021",
        role="candidate",
        allow_final_oos=False,
        persist=True,
        ew56_benchmark_returns=ew_st,
        precomputed_raw_signals=raw_t5_2021.loc["2008-01-02":"2021-12-31"],
        notes=f"Pre-frozen Tier 5 Orthogonal Ensemble ({frozen_weights}) evaluated on Stitched WFO (2008-2021) prior to Final-OOS unlock.",
    )
    print(
        f"  -> T5 Pre-OOS Check | Val SR={res_t5_val.metrics['sharpe']:.3f}, Stitched SR={res_t5_stitched.metrics['sharpe']:.3f}, "
        f"Turn={res_t5_stitched.metrics['annual_one_way_turnover']*100:.1f}%",
        flush=True,
    )

    # Compute PBO via CSCV (`S=16` blocks, 12,870 splits) strictly on `2008-2021` stitched OOS candidate matrix!
    stitched_excess_df["T5_Orthogonal_Ensemble"] = res_t5_stitched.equity_daily["net_return"] - rf_stitched
    pbo_result = compute_pbo_cscv(stitched_excess_df, n_blocks=16)
    print(f"  -> 2008-2021 Stitched CSCV PBO (12,870 splits) = {pbo_result['pbo']:.4f}", flush=True)

    # =========================================================================
    # PHASE B: EXTEND FROZEN WFO MODELS TO 2022..2026 & SAVE CHAMPION ARTIFACTS
    # =========================================================================
    print("\n[Cycle 6] PHASE B: Extending frozen annual WFO refits (2022..2026) & saving `models/champion/`...", flush=True)
    CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
    ext_cache_pkl = CHAMPION_DIR / "extended_wfo_2008_2026.pkl"
    if ext_cache_pkl.exists():
        print("  -> Loading cached frozen 2008..2026 WFO models from models/champion/extended_wfo_2008_2026.pkl...", flush=True)
        with ext_cache_pkl.open("rb") as fh:
            ext_saved = pickle.load(fh)
        t2_full, t3_full = ext_saved["t2_full"], ext_saved["t3_full"]
    else:
        t2_full, t3_full = _extend_tier2_tier3_wfo_2022_2026(full_panel_56, macro_df, t2_2021, t3_2021, best_t2, best_t3)
        with ext_cache_pkl.open("wb") as fh:
            pickle.dump({"t2_full": t2_full, "t3_full": t3_full}, fh)

    full_candidates_map: dict[str, BaseStrategy] = {
        "T1A_MR_TrendFilter": T1A_MR_TrendFilter(),
        "T1B_PeerCluster_RV": T1B_PeerCluster_RV(),
        "T1C_DualMom_VolTarget": T1C_DualMom_VolTarget(),
        "T1D_ResidMom_LowVol": T1D_ResidMom_LowVol(),
        "T2A_CatBoost": t2_full["T2A_CatBoost"],
        "T2A_GBDT_CSRank": t2_full["T2A_GBDT_CSRank"],
        "T2B_MetaLabel_Filter": t2_full["T2B_MetaLabel_Filter"],
        "T3A_Compact_TCN_GRU": t3_full["T3A_Compact_TCN_GRU"],
        "T3B_CrossStock_PeerAttn": t3_full["T3B_CrossStock_PeerAttn"],
    }

    champion_t5 = T5_Orthogonal_Ensemble(
        sleeves={
            sleeve_a_winner: full_candidates_map[sleeve_a_winner],
            sleeve_b_winner: full_candidates_map[sleeve_b_winner],
            sleeve_c_winner: full_candidates_map[sleeve_c_winner],
        },
        sleeve_weights=frozen_weights,
        target_vol=0.12,
        rebalance_mode="monthly",
        name="T5_Orthogonal_Ensemble",
    )

    CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
    with (CHAMPION_DIR / "champion_strategy.pkl").open("wb") as fh:
        pickle.dump(champion_t5, fh)

    champ_meta = {
        "champion_name": champion_t5.name,
        "frozen_before_final_oos": True,
        "sleeves": {
            "Sleeve_A_Trend_Mom": {"strategy": sleeve_a_winner, "weight": frozen_weights[sleeve_a_winner]},
            "Sleeve_B_MR_PeerRV": {"strategy": sleeve_b_winner, "weight": frozen_weights[sleeve_b_winner]},
            "Sleeve_C_ML_DL": {"strategy": sleeve_c_winner, "weight": frozen_weights[sleeve_c_winner]},
        },
        "target_vol": 0.12,
        "rebalance_mode": "monthly",
        "pre_oos_val_sharpe": res_t5_val.metrics["sharpe"],
        "pre_oos_stitched_sharpe": res_t5_stitched.metrics["sharpe"],
        "pbo_2008_2021": pbo_result["pbo"],
    }
    (CHAMPION_DIR / "champion_metadata.json").write_text(json.dumps(champ_meta, indent=2), encoding="utf-8")
    with (CONFIGS_DIR / "strategies" / "tier5_champion_frozen.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(champ_meta, fh, sort_keys=False)

    # =========================================================================
    # PHASE C: ONE-SHOT UNLOCK OF SACRED `Final-OOS (2022-01-03 -> 2026-12-08)`
    #          AND `Full WFO (2008-01-02 -> 2026-12-08)`
    # =========================================================================
    print("\n[Cycle 6] PHASE C: UNLOCKING SACRED FINAL-OOS (`2022-01-03 -> 2026-12-08`) ONCE!", flush=True)
    panel_oos = _slice(full_panel_56, "2022-01-03", "2026-12-08")
    panel_wfo = _slice(full_panel_56, "2008-01-02", "2026-12-08")
    panel_ctx_full = _slice(full_panel_56, "2007-09-01", "2026-12-08")

    spy_panel = make_single_etf_panel(benchmarks_df, "SPY")
    nobl_panel = make_single_etf_panel(benchmarks_df, "NOBL")

    # 1. Benchmarks on Final-OOS & Full-WFO
    res_ew_oos = engine.run(B1_EW_Rebalanced("B1_EW56_TR"), panel_oos, "final_oos_2022_2026", role="benchmark", allow_final_oos=True, persist=True)
    res_ew_wfo = engine.run(B1_EW_Rebalanced("B1_EW56_TR"), panel_wfo, "full_wfo_2008_2026", role="benchmark", allow_final_oos=True, persist=True)
    ew_ret_oos = res_ew_oos.equity_daily["net_return"]
    ew_ret_wfo = res_ew_wfo.equity_daily["net_return"]

    res_spy_oos = engine.run(B0_BuyHold_SingleETF("SPY", "B0_SPY_TR"), _slice(spy_panel, "2022-01-03", "2026-12-08"), "final_oos_2022_2026", role="benchmark", allow_final_oos=True, persist=True, ew56_benchmark_returns=ew_ret_oos)
    res_spy_wfo = engine.run(B0_BuyHold_SingleETF("SPY", "B0_SPY_TR"), _slice(spy_panel, "2008-01-02", "2026-12-08"), "full_wfo_2008_2026", role="benchmark", allow_final_oos=True, persist=True, ew56_benchmark_returns=ew_ret_wfo)
    res_nobl_oos = engine.run(B0_BuyHold_SingleETF("NOBL", "B0_NOBL_TR"), _slice(nobl_panel, "2022-01-03", "2026-12-08"), "final_oos_2022_2026", role="benchmark", allow_final_oos=True, persist=True, ew56_benchmark_returns=ew_ret_oos)
    res_a6_oos = engine.run(B0_SixStock_BuyHold(), panel_oos, "final_oos_2022_2026", role="benchmark", allow_final_oos=True, persist=True, ew56_benchmark_returns=ew_ret_oos)
    res_a6_wfo = engine.run(B0_SixStock_BuyHold(), panel_wfo, "full_wfo_2008_2026", role="benchmark", allow_final_oos=True, persist=True, ew56_benchmark_returns=ew_ret_wfo)
    res_vt_oos = engine.run(B2_VT_EW(), panel_oos, "final_oos_2022_2026", role="benchmark", allow_final_oos=True, persist=True, ew56_benchmark_returns=ew_ret_oos)
    res_vt_wfo = engine.run(B2_VT_EW(), panel_wfo, "full_wfo_2008_2026", role="benchmark", allow_final_oos=True, persist=True, ew56_benchmark_returns=ew_ret_wfo)

    # 2. Evaluate all frozen Tier 1-3 + Champion Tier 5 across Final-OOS & Full-WFO
    all_eval_strats: dict[str, BaseStrategy] = {**full_candidates_map, "T5_Orthogonal_Ensemble": champion_t5}
    oos_results: dict[str, BacktestResult] = {}
    wfo_results: dict[str, BacktestResult] = {}
    precomp_full_map: dict[str, pd.DataFrame] = {}

    for sname_k, strat_obj in all_eval_strats.items():
        raw_sig_all = strat_obj.precompute_signals(panel_ctx_full, macro_df)
        precomp_full_map[sname_k] = raw_sig_all
        r_o = engine.run(
            strat_obj,
            panel_oos,
            "final_oos_2022_2026",
            role="candidate",
            allow_final_oos=True,
            persist=True,
            ew56_benchmark_returns=ew_ret_oos,
            precomputed_raw_signals=raw_sig_all.loc["2022-01-03":"2026-12-08"],
            notes=f"One-shot vaulted Final-OOS (`2022-01-03 -> 2026-12-08`) evaluation of frozen `{sname_k}`.",
        )
        r_w = engine.run(
            strat_obj,
            panel_wfo,
            "full_wfo_2008_2026",
            role="candidate",
            allow_final_oos=True,
            persist=True,
            ew56_benchmark_returns=ew_ret_wfo,
            precomputed_raw_signals=raw_sig_all.loc["2008-01-02":"2026-12-08"],
            notes=f"Full 19-year expanding walk-forward (`2008-01-02 -> 2026-12-08`) evaluation of frozen `{sname_k}`.",
        )
        oos_results[sname_k] = r_o
        wfo_results[sname_k] = r_w
        print(
            f"  {sname_k:25s} | OOS SR={r_o.metrics['sharpe']:5.3f} (CAGR={r_o.metrics['cagr']*100:5.2f}%, DD={r_o.metrics['max_drawdown']*100:6.2f}%) "
            f"| WFO SR={r_w.metrics['sharpe']:5.3f} (CAGR={r_w.metrics['cagr']*100:5.2f}%, DD={r_w.metrics['max_drawdown']*100:6.2f}%)",
            flush=True,
        )

    # 3. Tier 4 Post-Cutoff Final-OOS FinBERT Overlay & Post-Release Chronos Prospective Diagnostics
    fb_oos_strat = T4A_FinBERT_FilingOverlay(T1D_ResidMom_LowVol(), tier4_panel, name="T4A_FinBERT_Overlay")
    res_fb_oos = engine.run(
        fb_oos_strat,
        panel_oos,
        "final_oos_2022_2026",
        role="candidate",
        allow_final_oos=True,
        persist=True,
        ew56_benchmark_returns=ew_ret_oos,
        notes="Frozen pre-2019 FinBERT SEC 10-K/10-Q risk-delta overlay evaluated once on Final-OOS (2022-2026).",
    )
    oos_results["T4A_FinBERT_Overlay"] = res_fb_oos

    # Chronos-T5-Small strictly post-2024-03-01 prospective diagnostic
    p_c_t5 = _slice(full_panel_56, "2024-03-01", "2026-12-08")
    ew_c_t5 = engine.run(B1_EW_Rebalanced(), p_c_t5, "prospective_2024_03_2026_12", persist=False, allow_final_oos=True)
    base_t1d_c_t5 = engine.run(T1D_ResidMom_LowVol(name="T1D_Base_Post2024_03"), p_c_t5, "prospective_2024_03_2026_12", role="stress_test", persist=True, allow_final_oos=True, ew56_benchmark_returns=ew_c_t5.equity_daily["net_return"])
    chronos_t5_strat = T4B_Chronos_VolSizer(
        base_strategy=T1D_ResidMom_LowVol(),
        tier4_panel=tier4_panel,
        q90_col="chronos_t5_vol_q90",
        width_col="chronos_t5_vol_width",
        min_valid_date="2024-03-01",
        name="T4B_ChronosT5_VolSizer",
    )
    res_chronos_t5 = engine.run(
        chronos_t5_strat,
        p_c_t5,
        "prospective_2024_03_2026_12",
        role="stress_test",
        allow_final_oos=True,
        persist=True,
        ew56_benchmark_returns=ew_c_t5.equity_daily["net_return"],
        notes="Standalone zero-shot `amazon/chronos-t5-small` 20d volatility-quantile risk sizer strictly post-release (`>= 2024-03-01`).",
    )

    res_chronos_2 = None
    base_t1d_c2 = None
    if tier4_panel["chronos2_vol_q90"].notna().any():
        p_c2 = _slice(full_panel_56, "2025-11-01", "2026-12-08")
        ew_c2 = engine.run(B1_EW_Rebalanced(), p_c2, "prospective_2025_11_2026_12", persist=False, allow_final_oos=True)
        base_t1d_c2 = engine.run(T1D_ResidMom_LowVol(name="T1D_Base_Post2025_11"), p_c2, "prospective_2025_11_2026_12", role="stress_test", persist=True, allow_final_oos=True, ew56_benchmark_returns=ew_c2.equity_daily["net_return"])
        chronos2_strat = T4B_Chronos_VolSizer(
            base_strategy=T1D_ResidMom_LowVol(),
            tier4_panel=tier4_panel,
            q90_col="chronos2_vol_q90",
            width_col="chronos2_vol_width",
            min_valid_date="2025-11-01",
            name="T4B_Chronos2_VolSizer",
        )
        res_chronos_2 = engine.run(
            chronos2_strat,
            p_c2,
            "prospective_2025_11_2026_12",
            role="stress_test",
            allow_final_oos=True,
            persist=True,
            ew56_benchmark_returns=ew_c2.equity_daily["net_return"],
            notes="Standalone zero-shot `amazon/chronos-2` 20d volatility-quantile risk sizer strictly post-release (`>= 2025-11-01`).",
        )

    # =========================================================================
    # PHASE D: COMPLETE STRESS, SURVIVORSHIP, $10K IBKR & STATISTICAL SUITE
    # =========================================================================
    print("\n[Cycle 6] PHASE D: Running full stress, survivorship, $10k IBKR & statistical suite...", flush=True)
    res_t5_oos = oos_results["T5_Orthogonal_Ensemble"]
    res_t5_wfo = wfo_results["T5_Orthogonal_Ensemble"]
    sig_t5_all = precomp_full_map["T5_Orthogonal_Ensemble"]

    # 1. `t+2` Open Full-Day Latency Delay
    res_t5_oos_t2 = engine.run(
        champion_t5,
        panel_oos,
        "final_oos_delay_t2",
        role="stress_test",
        exec_delay_days=2,
        allow_final_oos=True,
        persist=True,
        ew56_benchmark_returns=ew_ret_oos,
        precomputed_raw_signals=sig_t5_all.loc["2022-01-03":"2026-12-08"],
        notes="Full 1-day execution delay stress test (`t` Close -> `t+2` Open) on Final-OOS.",
    )
    res_t5_wfo_t2 = engine.run(
        champion_t5,
        panel_wfo,
        "full_wfo_delay_t2",
        role="stress_test",
        exec_delay_days=2,
        allow_final_oos=True,
        persist=True,
        ew56_benchmark_returns=ew_ret_wfo,
        precomputed_raw_signals=sig_t5_all.loc["2008-01-02":"2026-12-08"],
        notes="Full 1-day execution delay stress test (`t` Close -> `t+2` Open) on Full WFO.",
    )
    delay_summary = {
        "oos_t1_sharpe": res_t5_oos.metrics["sharpe"],
        "oos_t2_sharpe": res_t5_oos_t2.metrics["sharpe"],
        "oos_retention": round(res_t5_oos_t2.metrics["sharpe"] / max(1e-6, res_t5_oos.metrics["sharpe"]), 4),
        "wfo_t1_sharpe": res_t5_wfo.metrics["sharpe"],
        "wfo_t2_sharpe": res_t5_wfo_t2.metrics["sharpe"],
        "wfo_retention": round(res_t5_wfo_t2.metrics["sharpe"] / max(1e-6, res_t5_wfo.metrics["sharpe"]), 4),
    }

    # 2. 0-25 bps Transaction-Cost Sweep
    cost_sweep_oos = run_cost_sensitivity_sweep(
        engine, champion_t5, panel_oos, "final_oos", sig_t5_all.loc["2022-01-03":"2026-12-08"], ew_ret_oos, allow_final_oos=True
    )
    cost_sweep_wfo = run_cost_sensitivity_sweep(
        engine, champion_t5, panel_wfo, "full_wfo", sig_t5_all.loc["2008-01-02":"2026-12-08"], ew_ret_wfo, allow_final_oos=True
    )

    # 3. 0% Cash-Yield Sensitivity
    res_zero_cash_oos = engine.run(
        champion_t5,
        panel_oos,
        "final_oos_zero_cash_yield",
        role="stress_test",
        cash_yield_override=0.0,
        allow_final_oos=True,
        persist=True,
        ew56_benchmark_returns=ew_ret_oos,
        precomputed_raw_signals=sig_t5_all.loc["2022-01-03":"2026-12-08"],
        notes="Zero-percent idle cash yield sensitivity test on Final-OOS (isolating equity selection vs 4-5% T-bill yield).",
    )
    res_zero_cash_wfo = engine.run(
        champion_t5,
        panel_wfo,
        "full_wfo_zero_cash_yield",
        role="stress_test",
        cash_yield_override=0.0,
        allow_final_oos=True,
        persist=True,
        ew56_benchmark_returns=ew_ret_wfo,
        precomputed_raw_signals=sig_t5_all.loc["2008-01-02":"2026-12-08"],
        notes="Zero-percent idle cash yield sensitivity test on Full WFO (2008-2026).",
    )

    # 4. 71-Stock Survivorship Pool (56 Primary + 15 Fallen Aristocrats/Blue-Chips, Zero Retraining!)
    p71_ctx = _slice(full_panel_71, "2007-09-01", "2026-12-08")
    p71_wfo = _slice(full_panel_71, "2008-01-02", "2026-12-08")
    p71_oos = _slice(full_panel_71, "2022-01-03", "2026-12-08")

    res_ew71_wfo = engine.run(B1_EW_Rebalanced("B1_EW71_TR"), p71_wfo, "full_wfo_71stocks", role="stress_test", allow_final_oos=True, persist=True)
    res_ew71_oos = engine.run(B1_EW_Rebalanced("B1_EW71_TR"), p71_oos, "final_oos_71stocks", role="stress_test", allow_final_oos=True, persist=True)

    sig_t5_71 = champion_t5.precompute_signals(p71_ctx, macro_df)
    res_t5_71_wfo = engine.run(
        champion_t5,
        p71_wfo,
        "full_wfo_71stocks",
        role="stress_test",
        allow_final_oos=True,
        persist=True,
        ew56_benchmark_returns=res_ew71_wfo.equity_daily["net_return"],
        precomputed_raw_signals=sig_t5_71.loc["2008-01-02":"2026-12-08"],
        notes="Zero-retraining survivorship stress test on 71-stock combined pool (56 primary + 15 fallen blue-chips).",
    )
    res_t5_71_oos = engine.run(
        champion_t5,
        p71_oos,
        "final_oos_71stocks",
        role="stress_test",
        allow_final_oos=True,
        persist=True,
        ew56_benchmark_returns=res_ew71_oos.equity_daily["net_return"],
        precomputed_raw_signals=sig_t5_71.loc["2022-01-03":"2026-12-08"],
        notes="Zero-retraining survivorship stress test on 71-stock combined pool over Final-OOS (2022-2026).",
    )

    fallen_watch = ["MMM", "T", "VFC", "GE", "INTC", "PFE", "BMY", "CVS", "BA", "XRX"]
    fallen_exposure: dict[str, dict[str, Any]] = {}
    ep71 = res_t5_71_wfo.trades_episodes
    w71 = res_t5_71_wfo.weights_eod
    for fsym in fallen_watch:
        sub_ep = ep71[ep71["ticker"] == fsym]
        fallen_exposure[fsym] = {
            "avg_weight_pct": round(float(w71[fsym].mean() * 100.0), 3) if fsym in w71.columns else 0.0,
            "pct_days_held": round(float((w71[fsym] > 1e-5).mean() * 100.0), 2) if fsym in w71.columns else 0.0,
            "episodes": int(len(sub_ep)),
            "net_pnl_contrib_pct": round(float(sub_ep["net_pnl_contrib"].sum() * 100.0), 3) if not sub_ep.empty else 0.0,
        }

    surv_summary = {
        "t5_56_wfo_sharpe": res_t5_wfo.metrics["sharpe"],
        "t5_71_wfo_sharpe": res_t5_71_wfo.metrics["sharpe"],
        "ew71_wfo_sharpe": res_ew71_wfo.metrics["sharpe"],
        "t5_71_wfo_max_dd": res_t5_71_wfo.metrics["max_drawdown"],
        "ew71_wfo_max_dd": res_ew71_wfo.metrics["max_drawdown"],
        "wfo_rel_sharpe_drop": round(max(0.0, (res_t5_wfo.metrics["sharpe"] - res_t5_71_wfo.metrics["sharpe"]) / max(1e-6, res_t5_wfo.metrics["sharpe"])), 4),
        "t5_71_oos_sharpe": res_t5_71_oos.metrics["sharpe"],
        "ew71_oos_sharpe": res_ew71_oos.metrics["sharpe"],
        "fallen_stocks_audit": fallen_exposure,
    }

    # 5. 1,000-Trial Adversarial Delisting Monte Carlo
    delist_wfo = run_adversarial_delisting_stress(res_t5_wfo, panel_wfo, macro_df["rf_daily"], n_trials=1000, seed=42)
    delist_oos = run_adversarial_delisting_stress(res_t5_oos, panel_oos, macro_df["rf_daily"], n_trials=1000, seed=42)

    # 6. 56-Run Leave-One-Stock-Out Jackknife (fast signal masking on WFO)
    print("  -> Running 56-stock Leave-One-Out Jackknife...", flush=True)
    all_56_syms = res_t5_wfo.weights_eod.columns.tolist()
    jk_sharpes: dict[str, float] = {}
    sig_wfo_base = sig_t5_all.loc["2008-01-02":"2026-12-08"]
    for drop_sym in all_56_syms:
        keep_syms = [s for s in all_56_syms if s != drop_sym]
        sub_jk = panel_wfo.loc[panel_wfo.index.get_level_values("ticker").isin(keep_syms)]
        # Re-normalize remaining weights cleanly up to original daily gross target
        sig_sub = sig_wfo_base[keep_syms].copy()
        orig_g = sig_wfo_base.sum(axis=1)
        new_g = sig_sub.sum(axis=1).replace(0.0, 1.0)
        sig_sub = sig_sub.mul(orig_g / new_g, axis=0).clip(upper=0.08)
        r_jk = engine.run(champion_t5, sub_jk, "jk", allow_final_oos=True, persist=False, precomputed_raw_signals=sig_sub)
        jk_sharpes[drop_sym] = r_jk.metrics["sharpe"]

    worst_jk_sym = min(jk_sharpes, key=jk_sharpes.get)
    jackknife_summary = {
        "min_sharpe": round(float(jk_sharpes[worst_jk_sym]), 4),
        "worst_dropped_ticker": worst_jk_sym,
        "median_sharpe": round(float(np.median(list(jk_sharpes.values()))), 4),
        "max_sharpe": round(float(max(jk_sharpes.values())), 4),
    }

    # 7. Dedicated $10,000 USD IBKR Pro 4-Mode Comparison Matrix + $100k Integer-Share Check
    def _run_ibkr_4_modes(res_bt: BacktestResult, panel_sub: pd.DataFrame) -> dict[str, Any]:
        dts = res_bt.scheduled_exec_weights.index
        tkrs = res_bt.scheduled_exec_weights.columns.tolist()
        ro = panel_sub["raw_open"].unstack("ticker").reindex(index=dts, columns=tkrs)
        rc = panel_sub["raw_close"].unstack("ticker").reindex(index=dts, columns=tkrs)
        rd = panel_sub["raw_div"].unstack("ticker").reindex(index=dts, columns=tkrs)
        sp_div = panel_sub["is_spinoff_div"].unstack("ticker").reindex(index=dts, columns=tkrs)
        sp_stk = (
            panel_sub["stock_splits"].unstack("ticker").reindex(index=dts, columns=tkrs)
            if "stock_splits" in panel_sub.columns
            else pd.DataFrame(0.0, index=dts, columns=tkrs)
        )
        dtb3 = macro_df["DTB3"].reindex(dts).fillna(0.0)

        modes = {
            "Tiered + Fractional + SHV Sweep": ("tiered", True, "shv_sweep"),
            "Tiered + Fractional + Raw IBKR 0% Cash": ("tiered", True, "raw_ibkr_cash"),
            "Fixed ($1 min) + Fractional + SHV Sweep": ("fixed", True, "shv_sweep"),
            "Tiered + Whole Shares + SHV Sweep": ("tiered", False, "shv_sweep"),
        }
        out_m: dict[str, Any] = {}
        for label_m, (pl, frac, cm) in modes.items():
            sim = simulate_ibkr_10k_account(
                target_weights_eod=res_bt.scheduled_exec_weights,
                raw_open_df=ro,
                raw_close_df=rc,
                raw_div_df=rd,
                is_spinoff_div_df=sp_div,
                stock_splits_df=sp_stk,
                dtb3_pct_series=dtb3,
                has_trade_order_df=res_bt.has_trade_order,
                initial_nav_usd=10000.0,
                plan=pl,
                fractional_shares=frac,
                cash_mode=cm,
                min_order_usd=250.0,
            )
            out_m[label_m] = {k: v for k, v in sim.items() if k not in ("nav_series", "yearly_df")}
        return out_m

    ibkr_4modes_wfo = _run_ibkr_4_modes(res_t5_wfo, panel_wfo)
    ibkr_4modes_oos = _run_ibkr_4_modes(res_t5_oos, panel_oos)

    dts_wfo = res_t5_wfo.scheduled_exec_weights.index
    tkrs_wfo = res_t5_wfo.scheduled_exec_weights.columns.tolist()
    int_100k_wfo = simulate_integer_share_discretization(
        target_weights_eod=res_t5_wfo.scheduled_exec_weights,
        raw_open=panel_wfo["raw_open"].unstack("ticker").reindex(index=dts_wfo, columns=tkrs_wfo),
        raw_close=panel_wfo["raw_close"].unstack("ticker").reindex(index=dts_wfo, columns=tkrs_wfo),
        raw_div=panel_wfo["raw_div"].unstack("ticker").reindex(index=dts_wfo, columns=tkrs_wfo),
        stock_splits=panel_wfo["stock_splits"].unstack("ticker").reindex(index=dts_wfo, columns=tkrs_wfo),
        rf_daily=macro_df["rf_daily"].reindex(dts_wfo).fillna(0.0),
        initial_nav_usd=100000.0,
    )

    # 8. Statistical Anti-Overfitting Tests (DSR, Bootstrap, Hansen SPA, 6-Regime Matrix)
    rf_wfo = macro_df["rf_daily"].reindex(dts_wfo).fillna(0.0)
    rf_oos = macro_df["rf_daily"].reindex(res_t5_oos.equity_daily.index).fillna(0.0)

    wfo_cand_net_df = pd.DataFrame({k: v.equity_daily["net_return"] for k, v in wfo_results.items()})
    wfo_cand_exc_df = wfo_cand_net_df.sub(rf_wfo, axis=0)
    oos_cand_net_df = pd.DataFrame({k: v.equity_daily["net_return"] for k, v in oos_results.items()})
    oos_cand_exc_df = oos_cand_net_df.sub(rf_oos, axis=0)

    dsr_wfo = compute_deflated_sharpe_ratio(wfo_cand_exc_df["T5_Orthogonal_Ensemble"], wfo_cand_exc_df)
    dsr_oos = compute_deflated_sharpe_ratio(oos_cand_exc_df["T5_Orthogonal_Ensemble"], oos_cand_exc_df)

    boot_wfo = compute_bootstrap_and_hansen_spa(
        bot_net_returns=res_t5_wfo.equity_daily["net_return"],
        ew56_returns=ew_ret_wfo,
        spy_returns=res_spy_wfo.equity_daily["net_return"],
        rf_daily=rf_wfo,
        candidate_net_returns_df=wfo_cand_net_df,
        n_boot=5000,
        mean_block=15.0,
        seed=42,
    )
    boot_oos = compute_bootstrap_and_hansen_spa(
        bot_net_returns=res_t5_oos.equity_daily["net_return"],
        ew56_returns=ew_ret_oos,
        spy_returns=res_spy_oos.equity_daily["net_return"],
        rf_daily=rf_oos,
        candidate_net_returns_df=oos_cand_net_df,
        n_boot=5000,
        mean_block=15.0,
        seed=42,
    )

    regimes_wfo_df = compute_six_regime_attribution(
        net_returns=res_t5_wfo.equity_daily["net_return"],
        cash_weights=res_t5_wfo.equity_daily["cash_weight"],
        benchmarks_daily=benchmarks_df,
        macro_fred_daily=macro_df,
        ew56_returns=ew_ret_wfo,
    )
    regimes_oos_df = compute_six_regime_attribution(
        net_returns=res_t5_oos.equity_daily["net_return"],
        cash_weights=res_t5_oos.equity_daily["cash_weight"],
        benchmarks_daily=benchmarks_df,
        macro_fred_daily=macro_df,
        ew56_returns=ew_ret_oos,
    )

    # 9. Evaluate Final GO / ITERATE / REJECT Verdict
    verdict, gates_list = evaluate_go_nogo_gates(
        t5_oos=res_t5_oos.metrics,
        t5_wfo=res_t5_wfo.metrics,
        ew_oos=res_ew_oos.metrics,
        ew_wfo=res_ew_wfo.metrics,
        vt_oos=res_vt_oos.metrics,
        vt_wfo=res_vt_wfo.metrics,
        spy_oos=res_spy_oos.metrics,
        spy_wfo=res_spy_wfo.metrics,
        delay_res=delay_summary,
        cost_oos=cost_sweep_oos,
        cost_wfo=cost_sweep_wfo,
        surv_res=surv_summary,
        delist_wfo=delist_wfo,
        dsr_wfo=dsr_wfo,
        pbo_res=pbo_result,
        boot_wfo=boot_wfo,
    )
    print(f"\n[Cycle 6] HONEST FINAL VERDICT: {verdict}", flush=True)
    for g in gates_list:
        print(f"  [{g['status']:7s}] {g['dimension']}: {g['observed']}", flush=True)

    # =========================================================================
    # PHASE E: GENERATE ALL 6 PUBLICATION-GRADE PNG DIAGNOSTIC CHARTS
    # =========================================================================
    print("\n[Cycle 6] PHASE E: Rendering visual diagnostic PNG charts under `reports/figures/`...", flush=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_10k_ibkr_account_growth(
        wfo_curves={
            "Tier 5 Champion Bot": res_t5_wfo.equity_daily["nav_10k_ibkr_tiered_shv"],
            "EW_56 Blue-Chips": res_ew_wfo.equity_daily["nav_10k_ibkr_tiered_shv"],
            "SPY (S&P 500)": res_spy_wfo.equity_daily["nav_10k_ibkr_tiered_shv"],
            "6-Stock Dividend Basket": res_a6_wfo.equity_daily["nav_10k_ibkr_tiered_shv"],
        },
        oos_curves={
            "Tier 5 Champion Bot": res_t5_oos.equity_daily["nav_10k_ibkr_tiered_shv"],
            "EW_56 Blue-Chips": res_ew_oos.equity_daily["nav_10k_ibkr_tiered_shv"],
            "NOBL Aristocrats ETF": res_nobl_oos.equity_daily["nav_10k_ibkr_tiered_shv"],
            "SPY (S&P 500)": res_spy_oos.equity_daily["nav_10k_ibkr_tiered_shv"],
            "6-Stock Dividend Basket": res_a6_oos.equity_daily["nav_10k_ibkr_tiered_shv"],
        },
        ibkr_modes_oos={k: v["ending_nav_usd"] for k, v in ibkr_4modes_oos.items()},
        out_path=FIGURES_DIR / "10k_ibkr_account_growth.png",
    )

    plot_equity_curves_vs_buy_and_hold(
        pretax_wfo={
            "Tier 5 Champion Bot": res_t5_wfo.equity_daily["nav_100k_pretax"],
            "EW_56 Blue-Chips": res_ew_wfo.equity_daily["nav_100k_pretax"],
            "VT_EW56 (10% Vol Target)": res_vt_wfo.equity_daily["nav_100k_pretax"],
            "SPY (S&P 500)": res_spy_wfo.equity_daily["nav_100k_pretax"],
            "6-Stock Dividend Basket": res_a6_wfo.equity_daily["nav_100k_pretax"],
        },
        aftertax_wfo={
            "Tier 5 Champion Bot": res_t5_wfo.equity_daily["nav_100k_after_tax"],
            "EW_56 Blue-Chips": res_ew_wfo.equity_daily["nav_100k_after_tax"],
            "VT_EW56 (10% Vol Target)": res_vt_wfo.equity_daily["nav_100k_after_tax"],
            "SPY (S&P 500)": res_spy_wfo.equity_daily["nav_100k_after_tax"],
            "6-Stock Dividend Basket": res_a6_wfo.equity_daily["nav_100k_after_tax"],
        },
        out_path=FIGURES_DIR / "equity_curves_vs_buy_and_hold.png",
    )

    plot_underwater_drawdowns(
        ibkr_10k_series_map={
            "Tier 5 Champion Bot": res_t5_wfo.equity_daily["nav_10k_ibkr_tiered_shv"],
            "EW_56 Blue-Chips": res_ew_wfo.equity_daily["nav_10k_ibkr_tiered_shv"],
            "SPY (S&P 500)": res_spy_wfo.equity_daily["nav_10k_ibkr_tiered_shv"],
        },
        out_path=FIGURES_DIR / "underwater_drawdowns_pct_and_usd.png",
    )

    plot_sleeve_correlation_matrix(
        returns_df=stitched_excess_df.drop(columns=["T5_Orthogonal_Ensemble"]),
        out_path=FIGURES_DIR / "sleeve_correlation_matrix.png",
    )

    plateau_grids = json.loads((REPORTS_DIR / "cycle2_plateau_grids.json").read_text(encoding="utf-8"))
    plot_parameter_stability_heatmaps(
        plateau_grids=plateau_grids,
        out_path=FIGURES_DIR / "parameter_stability_heatmaps.png",
    )

    plot_cost_and_delay_sensitivity(
        cost_sweep_wfo=cost_sweep_wfo,
        cost_sweep_oos=cost_sweep_oos,
        delay_summary=delay_summary,
        out_path=FIGURES_DIR / "cost_and_delay_sensitivity.png",
    )

    # Save complete Cycle 6 machine-readable master bundle for report generation
    # Extract concrete winning & losing closed episodes from Champion Tier 5 for plain-English storytelling
    closed_t5 = res_t5_wfo.trades_episodes[res_t5_wfo.trades_episodes["closed"] == True].copy()
    top_winners = closed_t5.sort_values("net_return", ascending=False).head(6).to_dict(orient="records")
    top_losers = closed_t5.sort_values("net_return", ascending=True).head(6).to_dict(orient="records")

    master_bundle = {
        "elapsed_sec": round(time.time() - t0, 1),
        "verdict": verdict,
        "gates": gates_list,
        "champion_metadata": champ_meta,
        "benchmarks_oos": {
            "B0_SPY_TR": res_spy_oos.metrics,
            "B0_NOBL_TR": res_nobl_oos.metrics,
            "B0_Anchor6_BH": res_a6_oos.metrics,
            "B1_EW56_TR": res_ew_oos.metrics,
            "B2_VT_EW56": res_vt_oos.metrics,
        },
        "benchmarks_wfo": {
            "B0_SPY_TR": res_spy_wfo.metrics,
            "B0_Anchor6_BH": res_a6_wfo.metrics,
            "B1_EW56_TR": res_ew_wfo.metrics,
            "B2_VT_EW56": res_vt_wfo.metrics,
        },
        "candidates_oos": {k: v.metrics for k, v in oos_results.items()},
        "candidates_wfo": {k: v.metrics for k, v in wfo_results.items()},
        "chronos_prospective": {
            "chronos_t5_2024_03": res_chronos_t5.metrics,
            "t1d_base_2024_03": base_t1d_c_t5.metrics,
            "ew56_2024_03": ew_c_t5.metrics,
            "chronos_2_2025_11": res_chronos_2.metrics if res_chronos_2 else None,
            "t1d_base_2025_11": base_t1d_c2.metrics if base_t1d_c2 else None,
        },
        "stress_suite": {
            "delay_t2": delay_summary,
            "cost_sweep_oos": cost_sweep_oos,
            "cost_sweep_wfo": cost_sweep_wfo,
            "zero_cash_oos_sharpe": res_zero_cash_oos.metrics["sharpe"],
            "zero_cash_oos_cagr": res_zero_cash_oos.metrics["cagr"],
            "zero_cash_wfo_sharpe": res_zero_cash_wfo.metrics["sharpe"],
            "zero_cash_wfo_cagr": res_zero_cash_wfo.metrics["cagr"],
            "survivorship_71": surv_summary,
            "delisting_mc_wfo": delist_wfo,
            "delisting_mc_oos": delist_oos,
            "jackknife_56": jackknife_summary,
            "int_100k_wfo": int_100k_wfo,
        },
        "ibkr_10k_4modes_wfo": ibkr_4modes_wfo,
        "ibkr_10k_4modes_oos": ibkr_4modes_oos,
        "yearly_10k_ibkr_wfo": res_t5_wfo.yearly_10k_ibkr.to_dict(orient="records"),
        "yearly_10k_ibkr_oos": res_t5_oos.yearly_10k_ibkr.to_dict(orient="records"),
        "statistical_tests": {
            "pbo_cscv_2008_2021": pbo_result,
            "dsr_wfo": dsr_wfo,
            "dsr_oos": dsr_oos,
            "bootstrap_spa_wfo": boot_wfo,
            "bootstrap_spa_oos": boot_oos,
        },
        "regimes_wfo": regimes_wfo_df.to_dict(orient="records"),
        "regimes_oos": regimes_oos_df.to_dict(orient="records"),
        "example_winning_episodes": top_winners,
        "example_losing_episodes": top_losers,
    }
    (REPORTS_DIR / "cycle6_master_results.json").write_text(json.dumps(master_bundle, indent=2), encoding="utf-8")
    print(f"[Cycle 6] Complete in {time.time() - t0:.1f}s -> saved reports/cycle6_master_results.json", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
