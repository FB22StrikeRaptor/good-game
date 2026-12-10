"""Cycle 5: Tier 4 Leak-Free AI / Financial NLP (`ProsusAI/finbert`) & TSFM (`Chronos`) Feature Extraction + Val Ablation.

Strict Vault Rule:
  - Generates `data/features/panel_tier4_features_v1.parquet` (`2020+` FinBERT SEC filing tone/deltas,
    and post-`2024-03-01` / post-`2025-11-01` zero-shot Chronos 20d volatility quantiles with pre-release dates = NaN).
  - Evaluates `T4A_FinBERT_Overlay` strictly on `finbert_val_2020_2021` (`2020-01-02 -> 2021-12-31`, `allow_final_oos=False`)!
  - Post-2022 `Final-OOS` FinBERT evaluation and post-2024/2025 Chronos prospective diagnostics remain
    strictly vaulted until Cycle 6 after Tier 5 ensemble weights are permanently frozen!
"""

from __future__ import annotations

import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import json
import sys
import time
import pandas as pd
import torch

from good_game.backtest.engine import BacktestEngine
from good_game.config import CLEAN_DATA_DIR, FEATURES_DATA_DIR, REPORTS_DIR
from good_game.strategies.tier0_benchmarks import B1_EW_Rebalanced
from good_game.strategies.tier1_classic import T1D_ResidMom_LowVol
from good_game.strategies.tier4_ai_nlp_tsfm import (
    T4A_FinBERT_FilingOverlay,
    build_and_save_tier4_panel,
)


def main() -> int:
    t0 = time.time()
    assert torch.cuda.is_available() and "+cu" in torch.__version__, "RTX 5090 CUDA wheel required!"
    print(f"[Cycle 5] RTX 5090 verified: {torch.__version__} {torch.cuda.get_device_capability(0)}", flush=True)

    benchmarks_df = pd.read_parquet(CLEAN_DATA_DIR / "benchmarks_daily.parquet")
    macro_df = pd.read_parquet(CLEAN_DATA_DIR / "macro_fred_daily.parquet")
    edgar_pit = pd.read_parquet(CLEAN_DATA_DIR / "edgar_pit_events.parquet")
    panel_56 = pd.read_parquet(FEATURES_DATA_DIR / "panel_core_features_v1.parquet")

    print("[Cycle 5] 1/2 Building leak-free `panel_tier4_features_v1.parquet` (FinBERT + post-release Chronos)...", flush=True)
    tier4_panel = build_and_save_tier4_panel(panel_56=panel_56, edgar_pit_events=edgar_pit, max_http_fetches=280, force=False)

    # Verify strict pre-release NaN enforcement on Chronos columns!
    pre_t5 = tier4_panel.loc[tier4_panel.index.get_level_values("date") < pd.Timestamp("2024-03-01"), "chronos_t5_vol_q90"]
    assert pre_t5.isna().all(), "Leakage error: chronos_t5_vol_q90 populated prior to 2024-03-01!"
    post_t5 = tier4_panel.loc[tier4_panel.index.get_level_values("date") >= pd.Timestamp("2024-03-01"), "chronos_t5_vol_q90"]
    assert post_t5.notna().all(), "Missing chronos_t5_vol_q90 values on/after 2024-03-01!"
    print(f"  -> Saved panel_tier4_features_v1.parquet shape={tier4_panel.shape} (pre-release Chronos NaN guard verified!)", flush=True)

    # Evaluate FinBERT SEC filing overlay strictly on `2020-01-02 -> 2021-12-31` (`allow_final_oos=False`!)
    print("[Cycle 5] 2/2 Running Post-2020 FinBERT SEC Filing Overlay ablation on `finbert_val_2020_2021`...", flush=True)
    d_idx = panel_56.index.get_level_values("date")
    sub_2020_2021 = panel_56.loc[(d_idx >= pd.Timestamp("2020-01-02")) & (d_idx <= pd.Timestamp("2021-12-31"))]
    tier4_val = tier4_panel.loc[tier4_panel.index.get_level_values("date") <= pd.Timestamp("2021-12-31")]

    engine = BacktestEngine(macro_fred_daily=macro_df, benchmarks_daily=benchmarks_df)
    res_ew = engine.run(B1_EW_Rebalanced(), sub_2020_2021, "finbert_val_2020_2021", role="benchmark", persist=False)
    ew_r = res_ew.equity_daily["net_return"]

    base_t1d = T1D_ResidMom_LowVol(name="T1D_Base_2020_2021")
    res_base = engine.run(
        strategy=base_t1d,
        eval_panel=sub_2020_2021,
        split_name="finbert_val_2020_2021",
        role="candidate",
        allow_final_oos=False,
        persist=True,
        ew56_benchmark_returns=ew_r,
        notes="Unfiltered T1D Residual Momentum baseline over the post-2020 FinBERT validation window (2020-2021).",
    )

    fb_strat = T4A_FinBERT_FilingOverlay(
        base_strategy=T1D_ResidMom_LowVol(),
        tier4_panel=tier4_val,
        name="T4A_FinBERT_Overlay",
    )
    res_fb = engine.run(
        strategy=fb_strat,
        eval_panel=sub_2020_2021,
        split_name="finbert_val_2020_2021",
        role="candidate",
        allow_final_oos=False,
        persist=True,
        ew56_benchmark_returns=ew_r,
        notes=(
            "Pre-2019 FinBERT (`ProsusAI/finbert`) SEC 10-K/10-Q sentiment & tone-delta overlay tested strictly "
            "post-training-cutoff on 2020-2021 (`filingDate + 1 NYSE day`). Vetoes severely deteriorating filings "
            "and tilts modestly toward improving regulatory sentiment."
        ),
    )

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "tier4_rows": int(len(tier4_panel)),
        "chronos_c2_populated": bool(tier4_panel["chronos2_vol_q90"].notna().any()),
        "finbert_val_2020_2021": {
            "EW56_sharpe": round(res_ew.metrics["sharpe"], 4),
            "T1D_base_sharpe": round(res_base.metrics["sharpe"], 4),
            "T1D_base_cagr_pct": round(res_base.metrics["cagr"] * 100, 2),
            "T1D_base_max_dd_pct": round(res_base.metrics["max_drawdown"] * 100, 2),
            "T4A_finbert_sharpe": round(res_fb.metrics["sharpe"], 4),
            "T4A_finbert_cagr_pct": round(res_fb.metrics["cagr"] * 100, 2),
            "T4A_finbert_max_dd_pct": round(res_fb.metrics["max_drawdown"] * 100, 2),
        },
    }
    (REPORTS_DIR / "cycle5_tier4_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# Cycle 5 Summary — Tier 4 Leak-Free Financial NLP (`ProsusAI/finbert`) & TSFM (`Chronos`) Audit",
        "",
        "> **Strict Anti-Contamination Protocol (Glasserman & Lin 2024; Sarkar & Vafa 2024):**",
        "> 1. `ProsusAI/finbert` (trained strictly on pre-2019 corpora) scored post-2019 SEC `10-K`/`10-Q` filings (`filingDate + 1 NYSE trading day`) into `panel_tier4_features_v1.parquet` and was evaluated strictly on `2020–2021` Validation (`Final-OOS 2022–2026` remains locked until Cycle 6!).",
        "> 2. Zero-shot `amazon/chronos-t5-small` (released `2024-02-21`, scored strictly `>= 2024-03-01`) and `amazon/chronos-2` (released `2025-10-30`, scored strictly `>= 2025-11-01`) forecasted 20-day log-volatility quantiles (`q10, q90`) into `panel_tier4_features_v1.parquet` with **100% `NaN` enforced before release dates**, reserved strictly as standalone post-release prospective diagnostics in Cycle 6 (excluded from `2018–2021` Val & Tier 5 ensemble).",
        "",
        "## Post-2020 Validation Ablation (`2020-01-02` -> `2021-12-31`)",
        "",
        "| Strategy | Pre-Tax CAGR | Sharpe | MaxDD | Turnover | $10k IBKR End |",
        "|---|---:|---:|---:|---:|---:|",
        f"| `T1D_Base_2020_2021` (No NLP) | {res_base.metrics['cagr']*100:.2f}% | **{res_base.metrics['sharpe']:.3f}** | {res_base.metrics['max_drawdown']*100:.2f}% | {res_base.metrics['annual_one_way_turnover']*100:.0f}% | ${res_base.metrics['ibkr_10k']['ending_nav_usd']:,.0f} |",
        f"| `T4A_FinBERT_Overlay` (+SEC FinBERT) | {res_fb.metrics['cagr']*100:.2f}% | **{res_fb.metrics['sharpe']:.3f}** | {res_fb.metrics['max_drawdown']*100:.2f}% | {res_fb.metrics['annual_one_way_turnover']*100:.0f}% | ${res_fb.metrics['ibkr_10k']['ending_nav_usd']:,.0f} |",
        "",
    ]
    (REPORTS_DIR / "cycle5_tier4_summary.md").write_text("\n".join(md), encoding="utf-8")
    print("[Cycle 5] Complete:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
