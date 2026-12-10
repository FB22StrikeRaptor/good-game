"""Cycle 3: Tier 2 GPU GBDTs (`T2A_GBDT_CSRank`) & Triple-Barrier Meta-Labeler (`T2B_MetaLabel_Filter`).

Protocol:
  1. Strictly isolate data <= 2021-12-31 (`Final-OOS` remains 100% vaulted!).
  2. Run Optuna hyperparameter search ONCE on `Dev (2000-2017)` Purged & Embargoed 5-Fold CV
     (30 trials per model family, seed=42; NEVER nested inside annual WFO).
  3. Freeze tuned hyperparameters and train annual expanding WFO models (`2008..2021`,
     purging `H+1` trading days before every Jan 1 boundary).
  4. Evaluate `T2A_XGB_CUDA`, `T2A_LGB_CPU24`, `T2A_CatBoost`, `T2A_GBDT_CSRank` (ensemble),
     and `T2B_MetaLabel_Filter` on `wfo_dev_2008_2017`, `val_2018_2021`, and `stitched_2008_2021`.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
import numpy as np
import optuna
import pandas as pd

from good_game.backtest.engine import BacktestEngine
from good_game.config import CLEAN_DATA_DIR, FEATURES_DATA_DIR, MODELS_DIR, REPORTS_DIR, load_splits_config
from good_game.strategies.tier0_benchmarks import B1_EW_Rebalanced
from good_game.strategies.tier2_gbdt import (
    T2A_GBDT_CSRank,
    T2B_MetaLabel_Filter,
    WalkForwardStrategyContainer,
    _probe_catboost_gpu,
)
from good_game.validation.purged_cv import PurgedEmbargoedKFold, generate_annual_wfo_splits


optuna.logging.set_verbosity(optuna.logging.WARNING)


def _slice_panel(panel: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    d = panel.index.get_level_values("date")
    return panel.loc[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]


def tune_t2a_on_dev_purged_cv(
    dev_panel: pd.DataFrame,
    macro_df: pd.DataFrame,
    engine: BacktestEngine,
    n_trials: int = 30,
) -> dict:
    dev_dates = dev_panel.index.get_level_values("date").unique().sort_values()
    pkf = PurgedEmbargoedKFold(n_splits=5, horizon_days=60, embargo_days=5)
    folds = pkf.split_dates(dev_dates)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "backend": "xgb",  # Fast RTX 5090 CUDA surrogate during CV search; applied across ensemble in WFO
            "max_depth": trial.suggest_int("max_depth", 3, 5),
            "n_estimators": trial.suggest_int("n_estimators", 100, 220, step=20),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.06, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 5.0, 50.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 200, 450, step=50),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.50, 0.70),
            "w_horizon_20": trial.suggest_float("w_horizon_20", 0.30, 0.70),
            "k_top": trial.suggest_categorical("k_top", [14, 16, 18]),
            "seed": 42,
        }
        params["k_hold"] = params["k_top"] + 8
        fold_sharpes: list[float] = []
        for fold in folds:
            tr_p = dev_panel.loc[dev_panel.index.get_level_values("date").isin(fold.train_dates)]
            te_p = dev_panel.loc[dev_panel.index.get_level_values("date").isin(fold.test_dates)]
            mdl = T2A_GBDT_CSRank(**params)
            mdl.fit(tr_p, macro_df)
            res = engine.run(mdl, te_p, f"cv_f{fold.fold_id}", persist=False)
            fold_sharpes.append(res.metrics["sharpe"])
        return float(np.mean(fold_sharpes))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    best["k_hold"] = int(best["k_top"]) + 8
    best["best_cv_sharpe"] = round(float(study.best_value), 4)
    return best


def tune_t2b_on_dev_purged_cv(
    dev_panel: pd.DataFrame,
    macro_df: pd.DataFrame,
    engine: BacktestEngine,
    n_trials: int = 30,
) -> dict:
    dev_dates = dev_panel.index.get_level_values("date").unique().sort_values()
    pkf = PurgedEmbargoedKFold(n_splits=5, horizon_days=20, embargo_days=5)
    folds = pkf.split_dates(dev_dates)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 4),
            "n_estimators": trial.suggest_int("n_estimators", 80, 180, step=20),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.06, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 10.0, 50.0, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 80, 220, step=20),
            "prob_thresh": trial.suggest_float("prob_thresh", 0.50, 0.58),
            "seed": 42,
        }
        fold_sharpes: list[float] = []
        for fold in folds:
            tr_p = dev_panel.loc[dev_panel.index.get_level_values("date").isin(fold.train_dates)]
            te_p = dev_panel.loc[dev_panel.index.get_level_values("date").isin(fold.test_dates)]
            mdl = T2B_MetaLabel_Filter(**params)
            mdl.fit(tr_p, macro_df)
            res = engine.run(mdl, te_p, f"cv_f{fold.fold_id}", persist=False)
            fold_sharpes.append(res.metrics["sharpe"])
        return float(np.mean(fold_sharpes))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    best["best_cv_sharpe"] = round(float(study.best_value), 4)
    return best


def fit_wfo_container_t2a(
    panel_pre2022: pd.DataFrame,
    macro_df: pd.DataFrame,
    best_params: dict,
    backend: str,
    strat_name: str,
) -> WalkForwardStrategyContainer:
    dates = panel_pre2022.index.get_level_values("date").unique().sort_values()
    splits = generate_annual_wfo_splits(dates, start_oos_year=2008, end_oos_year=2021, horizon_days=60, allow_final_oos=False)
    models_by_yr: dict[int, T2A_GBDT_CSRank] = {}

    kw = {k: v for k, v in best_params.items() if k != "best_cv_sharpe"}
    kw["backend"] = backend
    kw["seed"] = 42

    for wf in splits:
        yr = int(wf.test_dates[0].year)
        tr_p = panel_pre2022.loc[panel_pre2022.index.get_level_values("date").isin(wf.train_dates)]
        mdl = T2A_GBDT_CSRank(name=strat_name, **kw)
        mdl.fit(tr_p, macro_df)
        models_by_yr[yr] = mdl

    return WalkForwardStrategyContainer(
        name=strat_name,
        tier="Tier2",
        family="ml_gbdt",
        models_by_year=models_by_yr,
        params=kw,
    )


def fit_wfo_container_t2b(
    panel_pre2022: pd.DataFrame,
    macro_df: pd.DataFrame,
    best_params: dict,
) -> WalkForwardStrategyContainer:
    dates = panel_pre2022.index.get_level_values("date").unique().sort_values()
    splits = generate_annual_wfo_splits(dates, start_oos_year=2008, end_oos_year=2021, horizon_days=20, allow_final_oos=False)
    models_by_yr: dict[int, T2B_MetaLabel_Filter] = {}

    kw = {k: v for k, v in best_params.items() if k != "best_cv_sharpe"}
    kw["seed"] = 42

    for wf in splits:
        yr = int(wf.test_dates[0].year)
        tr_p = panel_pre2022.loc[panel_pre2022.index.get_level_values("date").isin(wf.train_dates)]
        mdl = T2B_MetaLabel_Filter(name="T2B_MetaLabel_Filter", **kw)
        mdl.fit(tr_p, macro_df)
        models_by_yr[yr] = mdl

    return WalkForwardStrategyContainer(
        name="T2B_MetaLabel_Filter",
        tier="Tier2",
        family="mean_reversion",
        models_by_year=models_by_yr,
        params=kw,
    )


def main() -> int:
    t0 = time.time()
    benchmarks_df = pd.read_parquet(CLEAN_DATA_DIR / "benchmarks_daily.parquet")
    macro_df = pd.read_parquet(CLEAN_DATA_DIR / "macro_fred_daily.parquet")
    full_panel = pd.read_parquet(FEATURES_DATA_DIR / "panel_core_features_v1.parquet")

    # STRICT VAULT BARRIER: Physically drop all >= 2022-01-03 rows in Cycle 3!
    panel_pre2022 = full_panel.loc[full_panel.index.get_level_values("date") <= pd.Timestamp("2021-12-31")].copy()
    dev_panel = _slice_panel(panel_pre2022, "2000-01-03", "2017-12-29")

    cb_gpu = _probe_catboost_gpu()
    print(f"[Cycle 3] CatBoost GPU available={cb_gpu} (24-thread CPU fallback automatic if False)")

    engine = BacktestEngine(macro_fred_daily=macro_df, benchmarks_daily=benchmarks_df)

    print("[Cycle 3] 1/4 Tuning T2A_GBDT_CSRank ONCE on Dev (2000-2017) Purged 5-Fold CV (30 trials)...")
    best_t2a = tune_t2a_on_dev_purged_cv(dev_panel, macro_df, engine, n_trials=30)
    print("  -> Best T2A params:", best_t2a)

    print("[Cycle 3] 2/4 Tuning T2B_MetaLabel_Filter ONCE on Dev (2000-2017) Purged 5-Fold CV (30 trials)...")
    best_t2b = tune_t2b_on_dev_purged_cv(dev_panel, macro_df, engine, n_trials=30)
    print("  -> Best T2B params:", best_t2b)

    print("[Cycle 3] 3/4 Training Expanding Annual WFO models (2008..2021, purged H+1 days before Jan 1)...")
    wfo_xgb = fit_wfo_container_t2a(panel_pre2022, macro_df, best_t2a, "xgb", "T2A_XGB_CUDA")
    wfo_lgb = fit_wfo_container_t2a(panel_pre2022, macro_df, best_t2a, "lgb", "T2A_LGB_CPU24")
    wfo_cat = fit_wfo_container_t2a(panel_pre2022, macro_df, best_t2a, "cat", "T2A_CatBoost")
    wfo_ens = fit_wfo_container_t2a(panel_pre2022, macro_df, best_t2a, "ensemble", "T2A_GBDT_CSRank")
    wfo_t2b = fit_wfo_container_t2b(panel_pre2022, macro_df, best_t2b)

    tier2_dir = MODELS_DIR / "tier2"
    tier2_dir.mkdir(parents=True, exist_ok=True)
    (tier2_dir / "best_params_tier2.json").write_text(
        json.dumps({"T2A": best_t2a, "T2B": best_t2b, "catboost_gpu": cb_gpu}, indent=2),
        encoding="utf-8",
    )
    with (tier2_dir / "wfo_2008_2021_containers.pkl").open("wb") as fh:
        pickle.dump(
            {
                "T2A_XGB_CUDA": wfo_xgb,
                "T2A_LGB_CPU24": wfo_lgb,
                "T2A_CatBoost": wfo_cat,
                "T2A_GBDT_CSRank": wfo_ens,
                "T2B_MetaLabel_Filter": wfo_t2b,
            },
            fh,
        )

    splits = load_splits_config()["splits"]
    windows = [
        ("wfo_dev_2008_2017", splits["wfo_dev"]["start"], splits["wfo_dev"]["end"]),
        ("val_2018_2021", splits["val"]["start"], splits["val"]["end"]),
        ("stitched_2008_2021", splits["stitched_dev_val_wfo"]["start"], splits["stitched_dev_val_wfo"]["end"]),
    ]

    ew_by_split: dict[str, pd.Series] = {}
    ew_sr_by_split: dict[str, float] = {}
    for sname, s_dt, e_dt in windows:
        sub = _slice_panel(panel_pre2022, s_dt, e_dt)
        r_ew = engine.run(B1_EW_Rebalanced(), sub, sname, role="benchmark", persist=False)
        ew_by_split[sname] = r_ew.equity_daily["net_return"]
        ew_sr_by_split[sname] = r_ew.metrics["sharpe"]

    print("[Cycle 3] 4/4 Evaluating Tier 2 WFO models across WFO-Dev / Val / Stitched...")
    summary_rows: list[dict] = []
    containers = [
        (
            wfo_xgb,
            "GPU XGBoost (`device='cuda'`) cross-sectional Huber + LambdaRank ranker across 20d/60d excess returns.",
        ),
        (
            wfo_lgb,
            "24-thread LightGBM cross-sectional Huber ranker across 20d/60d excess returns.",
        ),
        (
            wfo_cat,
            "CatBoost symmetric-tree Huber ranker across 20d/60d excess returns.",
        ),
        (
            wfo_ens,
            "Full Tier 2A Ensemble combining GPU XGBoost (Huber + LambdaRank) + LightGBM + CatBoost across 20d & 60d "
            "volatility-normalized cross-sectional excess returns, refitted annually with 61-day pre-January purge.",
        ),
        (
            wfo_t2b,
            "Triple-Barrier Meta-Labeling Filter (López de Prado 2018) vetting T1A + T1B pullback/peer-RV candidates "
            "using Platt-calibrated GPU XGBoost + LightGBM probability estimates.",
        ),
    ]

    for strat_c, note_txt in containers:
        # Precompute stitched 2008-2021 signals once per container so sub-slices are fast and exact
        stitched_sub = _slice_panel(panel_pre2022, "2008-01-02", "2021-12-31")
        raw_2008_2021 = strat_c.precompute_signals(stitched_sub, macro_df)
        for sname, s_dt, e_dt in windows:
            sub = _slice_panel(panel_pre2022, s_dt, e_dt)
            sig_slice = raw_2008_2021.loc[pd.Timestamp(s_dt) : pd.Timestamp(e_dt)]
            res = engine.run(
                strategy=strat_c,
                eval_panel=sub,
                split_name=sname,
                role="candidate",
                allow_final_oos=False,
                persist=True,
                ew56_benchmark_returns=ew_by_split[sname],
                precomputed_raw_signals=sig_slice,
                notes=note_txt,
            )
            m = res.metrics
            summary_rows.append(
                {
                    "split": sname,
                    "strategy": strat_c.name,
                    "cagr_pct": round(m["cagr"] * 100, 2),
                    "after_tax_cagr_pct": round(m["after_tax"]["after_tax_cagr_post_liquidation"] * 100, 2),
                    "sharpe": round(m["sharpe"], 3),
                    "ew56_sharpe": round(ew_sr_by_split[sname], 3),
                    "sortino": round(m["sortino"], 3),
                    "upi": round(m["upi"], 3),
                    "max_dd_pct": round(m["max_drawdown"] * 100, 2),
                    "turnover_pct": round(m["annual_one_way_turnover"] * 100, 1),
                    "med_hold_d": m["median_hold_days"],
                    "mean_hold_d": m["mean_hold_days"],
                    "ibkr_10k_end_usd": m["ibkr_10k"]["ending_nav_usd"],
                }
            )
            print(
                f"  {strat_c.name:20s} | {sname:18s} | SR={m['sharpe']:5.3f} (EW56={ew_sr_by_split[sname]:5.3f}) "
                f"| CAGR={m['cagr']*100:5.2f}% | MaxDD={m['max_drawdown']*100:6.2f}% | Turn={m['annual_one_way_turnover']*100:5.1f}%"
            )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(REPORTS_DIR / "cycle3_tier2_table.csv", index=False)

    md = [
        "# Cycle 3 Summary — Tier 2 GPU Gradient Boosted Trees & Triple-Barrier Meta-Labeling",
        "",
        f"> **Runtime & Leakage Hygiene:** Tuned ONCE on `Dev (2000–2017)` Purged & Embargoed 5-Fold CV (`30` trials each for `T2A` and `T2B`, `seed=42`; total Cycle 3 elapsed `{time.time() - t0:.1f}s`). Zero nested WFO tuning; `H+1` days purged prior to every January 1 refit (`2008–2021`); `Final-OOS (2022–2026)` remained physically unloaded.",
        "",
        "## 1. Tuned Hyperparameters (`Dev 2000–2017` Purged 5-Fold CV)",
        f"- **`T2A_GBDT_CSRank`:** `{json.dumps(best_t2a)}`",
        f"- **`T2B_MetaLabel_Filter`:** `{json.dumps(best_t2b)}`",
        "",
        "## 2. Walk-Forward OOS Performance (`2008–2017`, `2018–2021`, `2008–2021`)",
        "",
        "| Split | Strategy | Pre-Tax CAGR | After-Tax CAGR | Sharpe | `EW_56` Sharpe | Sortino | UPI | MaxDD | Turnover | Med/Mean Hold | $10k IBKR End |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in df_sum.iterrows():
        md.append(
            f"| `{r['split']}` | `{r['strategy']}` | {r['cagr_pct']:.2f}% | {r['after_tax_cagr_pct']:.2f}% | "
            f"**{r['sharpe']:.3f}** | {r['ew56_sharpe']:.3f} | {r['sortino']:.3f} | {r['upi']:.3f} | "
            f"{r['max_dd_pct']:.2f}% | {r['turnover_pct']:.0f}% | {r['med_hold_d']:.0f}d / {r['mean_hold_d']:.1f}d | "
            f"${r['ibkr_10k_end_usd']:,.0f} |"
        )
    md.append("")
    (REPORTS_DIR / "cycle3_tier2_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[Cycle 3] Completed in {time.time() - t0:.1f}s -> saved reports/cycle3_tier2_summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
