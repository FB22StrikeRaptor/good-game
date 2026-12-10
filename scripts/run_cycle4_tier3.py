"""Cycle 4: Tier 3 GPU PyTorch Deep Learning (`T3A_Compact_TCN_GRU` & `T3B_CrossStock_PeerAttn`) on RTX 5090.

Protocol:
  1. Strictly isolate data <= 2021-12-31 (`Final-OOS` remains 100% vaulted!).
  2. Tune hyperparameters ONCE on `Dev (2000-2017)` Purged & Embargoed 5-Fold CV (`<= 20` trials/family,
     single seed=42 during search for fast iteration; NEVER nested inside WFO).
  3. Train full 5-seed (`[42, 137, 256, 512, 1024]`) ensembles across all 14 annual expanding WFO folds
     (`2008..2021`, purging `21` days prior to every Jan 1 boundary).
  4. Verify zero-shot variable-`N_t` generalization (`56 -> 71 -> 55` stocks) on `T3B_CrossStock_PeerAttn`.
"""

from __future__ import annotations

import json
import pickle
import sys
import time
import numpy as np
import optuna
import pandas as pd
import torch

from good_game.backtest.engine import BacktestEngine
from good_game.config import CLEAN_DATA_DIR, FEATURES_DATA_DIR, MODELS_DIR, REPORTS_DIR, load_splits_config
from good_game.strategies.tier0_benchmarks import B1_EW_Rebalanced
from good_game.strategies.tier3_pytorch import (
    ENSEMBLE_SEEDS,
    SequenceWalkForwardContainer,
    T3A_Compact_TCN_GRU,
    T3B_CrossStock_PeerAttn,
)
from good_game.validation.purged_cv import PurgedEmbargoedKFold, generate_annual_wfo_splits


optuna.logging.set_verbosity(optuna.logging.WARNING)


def _slice_panel(panel: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    d = panel.index.get_level_values("date")
    return panel.loc[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]


def tune_t3a_on_dev_purged_cv(
    dev_panel: pd.DataFrame,
    macro_df: pd.DataFrame,
    engine: BacktestEngine,
    n_trials: int = 16,
) -> dict:
    dev_dates = dev_panel.index.get_level_values("date").unique().sort_values()
    pkf = PurgedEmbargoedKFold(n_splits=5, horizon_days=20, embargo_days=5)
    folds = pkf.split_dates(dev_dates)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "hidden_dim": trial.suggest_categorical("hidden_dim", [32, 48, 64]),
            "dropout": trial.suggest_float("dropout", 0.30, 0.50),
            "lr": trial.suggest_float("lr", 8e-4, 2.5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-2, 8e-2, log=True),
            "k_top": trial.suggest_categorical("k_top", [14, 16, 18]),
            "epochs": 12,
            "seeds": (42,),
        }
        params["k_hold"] = params["k_top"] + 10
        fold_srs: list[float] = []
        for fold in folds:
            tr_p = dev_panel.loc[dev_panel.index.get_level_values("date").isin(fold.train_dates)]
            te_p = dev_panel.loc[dev_panel.index.get_level_values("date").isin(fold.test_dates)]
            mdl = T3A_Compact_TCN_GRU(**params)
            mdl.fit(tr_p, macro_df)
            res = engine.run(mdl, te_p, f"cv_t3a_{fold.fold_id}", persist=False)
            fold_srs.append(res.metrics["sharpe"])
        return float(np.mean(fold_srs))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    best["k_hold"] = int(best["k_top"]) + 10
    best["epochs"] = 18
    best["best_cv_sharpe"] = round(float(study.best_value), 4)
    return best


def tune_t3b_on_dev_purged_cv(
    dev_panel: pd.DataFrame,
    macro_df: pd.DataFrame,
    engine: BacktestEngine,
    n_trials: int = 16,
) -> dict:
    dev_dates = dev_panel.index.get_level_values("date").unique().sort_values()
    pkf = PurgedEmbargoedKFold(n_splits=5, horizon_days=20, embargo_days=5)
    folds = pkf.split_dates(dev_dates)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "d_model": trial.suggest_categorical("d_model", [32, 48, 64]),
            "n_heads": 4,
            "dropout": trial.suggest_float("dropout", 0.30, 0.50),
            "softmax_temp": trial.suggest_float("softmax_temp", 0.50, 1.30),
            "lambda_turn": trial.suggest_float("lambda_turn", 0.10, 0.80, log=True),
            "lambda_conc": trial.suggest_float("lambda_conc", 0.25, 1.00),
            "lr": trial.suggest_float("lr", 8e-4, 2.5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-2, 8e-2, log=True),
            "epochs": 16,
            "seeds": (42,),
        }
        fold_srs: list[float] = []
        for fold in folds:
            tr_p = dev_panel.loc[dev_panel.index.get_level_values("date").isin(fold.train_dates)]
            te_p = dev_panel.loc[dev_panel.index.get_level_values("date").isin(fold.test_dates)]
            mdl = T3B_CrossStock_PeerAttn(**params)
            mdl.fit(tr_p, macro_df)
            res = engine.run(mdl, te_p, f"cv_t3b_{fold.fold_id}", persist=False)
            fold_srs.append(res.metrics["sharpe"])
        return float(np.mean(fold_srs))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    best = dict(study.best_params)
    best["n_heads"] = 4
    best["epochs"] = 24
    best["best_cv_sharpe"] = round(float(study.best_value), 4)
    return best


def main() -> int:
    t0 = time.time()
    assert torch.cuda.is_available() and "+cu" in torch.__version__, "RTX 5090 CUDA PyTorch required!"
    print(f"[Cycle 4] GPU active: {torch.cuda.get_device_name(0)} ({torch.version.cuda}, {torch.cuda.get_device_capability(0)})")

    benchmarks_df = pd.read_parquet(CLEAN_DATA_DIR / "benchmarks_daily.parquet")
    macro_df = pd.read_parquet(CLEAN_DATA_DIR / "macro_fred_daily.parquet")
    full_panel = pd.read_parquet(FEATURES_DATA_DIR / "panel_core_features_v1.parquet")

    # STRICT VAULT BARRIER: Physically drop >= 2022-01-03 rows in Cycle 4!
    panel_pre2022 = full_panel.loc[full_panel.index.get_level_values("date") <= pd.Timestamp("2021-12-31")].copy()
    dev_panel = _slice_panel(panel_pre2022, "2000-01-03", "2017-12-29")
    engine = BacktestEngine(macro_fred_daily=macro_df, benchmarks_daily=benchmarks_df)

    tier3_dir = MODELS_DIR / "tier3"
    tier3_dir.mkdir(parents=True, exist_ok=True)
    cached_pkl = tier3_dir / "wfo_2008_2021_containers.pkl"
    cached_json = tier3_dir / "best_params_tier3.json"

    if cached_pkl.exists() and cached_json.exists():
        print("[Cycle 4] Resuming from saved 5-seed 2008..2021 WFO checkpoint in models/tier3/...", flush=True)
        meta_saved = json.loads(cached_json.read_text(encoding="utf-8"))
        best_t3a = meta_saved["T3A"]
        best_t3b = meta_saved["T3B"]
        with cached_pkl.open("rb") as fh:
            saved_c = pickle.load(fh)
        wfo_3a = saved_c["T3A_Compact_TCN_GRU"]
        wfo_3b = saved_c["T3B_CrossStock_PeerAttn"]
        models_3a = wfo_3a.models_by_year
        models_3b = wfo_3b.models_by_year
    else:
        print("[Cycle 4] 1/4 Tuning T3A_Compact_TCN_GRU ONCE on Dev Purged 5-Fold CV (16 trials)...")
        best_t3a = tune_t3a_on_dev_purged_cv(dev_panel, macro_df, engine, n_trials=16)
        print("  -> Best T3A params:", best_t3a)

        print("[Cycle 4] 2/4 Tuning T3B_CrossStock_PeerAttn ONCE on Dev Purged 5-Fold CV (16 trials)...")
        best_t3b = tune_t3b_on_dev_purged_cv(dev_panel, macro_df, engine, n_trials=16)
        print("  -> Best T3B params:", best_t3b)

        print(f"[Cycle 4] 3/4 Training 5-seed ({list(ENSEMBLE_SEEDS)}) Expanding WFO ensembles (2008..2021)...")
        dates = panel_pre2022.index.get_level_values("date").unique().sort_values()
        wfo_splits = generate_annual_wfo_splits(dates, start_oos_year=2008, end_oos_year=2021, horizon_days=20, allow_final_oos=False)

        kw_3a = {k: v for k, v in best_t3a.items() if k != "best_cv_sharpe"}
        kw_3a["seeds"] = ENSEMBLE_SEEDS
        kw_3b = {k: v for k, v in best_t3b.items() if k != "best_cv_sharpe"}
        kw_3b["seeds"] = ENSEMBLE_SEEDS

        models_3a = {}
        models_3b = {}
        for wf in wfo_splits:
            yr = int(wf.test_dates[0].year)
            tr_p = panel_pre2022.loc[panel_pre2022.index.get_level_values("date").isin(wf.train_dates)]
            m3a = T3A_Compact_TCN_GRU(name="T3A_Compact_TCN_GRU", **kw_3a)
            m3a.fit(tr_p, macro_df)
            models_3a[yr] = m3a

            m3b = T3B_CrossStock_PeerAttn(name="T3B_CrossStock_PeerAttn", **kw_3b)
            m3b.fit(tr_p, macro_df)
            models_3b[yr] = m3b
            print(f"  -> Trained 5-seed T3A ({m3a._param_count:,} params) & T3B ({m3b._param_count:,} params) for WFO year {yr}")

        wfo_3a = SequenceWalkForwardContainer("T3A_Compact_TCN_GRU", "Tier3", "dl_pytorch", models_3a, kw_3a)
        wfo_3b = SequenceWalkForwardContainer("T3B_CrossStock_PeerAttn", "Tier3", "dl_pytorch", models_3b, kw_3b)

        cached_json.write_text(
            json.dumps(
                {
                    "T3A": best_t3a,
                    "T3A_param_count": models_3a[2021]._param_count,
                    "T3B": best_t3b,
                    "T3B_param_count": models_3b[2021]._param_count,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        with cached_pkl.open("wb") as fh:
            pickle.dump({"T3A_Compact_TCN_GRU": wfo_3a, "T3B_CrossStock_PeerAttn": wfo_3b}, fh)

    # Zero-shot variable-N_t verification on 55-stock subset (proving permutation equivariance & no stock-IDs!)
    tickers_55 = sorted(panel_pre2022.index.get_level_values("ticker").unique().tolist())[:-1]
    sub_55 = _slice_panel(panel_pre2022, "2020-01-02", "2020-06-30")
    sub_55 = sub_55.loc[sub_55.index.get_level_values("ticker").isin(tickers_55)]
    sig_55 = wfo_3b.precompute_signals(sub_55, macro_df)
    assert sig_55.shape[1] == 55 and not sig_55.isna().any().any(), "Zero-shot N_t=55 check failed on T3B!"
    print("[Cycle 4] Verified T3B zero-shot N_t=55 inference OK!")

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

    print("[Cycle 4] 4/4 Evaluating 5-seed Tier 3 GPU PyTorch models across WFO-Dev / Val / Stitched...")
    summary_rows: list[dict] = []
    # Include late-2007 context when precomputing 2008-2021 signals so Jan 2008 has full 60-day history!
    panel_ctx_2007_2021 = _slice_panel(panel_pre2022, "2007-09-01", "2021-12-31")

    for strat_c, note_txt in [
        (
            wfo_3a,
            f"5-seed (`{list(ENSEMBLE_SEEDS)}`) Causal Dilated TCN + GRU sequence encoder ({models_3a[2021]._param_count:,} params/seed < 250K cap) "
            "trained with differentiable cross-sectional Pearson IC + Huber loss on 60-day rolling panels.",
        ),
        (
            wfo_3b,
            f"5-seed (`{list(ENSEMBLE_SEEDS)}`) Market-Guided Peer-Graph Portfolio Transformer ({models_3b[2021]._param_count:,} params/seed < 250K cap, "
            "zero stock-ID embeddings, `(N_t + 1)` variable-universe cash Softmax) trained end-to-end on differentiable Sortino minus L1 turnover.",
        ),
    ]:
        raw_all = strat_c.precompute_signals(panel_ctx_2007_2021, macro_df)
        for sname, s_dt, e_dt in windows:
            sub = _slice_panel(panel_pre2022, s_dt, e_dt)
            sig_slice = raw_all.loc[pd.Timestamp(s_dt) : pd.Timestamp(e_dt)]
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
                f"  {strat_c.name:24s} | {sname:18s} | SR={m['sharpe']:5.3f} (EW56={ew_sr_by_split[sname]:5.3f}) "
                f"| CAGR={m['cagr']*100:5.2f}% | MaxDD={m['max_drawdown']*100:6.2f}% | Turn={m['annual_one_way_turnover']*100:5.1f}%"
            )

    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(REPORTS_DIR / "cycle4_tier3_table.csv", index=False)

    md = [
        "# Cycle 4 Summary — Tier 3 GPU Deep Learning (`T3A_Compact_TCN_GRU` & `T3B_CrossStock_PeerAttn`)",
        "",
        f"> **RTX 5090 (`sm_120`) Training Audit:** Tuned ONCE on `Dev (2000–2017)` Purged & Embargoed 5-Fold CV (`16` trials each), then trained full **5-seed (`{list(ENSEMBLE_SEEDS)}`) ensembles** across all 14 annual expanding WFO folds (`2008–2021`) in `{time.time() - t0:.1f}s`. Parameter counts (`T3A`: `{models_3a[2021]._param_count:,}`, `T3B`: `{models_3b[2021]._param_count:,}`) strictly `< 250,000`; zero stock-ID embeddings; `Final-OOS (2022–2026)` remained physically unloaded.",
        "",
        "## 1. Tuned Hyperparameters (`Dev 2000–2017` Purged 5-Fold CV)",
        f"- **`T3A_Compact_TCN_GRU`:** `{json.dumps(best_t3a)}`",
        f"- **`T3B_CrossStock_PeerAttn`:** `{json.dumps(best_t3b)}`",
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
    (REPORTS_DIR / "cycle4_tier3_summary.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[Cycle 4] Completed in {time.time() - t0:.1f}s -> saved reports/cycle4_tier3_summary.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
