# Cycle 3 Summary — Tier 2 GPU Gradient Boosted Trees & Triple-Barrier Meta-Labeling

> **Runtime & Leakage Hygiene:** Tuned ONCE on `Dev (2000–2017)` Purged & Embargoed 5-Fold CV (`30` trials each for `T2A` and `T2B`, `seed=42`; total Cycle 3 elapsed `662.1s`). Zero nested WFO tuning; `H+1` days purged prior to every January 1 refit (`2008–2021`); `Final-OOS (2022–2026)` remained physically unloaded.

## 1. Tuned Hyperparameters (`Dev 2000–2017` Purged 5-Fold CV)
- **`T2A_GBDT_CSRank`:** `{"max_depth": 5, "n_estimators": 180, "learning_rate": 0.049191980105132524, "reg_lambda": 6.04154725442635, "min_child_samples": 250, "colsample_bytree": 0.5606550110637738, "w_horizon_20": 0.48597210926892526, "k_top": 16, "k_hold": 24, "best_cv_sharpe": 0.9834}`
- **`T2B_MetaLabel_Filter`:** `{"max_depth": 4, "n_estimators": 180, "learning_rate": 0.05411796592290353, "reg_lambda": 17.190968279451166, "min_child_samples": 120, "prob_thresh": 0.5780057309632315, "best_cv_sharpe": 0.7001}`

## 2. Walk-Forward OOS Performance (`2008–2017`, `2018–2021`, `2008–2021`)

| Split | Strategy | Pre-Tax CAGR | After-Tax CAGR | Sharpe | `EW_56` Sharpe | Sortino | UPI | MaxDD | Turnover | Med/Mean Hold | $10k IBKR End |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wfo_dev_2008_2017` | `T2A_XGB_CUDA` | 10.07% | 7.24% | **0.982** | 0.822 | 0.087 | 1.640 | -17.69% | 607% | 20d / 33.9d | $22,110 |
| `val_2018_2021` | `T2A_XGB_CUDA` | 6.92% | 4.96% | **0.554** | 0.870 | 0.047 | 0.832 | -15.46% | 785% | 14d / 26.7d | $12,126 |
| `stitched_2008_2021` | `T2A_XGB_CUDA` | 8.44% | 6.04% | **0.840** | 0.836 | 0.073 | 1.345 | -17.24% | 576% | 20d / 32.1d | $24,935 |
| `wfo_dev_2008_2017` | `T2A_LGB_CPU24` | 9.92% | 7.08% | **0.953** | 0.822 | 0.084 | 1.705 | -17.07% | 642% | 20d / 32.5d | $22,622 |
| `val_2018_2021` | `T2A_LGB_CPU24` | 4.86% | 3.51% | **0.377** | 0.870 | 0.032 | 0.531 | -15.67% | 784% | 19d / 27.2d | $11,529 |
| `stitched_2008_2021` | `T2A_LGB_CPU24` | 7.99% | 5.71% | **0.782** | 0.836 | 0.068 | 1.311 | -16.90% | 599% | 20d / 31.2d | $24,329 |
| `wfo_dev_2008_2017` | `T2A_CatBoost` | 10.28% | 7.33% | **0.992** | 0.822 | 0.088 | 1.728 | -16.53% | 622% | 21d / 33.6d | $23,259 |
| `val_2018_2021` | `T2A_CatBoost` | 7.67% | 5.56% | **0.622** | 0.870 | 0.053 | 1.065 | -13.53% | 808% | 16d / 26.9d | $12,202 |
| `stitched_2008_2021` | `T2A_CatBoost` | 8.74% | 6.28% | **0.861** | 0.836 | 0.075 | 1.511 | -15.28% | 595% | 20d / 31.8d | $27,569 |
| `wfo_dev_2008_2017` | `T2A_GBDT_CSRank` | 9.96% | 7.15% | **0.970** | 0.822 | 0.086 | 1.574 | -17.95% | 604% | 20d / 34.1d | $22,320 |
| `val_2018_2021` | `T2A_GBDT_CSRank` | 7.73% | 5.42% | **0.621** | 0.870 | 0.053 | 1.051 | -14.76% | 784% | 18d / 28.0d | $12,492 |
| `stitched_2008_2021` | `T2A_GBDT_CSRank` | 8.50% | 6.11% | **0.846** | 0.836 | 0.074 | 1.364 | -17.57% | 570% | 20d / 32.8d | $25,812 |
| `wfo_dev_2008_2017` | `T2B_MetaLabel_Filter` | 2.60% | 1.83% | **0.549** | 0.822 | 0.049 | 1.297 | -5.99% | 230% | 21d / 26.1d | $11,992 |
| `val_2018_2021` | `T2B_MetaLabel_Filter` | 1.62% | 1.20% | **0.226** | 0.870 | 0.020 | 0.299 | -4.30% | 102% | 19d / 21.5d | $10,502 |
| `stitched_2008_2021` | `T2B_MetaLabel_Filter` | 2.29% | 1.63% | **0.472** | 0.836 | 0.042 | 0.997 | -5.96% | 193% | 21d / 25.3d | $12,591 |
