# Cycle 4 Summary — Tier 3 GPU Deep Learning (`T3A_Compact_TCN_GRU` & `T3B_CrossStock_PeerAttn`)

> **RTX 5090 (`sm_120`) Training Audit:** Tuned ONCE on `Dev (2000–2017)` Purged & Embargoed 5-Fold CV (`16` trials each), then trained full **5-seed (`[42, 137, 256, 512, 1024]`) ensembles** across all 14 annual expanding WFO folds (`2008–2021`) in `10.0s`. Parameter counts (`T3A`: `14,049`, `T3B`: `35,274`) strictly `< 250,000`; zero stock-ID embeddings; `Final-OOS (2022–2026)` remained physically unloaded.

## 1. Tuned Hyperparameters (`Dev 2000–2017` Purged 5-Fold CV)
- **`T3A_Compact_TCN_GRU`:** `{"hidden_dim": 32, "dropout": 0.4608658404879308, "lr": 0.0008085975423283621, "weight_decay": 0.061095452905322284, "k_top": 16, "k_hold": 26, "epochs": 18, "best_cv_sharpe": 0.9034}`
- **`T3B_CrossStock_PeerAttn`:** `{"d_model": 48, "dropout": 0.44599409256014005, "softmax_temp": 1.2643854519106072, "lambda_turn": 0.10684914145603876, "lambda_conc": 0.6773881251229641, "lr": 0.0009242505814997825, "weight_decay": 0.03624002520312367, "n_heads": 4, "epochs": 24, "best_cv_sharpe": 1.3457}`

## 2. Walk-Forward OOS Performance (`2008–2017`, `2018–2021`, `2008–2021`)

| Split | Strategy | Pre-Tax CAGR | After-Tax CAGR | Sharpe | `EW_56` Sharpe | Sortino | UPI | MaxDD | Turnover | Med/Mean Hold | $10k IBKR End |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `wfo_dev_2008_2017` | `T3A_Compact_TCN_GRU` | 10.29% | 7.32% | **1.045** | 0.822 | 0.093 | 1.978 | -14.59% | 480% | 24d / 39.8d | $23,309 |
| `val_2018_2021` | `T3A_Compact_TCN_GRU` | 11.79% | 8.37% | **0.964** | 0.870 | 0.084 | 2.165 | -13.37% | 593% | 22d / 33.7d | $14,048 |
| `stitched_2008_2021` | `T3A_Compact_TCN_GRU` | 10.74% | 7.64% | **1.020** | 0.836 | 0.090 | 2.034 | -14.59% | 512% | 22d / 38.0d | $33,982 |
| `wfo_dev_2008_2017` | `T3B_CrossStock_PeerAttn` | 7.17% | 5.02% | **0.989** | 0.822 | 0.090 | 2.340 | -14.35% | 530% | 11d / 18.8d | $18,632 |
| `val_2018_2021` | `T3B_CrossStock_PeerAttn` | 6.38% | 4.52% | **0.733** | 0.870 | 0.065 | 1.153 | -12.32% | 466% | 12d / 21.6d | $11,577 |
| `stitched_2008_2021` | `T3B_CrossStock_PeerAttn` | 6.92% | 4.87% | **0.912** | 0.836 | 0.082 | 1.835 | -14.35% | 511% | 11d / 19.7d | $22,456 |
