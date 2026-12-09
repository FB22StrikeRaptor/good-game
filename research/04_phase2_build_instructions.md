# 04 — Phase 2 Engineering Playbook, GPU Stack & Paper-Trading Blueprint

**Project:** `good-game` (Phase 1 → Phase 2 Execution Specification)  
**Isolated Conda Environment:** `good-game` (`C:\Users\Saulius\anaconda3\envs\good-game`, Python `3.12.16`)

---

## 1. Local Hardware & GPU Audit Summary

Verified directly on this Windows workstation during Phase 1 (`research/verification_report.json`):

| Component | Detected Specification | Engineering Implication for Phase 2 |
|---|---|---|
| **GPU** | **NVIDIA GeForce RTX 5090** (Blackwell architecture, Compute Capability **`sm_120`**) | Requires **PyTorch CUDA 13.0 (`cu130`, `torch 2.14.1+cu130`, recommended)** or `cu132`/`cu128` wheels—older `cu121`/`cu124`/`cu126` wheels fail on `sm_120` with `no kernel image available`. Always pass `--extra-index-url https://download.pytorch.org/whl/cu130` during subsequent `pip install` calls so PyPI never overwrites CUDA PyTorch with CPU wheels. |
| **GPU VRAM & Driver** | **32,607 MiB (~32 GB GDDR7)** | Driver `610.88`, CUDA UMD `13.3` | Comfortably handles GPU GBDTs, 5-seed PyTorch cross-stock transformers, FinBERT, Chronos-2/TimesFM, AND local 4-bit quantized 27B–32B LLMs (~17–20 GB VRAM) or BF16 7B–14B LLMs. |
| **CPU** | **12th Gen Intel Core i9-12900K** (16 physical cores / 24 threads) | Ultra-fast vectorized feature engineering (`polars`/`numpy`/`numba`), CSCV/PBO (12,870 splits), and 5,000-trial Politis-Romano bootstraps in seconds. |
| **System RAM** | **127.75 GB (~128 GB)** | Entire 32-year daily panel + full SEC EDGAR cache + multi-fold feature tensors fit effortlessly in memory. |
| **OS, Conda & Pandas 3.1** | **Windows 11 Pro (Build 26300)** | Anaconda `conda.exe` `4.12.0` (`pandas==3.1.2`, `numpy==2.5.5`) | **PowerShell & Pandas 3 Notes:** Always invoke `& "C:\Users\Saulius\anaconda3\Scripts\conda.exe" run --no-capture-output -n good-game python ...` so stdout streams live without `Invoke-Conda` alias bugs. Write strict **Pandas 3.1-compliant code**: Copy-on-Write (`.loc`), `'ME'`/`'QE'`/`'YE'` resample offsets (never removed `'M'`/`'Q'`/`'Y'`), `.day_of_week` (not `.dayofweek`), and `tz_localize(None).as_unit("ns")` before joining across `yfinance` / `Polars` / `Parquet`. |

---

## 2. Reproducible Phase 2 Package Setup (Strictly Inside `good-game`)

**Rule:** Never install packages globally or into Conda `base`. All commands below target `good-game` exclusively, pass `--extra-index-url https://download.pytorch.org/whl/cu130` to protect CUDA wheels, and **`environment.yml` + `requirements.txt` MUST be re-exported** after installing Phase 2 packages!

### Step A — Core Quant, ML & Validation Stack (Inside `good-game`)
```powershell
$conda = "C:\Users\Saulius\anaconda3\Scripts\conda.exe"

# 1. PyTorch with Blackwell sm_120 support (cu130 recommended for CUDA 13.3 + HF 5.x / Chronos 3.x; cu132/cu128 optional)
# Avoid installing xformers on Windows Blackwell; use native PyTorch SDPA.
& $conda run --no-capture-output -n good-game python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

# 2. Core quant, fast dataframes, GPU GBDTs, stats, optimization & testing
& $conda run --no-capture-output -n good-game python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 `
    polars scipy statsmodels scikit-learn numba `
    lightgbm xgboost catboost optuna `
    matplotlib seaborn tqdm pydantic pyyaml pytest
```

### Step B — Optional Tier 4 AI / NLP / Foundation-Model Stack (Inside `good-game`, Cycle 5)
```powershell
$conda = "C:\Users\Saulius\anaconda3\Scripts\conda.exe"

# Financial NLP (FinBERT) & Time-Series Foundation Models (Chronos / HuggingFace) — keep --extra-index-url cu130!
& $conda run --no-capture-output -n good-game python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 `
    transformers accelerate safetensors chronos-forecasting
```

### Step C — Mandatory Blackwell `sm_120` Smoke Test & Snapshot Update
```powershell
& $conda run --no-capture-output -n good-game python -c "import torch; assert torch.cuda.is_available() and '+cu' in torch.__version__; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); x=torch.randn(1024,1024,device='cuda'); y=(x@x).sum().item(); print('sm_120 matmul OK:', round(y,2))"
& $conda run --no-capture-output -n good-game python -m pip freeze | Set-Content -Path requirements.txt -Encoding UTF8
& $conda env export -n good-game --no-builds | Set-Content -Path environment.yml -Encoding UTF8
```
*(Important: Always assert `'+cu' in torch.__version__` after every `pip install`!)*

---

## 3. Target Phase 2 Repository Architecture

```text
d:\Projects\good-game\
├── .gitignore                       # Exclude data/, models/, experiments/, caches from git
├── environment.yml                  # Conda spec for recreating good-game
├── requirements.txt                 # Exact pip freeze inside good-game
├── README_ENV.md                    # Exact Windows + RTX 5090 setup & recreation guide
├── research/                        # Phase 1 locked research blueprints & verification logs
│   ├── 00_master_blueprint.md
│   ├── 01_strategy_research_and_literature.md
│   ├── 02_universe_and_data_engineering.md
│   ├── 03_validation_and_success_criteria.md
│   ├── 04_phase2_build_instructions.md
│   ├── universe.csv
│   ├── survivorship_stress_universe.csv
│   ├── verify_data_and_env.py
│   └── verification_report.json
├── configs/
│   ├── splits.yaml                  # Locked 1995/2000/2018/2022/2026 date boundaries
│   ├── costs_and_taxes.yaml         # 10 bps base, 0-25 bps sweep, STCG/LTCG tax params
│   └── strategies/                  # One YAML config per Tier 0-5 strategy
├── data/                            # Local Parquet store (gitignored raw/clean/features)
├── src/good_game/
│   ├── data/
│   │   ├── download_yfinance.py     # Primary + stress + benchmark daily OHLCV+actions
│   │   ├── download_fred.py         # 9 FRED series + strict +1d publication lag alignment
│   │   ├── download_edgar.py        # Polite <=5 req/s SEC EDGAR XBRL & filing indexer
│   │   └── qa_checks.py             # Automated OHLC, split/div, gap & lag assertions
│   ├── features/
│   │   ├── technical_and_vol.py     # Families 1-3 (momentum, RSI/IBS, Garman-Klass vol)
│   │   ├── cross_sectional.py       # Families 4-5 (peer-cluster z-scores, OU half-life, liquidity)
│   │   ├── macro_and_pit.py         # Families 6-7 (lagged FRED regimes, EDGAR filing features)
│   │   └── labels.py                # 20d/60d vol-norm excess returns & triple-barrier meta-labels
│   ├── backtest/
│   │   ├── engine.py                # Unified apples-to-apples daily portfolio simulator (t -> t+1 open)
│   │   ├── accounting.py            # Dual-ledger total return, DTB3 cash yield, integer-share check
│   │   ├── tax_model.py             # Taxable retail STCG/LTCG/dividend drag simulator
│   │   └── metrics.py               # Sharpe, Sortino, Calmar, UI/UPI, capture, hold days, turnover
│   ├── validation/
│   │   ├── purged_cv.py             # Purged & Embargoed K-Fold CV + Expanding WFO orchestrator
│   │   ├── overfitting.py           # DSR, PBO/CSCV (S=16), Politis-Romano bootstrap, Hansen SPA
│   │   ├── stress_tests.py          # t+2 delay, 0-25 bps cost sweep, 71-stock & synthetic delisting
│   │   └── regimes.py               # 6-regime performance attribution & plateau heatmaps
│   ├── strategies/
│   │   ├── base.py                  # Unified Strategy protocol & PortfolioOverlay (caps, no-trade band)
│   │   ├── tier0_benchmarks.py      # B0_SPY_TR, B1_EW56_TR, B2_VT_EW56
│   │   ├── tier1_classic.py         # T1A_MR_TrendFilter, T1B_PeerCluster_RV, T1C_DualMom, T1D_ResidMom
│   │   ├── tier2_gbdt.py            # T2A_GBDT_CSRank (LGB/XGB/CatBoost GPU), T2B_MetaLabel_Filter
│   │   ├── tier3_pytorch.py         # T3A_Compact_TCN_GRU, T3B_CrossStock_PeerAttn (RTX 5090)
│   │   ├── tier4_ai_nlp_tsfm.py     # FinBERT / local LLM SEC risk delta & Chronos/TimesFM vol quantiles
│   │   └── tier5_ensemble.py        # Orthogonal multi-sleeve blender + risk overlay
│   └── tracking/
│       └── registry.py              # Append-only experiments/registry.jsonl (exact trial count N!)
├── scripts/                         # Thin CLI entrypoints per cycle + generate_daily_signals.py
├── tests/                           # Pytest suite (leakage, accounting, holding-lock, lag tests)
├── models/                          # Saved champion weights, scalers & frozen configs (gitignored)
│   └── champion/                    # Ready-to-run Phase 3 inference artifact
├── experiments/                     # Per-run configs, equity curves, trade logs, registry.jsonl
└── reports/                         # Phase 2 markdown summaries, figures/ & final Go/No-Go report
    └── figures/                     # Equity, drawdown, correlation, plateau & cost-decay PNGs
```

---

## 4. Unified Backtest Engine Contract (Fast Vectorized Fold Scoring + Zero-Leakage Sequential Execution)

To prevent per-day DataFrame slicing from bottlenecking 18-year WFO sweeps and 1,000-trial Monte Carlo stress tests while preserving strict causality, every Tier 0–5 strategy implements both **vectorized fold-level raw signal generation** and **single-date causal inference**:
```python
class Strategy(Protocol):
    name: str
    tier: str
    apply_overlay: bool  # False ONLY for Tier 0 benchmarks (B0_SPY_TR, B1_EW56_TR, B2_VT_EW56)
    def fit(self, train_panel: pd.DataFrame, macro_df: pd.DataFrame) -> None: ...
    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> np.ndarray:
        """Fast causal batch computation of unconstrained daily scores/desired weights shape (T, N_t)."""
        ...
    def target_weights(
        self,
        asof_date: pd.Timestamp,       # Close of trading day t (strictly <= t visible!)
        history_panel: pd.DataFrame,   # Guaranteed slice where date <= asof_date (used by leakage test & Phase 3 CLI)
        macro_row: pd.Series,          # Guaranteed FRED lag >= 1 NYSE trading day
        current_weights: dict[str, float],
        days_held: dict[str, int],
    ) -> dict[str, float]:             # Long-only: w_i >= 0, sum(w_i) <= 1.0 (remainder -> DTB3)
        ...
```
**Engine Enforcement Rules (Cannot Be Bypassed by Individual Strategies):**
1. **Strict Temporal Barrier & Fast NumPy/Numba Execution:** `engine.py` steps through `(T, N_t)` daily price/open/return matrices in NumPy/Numba (`< 10 ms` per 26-year run!), feeding only day-`t` causal signals into `PortfolioOverlay` and executing fills strictly at `t+1` open (`t+2` open in delay stress mode). Meanwhile, `test_future_perturbation_invariance` verifies that `precompute_signals` and `target_weights(asof_date=t*)` match and remain bit-for-bit invariant when future bars $> t^*$ are corrupted.
2. **Long-Only & Cash Conservation:** Asserts every weight $w_i \in [0, 1]$, $\sum w_i \le 1 + 10^{-9}$, and assigns $w_{\text{cash}} = 1 - \sum w_i$ to daily `DTB3` accrual.
3. **Overlay Enforcement (Tier 1–5 Active Strategies; Tier 0 Exempt):** Shared `PortfolioOverlay` enforces **target rebalance caps** (per-stock $\le 8\%$, peer-cluster $\le 20\%$, sector $\le 30\%$; `< 8` active stocks when equity $> 50\%$ scales equity sum to $50\%$), minimum 5-day hold lock (except EOD $-8\%$ stop evaluated at day `t` Close → `t+1` Open), 1.5% NAV no-trade band, and drawdown throttle. Between rebalances, natural return drift inside the no-trade band / hold lock is allowed within drift ceilings (`9.5% / 23% / 34%`).
4. **Stock-Count-Agnostic Generalization (`56` vs `71` vs `55`):** Zero strategies (including `T3B_CrossStock_PeerAttn`) may hardcode $N=56$ output dimensions or stock-ID embeddings, ensuring frozen models execute cleanly on the 71-stock survivorship pool and 55-stock leave-one-out jackknife.
5. **Automatic Trial Registration:** Every `engine.run()` call appends one immutable JSON record to `experiments/registry.jsonl` (timestamp, git commit, tier, `role` in `{"candidate", "plateau_diagnostic", "stress_test"}`, params hash, split ID, metrics) so $N_{\text{eff}}$ in DSR is 100% honest without double-counting stability/stress diagnostics.

---

## 5. Iterative Multi-Cycle Testing Workflow (Phase 2)

Execute strictly in sequence; **do NOT touch Final-OOS (`2022-01-03` → `2026-12-08`) until Cycle 6!**

1. **Cycle 0 — Environment, Data & Leakage Tests:** Install CUDA `cu130` PyTorch + quant/GBDT stack inside `good-game`, update `environment.yml`/`requirements.txt`, ingest full 1995–2026 Yahoo/FRED/EDGAR (with predecessor CIK stitching for `XOM`, `MDT`, `DUK`, `XRX` and full `filings.files` pagination) into `data/clean/` + `panel_core_features_v1.parquet` (`2000+` strict zero-NaN), and pass 100% of `pytest` leakage & accounting unit tests.
2. **Cycle 1 — Tier 0 Benchmarks:** Run `B0_SPY_TR`, `B1_EW56_TR`, and `B2_VT_EW56` on Dev (`2000–2017`) and Val (`2018–2021`) to establish exact baseline hurdles (pre-tax & after-tax).
3. **Cycle 2 — Tier 1 Classic Quant Baselines:** Build, test, and run parameter-plateau sensitivity sweeps (`role="plateau_diagnostic"`) for `T1A_MR_TrendFilter`, `T1B_PeerCluster_RV` (cluster-median spread), `T1C_DualMom_VolTarget`, and `T1D_ResidMom_LowVol`. Discard fragile/needle-peak configs; record clean baselines.
4. **Cycle 3 — Tier 2 GPU Tabular ML & Meta-Labeling:** Train GPU XGBoost, CatBoost, and LightGBM (`T2A_GBDT_CSRank`) and Triple-Barrier Meta-Labeler (`T2B_MetaLabel_Filter`) via Purged & Embargoed 5-Fold CV + annual expanding WFO (strict `H+1` label purge before every `Jan 1` boundary) on RTX 5090. Verify clear uplift over Tier 1 on Dev-WFO & Val-WFO.
5. **Cycle 4 — Tier 3 GPU Deep Learning:** Train 5-seed ensembles of `T3A_Compact_TCN_GRU` and variable-$N_t$ `T3B_CrossStock_PeerAttn` (`(N_t + 1)` shared-logit Softmax, differentiable Sortino minus L1 turnover loss) on RTX 5090. Promote ONLY if beating Tier 1/2 or providing orthogonal low-correlation alpha on Val-WFO.
6. **Cycle 5 — Tier 4 Leak-Free AI / NLP / TSFM Experiments (`panel_tier4_features_v1.parquet`):**
   - Test pre-2019 FinBERT (`ProsusAI/finbert`) SEC filing sentiment/risk-delta overlay strictly on post-2019 dates (`2020–2021` Val → `2022–2026` Final-OOS standalone overlay ablation, with fault-tolerant HTML Item 1A/7 parser + `submissions`/8-K fallback; never mixed into `2000–2026` WFO features).
   - Evaluate Chronos (`amazon/chronos-t5-small` strictly post-`2024-03-01` and/or `amazon/chronos-2` strictly post-`2025-11-01`) zero-shot 20d volatility-quantile risk sizing as a **standalone post-release prospective diagnostic** (excluded from `2018–2021` Val & `2022–2026` Tier 5 ensemble because zero TSFMs existed before `2024-02-21`).
7. **Cycle 6 — Tier 5 Ensemble, Full Stress Suite & One-Shot Final-OOS Unlock:**
   - Blend top 3 orthogonal sleeves from Val-WFO (`2018–2021`) + risk overlay, freeze ALL weights & hyperparameters permanently, and save to `models/champion/`.
   - Execute full stress suite (`t+2` open delay, 0–25 bps cost sweep, 0% cash-yield sensitivity, 71-stock survivorship pool, 1,000-trial permanent delisting Monte Carlo, leave-one-stock-out jackknife, reconstructed `RawClose` \$100k/\$25k integer-share check, 61-day qualified-dividend taxable model, daily-unit DSR, `2008–2021` stitched-OOS PBO/CSCV, Politis-Romano bootstrap, Hansen SPA, 6-regime attribution).
   - **Unlock `Final-OOS (2022-01-03 → 2026-12-08)` ONCE**, score every frozen tier against the Section 5 Go/Iterate/Reject matrix in `research/03_validation_and_success_criteria.md`, and emit `reports/final_phase2_evaluation.md`.

---

## 6. Mandatory Unit & Anti-Leakage Test Suite (`tests/`)

Phase 2 may NOT run any strategy benchmark until all 7 automated `pytest` guards pass:
1. **`test_future_perturbation_invariance`:** Pick 5 random dates $t^*$, multiply all prices and volumes on dates $> t^*$ by `5.0`, and assert both `precompute_signals` at row $t^*$ and `target_weights(asof_date=t^*)` are **bit-for-bit identical** for every strategy.
2. **`test_fred_publication_lag`:** Assert every aligned FRED column (`reindex(SPY) -> ffill(5) -> shift(1)`) at NYSE row `t` matches `source_date <= previous_nyse_trading_day(t)`.
3. **`test_edgar_filing_date_pit`:** Assert stitched predecessor CIK history (`XOM`, `MDT`, `DUK`, `XRX`) + paginated `filings.files` covers `< 1999-06-01`, and zero SEC EDGAR records appear prior to `filingDate + 1 NYSE trading day`.
4. **`test_dual_ledger_reconciliation`:** Assert split-adjusted `Close` + `Dividends` reinvestment (`(Close_t + Div_t) / Close_{t-1}`, **without double-counting `Stock Splits`**) matches `Adj Close` CAGR within `< 5 bps/yr` across `KO`, `PEP`, `JNJ`, `MMM`, `GE`, and verify spinoff-coded distributions (`Div_t / Close_{t-1} > 0.05`, e.g., `CAH` `2009-09-01`, `XRX` `2017-01-03`) are excluded from `div_yield_ttm` and dividend tax.
5. **`test_long_only_and_caps`:** Exempt Tier 0 benchmarks; for Tier 1–5 active strategies, assert $w_i \ge 0$, $\sum w_i \le 1.0 + 10^{-9}$, **emitted rebalance target caps** ($\le 8\%$ stock, $\le 20\%$ cluster, $\le 30\%$ sector), and post-drift EOD bounds ($\le 9.5\% / 23\% / 34\%$).
6. **`test_anti_scalping_hold_lock`:** Assert no non-emergency-EOD-stop exit occurs prior to day 5 (with `-8%` stop evaluated strictly at day `t` Close → `t+1` Open fill) and weight deltas $< 1.5\%$ are suppressed.
7. **`test_purged_cv_zero_overlap`:** Assert zero overlapping `[t_i, t_i + H + 1]` label spans across both K-Fold CV splits and annual WFO `Dec 31 -> Jan 2` refit boundaries, plus 5-day post-test embargo enforcement.

---

## 7. Phase 3 Operational & Paper-Trading Readiness Blueprint

Any Tier 5 bot achieving **GO** in Phase 2 transitions cleanly into unattended daily paper trading without rewriting strategy logic:
* **Daily Post-Close Schedule:** Trigger via Windows Task Scheduler or Antigravity `/schedule` at **17:30 ET** (Mon–Fri, US market calendar aware) inside `good-game`.
* **Pre-Order Data Sanity Guards:** Abort and alert (never trade blind!) if: (a) fewer than 56/56 tickers return today's bar, (b) any stock prints an unverified $>25\%$ single-day move without a matching split/corporate action, or (c) stale close date detected.
* **Broker Paper-Trading API Options:**
  - **Primary Starter — Alpaca (`alpaca-py`):** Instant free paper account, pure cloud REST API, free US equities daily data cross-check, zero desktop gateway maintenance, supports fractional shares and `MOO` / next-day market-or-limit-near-open orders.
  - **Institutional Upgrade — Interactive Brokers (`ib_async` + IB Gateway):** Best for live deployment, superior execution quality, direct access to short-term Treasury ETFs (`SGOV`/`SHV`) or cash sweeps, and full global/tax-lot control.
* **Live Monitoring & Kill Switches:** Persist daily target vs. actual fill prices (track realized slippage vs. 10 bps backtest model), monitor rolling 60-day live tracking error vs. backtest replay, and enforce an automatic **paper/live halt switch** if live drawdown exceeds `1.5x` Validation MaxDD or realized round-trip slippage averages $> 20\text{ bps}$ over 20 consecutive fills.

---

## 8. Ready-to-Paste Phase 2 `/goal` Command

Copy and paste the exact command below into a new chat turn to launch autonomous Phase 2 building and multi-cycle testing:

```text
/goal Execute Phase 2 of the `good-game` daily-bar blue-chip trading bot project following the locked Phase 1 blueprints in `research/00_master_blueprint.md`, `research/01_strategy_research_and_literature.md`, `research/02_universe_and_data_engineering.md`, `research/03_validation_and_success_criteria.md`, and `research/04_phase2_build_instructions.md`.

### Mandatory Environment, Data Reality, Determinism & Scientific Integrity Rules
1. **Isolated Conda Environment Only:** Execute all Python commands strictly inside the existing Conda environment `good-game` using `C:\Users\Saulius\anaconda3\Scripts\conda.exe run --no-capture-output -n good-game python ...` so logs stream in real time. NEVER install packages into Conda `base` or global Python.
2. **RTX 5090 (`sm_120`) CUDA & Pandas 3.1 Protection:** Install Phase 2 dependencies strictly inside `good-game`—PyTorch with Blackwell CUDA 13.0 support (`--index-url https://download.pytorch.org/whl/cu130`, avoiding `xformers`), and pass `--extra-index-url https://download.pytorch.org/whl/cu130` on EVERY subsequent `pip install` (`polars`, `scipy`, `statsmodels`, `scikit-learn`, `numba`, `lightgbm`, `xgboost`, `catboost`, `optuna`, `matplotlib`, `seaborn`, `pyyaml`, `pydantic`, `pytest`, plus `transformers`, `accelerate`, `safetensors`, `chronos-forecasting` in Cycle 5) so PyPI never overwrites CUDA PyTorch with CPU wheels. After every `pip install`, assert `torch.cuda.is_available() and '+cu' in torch.__version__` and run an `sm_120` CUDA matmul check. Write strict **Pandas 3.1 (`pandas==3.1.2`) compliant code**: Copy-on-Write (`.loc`), `'ME'`/`'QE'`/`'YE'` resample aliases (never removed `'M'`/`'Q'`/`'Y'`), `.day_of_week`, and timezone-naive `datetime64[ns]` (`tz_localize(None).as_unit("ns")`). Re-export `requirements.txt` and `environment.yml` after environment updates.
3. **Verified Data & Accounting Edge Cases:**
   - **Yahoo Finance (`auto_adjust=False, actions=True`):** `Open, High, Low, Close` and `Dividends` are ALREADY split-adjusted—do NOT double-multiply by `Stock Splits` in `test_dual_ledger_reconciliation`; reconstruct true historical unadjusted `RawClose` via reverse-cumulative future `Stock Splits` for integer-share checks; filter spinoff-coded distributions (`Div_t / Close_{t-1} > 0.05`, e.g., `CAH` `2009-09-01`, `XRX` `2017-01-03`, `ABT` `2004-05-03`) out of `div_yield_ttm` and dividend tax; guard flat `H == L` bars (`IBS = 0.5`, `CLV = 0.0`) and `Volume == 0` days (`DollarVol` floor in Amihud).
   - **FRED Alignment:** Replace `"."` -> `NaN` -> `ffill(5)` -> `reindex(SPY_NYSE)` -> `ffill(5)` -> `.shift(1)` by 1 NYSE trading day (handling `USEPUINDXD` weekend rows and bond-market holidays cleanly).
   - **SEC EDGAR Completeness:** Paginate all `filings.files` archives (beyond the 1,000-row `filings.recent` cap), stitch predecessor CIKs (`XOM: 0000034088`, `MDT: 0000064670`, `DUK: 0000030371`, `XRX: 0000108772`), index by `filingDate + 1 NYSE trading day`, and separate `panel_core_features_v1.parquet` (`2000-01-03+` strict zero-NaN) from `panel_tier4_features_v1.parquet` (`2020+`).
4. **Fast Vectorized Scoring, Variable-$N_t$ Models & Honest Registry:** Separate vectorized per-fold signal generation from fast NumPy/Numba sequential `PortfolioOverlay` simulation (`t -> t+1` open, 10 bps round-trip base, `DTB3` idle cash, `0 -> >0 -> 0` trade episode tracking). Exempt Tier 0 benchmarks from overlay caps; enforce `8%/20%/30%` on active rebalance target weights (`9.5%/23%/34%` post-drift ceiling). Build `T3B_CrossStock_PeerAttn` without stock-ID embeddings using a shared per-stock logit head + 1 `CASH` logit (`(N_t + 1)` Softmax) so frozen `56`-stock models run zero-shot on `71`-stock stress and `55`-stock jackknife tests. Log every run in `experiments/registry.jsonl` with `role` (`candidate`, `plateau_diagnostic`, `stress_test`) and cap search budgets (`<= 30-50` trials per model family). Fix seeds (`42`; `[42, 137, 256, 512, 1024]` for Tier 3).
5. **Vaulted Final-OOS & Honest Verdict Rule:** Keep `Final-OOS (2022-01-03 -> 2026-12-08)` strictly vaulted during Cycles 1–5; evaluate it ONCE in Cycle 6 strictly on frozen models/weights. **An honest `ITERATE` or `REJECT` verdict on Final-OOS is a valid, successful Phase 2 outcome—NEVER re-tune after viewing Final-OOS or weaken Go/No-Go gates to force a `GO`.**

### Execution Cycles
- **Cycle 0:** Verify `.gitignore` and git commit state, install Phase 2 `cu130` GPU/quant packages inside `good-game`, build `src/good_game/data/`, `features/`, `backtest/`, `validation/`, `tracking/`, ingest cached/resumable 1995–2026 Yahoo/FRED/stitched-EDGAR Parquet datasets + `panel_core_features_v1.parquet`, and pass 100% of `tests/` (all 7 mandatory anti-leakage and accounting tests).
- **Cycle 1:** Run Tier 0 benchmarks (`B0_SPY_TR`, `B1_EW56_TR`, `B2_VT_EW56`) on Dev (`2000–2017`) and Val (`2018–2021`) with both pre-tax and 61-day-qualified taxable ledgers.
- **Cycle 2:** Implement and test Tier 1 classic baselines (`T1A_MR_TrendFilter`, cluster-median `T1B_PeerCluster_RV`, `T1C_DualMom_VolTarget`, `T1D_ResidMom_LowVol`) with parameter-plateau sensitivity heatmaps (`role="plateau_diagnostic"`) and ablations.
- **Cycle 3:** Implement and train Tier 2 GPU GBDTs (`T2A_GBDT_CSRank` across LightGBM/XGBoost/CatBoost) and Triple-Barrier Meta-Labeler (`T2B_MetaLabel_Filter`) via Purged & Embargoed 5-Fold CV + annual expanding WFO (purging `H+1` days prior to every `Jan 1` boundary).
- **Cycle 4:** Implement and train Tier 3 GPU PyTorch models (`T3A_Compact_TCN_GRU` and variable-$N_t$ `T3B_CrossStock_PeerAttn` with differentiable Sortino minus L1 turnover penalty, 5-seed ensemble) on the RTX 5090.
- **Cycle 5:** Run leak-free Tier 4 experiments into `panel_tier4_features_v1.parquet`: (a) pre-2019 FinBERT (`ProsusAI/finbert`) post-2020 SEC filing overlay ablation (`2020–2021` Val -> `2022–2026` Final-OOS, with fault-tolerant HTML section parser + `submissions`/8-K fallback), and (b) Chronos zero-shot 20d volatility-quantile risk sizing strictly post-release (`chronos-t5-small` post-`2024-03-01` and/or `chronos-2` post-`2025-11-01` as a standalone prospective diagnostic, excluded from `2018–2021` Val & `2022–2026` Tier 5 ensemble).
- **Cycle 6:** Build the Tier 5 orthogonal multi-sleeve ensemble + risk overlay locked strictly on Val (`2018–2021`), save frozen artifacts to `models/champion/`, verify `scripts/generate_daily_signals.py --dry-run`, run the complete stress suite (`t+2` open delay, 0–25 bps cost sweep, 0% cash-yield sensitivity, 71-stock survivorship pool, 1,000-trial permanent delisting Monte Carlo, leave-one-stock-out jackknife, reconstructed `RawClose` `$100k`/`$25k` integer-share check, pre-tax & after-tax simulation, daily-unit excess-kurtosis DSR over $N_{\text{eff}}$, `2008–2021` stitched-OOS PBO/CSCV, Politis-Romano bootstrap, Hansen SPA, 6-regime attribution), generate visual diagnostics under `reports/figures/`, unlock `Final-OOS (2022-01-03 -> 2026-12-08)` ONCE (also reporting `NOBL` diagnostic), and write `reports/final_phase2_evaluation.md`.

### Completion & Verification Criteria
Do not stop until:
1. `pytest` passes 100% inside `good-game` (all 7 anti-leakage and accounting tests green) and RTX 5090 `sm_120` CUDA verification (`+cu` wheel) passes after all package installs.
2. Every Tier 0–5 strategy run is logged in `experiments/registry.jsonl` with reproducible configs, equity curves, episode trade logs, and full stress-test outputs; frozen champion artifacts exist in `models/champion/` and `scripts/generate_daily_signals.py --dry-run` exits with code 0 inside `good-game`.
3. `reports/figures/` contains saved PNG plots (equity curves vs. benchmarks, underwater drawdowns, sleeve correlation matrix, parameter-plateau heatmaps, and cost-decay curve) embedded into `reports/final_phase2_evaluation.md`.
4. `reports/final_phase2_evaluation.md` presents complete apples-to-apples tables (Dev-WFO, Val-WFO, Final-OOS, Pre-Tax vs After-Tax, Cost/Delay/0%-Cash/71-Stock/Delisting-MC/Leave-One-Out stresses, DSR/PBO/SPA, prospective Tier 4 diagnostics, and honest Go/Iterate/Reject verdicts), ends with either a ready-to-paste **Phase 3 Paper-Trading `/goal`** (if `GO`) or a concrete **next-iteration diagnostic plan** (if `ITERATE`/`REJECT`), and `.gitignore`, `environment.yml`, and `requirements.txt` are cleanly updated.
```
