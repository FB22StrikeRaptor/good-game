# 05 — Track B Software Architecture, Multi-Cycle Engineering Playbook & Ready-to-Paste `/goal` Command

**Project:** `good-game` Track B (`Smart "When-to-Buy-to-Hold" Accumulation & Signal Bot`)  
**Isolated Conda Environment:** `good-game` (`C:\Users\Saulius\anaconda3\envs\good-game\python.exe`, Python `3.12.16`, `pandas 3.1.2`, `numpy 2.5.5`, `torch 2.14.1+cu130` on `NVIDIA GeForce RTX 5090 sm_120`)

---

## 1. Non-Destructive Repository Extension Architecture

**Hard Preservation Rule:** Zero Phase 1 or Phase 2 files (`research/00..04_*.md`, `reports/final_phase2_evaluation.*`, `experiments/runs/`, `experiments/registry.jsonl`, `models/champion/`, `src/good_game/backtest/`, `src/good_game/strategies/`, and `tests/test_anti_leakage_and_accounting.py`) may be overwritten, mutated, or deleted. All `7/7` Phase 2 pytest tests MUST continue passing alongside Track B's **8 new unit tests (`15/15` total passing)**.

```text
d:\Projects\good-game\
├── research/
│   ├── 00..04_*.md                          # [PRESERVED INTACT] Phase 1 blueprints
│   └── smart_dca_hold/                      # [TRACK B BLUEPRINTS & PRE-OOS AUDIT]
│       ├── verify_dca_data_and_priors.py
│       ├── verification_summary.json
│       ├── 00_master_blueprint.md
│       ├── 01_literature_and_dca_science.md
│       ├── 02_splits_cohorts_and_feature_engineering.md
│       ├── 03_strategy_ladder_and_broken_moat_rules.md
│       ├── 04_validation_metrics_and_ibkr_taxes.md
│       └── 05_phase_build_instructions.md
├── configs/
│   ├── splits.yaml & costs_and_taxes.yaml   # [PRESERVED INTACT]
│   └── smart_dca/                           # [NEW] Track B configs
│       ├── splits_and_cohorts.yaml          # 1995/2000/2018/2022 splits + 36m/60m/120m cohorts + H-day purges
│       ├── ibkr_and_3lens_taxes.yaml        # Track A ($500/mo), Track B ($10k+$500/mo), IBKR & 3 tax lenses
│       ├── sample_holdings.json             # Sample portfolio for daily scanner Broken-Moat audit
│       └── strategies/                      # Per-tier YAML configs (tier0..tier3 + champion_frozen.yaml)
├── data/
│   ├── raw/edgar/companyfacts/              # [CACHED] 71-stock SEC EDGAR XBRL JSONs (fetched in pre-OOS audit)
│   ├── clean/                               # [REUSED READ-ONLY] prices_daily, benchmarks, macro_fred, edgar_pit
│   └── features/
│       ├── panel_core_features_v1.parquet   # [PRESERVED INTACT]
│       ├── panel_dca_features_v1.parquet    # [NEW] 56-stock 28-feature structural panel + 1y/3y/5y labels (2000+)
│       ├── panel_dca_features_71_v1.parquet # [NEW] 71-stock survivorship stress structural panel (2000+)
│       └── panel_edgar_xbrl_pit_v1.parquet  # [NEW] 2011+ PIT SEC EDGAR OCF/EPS/Debt fundamental overlay
├── src/good_game/
│   ├── data/, features/, backtest/, ...     # [PRESERVED INTACT] Phase 2 modules
│   └── dca/                                 # [NEW] Dedicated Track B Accumulation & Cohort Engine
│       ├── __init__.py
│       ├── dividend_pit.py                  # Cadence-adaptive, stub-cleaned dividend state & Two-Key Broken_Moat_Guard
│       ├── features_dca.py                  # 28 structural features, 2011+ XBRL extractor, 1y/3y/5y targets
│       ├── dca_engine.py                    # Track A & B lot simulator, pooled div reinvestment, rate-aware SHV gate
│       ├── dca_tax_models.py                # Pre-Tax, US Retail Taxable, and EU W-8BEN / Lithuanian Investicinė sąskaita
│       ├── cohorts_and_metrics.py           # Rolling 3y/5y/10y/Full cohorts, Brent XIRR, TVPI, TWR, YoC, HAC stats
│       ├── purged_multiyear_cv.py           # PurgedEmbargoedMultiYearSplit (H = 252/756/1260d + Final-OOS vault)
│       ├── gpu_cohort_bootstrap.py          # RTX 5090 CUDA 10,000-path block bootstrap & -60% delisting MC engine
│       ├── strategies_tier0_tier1.py        # Tier 0 passive DCA/LS + Tier 1A/1B/1C/1D zero-retraining routers
│       ├── strategies_tier2_gbdt.py         # 5-Factor Scorecard + Long-Horizon GPU GBDT (Frozen vs 3y vs 1y refit)
│       ├── strategies_tier3_pytorch.py      # 5-Seed Multi-Horizon Quantile & Discrete Survival Hazard Net (RTX 5090)
│       └── dca_registry.py                  # Immediate disk archiver -> experiments/smart_dca_runs/
├── scripts/
│   ├── run_dca_cycle0_setup.py              # Build panels, run 15/15 pytest checks, verify CUDA sm_120
│   ├── run_dca_cycle1_benchmarks.py         # Tier 0 Monthly DCA & Track B Lump-Sum vs 12m DCA baselines
│   ├── run_dca_cycle2_tier1_rules.py        # Tier 1A/1B/1C/1D + Mode 1 vs Mode 2 + 2011+ XBRL + ±20% plateaus
│   ├── run_dca_cycle3_tier2_gbdt.py         # Scorecard + GPU GBDT + Retraining Overhead Ablation (Frozen/3y/1y)
│   ├── run_dca_cycle4_tier3_gpu.py          # 5-Seed RTX 5090 Quantile/Survival Net + Occam's Razor Selection Gate
│   ├── run_dca_cycle5_final_eval.py         # Freeze Champion, run GPU 10k bootstrap/delisting, unlock 2022-2026 ONCE
│   ├── build_smart_dca_html_report.py       # Standalone interactive HTML report builder
│   └── scan_buy_to_hold_signals.py          # <2s Offline + `--refresh-live` (`data/live_cache/`) Operational CLI
├── tests/
│   ├── test_anti_leakage_and_accounting.py  # [PRESERVED INTACT] 7/7 passing Phase 2 tests
│   └── test_smart_dca_leakage_and_cashflows.py # [NEW] 8 mandatory Track B anti-leakage, cashflow & 3-lens tax tests
├── models/
│   ├── champion/                            # [PRESERVED INTACT] Phase 2 artifact
│   └── smart_dca_champion/                  # [NEW] Frozen Track B Champion artifact & configs
├── experiments/
│   ├── runs/ & registry.jsonl               # [PRESERVED INTACT] 251 Phase 2 runs
│   ├── smart_dca_registry.jsonl             # [NEW] Append-only Track B master JSONL log
│   ├── smart_dca_leaderboard.csv            # [NEW] Auto-updated leaderboard across Track A & B, 3 tax lenses, cohorts
│   ├── smart_dca_catalog.md                 # [NEW] Plain-English browsable index of every Track B experiment
│   └── smart_dca_runs/<run_id>/             # [NEW] Permanent per-run folder flushed immediately on completion:
│                                            #   config.yaml, summary_metrics.json, ledger_daily.parquet,
│                                            #   cohort_matrix.parquet, yearly_account_table.csv,
│                                            #   orders_and_moat_exits.csv, conclusion.md
└── reports/
    ├── final_phase2_evaluation.*            # [PRESERVED INTACT]
    └── smart_dca/                           # [NEW] Per-cycle summaries, PNG figures, final MD & HTML reports
        ├── cycle1_benchmarks_summary.md .. cycle4_gpu_summary.md
        ├── latest_buy_to_hold_scan.md & .json
        ├── final_smart_dca_evaluation.md
        ├── final_smart_dca_evaluation.html
        └── figures/*.png
```

Also verify `.gitignore` preserves GitHub's `1.0 GB` free Git LFS quota (`802 MB` already used by Phase 2!): keep `/data/features/panel_dca_*.parquet`, `/data/features/panel_edgar_*.parquet`, `/data/live_cache/`, `/models/smart_dca_*/*.pkl`, `/models/smart_dca_*/*.pt`, `experiments/smart_dca_runs/**/*.parquet`, `*.pt`, `*.pkl`, and `orders_and_moat_exits.csv` gitignored while keeping `config.yaml`, `summary_metrics.json`, `yearly_account_table.csv`, `conclusion.md`, `models/smart_dca_champion/*.json`, and `reports/smart_dca/` git-tracked, and keep per-cycle commits strictly **local** (never auto-pushing LFS binaries mid-run).

---

## 2. Environment, Blackwell `RTX 5090` & `Pandas 3.1` Execution Rules

1. **Direct Conda Python Invocation (Avoiding `conda 4.12.0` PowerShell Alias Issues):**
   Always execute Python and `pytest` directly via:
   ```powershell
   & "C:\Users\Saulius\anaconda3\envs\good-game\python.exe" <script_or_module>
   ```
   **NEVER** install packages into Conda `base` or global Python. If any package is ever added inside `good-game`, always pass `--extra-index-url https://download.pytorch.org/whl/cu130` and re-assert `torch.cuda.is_available() and '+cu' in torch.__version__` (`NVIDIA GeForce RTX 5090`, `sm_120`).
2. **`Pandas 3.1.2` & `NumPy 2.5.5` Strict Compliance:**
   - Respect Copy-on-Write (never chained assignment), use `'ME'`/`'QE'`/`'YE'` resample aliases (never removed `'M'`/`'Q'`/`'Y'`), use `.day_of_week`, and normalize all timestamps via `to_ns_naive_index(...)` (`datetime64[ns]`, timezone-naive).
3. **Fast Vectorized Cohort & Cash-Flow Simulation:**
   - Because monthly purchase signals (`Strategy 1A`, `1B`, `2A`, `2B`, `3A`) execute only on `M <= 324` monthly deposit dates (plus rare `Mode 2` Broken-Moat exits or `1C` panic tranches), precompute the `(T, N)` causal feature/score matrices once per split and step through the lot ledger in compiled Numba / tight NumPy arrays so a 27-year full ledger + all 3 tax lenses finishes in **`< 25 ms`** and all `264` rolling cohorts finish in **`< 0.5 s`**!

---

## 3. Eight Mandatory New Unit Tests (`tests/test_smart_dca_leakage_and_cashflows.py`)

Cycle 0 MUST implement and pass all **8 Track B unit tests** (plus all **7 existing Phase 2 unit tests** = **`15 / 15` green**) before running any Cycle 1–5 experiment:

1. **`test_cashflow_fairness_and_xirr_monotonicity`:** Verifies Track A (`\$500/mo`) and Track B (`\$10,000 + \$500/mo`) feed bit-for-bit identical external cash-flow dates and amounts across `B0_SPY_DCA`, `T1A`, `T1C`, and `T1D`, and proves empirically that across any two runs sharing that cash-flow vector, $V_A > V_B \iff \text{TVPI}_A > \text{TVPI}_B \iff \text{XIRR}_A > \text{XIRR}_B$ (zero Hayley `IRR` bias).
2. **`test_twr_deposit_neutrality`:** Simulates a flat `0.0%` price/dividend path with a `\$10,000` Day-1 deposit and `\$500` monthly deposits (`0` fees), asserting `R_TWR[t] == 0.0` on every deposit date so external cash inflows never distort `TWR`, `Sharpe`, `Sortino`, or `DSR`.
3. **`test_cadence_adaptive_dividend_and_two_key_moat_guard`:** Asserts across `2000–2021` that `KO`, `PG`, `JNJ`, `MCD` (`2008` Annual$\to$Quarterly shift), `CTAS` (`2021` Annual$\to$Quarterly shift), and `COST` (`2007/2014` specials) trigger **`0` false Two-Key Broken-Moat exits**, while `GE` (`2009` & `2017`), `PFE` (`2009`), `BA` (`2020`), `F` (`2006` & `2020`), and `XRX` (`2000`) trigger exact point-in-time Broken-Moat exits without look-ahead.
4. **`test_multi_year_purged_splits_and_final_oos_vault`:** Verifies `PurgedEmbargoedMultiYearSplit` across $H \in \{252, 756, 1260\}$ enforces `last_train_idx + 1 + H < first_eval_idx`, enforces the `21`-day post-test CV embargo, masks per-horizon neural net loss heads (`m_{t,h} == 0` whenever `t + 1 + h >= cutoff`), and raises `PermissionError` if `allow_final_oos=False` touches any date `>= 2022-01-03`.
5. **`test_dca_future_perturbation_invariance`:** Picks 5 monthly deposit dates $d_m^*$ in `2008–2016`, multiplies all prices, dividends, and macro values on dates $> t_{\text{sig}}(d_m^*)$ by `5.0`, rebuilds `panel_dca_features`, and asserts emitted purchase orders and Broken-Moat exit flags on $d_m^*$ are bit-for-bit identical across `T1A`, `T1B`, `T1C`, `T2B`, and `T3A`.
6. **`test_three_lens_tax_and_spinoff_accounting_exactness`:** Constructs a controlled multi-year dividend + corporate spinoff (`is_spinoff_div == True`) + realized-reinvestment scenario and verifies:
   - Corporate spinoff guard: `is_spinoff_div == True` (`CAH 2009`, `ABT 2004`, `XRX 2017`) incurs **`0.0%` tax/withholding across ALL 3 lenses** and immediately re-credits parent shares at `t` Open (`\$0` fee, zero 1-month cash drag);
   - Lens 1 (`Pre-Tax`): `0%` tax on dividends and sales;
   - Lens 2 (`US Retail Taxable`): overnight-only ex-div check, `15%` qualified vs. `32%` ordinary div, `32%` STCG vs. `15%` LTCG FIFO lots, `24%` interest tax;
   - Lens 3 (**EU `W-8BEN` / Lithuanian *Investicinė sąskaita***): `3.0 bps` (`0.03%`) IBKR Cash Auto-FX fee on external `EUR → USD` stock purchases, exact `15.0%` source withholding on regular US dividends, net `85.0%` dividend added to contribution base $B_{\text{contrib}}$, **`\$0.00` ongoing tax** when `Mode 2` sells a stock at a `+100%` gain and reinvests inside the account, and exact `15.0%` withdrawal tax strictly on $\max(0, V_T - B_{\text{contrib}, T})$.
7. **`test_ibkr_ticket_concentration_and_rate_aware_shv_gate`:** Verifies monthly buy orders never exceed configured `max_monthly_tickets` (`1–3`), pooled dividends generate `0` standalone mini-DRIP orders, and `SHV` cash sweep remains `0` during ZIRP (`DTB3_lag1 < 1.00%`) while activating cleanly when `DTB3_lag1 >= 1.00%` and `raw_cash >= \$550`.
8. **`test_mode1_never_sell_vs_mode2_zero_drag_recycling`:** Asserts `Mode 1` executes literally `0` equity sell orders (`SellTurnover == 0.0%`), whereas `Mode 2` sells `100%` of a triggered Broken-Moat ticker at `t+1` Open and reinvests proceeds at the **exact same `t+1` Open** (`0` days of uninvested cash drag) while respecting the `504`-day repurchase cooldown.

---

## 4. Multi-Cycle Execution Workflow & Reporting Requirements

Execute strictly in order, committing a clean git checkpoint after each completed cycle and **keeping `2022-01-03 → 2026-12-08` vaulted (`allow_final_oos=False`) until Cycle 5**:

- **Cycle 0 (`Setup, Features & 15/15 Tests`):** Build `configs/smart_dca/`, `src/good_game/dca/`, `panel_dca_features_v1.parquet` (`56` & `71` stocks, `2000+` zero-NaN), `panel_edgar_xbrl_pit_v1.parquet` (`2011+` from cached `companyfacts`), and pass all `15/15` pytest tests.
- **Cycle 1 (`Tier 0 Passive DCA & Lump-Sum Baselines`):** Run `B0_SPY_DCA`, `B0_Anchor6_DCA` (`2`-ticket vs. `6`-slice fee test), `B0_CoreKings20_DCA` (`2`-ticket vs. `20`-slice), `B0_EW56_DCA` (`2`-ticket vs. `56`-slice), `B0_EW71_DCA`, `B0_Blend50_SPY_Kings`, and `B0_NOBL_DCA` across **Track A (`\$500/mo`)** & **Track B (`\$10k + \$500/mo`: Lump Sum vs. 12m DCA)**, both `shv_sweep` and `raw_ibkr_cash`, all **3 tax lenses**, and all pre-OOS rolling cohorts (`3y / 5y / 10y / Dev+Val`). Write `reports/smart_dca/cycle1_benchmarks_summary.md`.
- **Cycle 2 (`Tier 1 Zero-Retraining Smart Routers, War-Chest & Broken-Moat Ablations`):** Run `T1A_Smart_DCA_Router_SPY_Core`, `T1B_Peer_Pair_Yield_Accumulator`, and `T1C_Regime_Tilted_WarChest_DCA` across `Anchor6`, `CoreKings_20`, `Primary_56`, and `Stress_71`; run head-to-head **Mode 1 (`Never-Sell`) vs. Mode 2 (`Two-Key Broken_Moat_Guard`)** (`T1D`) and the **`2011–2021` SEC EDGAR XBRL Coverage Ablation (`T1D_XBRL`)**; run `±20%` parameter-plateau stability grids (`role="plateau_diagnostic"`). Write `reports/smart_dca/cycle2_tier1_summary.md`.
- **Cycle 3 (`Tier 2 Statistical Scorecard, Long-Horizon GPU GBDT & Retraining Overhead Ablation`):** Fit `T2A_FiveFactor_Scorecard` and `T2B_LongHorizon_GPU_GBDT` (`H = 756d`, strictly purged!) on Purged `Dev` CV; run the mandatory **Retraining Overhead Ablation (`FrozenOnce` fit on `2000–2014` vs. `Refit3Yr` vs. `Refit1Yr`)** on `WFO-PreOOS (2008–2021)` & `Val (2018–2021)` strictly matched against `Tier 0/1` on the **exact same `2008–2021` & `2018–2021` cohort dates**. Write `reports/smart_dca/cycle3_tier2_summary.md`.
- **Cycle 4 (`Tier 3 RTX 5090 Quantile/Survival Net & Occam's Razor Champion Freeze`):** Train the 5-seed `T3A_QuantileSurvival_Net` (`1y/3y/5y` masked pinball quantile + survival loss, masking the `5y / 1260d` head on early folds until `>= 1,260` valid training dates exist in `2010+`) on `RTX 5090`; apply the **Binding Occam's Razor Selection Gate** on matched `Val (2018–2021)` & `WFO-PreOOS (2008–2021)` cohorts (`Tier 2/3` promoted **only** if beating the best zero-retraining `Tier 1` rule on identical dates by `>= +40 bps/yr` net `XIRR`—otherwise freeze the winning `Tier 1` rule as Primary Champion and archive the top ML model as Secondary Research Model!); save frozen artifacts to `models/smart_dca_champion/`. Write `reports/smart_dca/cycle4_gpu_summary.md`.
- **Cycle 5 (`One-Shot 2022–2026 Holdout Unlock, Paycheck-Timing & GPU 10,000-Path Stress Suite, Signal Bot CLI & Final Plain-English + HTML Report`):**
  1. Run the `RTX 5090` `10,000`-path Politis-Romano Stationary Block Bootstrap + `10,000`-path `-60%` Adversarial Delisting Monte Carlo across cohorts, **PLUS a Paycheck-Day (`1st` vs. `10th` vs. `15th` trading day of month) & `t+2` SEPA Transfer Delay Robustness Check** (proving zero reliance on turn-of-month calendar luck!).
  2. Unlock **`Final-OOS (2022-01-03 → 2026-12-08)` ONCE** (`allow_final_oos=True`) across all frozen tiers (`Tier 0` through `Tier 3` + Champion), evaluating the `60`-month `2022–2026` high-rate shock window, `24` rolling `3y` OOS cohorts, and full `2000–2026` (`324` deposits) / `2008–2026` (`228` deposits) stitched histories across **Track A & Track B** and **all 3 tax lenses**.
  3. Build and verify **`scripts/scan_buy_to_hold_signals.py`** (`exit code 0` inside `good-game`, `< 2s` deterministic offline runtime on `data/clean/` PLUS optional `--refresh-live` mode fetching newer `yfinance` + `FRED` closes into `data/live_cache/` without mutating frozen `data/clean/`, outputting `reports/smart_dca/latest_buy_to_hold_scan.md` & `.json`).
  4. Generate 7 high-resolution PNG charts in `reports/smart_dca/figures/` and author both **`reports/smart_dca/final_smart_dca_evaluation.md`** (plain-English 60-second executive verdict first, plain-language metric translations, exact year-by-year IBKR tables across Track A & B, 3-lens tax comparison including EU `W-8BEN` / Lithuanian *Investicinė sąskaita*, fallen-Aristocrat `Mode 1 vs. Mode 2` case studies, retraining ablation verdict, and binding 7-gate scorecard) AND standalone **`reports/smart_dca/final_smart_dca_evaluation.html`**.

---

## 5. Ready-to-Paste `/goal` Command to Launch the Track B Build & Testing Phase

Copy and paste the self-contained `/goal` prompt below into a fresh chat session to autonomously build, verify, test across Cycles 0–5, and evaluate the Track B Smart Accumulation & Signal Bot:

```text
/goal Execute the complete Track B build and multi-cycle testing phase for `good-game` ("When-to-Buy-to-Hold" Smart Accumulation & Signal Bot vs. Monthly DCA and Buy-and-Hold) strictly following the locked specifications in `research/smart_dca_hold/00_master_blueprint.md`, `01_literature_and_dca_science.md`, `02_splits_cohorts_and_feature_engineering.md`, `03_strategy_ladder_and_broken_moat_rules.md`, `04_validation_metrics_and_ibkr_taxes.md`, and `05_phase_build_instructions.md`.

### Mandatory Preservation, Environment, Hardware & Scientific Integrity Rules
1. **100% Preservation of Phase 1 & Phase 2 Work:** DO NOT overwrite, modify, or delete any Phase 1/2 files in `research/00..04_*.md`, `reports/final_phase2_evaluation.*`, `experiments/runs/`, `experiments/registry.jsonl`, `models/champion/`, `src/good_game/backtest/`, `src/good_game/strategies/`, or `tests/test_anti_leakage_and_accounting.py`. Build all new Track B library code inside `src/good_game/dca/`, configs in `configs/smart_dca/`, permanent experiment archives in `experiments/smart_dca_runs/` (`smart_dca_registry.jsonl`, `smart_dca_leaderboard.csv`, `smart_dca_catalog.md`), champion artifacts in `models/smart_dca_champion/`, and reports/figures in `reports/smart_dca/`. Both the 7 existing Phase 2 unit tests AND the 8 new Track B unit tests (`15/15` total) MUST pass.
2. **Isolated Conda `good-game` & RTX 5090 (`sm_120`) Rules:** Run every Python and `pytest` command exclusively via `C:\Users\Saulius\anaconda3\envs\good-game\python.exe` directly (NEVER touching Conda `base` or global Python). Protect the installed `torch 2.14.1+cu130` (`NVIDIA GeForce RTX 5090 sm_120`) stack—if any package is installed, pass `--extra-index-url https://download.pytorch.org/whl/cu130` and assert `torch.cuda.is_available() and '+cu' in torch.__version__`. Write strict `pandas 3.1.2` / `numpy 2.5.5` compliant code (Copy-on-Write, `'ME'`/`'QE'`/`'YE'` offsets, `.day_of_week`, timezone-naive `datetime64[ns]`).
3. **Strict Cash-Flow Fairness, Corporate Spinoff Guard, IBKR Reality & Three-Lens Tax Accounting:**
   - Evaluate every strategy side-by-side on **Track A (`$0` initial + `$500.00/month` on first NYSE open of each month)** and **Track B (`$10,000.00` Day-1 initial + `$500.00/month`)** with bit-for-bit identical external deposit dates/amounts across all compared strategies (zero Hayley `IRR` bias). Enforce smooth small-account concentration caps (`max($1,500, 15% of NAV)`, `max($2,500, 25% of NAV)` on `Anchor6`) so young Track A accounts never deadlock after a single `$500` lot.
   - Model exact `IBKR Pro Tiered` (`$0.35` min + pass-through, `1%` cap, `2.5 bps` spread, `0.0001` fractional shares on `RawOpen`/`RawClose` plus whole-share sensitivity check), **Pooled Monthly Dividend Reinvestment (`$0` extra mini-DRIP fees)**, **Immediate Zero-Tax Share Re-Credit on Corporate Spinoffs (`is_spinoff_div == True`, e.g., `CAH 2009`, `ABT 2004`, `XRX 2017` -> `0%` withholding across all 3 lenses and `$0`-fee immediate share reinvestment at `t` Open)**, `1–3` monthly order concentration, and **Rate-Aware `SHV` Sweep (`sweep >= $500` AND `DTB3_lag1 >= 1.00%`)** vs. `Raw IBKR Cash (`0%` on first `$10k`)`.
   - Compute parallel ledgers across **all 3 tax lenses**: (1) **Pre-Tax Total Return**, (2) **US Retail Taxable** (`32%` STCG, `15%` LTCG, `15%` 61d qualified div, `24%` T-bill tax, FIFO + loss carryforward), and (3) **Non-US / European `W-8BEN` Investment Account (Lithuanian *Investicinė sąskaita*, GPMĮ Art. 12-1: `3.0 bps` (`$0.15` per `$500`) IBKR Cash-Account Auto-FX fee on external `EUR -> USD` stock buys while avoiding the `$2.00` manual `FXCONV` trap, `15%` immediate US dividend withholding at source, net `85%` dividend credited to contribution base `B_contrib`, `0%` ongoing tax on unrealized gains and reinvested internal `Mode 2` / `SHV` sales, `15%` flat withdrawal GPM strictly above `B_contrib`, plus practical `VUAA`/`CSPX` & `IB01` UCITS notes)**.
4. **Anti-Snooping Vault, Multi-Year Purging, Matched-Window ML Fairness & Occam's Razor Hurdle:**
   - Keep `Final-OOS (2022-01-03 -> 2026-12-08)` strictly locked (`allow_final_oos=False`) throughout Cycles 0–4; purge the full `H + 1` forward trading days (`H in {252, 756, 1260}`) prior to every CV/WFO/Val/OOS boundary (`test_multi_year_purged_splits_and_final_oos_vault`), and mask `T3A`'s `5y (1260d)` head on early folds until `>= 1,260` valid training dates exist (`2010+`).
   - **Strict Matched-Window Comparison:** Because WFO ML models score from `2008-01-02+`, ALL head-to-head comparisons between `Tier 2/3` ML and `Tier 0/1` rules (including the `+40 bps/yr` Occam's Razor Gate!) MUST evaluate **identical `WFO-PreOOS (2008–2021)` and `Val (2018–2021)` cohort start dates** (`Tier 0/1` are *also* reported across the full `2000–2026` 27-year window). Evaluate `FrozenOnce` on `Val`/`Final-OOS` using the full Purged `Dev (2000–2014)` fit (`>= +25 bps/yr` required for `Refit3Yr`/`Refit1Yr` to beat `FrozenOnce`). An honest win for a Zero-Retraining Tier 1 Rule (or Blind DCA if active routing fails the 7-gate scorecard) is a desired, scientifically rigorous outcome—NEVER weaken gates or retune after unlocking `2022–2026`.
5. **Immediate Permanent Archiving, Git LFS Quota Protection & Local Checkpoints:** Flush every completed experiment immediately to `experiments/smart_dca_runs/<run_id>/` (`config.yaml`, `summary_metrics.json`, `ledger_daily.parquet`, `cohort_matrix.parquet`, `yearly_account_table.csv`, `orders_and_moat_exits.csv`, `conclusion.md`) and update `smart_dca_registry.jsonl`, `smart_dca_leaderboard.csv`, and `smart_dca_catalog.md`. Keep `.gitignore` rules for `/data/features/panel_dca_*.parquet`, `/data/features/panel_edgar_*.parquet`, `/models/smart_dca_*/*.pkl|*.pt`, and `experiments/smart_dca_runs/**/*.parquet|*.pkl|*.pt|orders_and_moat_exits.csv` intact so GitHub's `1.0 GB` free LFS quota (`802 MB` already used) is NEVER exceeded, and create **local** git checkpoint commits after each cycle (do NOT `git push` until asked).

### Execution Cycles
- **Cycle 0 (`Setup, Panels & 15/15 Pytest Suite`):** Verify `.gitignore` LFS protections, implement `configs/smart_dca/` and `src/good_game/dca/`, build `panel_dca_features_v1.parquet` (`56` & `71` stocks, `2000+` strict zero-NaN using `1995–1999` warmup) and `panel_edgar_xbrl_pit_v1.parquet` (`2011+` from cached `data/raw/edgar/companyfacts/`), build `tests/test_smart_dca_leakage_and_cashflows.py`, and pass all `15/15` unit tests (`7` Phase 2 + `8` Track B).
- **Cycle 1 (`Tier 0 Passive Monthly DCA & Lump-Sum Benchmarks`):** Run `B0_SPY_DCA`, `B0_Anchor6_DCA` (`2`-ticket vs `6`-slice fee ablation), `B0_CoreKings20_DCA` (`2`-ticket vs `20`-slice), `B0_EW56_DCA` (`2`-ticket vs `56`-slice), `B0_EW71_DCA`, `B0_Blend50_SPY_Kings`, and `B0_NOBL_DCA` (`2014+`) across Track A (`$500/mo`) & Track B (`$10k + $500/mo`: Lump Sum vs 12m DCA), `shv_sweep` vs `raw_ibkr_cash`, all 3 tax lenses, and rolling `3y / 5y / 10y / Dev+Val` cohorts (`<= 2021-12-31`). Save `reports/smart_dca/cycle1_benchmarks_summary.md`.
- **Cycle 2 (`Tier 1 Zero-Retraining Smart Routers, War-Chest & Broken-Moat Ablation`):** Run `T1A_Smart_DCA_Router_SPY_Core`, `T1B_Peer_Pair_Yield_Accumulator`, and `T1C_Regime_Tilted_WarChest_DCA` across `Anchor6`, `CoreKings_20`, `Primary_56`, and `Stress_71`; run head-to-head **Mode 1 (`Pure Never-Sell`) vs. Mode 2 (`Two-Key Broken_Moat_Guard`)** (`T1D`) plus the `2011–2021` SEC EDGAR XBRL ablation (`T1D_XBRL`) and `±20%` parameter-plateau grids (`role="plateau_diagnostic"`). Save `reports/smart_dca/cycle2_tier1_summary.md`.
- **Cycle 3 (`Tier 2 5-Factor Scorecard, Long-Horizon GPU GBDT & Retraining Overhead Ablation`):** Train `T2A_FiveFactor_Scorecard` and regularized GPU `XGBoost`/`CatBoost`/`LightGBM` `T2B_LongHorizon_GPU_GBDT` (`H = 756d` excess vs `SPY` + `-35%`/cut hazard classifier, strictly purged); run the **Retraining Overhead Ablation (`FrozenOnce` fit on `2000–2014` vs `Refit3Yr` vs `Refit1Yr`)** across matched `WFO-PreOOS (2008–2021)` & `Val (2018–2021)` cohorts. Save `reports/smart_dca/cycle3_tier2_summary.md`.
- **Cycle 4 (`Tier 3 RTX 5090 Quantile/Survival Net & Occam's Razor Champion Freeze`):** Train the 5-seed `T3A_QuantileSurvival_Net` (`1y/3y/5y` masked pinball quantiles + discrete survival hazard, with `1260d` cold-start guard `< 2010`) on `RTX 5090`; apply the Occam's Razor Selection Gate on matched `Val (2018–2021)` & `WFO-PreOOS (2008–2021)` cohorts to freeze the winning Primary Champion (and Secondary ML benchmark if Tier 1 wins on simplicity) into `models/smart_dca_champion/`. Save `reports/smart_dca/cycle4_gpu_summary.md`.
- **Cycle 5 (`GPU 10,000-Path Bootstrap/Delisting + Paycheck-Day Suite, One-Shot 2022–2026 Unlock, Daily Signal Bot CLI & Final Report`):**
  1. Run `gpu_cohort_bootstrap.py` (`10,000` Politis-Romano stationary block-bootstrap paths + `10,000` `-60%` adversarial delisting stress runs on `RTX 5090`), **PLUS the Paycheck-Day (`1st` vs `10th` vs `15th` trading day) & `t+2` SEPA Transfer Delay Robustness Check** (`>= 80%` excess `XIRR` retention required).
  2. Unlock `Final-OOS (2022-01-03 -> 2026-12-08)` ONCE across all frozen strategies (`2022–2026` standalone 60m window, `24` rolling `3y` OOS cohorts, and full `2000–2026` / `2008–2026` rolling `3y / 5y / 10y / Full` cohort matrices across Track A & Track B and all 3 tax lenses).
  3. Build and verify `scripts/scan_buy_to_hold_signals.py` (`< 2s` deterministic offline runtime inside `good-game` with `exit code 0`, plus optional `--refresh-live` mode pulling latest `yfinance` + `FRED` closes into `data/live_cache/` without mutating frozen `data/clean/`, generating clear "What To Buy Today / This Month" IBKR orders, rationale, IBKR Cash Auto-FX reminder, watchlist, and Broken-Moat holding alerts in `reports/smart_dca/latest_buy_to_hold_scan.md` & `.json`).
  4. Generate visual charts in `reports/smart_dca/figures/` and write both `reports/smart_dca/final_smart_dca_evaluation.md` (plain-English 60-second summary first, plain-language metric guide, head-to-head vs Blind `SPY` & Blue-Chip DCA, Track A `$500/mo` & Track B `$10k + $500/mo` year-by-year IBKR statements, Pre-Tax vs US Retail vs EU `W-8BEN` / *Investicinė sąskaita* comparison, Mode 1 vs Mode 2 fallen-Aristocrat case studies on `MMM, T, VFC, INTC, GE, XRX`, retraining-overhead verdict, and binding 7-gate Go/Iterate/Reject scorecard) and standalone `reports/smart_dca/final_smart_dca_evaluation.html`.

### Completion Criteria
Do not stop until: (1) all `15/15` pytest tests pass inside `good-game`, (2) all Phase 1/2 files remain untouched, (3) every Track B experiment is permanently archived in `experiments/smart_dca_runs/` and indexed in `smart_dca_leaderboard.csv` / `smart_dca_catalog.md`, (4) `scripts/scan_buy_to_hold_signals.py` runs cleanly with `exit code 0`, (5) `reports/smart_dca/final_smart_dca_evaluation.md` + `.html` + `figures/*.png` are complete on disk, and (6) clean git checkpoint commits are finalized.
```
