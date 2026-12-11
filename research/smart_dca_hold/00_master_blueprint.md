# 00 — Master Research Blueprint (`good-game` Track B: Smart "When-to-Buy-to-Hold" Accumulation & Signal Bot)

**Goal:** Design, mathematically specify, and empirically ground a low-overhead, daily-chart **"When-to-Buy-to-Hold" Smart Accumulation & Signal Bot** for long-lived, stable US blue-chip stocks (`KO`, `PEP`, `PG`, `JNJ`, `WMT`, `MCD`, Dividend Kings/Aristocrats) + `SPY`, directly benchmarked against **Blind Monthly Dollar-Cost Averaging (DCA)** and passive **Buy-and-Hold** under exact **Interactive Brokers (`IBKR Pro Tiered`)** execution and three tax lenses (Pre-Tax, US Retail Taxable, and European `W-8BEN` / Lithuanian *Investicinė sąskaita*).

---

## 1. Deliverable Map (`research/smart_dca_hold/`)

All Phase 1 and Phase 2 repository files (`research/00..04_*.md`, `reports/final_phase2_evaluation.md`, `experiments/runs/`, `models/champion/`, `src/good_game/`, and `7/7` passing unit tests) are **preserved 100% intact**. Track B research deliverables live exclusively inside `research/smart_dca_hold/`:

| Deliverable File | Scope & Purpose |
|---|---|
| `research/smart_dca_hold/verify_dca_data_and_priors.py` & `verification_summary.json` | Executed strictly inside Conda `good-game` (`exit code 0`), auditing **`1995-01-03 → 2021-12-31` only** (`final_oos_2022_2026_touched: false`) across `56` primary + `15` fallen blue-chips, `SPY`/`SHV`/`DTB3`/`DGS10`, dividend-cadence/cut/freeze mechanics, point-in-time SEC EDGAR `companyfacts` XBRL (`2009–2021`), IBKR `\$0.35` ticket & `SHV` sweep friction, and `204` rolling 5y / `144` rolling 10y monthly investor cohorts. |
| `research/smart_dca_hold/00_master_blueprint.md` | Executive summary of Track B thesis, Phase 2 failure post-mortem, locked scope, empirical discoveries, Occam's Razor promotion hurdle, and architecture map. |
| `research/smart_dca_hold/01_literature_and_dca_science.md` | Citation-backed synthesis of Periodic DCA vs. Lump Sum vs. Buy-the-Dip vs. Value Averaging vs. Cross-Sectional Valuation Routing, Hayley's (2013) `IRR` bias proof, rate-adjusted dividend yields, and dividend-cut negative drift. |
| `research/smart_dca_hold/02_splits_cohorts_and_feature_engineering.md` | Post-Phase-2 `2022–2026` anti-snooping protocol, Rolling Monthly Vintage Cohort matrix (`3y / 5y / 10y / Full`), exact `H`-day (`252d / 756d / 1260d`) multi-year label purging math, 28-feature slow structural dictionary, cadence-adaptive dividend state machine, and `2011+` SEC EDGAR XBRL ablation spec. |
| `research/smart_dca_hold/03_strategy_ladder_and_broken_moat_rules.md` | Complete algorithmic & mathematical specifications for **Cycle 1 (`Tier 0` DCA/LS Benchmarks)** $\to$ **Cycle 2 (`Tier 1` Zero-Retraining Smart Routers & War-Chest)** $\to$ **Mode 1 vs. Mode 2 Two-Key `Broken_Moat_Guard`** $\to$ **Cycle 3 (`Tier 2` 5-Factor Scorecard & Long-Horizon GPU GBDT + Retraining Ablation)** $\to$ **Cycle 4 (`Tier 3` RTX 5090 GPU Cohort/Bootstrap Engine & 5-Seed Quantile/Hazard Net)** $\to$ **Cycle 5 (`scan_buy_to_hold_signals.py` Daily Operational CLI)**. |
| `research/smart_dca_hold/04_validation_metrics_and_ibkr_taxes.md` | Cash-flow-locked accounting engine for **Track A (`\$500/mo`)** and **Track B (`\$10,000 + \$500/mo`)**, `XIRR` / `TVPI` / Excess Terminal `\$` / Cohort Win-Rate / Yield-on-Cost (`YoC`) formulas, `IBKR Pro Tiered` `1–3` ticket concentration & rate-aware `SHV` sweep math, **3-Lens Tax Engine** (Pre-Tax, US Retail, and **EU `W-8BEN` / Lithuanian *Investicinė sąskaita***), and binding **Occam's Razor Go / Iterate / Reject** gates. |
| `research/smart_dca_hold/05_phase_build_instructions.md` | Step-by-step software engineering blueprint extending `src/good_game/` cleanly (`src/good_game/dca/`), new unit tests, permanent archive under `experiments/smart_dca_runs/`, plain-English + interactive HTML reporting, daily scanner CLI, and **ready-to-paste `/goal` command** for autonomous multi-cycle build & testing. |

---

## 2. Why Track B Exists: Hard Empirical Lessons Proven in Phase 2

Phase 2 (`reports/final_phase2_evaluation.md`, 251 archived runs) proved that our anti-leakage pipeline, 71-stock survivorship stress pool, and RTX 5090 stack were 100% sound—**and honestly rejected high-turnover (`429%/yr`) tactical rotation (`T5_Orthogonal_Ensemble`) because passive Buy-and-Hold crushed it in terminal wealth.** Four empirical root causes directly govern Track B's design:

1. **Cash Drag Destroyed Bull-Market Compounding:** `T5` sat **34%–37% in idle cash** (`T2B` sat **88% in cash**), cutting `MaxDD` in half (`-18.73%` vs. `SPY` `-51.89%`) while forfeiting half of equity upside (`\$26,988` vs. `\$67,569` `EW_56` and `\$57,161` `SPY` on a `\$10,000` IBKR account over `2008–2026`).
2. **Unadjusted Short-Term Dip-Buying Failed Under `5%` Interest Rates (`2022–2026`):** `2`-to-`20` day oversold bounces (`T1A`, `T1B`) worked in the `2008–2021` zero-rate (`ZIRP`) era (`0.615` Sharpe) but collapsed to `0.012` / `-0.134` Sharpe in `2022–2026` when `4.5%–5.3%` Treasury yields caused rational downward valuation repricing of defensive dividend stocks (`GIS`, `TGT`, `HRL`, `NEE`) rather than quick snapbacks.
3. **Frequent Small-Ticket Orders Burned IBKR Commissions & Short-Term Taxes:** Placing `5,839` orders on a `\$10,000` IBKR Pro account burned **`\$2,127.38` (`21.3%` of starting capital!)** in commissions plus **`\$4,656.73`** in `32%` short-term capital-gains taxes—whereas buying and holding `Anchor6` (`KO, PEP, PG, JNJ, WMT, MCD`) paid **`\$9.97` total commissions over 19 years** and `\$0` realized capital-gains tax.
4. **Defensive Blue-Chips Already Possess Structural Compounding Moats:** Instead of fighting compounding with 23-day swing churn, the highest-value quantitative question for a real long-term investor is:
   > *"Each month when new savings arrive (or when deploying initial capital), **WHICH** healthy blue-chips (or `SPY`) offer rare multi-year valuation + dividend-safety fat pitches **with zero or strictly bounded cash drag**, `1–3` IBKR orders per month, and near-zero holding turnover?"*

---

## 3. Core Philosophy ("Simplicity First / Occam's Razor") & Locked Scope

### 3.1 Occam's Razor & Zero-Maintenance Hurdle
Blind Monthly DCA into `SPY` or `Anchor6` requires **zero model maintenance**, **one order per month (`\$0.36` IBKR fee)**, and **zero realized capital-gains tax**. Therefore:
- **Tier 1 Zero-Retraining Rules vs. Tier 0 Blind DCA:** A smart rule (`Tier 1`) only earns promotion over Blind Monthly DCA if it improves **Rolling Cohort Win Rate (`>= 60%` of starting months)**, **Median Excess `XIRR` (`>= +50 bps/yr`)**, OR cuts **Worst-Decile (`p10`) Underwater Pain by `>= 20%` without sacrificing Terminal Wealth** after exact IBKR fees and taxes.
- **Tier 2/3 ML & GPU Models vs. Tier 1 Zero-Retraining Rules:** Any supervised tree (`Tier 2`) or PyTorch network (`Tier 3`) MUST clear an explicit **Complexity & Retraining Hurdle**: it must beat the best **Zero-Retraining `Tier 1` Rule** on **matched `Val (2018–2021)` and `WFO-PreOOS (2008–2021)` rolling cohort dates** by **`>= +40 bps/yr` net `XIRR`** (and **`>= +25 bps/yr`** for Annual/3-Year Refit over *Frozen-Once (`2000–2014` fit)* weights)—otherwise **the simpler zero-retraining system wins automatically**.

### 3.2 Four Locked Experimental Dimensions

| Dimension | Locked Design Specification |
|---|---|
| **1. Parallel Cash-Flow Tracks** | **Track A (Pure Monthly Accumulation):** `\$0.00` initial capital + `\$500.00/month` deposited at open of the **first NYSE trading day of each calendar month**. <br>**Track B (Hybrid Lump + Monthly):** `\$10,000.00` Day-1 capital + `\$500.00/month` ongoing deposits (benchmarking Day-1 `\$10k` Lump Sum vs. 12-Month `\$10k` DCA vs. Signal-Paced `\$10k` Tranche Deployment). <br>**Strict Cash-Flow Fairness Rule:** Identical dated external cash-flow vector across every compared strategy; uninvested cash simulated under both **IBKR Raw Cash (`0%` on first `\$10k`)** and **Rate-Aware `SHV` / `DTB3` Sweep** (paying exact `SHV` buy/sell ticket fees). |
| **2. Holding & Selling Modes** | **Mode 1 — Pure `"Buy & Never Sell"` (`100%` Accumulation):** Zero sell orders ever (`0%` capital-gains tax, minimum broker tickets); relies purely on entry valuation/stabilization routing and smooth position concentration caps (`max(\$1,500, 15% of NAV)` single-stock purchase redirection). <br>**Mode 2 — `"Hold Forever + Rare Broken-Moat Exit"`:** Indefinite default holding horizon, selling **only** on a strictly point-in-time **Two-Key Broken-Moat Event** (confirmed cadence-adjusted dividend cut/suspension + structural price breakdown, OR `>= 10`-quarter dividend freeze + idiosyncratic bull-market collapse) and recycling proceeds into `SPY` or top-ranked healthy blue-chips. |
| **3. Triple Role of `SPY` & 3 Universe Scopes** | **`SPY` Roles:** (a) Primary passive Monthly DCA benchmark, (b) Market/macro regime gauge (`SPY` vs. `SMA_200`, drawdown), and (c) **Default zero-cash-drag compounding vehicle** when no individual blue-chip flashes a fat-pitch buy signal. <br>**3 Universe Tiers:** (i) **`Anchor6`** (`KO, PEP, PG, JNJ, WMT, MCD`) & **`CoreKings_20`** (`20` multi-cluster icons), (ii) **`Primary_56`** (`research/universe.csv`), and (iii) **`Stress_71` (`56 + 15` fallen Aristocrats/blue-chips)** (`MMM, T, VFC, GE, INTC, PFE, BMY, CVS, BA, CPB, CAG, WHR, HAS, F, XRX`). |
| **4. IBKR Pro & 3-Lens Tax Realism** | **IBKR Pro Tiered (`\$0.35` min + pass-through, `1%` cap, `0.0001` fractional shares on `RawClose`, Pooled Monthly Dividend Reinvestment, zero-tax immediate share re-credit on `is_spinoff_div`):** Restricts monthly `\$500` purchases to **`1–3` tickets/month (`\$0.36–\$1.08` fee = `0.07%–0.22%`)**. <br>**3 Parallel Tax Lenses:** **(1) Pre-Tax Total Return**, **(2) US Retail Taxable** (`15%` LTCG, `32%` STCG, `15%` 61d qualified div, `24%` T-bill tax), and **(3) Non-US / European `W-8BEN` Investment Account (Lithuanian *Investicinė sąskaita* GPMĮ Art. 12-1):** `3.0 bps` (`\$0.15`) IBKR Cash Auto-FX fee on external `EUR -> USD` stock buys (avoiding `\$2.00` manual `FXCONV`), `15%` US treaty dividend withholding at source (`0%` extra VMI tax via treaty credit; net `85%` dividend credited to account contribution base), **`0%` tax on unrealized holds AND `0%` tax on reinvested sales (`Mode 2` / `SHV` switches) inside the account until external withdrawal (`15%` flat GPM above cumulative paid-in capital)**, plus EU PRIIPs mapping (`VUAA`/`CSPX` & `IB01` UCITS equivalents). |

---

## 4. Key Pre-OOS (`1995–2021`) Empirical Discoveries (`verification_summary.json`)

Running `research/smart_dca_hold/verify_dca_data_and_priors.py` inside Conda `good-game` (`NVIDIA GeForce RTX 5090 sm_120`, `pandas 3.1.2`, `torch 2.14.1+cu130`, strictly capped at `<= 2021-12-31`) established five foundational design anchors before writing a single line of strategy code:

1. **Empirical Proof of Cash-Drag Destruction (`204` Rolling 5y & `144` Rolling 10y Cohorts, `2000–2021`):**
   - Naive *"Save `\$500/mo` in T-Bills & Wait for a `-15%` `SPY` Dip"* sat **`38.97%` in cash** across 5-year cohorts, **losing to Blind Monthly `SPY` DCA in `60.8%` of 5-year cohorts (`39.22%` win rate; median `XIRR` `7.66%` vs. `11.26%`) and `68.1%` of 10-year cohorts (`31.94%` win rate; `-\$5,414` median terminal shortfall)**!
   - On Track B (`\$10,000 + \$500/mo`), Day-1 `\$10k` Lump Sum beat 12-Month `\$10k` DCA into `SPY` in **`68.14%` of rolling 5-year cohorts**—matching Vanguard's global benchmark (`~67–68%`).
2. **IBKR Ticket Concentration & The `SHV` ZIRP Sweep Trap:**
   - Splitting `\$500/mo` across `56` stocks (`\$8.93/order`) loses **`\$19.60/mo` (`3.92%`)** under uncapped `\$0.35` minimums (`-\$13,461` 20-year wealth lost) and still hits IBKR's **`1.00%` maximum fee cap (`\$5.13/mo` with spread = `-\$3,497` lost)**—whereas **`1–3` tickets/month costs just `0.097%–0.241%` (`\$0.49–\$1.21/mo`)**.
   - **Critical Discovery:** Buying and later selling a `\$500` `SHV` T-bill sweep tranche costs **`\$0.82` round-trip** (`2 × \$0.36` ticket + `1 bp` spread). At `DTB3 = 5.00%`, `SHV` breaks even in **`9` trading days** (`3` days on `\$2,500`). **At `DTB3 = 0.15%` (`ZIRP`), `SHV` takes `689` trading days (`2.7` years!) to earn back `\$0.82`!** All Track B strategies therefore enforce a **Rate-Aware `SHV` Sweep Gate (`sweep_usd >= \$500` AND `DTB3_lag1 >= 1.00%`)**.
3. **Solving Four Real-World Dividend Data Artifacts (`1995–2021`):**
   - Naive `rolling(252).sum()` YoY checks falsely flagged `>18%` "dividend cuts" on **`PG` (`298` days), `KO` (`270` days), and `MCD` (`255` days)** due to `±5`-day quarterly ex-date shifts (`3` vs. `5` payments in 252 trading days).
   - Annual-to-Quarterly cadence upgrades (`MCD` in `2008`, `CTAS` in `2021`, `FAST` in `2013`), shareholder-rights penny redemptions (`MDT \$0.001`, `XOM \$0.01`), and tax-accelerated special dividends (`COST` `2007/2014`) trip naive per-payment rules unless paired with our **Cadence-Adaptive & Special-Capped Dividend State Machine + Structural Distress Confirmation (`AdjClose < SMA_200` and `dd_756d <= -20%`)**.
4. **SEC EDGAR `companyfacts` (`2009+`) Coverage & The Regulated-Utility `FCF` Trap:**
   - PIT XBRL (`filingDate + 1d`) has **`0%` coverage pre-2009**, `4%` in `2009`, `76–85%` in `2010`, and **`93%–100%` (`66–71 / 71` tickers) across `2011–2021`**.
   - **Critical Accounting Trap:** **`0 out of 5` Regulated Utilities (`NEE, ED, SO, DUK, ATO`) pass a naive `GAAP FCF > Dividends` check in `2021`** because regulated rate-base grid `CapEx` makes `OCF - CapEx` structurally negative (`ED -\$$1.89\text{B}`, `DUK -\$$1.05\text{B}`), even while **`Operating Cash Flow` covers dividends `2.2x–3.1x`**! Core features (`1995–2026`) therefore stay 100% dense on Price + Clean Dividends + Macro, while `2011+` PIT XBRL (`OCF` coverage & `EPS` payout, sector-adjusted) is tested as a clean **Cycle 2/3 Ablation**.
5. **Purged `Dev (2000–2014)` 3-Year Forward Priors (`756d` Purge Before `2018`):**
   - Combining **Self-History Dividend Yield (`>= 75th` 5y pct) + Treasury Rate-Spread (`>= 65th` 5y pct) + Positive 3y Dividend Growth + Price Stabilization (`Close > SMA_20` after `-10%..-45%` pullback)** slashed severe 3-year `-30%` impairment hazard by **65% (`3.95% -> 1.39%`, and `74%` vs. expensive low-yield stocks at `5.33%`)** while delivering **`+16.65%` mean 3-year excess total return over `SPY`**.

---

## 5. Honest Post-Phase-2 Holdout Hygiene & Next Step

Because `2022-01-03 → 2026-12-08` was unlocked once in Phase 2 for short-term active rotation, Track B enforces **two-layer scientific honesty**:
1. **Strict Anti-Snooping Vault During Cycles 0–4:** Zero `2022–2026` strategy backtests may be inspected while engineering features, thresholds, Broken-Moat rules, or ML hyperparameters (`Warmup 1995–1999` $\to$ `Dev 2000–2017` with full `H`-day label purge $\to$ `Val 2018–2021` selection $\to$ single frozen `Final-OOS 2022–2026` evaluation in final cycle, transparently labeled *"Post-Phase-2 Architecture-Transfer Holdout"*).
2. **Multi-Decade Rolling Vintage Cohort Matrix (`264+` Monthly Start Dates) + Live Forward Paper Scanner:** Evaluates strategies across every possible investor start month (`3y`, `5y`, `10y`, and `Full-Horizon` cohorts) so single start-date luck can never disguise fragility, paired with `scripts/scan_buy_to_hold_signals.py` for live prospective verification.

To launch the autonomous build and multi-cycle testing phase, copy the self-contained `/goal` command at the end of `research/smart_dca_hold/05_phase_build_instructions.md`.
