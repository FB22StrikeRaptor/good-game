# 02 — Chronological Splits, Multi-Cohort Validation, Label Purging & Long-Horizon Feature Engineering

**Project:** `good-game` Track B (`research/smart_dca_hold/`)  
**Canonical Trading Calendar:** `SPY` NYSE sessions `1995-01-03 → 2026-12-08` (`8,037` total sessions: `6,799` strictly pre-OOS `1995–2021` + `1,238` vaulted `2022–2026`)

---

## 1. Chronological Splits & Honest Post-Phase-2 `2022–2026` Anti-Snooping Protocol

### 1.1 Transparent Disclosure of `2022–2026` Status
In Phase 2 (`reports/final_phase2_evaluation.md`), the `2022-01-03 → 2026-12-08` window (`4.93` years, `60` calendar months) was unlocked **once** to evaluate short-term active swing/momentum rotation (`T1`–`T5`), yielding an honest `REJECT` verdict. Although Track B solves a fundamentally different problem (**long-horizon buy-to-hold accumulation at `1–3` tickets/month vs. Monthly DCA** rather than 23-day swing trading), rigorous quantitative science requires **explicit anti-snooping safeguards**:

1. **Software-Enforced Vault (`allow_final_oos=False`) Through Cycles 0–4:** During this research phase (`verify_dca_data_and_priors.py`) and Cycles 0–4 of the build phase, all strategy development, feature engineering, Broken-Moat thresholds, parameter-plateau checks, and ML hyperparameter/retraining selections **MUST raise `PermissionError` if any date `>= 2022-01-03` is passed**.
2. **Honest Terminology:** When `2022-01-03 → 2026-12-08` is evaluated once on frozen strategies in the final evaluation cycle, all reports label it **"Frozen Post-Phase-2 Architecture-Transfer Holdout (`2022–2026`)"** rather than pretending Phase 2 never occurred.
3. **Dual Structural Safeguards Against Single-Window Bias:** Every strategy is judged jointly on **(a) `204`–`288` Rolling Multi-Decade Investor Cohorts** (testing across 2000 Dot-Com, 2008 GFC, 2011 Euro crisis, 2012–2017 ZIRP, 2018 Fed hike, 2020 COVID, and 2022–2026 5% rate shock) AND **(b) Prospective Live Paper Signals (`scripts/scan_buy_to_hold_signals.py`)**.

### 1.2 Locked Chronological Split Table (`configs/smart_dca_splits.yaml`)

| Split Block | Date Range | NYSE Days | Monthly Deposits | Permitted Role in Track B |
|---|---|---:|---:|---|
| **0. Long-Horizon Warm-Up** | `1995-01-03` → `1999-12-31` | `1,263` (`5.0y`) | `0` *(unscored)* | Initializes `5y` (`1260d`) rolling dividend-yield percentiles, `SMA_500`, `3y/5y` dividend growth, and cadence trackers so Day 1 (`2000-01-03`) is 100% populated. |
| **1. Development (`Dev`)** | `2000-01-03` → `2017-12-29` | `4,528` (`18.0y`) | `216` | Feature diagnostics, prior calibration, Broken-Moat threshold verification, `PurgedEmbargoedMultiYearCV`, and `Dev` rolling cohorts (`3y/5y/10y`). |
| **2. Validation (`Val`)** | `2018-01-02` → `2021-12-31` | `1,008` (`4.0y`) | `48` | Candidate comparison, Occam's Razor model vs. zero-retraining gate, retraining-frequency ablation (`Frozen` vs. `3y` vs. `1y`), and **permanent parameter freeze**. |
| **2b. Pre-OOS Stitched (`Dev+Val`)** | `2000-01-03` → `2021-12-31` | `5,536` (`22.0y`) | `264` | Pre-OOS rolling `3y` (`228` cohorts), `5y` (`204` cohorts), and `10y` (`144` cohorts) evaluation prior to touching `2022–2026`. *(For ML models first scored at `2008-01-02`, `WFO-PreOOS` spans `2008–2021` = `168` deposits.)* |
| **3. Frozen Holdout (`Final-OOS`)** | `2022-01-03` → `2026-12-08` | `1,238` (`4.93y`) | `60` | **VAULTED until final evaluation cycle.** Evaluated **ONCE** per frozen tier (`60`-month `2022–2026` standalone account + `24` rolling `3y` OOS cohorts + `Full 2000–2026` / `2008–2026` stitched cohort matrix). |

---

## 2. Solving "Single Start-Date Luck": The Rolling Monthly Vintage Cohort Matrix

A single DCA backtest starting on `2000-01-03` (dot-com peak) or `2009-03-02` (GFC bottom) is dominated by **start-date luck** because early deposits compound longest while late deposits experience only final-year returns.

### 2.1 Formal Cohort Construction
Let $\{d_1, d_2, \dots, d_M\}$ be the ordered sequence of **first NYSE trading days of each calendar month** (`264` dates in `2000-01..2021-12`; `324` dates in `2000-01..2026-12`). For a cohort horizon of $K \in \{36, 60, 120\}$ months (`3y`, `5y`, `10y`) and starting month index $s \in \{1, \dots, M - K\}$:
- **Cohort Deposit Dates:** $\{d_s, d_{s+1}, \dots, d_{s+K-1}\}$ ($K$ monthly external deposits; signal evaluated on the prior NYSE close $t = \text{prev\_nyse}(d_m)$, executed at open of $d_m$).
- **Cohort Valuation End Date ($T_{s,K}$):** The final NYSE trading session strictly preceding $d_{s+K}$ (or `2026-12-08` for the final cohort ending Dec 2026), ensuring the $K$-th deposit stays invested for a full final month.
- **Track A External Cash Flows:** $\text{CF}_m = -500.00\text{ USD}$ for $m \in \{0, \dots, K-1\}$, and terminal inflow $+V_{\text{end}}(T_{s,K})$ at $T_{s,K}$ (`Total Paid-In` $= 500 K$).
- **Track B External Cash Flows:** $\text{CF}_0 = -10,500.00\text{ USD}$ at $d_s$, $\text{CF}_m = -500.00\text{ USD}$ for $m \in \{1, \dots, K-1\}$, and $+V_{\text{end}}(T_{s,K})$ at $T_{s,K}$ (`Total Paid-In` $= 10,000 + 500 K$).

| Cohort Horizon $K$ | Pre-OOS (`2000–2021`) Cohorts | WFO Pre-OOS (`2008–2021`) Cohorts | Vaulted `2022–2026` Pure-OOS Cohorts | Full `2000–2026` Cohorts | Primary Purpose |
|---|---:|---:|---:|---:|---|
| **`3-Year` (`36m`)** | `228` | `132` | **`24`** *(100% inside `2022–2026`!)* | `288` | Medium-term consistency & high-rate `2022–2026` cohort breadth |
| **`5-Year` (`60m`)** | `204` | `108` | **`1`** (`60m` `2022-01 → 2026-12`) | `264` | Core medium-to-long accumulation benchmark |
| **`10-Year` (`120m`)** | `144` | `48` | *(Cross-boundary in Full)* | `204` | True multi-cycle wealth compounding & dividend snowball |
| **`Full-Window`** | `1` (`22.0y`, `\$132k` A / `\$142k` B) | `1` (`14.0y`, `\$84k` A / `\$94k` B) | `1` (`4.93y`, `\$30k` A / `\$40k` B) | `1` (`26.9y`, `\$162k` A / `\$172k` B) | End-to-end tax, dividend income (`YoC`), and IBKR ledger audit |

### 2.2 Autocorrelation-Safe Inference Across Overlapping Cohorts
Adjacent $K$-month cohorts ($s$ and $s+1$) share $K-1$ months of overlapping market returns, so $N_c$ rolling cohorts have effective independent sample size $N_{\text{ind}} \approx M / K$ (not $N_c$!). All hypothesis tests on cohort excess `XIRR` and excess `TVPI` $\Delta_{s,K} = \text{XIRR}^{\text{strat}}_{s,K} - \text{XIRR}^{\text{bench}}_{s,K}$ MUST use **both**:
1. **Newey-West (1987) / Hansen-Hodrick HAC $t$-statistics** with lag truncation $L = K - 1$ months, AND
2. **Politis & Romano (1994) Stationary Block Bootstrap** (`B = 10,000` GPU-vectorized resamples of monthly/daily return blocks with mean block length $b = 18$ months / `378` trading days), requiring `p <= 0.05` for outperformance claims.

---

## 3. Strict Multi-Year Label Purging (`H = 252d, 756d, 1260d`) for Supervised Models

Any Tier 2 (`GBDT`) or Tier 3 (`PyTorch`) model trained on multi-year forward outcomes ($H \in \{252, 756, 1260\}$ NYSE trading days $= 1\text{y}, 3\text{y}, 5\text{y}$) spans years of future prices and dividends per training row:
- A sample at signal close index $i$ executes at open $i+1$ and resolves its $H$-day forward target at index $i + 1 + H$.
- **Catastrophic Leakage Hazard if Unpurged:** If a 3-year ($H = 756$) model trains on rows up to `2021-12-31` to predict `2022-01-03+`, training rows from `2019-01-02` through `2021-12-31` directly contain realized `2022–2024` prices and dividend cuts inside their targets $y^{(756)}_{i}$!

### 3.1 Exact Mathematical Purge & Embargo Rules (`PurgedEmbargoedMultiYearSplit`)
Let $\{t_0, t_1, \dots, t_{D-1}\}$ be the canonical NYSE trading calendar indices:

1. **Walk-Forward / Holdout Cutoff Rule:** Given any validation or OOS evaluation start index $t_{\text{eval\_start}}$ and maximum model label horizon $H_{\max} = \max_m H_m$:
   $$\text{Permitted Training Indices} = \left\{\, i \in [t_{\text{train\_min}},\, t_{\text{eval\_start}} - 1] \;\Big|\; i + 1 + H_{\max} < t_{\text{eval\_start}} \,\right\}$$
   $$\implies i_{\text{train\_max}} = t_{\text{eval\_start}} - H_{\max} - 2$$
   - **Concrete Pre-`Val` (`2018-01-02`) Cutoff:**
     - $H = 252\text{d}$ (`1y`): last `Dev` training signal date is **`2016-12-29`**.
     - $H = 756\text{d}$ (`3y`): last `Dev` training signal date is **`2014-12-30`** (verified in `verify_dca_data_and_priors.py`).
     - $H = 1260\text{d}$ (`5y`): last `Dev` training signal date is **`2012-12-28`**.
   - **Concrete Pre-`Final-OOS` (`2022-01-03`) Cutoff:**
     - $H = 252\text{d}$ (`1y`): last pre-OOS training date is **`2020-12-30`**.
     - $H = 756\text{d}$ (`3y`): last pre-OOS training date is **`2018-12-28`**.
     - $H = 1260\text{d}$ (`5y`): last pre-OOS training date is **`2016-12-29`**.
2. **Multi-Horizon Simultaneous Training Rule (Tier 3 Joint `1y/3y/5y` Net):**
   - Option A (*Strictest Uniform Purge*): Purge by $H_{\max} = 1260\text{d}$.
   - Option B (*Per-Head Masked Loss + Cold-Start Guard — Recommended so recent `1y` & `3y` data aren't wasted*): For each training row $i < t_{\text{eval\_start}}$, include horizon head $h \in \{252, 756, 1260\}$ in the loss mask $m_{i,h} \in \{0, 1\}$ **if and only if** $i + 1 + h < t_{\text{eval\_start}}$ (forcing $y_{i,h} = \text{NaN}$ and $m_{i,h} = 0$ whenever $i + 1 + h \ge t_{\text{eval\_start}}$), **AND keep $m_{i, 1260} = 0$ on early `2008–2009` folds until $\ge 1,260$ purged `5y`-labeled training sessions exist (`2010+`)**! Unit test `test_multi_year_purged_splits_and_final_oos_vault` verifies zero gradient or scaler leakage across every horizon head!
3. **K-Fold Cross-Validation Inside `Dev` (`n_splits = 4` Contiguous Era Blocks):**
   For test fold $[a_k, b_k]$ inside `[2000-01-03, 2017-12-29]`, delete all training indices $i$ where $[i, i + 1 + h] \cap [a_k, b_k] \neq \emptyset$ (i.e., $a_k - h - 1 \le i \le b_k$), delete post-test embargo $b_k < i \le b_k + 21$ (`1` trading month), and enforce $i + 1 + h \le t_{\text{2017-12-29}}$.

---

## 4. Universe Tiers & `SPY` / `SHV` Integration

All three equity universe tiers share identical `1995-01-03 → 2026-12-08` continuous daily coverage (`8,037` bars):

1. **Scope I — Focused Household & Compounder Kings:**
   - **`Anchor6` (`6` stocks):** `KO, PEP, PG, JNJ, WMT, MCD` (`configs/config.py::SIX_STOCK_ANCHOR`).
   - **`CoreKings_20` (`20` stocks across `8` peer clusters, selected strictly on pre-2000 corporate longevity):** `KO, PEP` (`BEVERAGES`), `PG, CL, KMB` (`HOUSEHOLD_PERSONAL`), `WMT, COST, MCD, HD, LOW` (`DEFENSIVE_RETAIL_QSR`), `JNJ, ABT, BDX` (`HEALTHCARE / MEDTECH`), `ITW, EMR, GPC, GWW` (`MULTI_INDUSTRIAL / SUPPLY`), `SHW` (`MATERIALS`), `ADP` (`ENTERPRISE_SERVICES`), `AFL` (`INSURANCE_FIN_DATA`).
2. **Scope II — `Primary_56` (`56` stocks across `13` peer clusters, `9` GICS sectors):** Exact `research/universe.csv`.
3. **Scope III — `Stress_71` (`56 + 15` Fallen/Ex-Aristocrat Blue-Chips across `10` GICS sectors):** Appends `research/survivorship_stress_universe.csv` (`MMM, T, VFC, GE, INTC, PFE, BMY, CVS, BA, CPB, CAG, WHR, HAS, F, XRX`). **Mandatory Survivorship Rule:** Every strategy is evaluated with **frozen parameters** on both `Primary_56` and `Stress_71`!
4. **Companion ETFs & Cash Vehicles:**
   - **`SPY`:** S&P 500 ETF (`1995-01-03+`, `0` splits, quarterly cash dividends `SPY_div`). Used simultaneously as Tier 0 benchmark, macro trend/drawdown gauge, and default monthly equity router.
   - **`SHV` / `DTB3`:** Short-Term Treasury ETF (`SHV` live bars `2007-01-11+`; prior to `2007-01-11`, synthesized seamlessly at constant `\$110.00` share price accruing daily `max(0, DTB3_{t-1} - 0.09%) / 252` with identical `\$0.36` IBKR ticket + `1 bp` spread on sweep buys/sells).
   - **`NOBL`:** S&P 500 Dividend Aristocrats ETF (`2013-10-10+`, diagnostic Tier 0 benchmark on `2014–2021` & `2022–2026`).

---

## 5. Leak-Free Long-Horizon Daily Feature Dictionary (`panel_dca_features_v1.parquet`)

Unlike Phase 2's fast 2-to-20-day swing indicators (`rsi_2`, `ibs_1d`, `ret_5d`), Track B engineers **28 slow, structural daily-bar features** (`100%` dense from `2000-01-03` onward using `1995–1999` warm-up) across **5 economic families**.

### 5.1 Prerequisite: Cadence-Adaptive & Stub-Cleaned Point-in-Time Dividend Engine
Our `1995–2021` empirical audit (`verification_summary.json`) proved that naive `rolling(252).sum()` creates `255–298` days of false dividend-cut signals on `KO`, `PG`, and `MCD`, while naive per-payment diffs misclassify `MCD` (`2008`), `FAST` (`2013`), and `CTAS` (`2021`) Annual-to-Quarterly cadence upgrades, `MDT`/`XOM` penny rights redemptions, and `COST` special dividends.

Every ticker's daily dividend state is therefore processed causally ($s \le t$) via **`compute_clean_dividend_state_pit`**:
1. **Spinoff & Micro-Stub Filtering:** Start from split-adjusted `regular_div` (`Dividends` where `Dividends_t / Close_{t-1} <= 0.05`). Discard micro-stub / rights-redemption pennies (`d_t < 0.12 × median_last_4_events`), consolidate split-record sub-payments arriving within `<= 5` trading days, and cap one-off supplemental `<5%` special bumps in trailing-yield calculations at `d_capped_k = min(d_k, 1.45 × median(d_{k-1}, d_{k-2}, d_{k-3}))` when `d_k` reverts on the next payment.
2. **Jitter-Free Annualized Dividend (`div_ann_clean_t`):**
   - Infer current payment frequency multiplier $m_{i,t} \in \{1, 2, 4\}$ from inter-event trading-day gap $\Delta\tau_k$: $\Delta\tau_k \le 85 \implies 4$ (quarterly), $85 < \Delta\tau_k \le 165 \implies 2$ (semi-annual), $\Delta\tau_k > 165 \implies 1$ (annual)—requiring **two consecutive short-gap payments** or a `370`-calendar-day trailing sum check before stepping $m_{i,t}$ down (`4 -> 2`) so year-end tax-accelerated December payouts (`COST 2012/2014`) never halve annualized run-rate!
   - Define **Clean Trailing Annual Dividend** as the hybrid smooth anchor:
     $$D^{\text{ann}}_{i,t} = \text{median}_{u \in [t-20, t]}\!\left(\sum_{s:\, 0 \le \text{cal\_days}(u - s) \le 370} d^{\text{capped}}_{i,s}\right)$$
     *(Using a `370`-calendar-day window with a `21`-trading-day trailing median completely eliminates `±10`-day quarterly ex-date boundary jitter while remaining 100% causal $\le t$!)*
   - Define **Clean Trailing Dividend Yield:** $y_{i,t} = D^{\text{ann}}_{i,t} / \max(C_{i,t}, 10^{-4})$.

### 5.2 Complete 28-Feature Core Structural Dictionary (`2000-01-03+`, Zero `NaN`)

| Family | Feature Name | Mathematical Definition (Strictly Causal $\le t$) | Economic Role |
|---|---|---|---|
| **F1. Self-History & Rate-Adjusted Yield Valuation (6)** | `div_yield_clean` | $y_{i,t} = D^{\text{ann}}_{i,t} / C_{i,t}$ | Raw clean regular cash dividend yield |
| | `yield_pct_3y` | Empirical percentile rank of $y_{i,t}$ over trailing `756` trading days | Medium-cycle firm-specific yield cheapness (Weiss 1988) |
| | `yield_pct_5y` | Empirical percentile rank of $y_{i,t}$ over trailing `1260` trading days (`min_periods=504`) | Full 5-year valuation anchor (`>= 0.75` = historically cheap) |
| | `yield_z_5y_mad` | $\text{clip}\!\left(\frac{y_{i,t} - \text{med}_{1260}(y_i)}{1.4826 \cdot \text{MAD}_{1260}(y_i) + 10^{-4}}, -4, +4\right)$ | Continuous outlier magnitude of yield discount |
| | `rate_spread_10y` | $y_{i,t} - \text{DGS10}_{t-1}/100$ | **Solves `2022–2026` bond competition:** equity yield minus 10Y Treasury |
| | `rate_spread_pct_5y` | Trailing `1260d` empirical percentile of `rate_spread_10y` (plus `chowder_rate_spread` $= y_{i,t} + \text{clip}(g^{(5\text{y})}_{i,t}, 0, 0.15) - \text{DGS10}_{t-1}/100$) | Fairly values both high-yield staples (`KO`) and low-yield fast dividend growers (`COST`, `SHW`, `CTAS`) across rate regimes |
| **F2. Dividend Growth & Moat Health (6)** | `div_cagr_1y` | $(D^{\text{ann}}_{i,t} / D^{\text{ann}}_{i,t-252}) - 1$ (clamped $[-1, +1]$; `0` if non-payer) | Recent dividend raise momentum |
| | `div_cagr_3y` | $(D^{\text{ann}}_{i,t} / D^{\text{ann}}_{i,t-756})^{1/3} - 1$ | Core 3-year dividend compounding rate |
| | `div_cagr_5y` | $(D^{\text{ann}}_{i,t} / D^{\text{ann}}_{i,t-1260})^{1/5} - 1$ | Structural 5-year moat cash-flow growth |
| | `years_no_cut_capped` | $\min(10.0,\; \text{trading\_days\_since\_confirmed\_cut}_{i,t} / 252.0)$ | Dividend reliability streak (`10.0` = untouched 10+ yr payer) |
| | `quarters_since_hike` | $\text{trading\_days\_since\_ann\_div\_high}_{i,t} / 63.0$ (capped at `20.0`) | **Stealth dividend-freeze detector** (`> 6` = pause; `> 10` = structural freeze warning) |
| | `is_broken_dividend_flag` | Binary `{0, 1}`: `1` iff confirmed cadence-adjusted cut ($\ge 15\%$) or omission active in trailing `504` days | Hard entry veto against post-cut negative drift (Michaely et al. 1995) |
| **F3. Long-Cycle Drawdown, Trend & Stabilization (7)** | `dd_252d` | $(\tilde{C}_{i,t} / \max_{s \in [t-251, t]} \tilde{C}_{i,s}) - 1$ | 1-year total-return pullback depth |
| | `dd_756d` | $(\tilde{C}_{i,t} / \max_{s \in [t-755, t]} \tilde{C}_{i,s}) - 1$ | 3-year structural drawdown depth |
| | `dist_sma200` | $(\tilde{C}_{i,t} / \text{SMA}_{200}(\tilde{C}_i)_t) - 1$ | Primary 10-month trend distance |
| | `dist_sma500` | $(\tilde{C}_{i,t} / \text{SMA}_{500}(\tilde{C}_i)_t) - 1$ | 2-year secular trend anchor |
| | `rsi_63` | 63-day Wilder RSI on $\tilde{C}_{i,t}$ (scaled `[0, 1]`) | Quarterly oversold/momentum state (replaces noisy `rsi_2`) |
| | `vol_ratio_20_63` | $\hat{\sigma}^{\text{GK}}_{20}(i,t) / \max(\hat{\sigma}^{\text{CC}}_{63}(i,t), 10^{-4})$ | Volatility cooling (`<= 1.05`) vs. panic liquidation (`> 1.30`) |
| | `stabilization_score` | $\frac{1}{3}\Big(\mathbb{I}[\tilde{C}_{i,t} > \text{SMA}_{20,t}] + \mathbb{I}[r^{(20)}_{i,t} > 0] + \mathbb{I}[\text{vol\_ratio\_20\_63} \le 1.05]\Big)$ | **Anti-Falling-Knife Trigger:** confirms selling exhaustion before monthly buy |
| **F4. Peer-Cluster & vs-`SPY` Relative Value (4)** | `rel_ret_spy_252d` | $\ln(\tilde{C}_{i,t}/\tilde{C}_{i,t-252}) - \ln(\tilde{C}_{\text{SPY},t}/\tilde{C}_{\text{SPY},t-252})$ | 1-year lag/lead vs. S&P 500 |
| | `rel_ret_cluster_252d` | $r^{(252)}_{i,t} - \text{median}_{j \in c(i)}\!\left(r^{(252)}_{j,t}\right)$ | 1-year discount vs. direct industry peers (`KO` vs `PEP`, `HD` vs `LOW`) |
| | `rel_ret_cluster_756d` | $r^{(756)}_{i,t} - \text{median}_{j \in c(i)}\!\left(r^{(756)}_{j,t}\right)$ | **3-year secular divergence detector** (`< -0.35` flags broken laggards like `TGT` vs `WMT` or `VFC` vs `HD`) |
| | `cluster_yield_spread` | $y_{i,t} - \text{median}_{j \in c(i)}(y_{j,t})$ | Intra-cluster yield pickup (`KO` vs `PEP`, `XOM` vs `CVX`) |
| **F5. Macro & Market Washout Regimes (5)** | `spy_dd_252d` | $(\tilde{C}_{\text{SPY},t} / \max_{s \in [t-251, t]} \tilde{C}_{\text{SPY},s}) - 1$ | Broad market drawdown depth (`-15%` / `-25%` war-chest trigger) |
| | `spy_dist_sma200` | $(\tilde{C}_{\text{SPY},t} / \text{SMA}_{200}(\tilde{C}_{\text{SPY}})_t) - 1$ | Bull (`> 0`) vs. Bear (`<= 0`) macro indicator |
| | `vix_lag1` | Lagged FRED `VIXCLS` (`shift(1)` NYSE day) | Systemic fear gauge (`>= 28` crisis deployment) |
| | `baa10y_z_252_lag1` | 252d rolling z-score of lagged `BAA10Y` corporate credit spread | Credit-stress confirmation |
| | `ew_breadth_200` | Fraction of active universe trading above `SMA_200` on day `t` | Market-wide washout (`< 0.25`) vs. euphoria (`> 0.80`) |

---

## 6. Optional Point-in-Time SEC EDGAR `companyfacts` XBRL Overlay (`2011+` Ablation)

Per Section 4 of `verification_summary.json`, SEC XBRL `companyfacts` (`filingDate + 1 NYSE trading day`) reaches `93%–100%` universe density starting in **`2011`** (`0%` pre-2009). To prevent `NaN` imputation bias across `2000–2010`, XBRL fundamentals are stored in a separate table **`data/features/panel_edgar_xbrl_pit_v1.parquet`** (`2011-01-03+`) and tested as an explicit **Fundamental Coverage Ablation**:

1. **Exact Concept Tag Hierarchy (Solving Missing Issuers Found in Pre-OOS Audit):**
   - `EPS_diluted`: `["EarningsPerShareDiluted", "IncomeLossFromContinuingOperationsPerDilutedShare", "EarningsPerShareBasic"]` (`USD/shares`).
   - `OCF`: `["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"]` (`USD`).
   - `CapEx`: `["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets", "AdditionsToPropertyPlantAndEquipment"]` (`USD`; default `0` for `INSURANCE_FIN_DATA`).
   - `DivPaid`: `["PaymentsOfDividendsCommonStock", "PaymentsOfOrdinaryDividends", "PaymentsOfDividends", "DividendsCommonStockCash"]` (`USD`; fallback to `D_ann_clean * SharesOutstanding` if cashflow tag omitted).
   - `TotalDebt`: `["LongTermDebtAndCapitalLeaseObligations", "LongTermDebtNoncurrent", "LongTermDebt", "DebtAndCapitalLeaseObligations"]` (`USD`).
2. **Sector-Safe Coverage Ratios (Solving the Regulated-Utility `FCF` Trap):**
   - **`ocf_div_coverage`:** $\text{OCF}_{\text{TTM}} / \max(\text{DivPaid}_{\text{TTM}}, 10^6)$ — primary cash-flow safety metric across **all** sectors (`>= 1.5x` healthy; `< 1.0x` distressed), avoiding the false negative where `ED`, `SO`, `DUK`, and `NEE` have negative GAAP `FCF` due to regulated utility rate-base `CapEx`.
   - **`eps_payout_ratio`:** $D^{\text{ann}}_{i,t} / \max(\text{EPS}_{\text{TTM}}, 0.01)$ (set to `1.50` cap when $\text{EPS}_{\text{TTM}} \le 0$).
   - **`debt_to_ocf`:** $\text{TotalDebt}_{\text{PIT}} / \max(\text{OCF}_{\text{TTM}}, 10^6)$, standardized **within GICS sector** (`debt_to_ocf_sector_z`) so utility/telecom balance sheets are compared strictly against utility peers.

---

## 7. Multi-Year Supervised ML Targets (`labels_dca.py`, Strictly No Raw Price Regression)

For Cycle 3 (`Tier 2` GBDT) and Cycle 4 (`Tier 3` PyTorch), every candidate stock-date $(t, i)$ defines two complementary, scale-free forward targets executed from `t+1` Open ($\tilde{O}_{i,t+1}$) to `t+1+H` Open ($\tilde{O}_{i,t+1+H}$) for $H \in \{252, 756, 1260\}$ trading days (`1y`, `3y`, `5y`):

1. **Forward Compounding Excess Log-Return Over `SPY` (`y_rel_spy_H`):**
   $$y^{\text{rel}, (H)}_{i,t} = \ln\!\left(\frac{\tilde{O}_{i,t+1+H}}{\tilde{O}_{i,t+1}}\right) - \ln\!\left(\frac{\tilde{O}_{\text{SPY},t+1+H}}{\tilde{O}_{\text{SPY},t+1}}\right)$$
   *Directly answers the investor's core allocation decision on deposit day `t`: "Will buying stock $i$ at tomorrow's open compound more wealth over the next $1/3/5$ years than putting that `\$500` into `SPY`?"*
2. **Forward Severe Impairment / Broken-Moat Hazard Indicator (`y_hazard_H` $\in \{0, 1\}$):**
   $$y^{\text{haz}, (H)}_{i,t} = \mathbb{I}\!\left[\min_{u \in [t+1, t+1+H]} \left(\frac{\tilde{C}_{i,u}}{\tilde{O}_{i,t+1}} - 1\right) \le -0.35 \;\;\lor\;\; \text{ConfirmedDivCutOrOmission}(i,\, t+1 \to t+1+H)\right]$$
   *Trains a calibrated downside-hazard head $\hat{p}^{\text{haz}}_{i,t}$ to veto value traps (`XRX`, `VFC`, `INTC`, `GE`, `T`, `MMM`) before a single dollar is invested.*
