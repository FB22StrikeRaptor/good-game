# 03 — Progressive Strategy Testing Ladder, Broken-Moat Exit Rules & RTX 5090 GPU Architecture

**Project:** `good-game` Track B (`research/smart_dca_hold/`)  
**Design Principle:** **Simplicity First (Occam's Razor).** Every strategy is evaluated on identical external cash-flow schedules (**Track A:** `\$500/mo`; **Track B:** `\$10,000 + \$500/mo`), identical `t` Close signal $\to$ `t+1` Open fill execution, identical `IBKR Pro Tiered` fractional-share fees, and identical universes (`Anchor6`, `CoreKings_20`, `Primary_56`, and `Stress_71`). A more complex tier **never** advances unless it beats simpler zero-maintenance tiers after fees, taxes, and retraining overhead.

---

## 1. Universal Execution & Anti-Fee-Bleed Mechanics (Shared Across All Tiers)

Before defining individual strategies, three execution invariants apply uniformly so differences reflect **signal quality**, never execution quirks:

1. **Monthly Deposit Signal & Fill Timing:**
   - Let $d_m$ be the **first NYSE trading day of calendar month $m$**.
   - All monthly buy signals are computed strictly from completed EOD bars on the **preceding NYSE session** $t_{\text{sig}}(m) = \text{prev\_nyse}(d_m)$ (e.g., last trading day of month $m-1$, after 4:00 PM ET) and filled at the **unadjusted `RawOpen` (`adj_open` in continuous check) of $d_m$**. *(For Day-1 initial `\$10,000` capital at `2000-01-03`, `t_sig` is `1999-12-31` Close $\to$ `2000-01-03` Open fill.)*
2. **Pooled Monthly Dividend Reinvestment (`\$0.00` Extra DRIP Ticket Drag):**
   - On Interactive Brokers, automatic per-ex-date DRIP charges standard commissions (`\$0.36` on a `\$5.00` quarterly dividend $= 7.2\%$ instant fee loss!).
   - Instead, overnight cash dividends (`shares_held_overnight × raw_div`, net of `15%` withholding under the EU `W-8BEN` lens) accumulate inside raw cash and are **automatically pooled into the next scheduled monthly equity purchase order (`\$500.00 + accumulated_net_dividends`)**, adding **zero extra IBKR tickets per year**.
3. **`1–3` Ticket Concentration Cap on Monthly Purchases:**
   - Every strategy (except the explicit `20`-ticket and `56`-ticket fee-erosion diagnostics in Cycle 1) divides each month's purchase budget into **at most `K_buy` $\in \{1, 2\}$ orders** (`min_ticket >= \$165.00`), keeping IBKR Pro Tiered entry friction strictly inside **`0.097%–0.169%` (`\$0.49–\$0.85` per `\$500` deposit)**.

---

## 2. Cycle 1 — Passive Monthly DCA & Lump-Sum Benchmarks (`Tier 0`)

Cycle 1 establishes the zero-effort passive benchmarks that active intelligence must beat:

| Benchmark ID | Universe | Monthly Execution Rule (`Track A: \$500/mo`) | `Track B` Initial `\$10,000` Handling | Tickets / Mo |
|---|---|---|---|---:|
| **`B0_SPY_DCA`** | `SPY` | Buy `100%` `SPY` (`\$500 + pooled_divs`) every month (`Mode 1: Never Sell`). | Test **both** `B0_SPY_LS` (`\$10,500` Day-1 buy) and `B0_SPY_12mDCA` (`\$833.33/mo` over Months `1..12` from rate-aware `SHV`/cash + `\$500/mo`). | `1` |
| **`B0_Anchor6_DCA`** | `Anchor6` (`6`) | **Smart Zero-Sell Equalizer:** Buy the `2` stocks in `Anchor6` (`KO, PEP, PG, JNJ, WMT, MCD`) with the **lowest current portfolio dollar weight** (`50% / 50%`, deterministic ticker tie-break). Naturally maintains `~16.7%` equal weights with `0` sell orders! *(Also run `B0_Anchor6_6Slice` diagnostic at `6 × \$83.33`.)* | Day-1 `\$10,000` split evenly across `6` stocks (`6 × \$1,666.67`, `0.22%` one-time fee) vs. `12m` DCA. | `2` |
| **`B0_CoreKings20_DCA`** | `CoreKings_20` (`20`) | Buy the `2` most underweight stocks in `CoreKings_20` each month (`2 × \$250`). *(Diagnostic comparison: `20 × \$25` slice.)* | Day-1 `\$10,000` equal-weight (`20 × \$500` = `\$7.20` one-time fee) vs. `12m` DCA. | `2` |
| **`B0_EW56_DCA`** | `Primary_56` (`56`) | **Ticket-Efficient `EW_56` Accumulator:** Buy the `2` most underweight stocks in `Primary_56` each month (`2 × \$250`, cycling across all `56` names cleanly over `28` months with `0.17%` friction vs. `B0_EW56_56Slice` diagnostic burning `1.03%–3.92%`!). | Day-1 `20` random/stratified or `28 × \$357` (`2` clusters/ticket) vs. `56 × \$178.57` (`\$20.16` Day-1 fee). | `2` |
| **`B0_EW71_DCA`** | `Stress_71` (`71`) | Buy the `2` most underweight stocks across all `71` stocks (`56` primary + `15` fallen icons) with **zero quality/moat filter**—quantifies raw survivorship drag under Pure Buy-and-Hold. | Same as `B0_EW56_DCA` over `71` names. | `2` |
| **`B0_Blend50_SPY_Kings`** | `SPY` + `CoreKings_20` | `\$250` into `SPY` + `\$250` into the single most underweight `CoreKings_20` stock every month. **Tough hybrid benchmark!** | `\$5,000` `SPY` + `\$5,000` `CoreKings_20` Day 1. | `2` |
| **`B0_NOBL_DCA`** *(2014+)* | `NOBL` ETF | Buy `100%` `NOBL` monthly (`2014-01+` diagnostic reference). | `\$10,000` Day-1 `NOBL`. | `1` |

---

## 3. Cycle 2 — Zero-Retraining Rule-Based Smart Accumulation (`Tier 1` — Zero Model Overhead)

All `Tier 1` strategies have **zero trained ML weights**, **zero retraining schedules**, and transparent economic formulas fixed strictly from pre-OOS (`2000–2017`) structural theory and priors (`verification_summary.json`), verified across a `±20%` **Parameter-Plateau Grid** (`role="plateau_diagnostic"`).

### 3.1 `Strategy 1A — Smart_DCA_Router_SPY_Core` (Always-Invested Fat-Pitch Router, `0%` Cash Drag)
* **Core Idea:** Invest **100% of every monthly deposit immediately (`0.0%` idle cash drag, `1–2` IBKR tickets/month)**. Treat `SPY` as the default wealth compounder, diverting monthly capital into `1–2` individual blue-chips **only** when they simultaneously pass **(1) Dividend & Moat Health**, **(2) Rate-Adjusted Historical Valuation Discount**, **(3) Daily Stabilization Confirmation**, and **(4) Portfolio Concentration Guard**.
* **Step 1 — Hard Eligibility Gates (Evaluated on $t_{\text{sig}}(m)$ Close):**
  A stock $i$ in the active universe (`CoreKings_20`, `Primary_56`, or `Stress_71`) is **Eligible** ($\mathcal{E}_{i,t} = 1$) iff **all four** conditions hold:
  1. **Moat & Dividend Integrity:** `is_broken_dividend_flag == 0` AND `quarters_since_hike <= 8.0` AND (`div_cagr_3y >= 0.02` OR `years_no_cut_capped >= 8.0`) AND `rel_ret_cluster_756d > -0.35`.
  2. **Rate-Adjusted Valuation / Pullback Value Zone:**
     $$\Big(\text{yield\_pct\_5y}_{i,t} \ge 0.70 \;\land\; \big[\text{rate\_spread\_pct\_5y}_{i,t} \ge 0.60 \;\lor\; \text{chowder\_rate\_spread}_{i,t} \ge 0.035\big]\Big) \;\;\lor\;\; \Big(\text{dd\_252d}_{i,t} \le -0.18 \;\land\; \text{yield\_pct\_5y}_{i,t} \ge 0.55 \;\land\; \text{div\_cagr\_5y}_{i,t} \ge 0.05\Big)$$
     *(The second clause allows compounding dividend-growth icons like `COST`, `SHW`, `HD`, `ADP`, `ABT` to qualify during rare `-18%+` drawdowns even when their base yield is modest!)*
  3. **Daily Stabilization Hook (Anti-Falling-Knife):** `stabilization_score >= 2/3` (at least two of: $\tilde{C}_{i,t} > \text{SMA}_{20,t}$, $r^{(20)}_{i,t} > 0$, $\text{vol\_ratio\_20\_63}_{i,t} \le 1.05$).
  4. **Position Concentration Cap (Zero-Sell Risk Control — Smooth Small-Account Floor):** Current stock position value $V_{i,t} < \max\!\big(\$1,500,\; 0.15 \cdot \text{NAV}_t\big)$ on `CoreKings_20`/`Primary_56`/`Stress_71` ($\max(\$2,500,\, 0.25 \cdot \text{NAV}_t)$ on `Anchor6`), and GICS sector value $< \max(\$3,000,\, 0.35 \cdot \text{NAV}_t)$. *(The `\$1,500` dollar floor prevents Track A `\$500/mo` accounts from deadlocking after a single `\$500` purchase in Year 1 while enforcing strict `15%` diversification as the account scales!)*
* **Step 2 — Conviction Score & Monthly Routing (`1–2` Tickets):**
  For all passing candidates $i \in \mathcal{E}_t$, compute the transparent conviction score:
  $$S^{(1A)}_{i,t} = 0.35 \cdot \text{yield\_pct\_5y}_{i,t} + 0.25 \cdot \text{rate\_spread\_pct\_5y}_{i,t} + 0.20 \cdot \text{clip}(-\text{dd\_252d}_{i,t} / 0.30,\, 0,\, 1) + 0.20 \cdot \text{clip}(\text{div\_cagr\_5y}_{i,t} / 0.12,\, 0,\, 1)$$
  - **`>= 2` Passing Candidates:** Allocate `50% / 50%` of monthly budget (`\$250 + \$250`) to the top `2` ranked stocks (`2` tickets).
  - **`1` Passing Candidate:** If $S^{(1A)}_{i_1, t} \ge 0.78$ (extreme fat pitch), allocate `100%` (`\$500`, `1` ticket) to $i_1$; else allocate `50%` to $i_1$ + `50%` to `SPY` (`2` tickets).
  - **`0` Passing Candidates:** Allocate **`100%` (`\$500`, `1` ticket) to `SPY`** (`0%` cash drag!).
* **Track B `\$10,000` Signal-Paced Tranche Rule (`Track B` of `1A`):**
  - **Day 1:** Invest `50%` (`\$5,000`) immediately via `1A` routing (spread across `SPY` + up to `3` passing pitches, `min \$1,000/order`) so half the windfall compounds immediately, parking the remaining `\$5,000` in rate-aware `SHV`/cash.
  - **Months `1..6`:** Add `\$833.33/mo` base tranche to the `\$500/mo` deposit (`\$1,333.33/mo`), **accelerating to `\$2,500` whenever `>= 2` fat pitches qualify or `spy_dd_252d <= -0.10`** so `100%` of the `\$10,000` is fully invested within `<= 6` months!

---

### 3.2 `Strategy 1B — Peer_Pair_Yield_Accumulator` (Iconic Duopoly & Cluster Value Router)
* **Core Idea:** Long-term blue-chip investors love owning durable industry oligopolies (`KO` vs. `PEP`, `PG` vs. `CL`/`KMB`, `HD` vs. `LOW`, `WMT` vs. `COST`, `JNJ` vs. `ABT`/`BDX`, `ITW` vs. `EMR`/`GPC`/`GWW`, `SHW` vs. `PPG`/`ECL`, `XOM` vs. `CVX`, `CB` vs. `AFL`/`SPGI`), buying whichever healthy twin is temporarily out of favor relative to its direct substitute (`Gatev et al. 2006`; `Brennan et al. 2005`).
* **Mathematical Rule:**
  1. Compute each stock's **5-Year Standardized Intra-Cluster Yield Spread**:
     $$z^{\text{pair}}_{i,t} = \frac{\text{cluster\_yield\_spread}_{i,t} - \text{med}_{1260}(\text{cluster\_yield\_spread}_i)}{1.4826 \cdot \text{MAD}_{1260}(\text{cluster\_yield\_spread}_i) + 10^{-4}}$$
     *(Standardizing each stock's peer yield spread against **its own 5-year history** solves structural baseline yield differences—e.g., `WMT` structurally yields `~1.0%` more than `COST`, so `WMT` only scores high when its yield premium over `COST` widens unusually beyond its normal 5-year gap!)*
  2. **Eligibility:** Same Moat & Dividend Integrity + Stabilization (`>= 2/3`) + Concentration Cap (`stock < 15%`, `cluster < 25%`) as `1A`, PLUS $z^{\text{pair}}_{i,t} \ge +1.00$ AND `rate_spread_pct_5y >= 0.50`.
  3. **Routing:** Buy top `1–2` highest-$z^{\text{pair}}_{i,t}$ peers from **distinct clusters**; if none qualify, route `100%` of the monthly deposit into `SPY`.

---

### 3.3 `Strategy 1C — Regime_Tilted_WarChest_DCA` (Bounded Dry Powder + Daily Panic Deployment)
* **Core Idea:** Tests directly whether holding a **strictly capped `20%` `SHV` T-bill war-chest** built during calm/expensive months and deployed in **`2x–4x` tranches on daily-bar market washouts** can improve `XIRR`, `TVPI`, or worst-decile drawdown over `100%`-invested `Strategy 1A`.
* **Exact Closed-System Budget Rules (Zero Hayley `IRR` Bias):**
  1. **Monthly Deposit Split (First NYSE Open $d_m$):**
     - If Market is in **Washout / Value Regime** (`spy_dd_252d <= -0.10` OR `vix_lag1 >= 24` OR `ew_breadth_200 <= 0.40` OR `>= 2` high-conviction `1A` pitches with $S^{(1A)} \ge 0.78$): invest **`100%` (`\$500`)** immediately into equities via `1A` (`0%` diverted to war-chest).
     - Else if **Current War-Chest Fraction** $w_{\text{wc}, t} = (\text{Cash} + V_{\text{SHV}}) / \max(\text{NAV}_t, \$2,500) < 0.20$: invest **`80%` (`\$400`, `1` ticket)** immediately via `1A` and retain **`20%` (`\$100`)** in the war-chest.
     - Else (**War-Chest Cap Reached: $w_{\text{wc}, t} \ge 0.20$**): invest **`100%` (`\$500`)** into equities via `1A`! *(Prevents cash drag from ever exceeding `20%` during decade-long bull markets!)*
  2. **Rate-Aware `SHV` Cash Sweep Gate:** Park accumulated war-chest cash into `SHV` **only** when `raw_cash >= \$550` (`\$500` sweep + `\$50` fee buffer) **AND** `DTB3_lag1 >= 1.00%` (avoiding negative-carry `SHV` ticket fees during `ZIRP`).
  3. **Daily-Monitored War-Chest Deployment Triggers (Checked Every Day `t` Close $\to$ `t+1` Open, Minimum `21`-Trading-Day Cooldown, Minimum Tranche `\$500`):**
     - **Level 1 Panic (`spy_dd_252d <= -0.15` OR `vix_lag1 >= 28` OR `ew_breadth_200 <= 0.25`):** Deploy **`50%`** of accumulated war-chest (`min \$500`) into top `1–2` `1A` blue-chips (or `SPY` if `stabilization_score` waits).
     - **Level 2 Systemic Capitulation (`spy_dd_252d <= -0.25` OR `vix_lag1 >= 38`):** Deploy **`100%`** of remaining war-chest (`1–2` tickets).

---

### 3.4 `Strategy 1D — Mode 1 (Pure Never-Sell) vs. Mode 2 (Two-Key Broken_Moat_Guard)` + `2011+` XBRL Ablation

Tested head-to-head on top of `Strategy 1A` (and `B0_EW71_DCA`!) across both `Primary_56` and **`Stress_71` (`56 + 15` fallen blue-chips)**:

#### Mode 1 — Pure `"Buy & Never Sell"` (`0` Sell Orders Ever)
- Holds every purchased share indefinitely. Relies exclusively on entry filters (`is_broken_dividend_flag == 0`, `quarters_since_hike <= 8`, `stabilization_score >= 2/3`) and the `15%` new-purchase concentration cap to avoid piling new money into deteriorating companies.

#### Mode 2 — `"Hold Forever + Rare Two-Key Broken-Moat Exit"` (`Broken_Moat_Guard`)
Evaluated strictly at EOD `t` on currently held individual stocks (`SPY` is exempt and never sold). A held stock $i$ triggers a **100% Broken-Moat Exit + Immediate Reinvestment (`t+1` Open)** if and only if **Path A OR Path B** fires:

1. **Path A — Confirmed Dividend Cut / Suspension + Market Distress Confirmation:**
   $$\Big(\text{NonSpinoffCadenceAdjustedDivCut}_{i,t} \ge 15\% \;\;\lor\;\; \text{DaysSinceLastDiv}_{i,t} > \max(170,\, 2.2 \cdot \Delta\tau_{\text{med}, i, t})\Big)$$
   $$\land\;\; \Big(\tilde{C}_{i,t} < \text{SMA}_{200}(\tilde{C}_i)_t \;\;\land\;\; \text{dd\_756d}_{i,t} \le -0.20\Big)$$
   *Why both keys are mandatory:* Verified on `1995–2021` (`verification_summary.json`): requiring `AdjClose < SMA_200` and `dd_756d <= -20%` eliminates **100% of corporate-action/special-dividend/cadence false alarms** (`COST` at `-0.3%` DD, `MCD` cadence shift, `ABT` spinoff) while catching real dividend collapses (`GE`, `PFE`, `BA`, `F`, `XRX`, `CPB`, `CAG`, `HAS`, and post-2021 `T`, `VFC`, `INTC`, `MMM`) cleanly!
2. **Path B — Prolonged Multi-Year Dividend Freeze + Idiosyncratic Secular Collapse During a Bull Market:**
   $$\big(\text{quarters\_since\_hike}_{i,t} \ge 10.0\big) \;\land\; \big(\tilde{C}_{i,t} < \text{SMA}_{200,t} \;\land\; \tilde{C}_{i,t} < \text{SMA}_{500,t}\big) \;\land\; \big(\text{dd\_756d}_{i,t} \le -0.30\big)$$
   $$\land\;\; \big(\text{rel\_ret\_cluster\_756d}_{i,t} \le -0.30 \;\land\; \text{rel\_ret\_spy\_756d}_{i,t} \le -0.30\big) \;\land\; \big(\text{spy\_dist\_sma200}_t > 0\big)$$
   *Why `spy_dist_sma200 > 0` and `-30%` cluster-relative decay are critical:* Prevents **ever** panic-selling healthy cyclical compounders (`HD` in GFC `2008`, `HSY` in `2009`, `XOM` in COVID `2020`) when the entire market or sector is depressed (`SPY <= SMA_200`), exiting **only** companies rotting away *idiosyncratically* for 2.5+ years while their industry peers and the S&P 500 are thriving (`XRX`, `CVS`, `GE`, `IBM` pre-turnaround, `INTC`)!
3. **Zero-Cash-Drag Capital Recycling & Cooldown:**
   - At `t+1` Open, liquidate `100%` of stock $i$ (`1` sell order) and **simultaneously invest `100%` of net sale proceeds** (after reserving estimated year-end realization tax ONLY in the US Retail Taxable simulation if net gain $> 0$) into `Strategy 1A`'s highest-ranked eligible stock or `SPY` (`1` buy order).
   - Blacklist stock $i$ from repurchase for `504` trading days (`2` years) AND until a fresh dividend hike prints (`div_cagr_1y > 0.01`).
4. **`Strategy 1D_XBRL` (`2011+` SEC EDGAR `companyfacts` Ablation):**
   - Tests on `2011–2021` whether adding `ocf_div_coverage >= 1.35` to `1A`'s entry filter and `(ocf_div_coverage < 1.00 AND debt_to_ocf_sector_z > +1.5)` as an early-warning Broken-Moat trigger improves net `XIRR` or drawdown over pure price/dividend rules.

---

## 4. Cycle 3 — Ultra-Low-Overhead Statistical Scorecard & Long-Horizon GPU GBDT (`Tier 2`)

Cycle 3 tests whether statistical weighting or non-linear tree interactions across our 28 structural features beat hand-crafted `Tier 1` thresholds—**and explicitly tests whether model retraining is even needed!**

### 4.1 `Strategy 2A — FiveFactor_QualityValue_Scorecard` (Linear Ridge / Rank Composite)
- **Model:** Ultra-transparent 5-pillar z-score composite (`Valuation_RateAdj`, `DivGrowth_Streak`, `Drawdown_Stabilization`, `Peer_Discount`, `Macro_Safety`) whose `5` scalar pillar weights $\mathbf{w} \in \Delta^4$ (non-negative simplex) are estimated **once** on Purged `Dev (2000–2014)` via strongly regularized Ridge / Logistic-Rank regression predicting $y^{\text{rel}, (756)}_{i,t} - 0.50 \cdot y^{\text{haz}, (756)}_{i,t}$.
- **Routing:** Identical `0%`-cash-drag monthly router as `1A`: buys top `1–2` stocks exceeding fixed `Dev` validation score hurdle $\tau_{2A}$ (subject to `is_broken_dividend_flag == 0` and `15%` concentration cap), else buys `SPY`.

### 4.2 `Strategy 2B — LongHorizon_GPU_GBDT` (`XGBoost CUDA` + `CatBoost GPU` + `LightGBM`)
- **Dual-Model Architecture (`H = 756` Trading Days = `3.0` Years):**
  1. **3-Year Relative Compounding Regressor ($\hat{\mu}^{(756)}_{i,t}$):** Equal-blend ensemble of `XGBoost` (`tree_method="hist", device="cuda"`), `CatBoost` (`task_type="GPU"` with clean CPU fallback), and `LightGBM` (`objective="huber"`), regularized heavily against small-$N$ memorization (`max_depth=4`, `min_child_samples=300`, `colsample_bytree=0.60`, `reg_lambda=25.0`, `n_estimators=250`, `learning_rate=0.03`).
  2. **3-Year Severe Impairment / Cut Hazard Classifier ($\hat{p}^{\text{haz}, (756)}_{i,t}$):** Regularized GBDT binary log-loss classifier predicting $y^{\text{haz}, (756)}_{i,t} \in \{0, 1\}$, isotonic-calibrated strictly inside Purged `Dev` CV folds.
- **Risk-Penalized Compounding Score & `SPY` Hurdle:**
  $$U^{(2B)}_{i,t} = \hat{\mu}^{(756)}_{i,t} - \lambda_{\text{haz}} \cdot \hat{p}^{\text{haz}, (756)}_{i,t}, \qquad \text{with hard veto if } \hat{p}^{\text{haz}, (756)}_{i,t} > 0.12 \text{ or } \text{is\_broken\_dividend\_flag}_{i,t} = 1$$
  Routes monthly `\$500` to top `1–2` stocks with $U^{(2B)}_{i,t} > \delta_{\text{hurdle}}$ (`+0.04` expected 3y log outperformance over `SPY`, calibrated on Purged `Dev` CV); otherwise routes `100%` into `SPY`!

### 4.3 Mandatory Retraining Overhead Ablation & Apples-to-Apples Window Rule (`Cycle 3 Core Experiment`)
To test the user's core question—*"Why add retraining overhead if a frozen rule/model works just as well?"*—`Strategy 2B` MUST follow two strict comparison rules:
1. **Strict Identical-Window Comparison vs. `Tier 0` & `Tier 1`:** Because WFO supervised models begin scoring on `2008-01-02` (`14` pre-OOS years, post-`2000–2002` dot-com bear), **every comparison between `Tier 2/3` ML and `Tier 0/1` rules (including the `+40 bps/yr` Occam's Razor Gate) MUST be computed on the exact same `WFO-PreOOS (2008–2021)` and `Val (2018–2021)` cohorts** (`Tier 0` and `Tier 1` are *additionally* reported across the full `2000–2026` 27-year window).
2. **Three Exact Refit Schedules** (all strictly purging `756 + 1` trading days prior to every training cutoff):
   - **`2B_FrozenOnce` (Zero Retraining Overhead):** For `Val (2018–2021)` and `Final-OOS (2022–2026)`, fit **once** on the full Purged `Dev` window (`2000-01-03 → 2014-12-30`, `15` full years covering both `2000–2002` and `2008–2009` bears!) and **never retrain again**. *(On `2008–2017` WFO diagnostic folds, compare freezing after `2010` vs. refitting.)*
   - **`2B_Refit3Yr` (Low-Maintenance Triennial Refit):** Refit once every `3` years (`Jan 2008, 2011, 2014, 2017, 2020`).
   - **`2B_Refit1Yr` (Annual Refit):** Refit every January (`2008..2021`), always purging the trailing `757` days before `Jan 1`.
*Decision Rule:* Unless `Refit1Yr` or `Refit3Yr` beats `FrozenOnce` by **`>= +25 bps/yr` net `XIRR`** on identical `Val (2018–2021)` cohorts, **periodic retraining is rejected as unnecessary maintenance!**

---

## 5. Cycle 4 — High-Value `NVIDIA RTX 5090` (`32 GB VRAM`, `sm_120`) GPU Applications (`Tier 3`)

Instead of wasting GPU compute on fragile daily day-trading neural nets, Cycle 4 deploys the **RTX 5090 (`torch 2.14.1+cu130`)** on **two scientifically high-leverage problems**:

### 5.1 GPU Application 1 — CUDA-Vectorized Multi-Cohort, Bootstrap & Adversarial Delisting Engine (`gpu_cohort_bootstrap.py`)
Evaluating `324` rolling monthly cohorts $\times$ `10,000` Politis-Romano stationary block-bootstrap resamples $\times$ `71` stocks $\times$ `9`-point parameter-plateau grids represents **`> 2.0 × 10^9` cohort-month portfolio updates**.
- **CUDA Tensor Formulation:** Represent monthly cohort deposit masks $M \in \mathbb{R}^{C \times T_m}$, bootstrapped return/dividend path indices $I \in \mathbb{Z}^{B \times T_m}$ on `cuda:0`, and solve batched vectorized `TVPI`, `XIRR` (12-step parallel Newton-Raphson in `torch.float64` on `RTX 5090`!), `Paid-In MaxDD`, and **10,000-Trial Adversarial Delisting Shocks** (injecting `3` surprise `-60%` overnight permanent bankruptcies weighted `3x` toward highest-yield / steepest-drawdown holdings in every cohort!) in **`< 3` seconds on `RTX 5090`**.

### 5.2 GPU Application 2 — `Strategy 3A: Compact 5-Seed Multi-Horizon Quantile & Survival Network` (`T3_QuantileSurvival_Net`)
* **Economic Rationale:** Tree regressors predict conditional *means*, which can confuse a skewed "value trap" (`+30%` median rebound, `-75%` 10th-percentile collapse) with a safe compounder (`+22%` median, `-8%` 10th-percentile floor). A compact multi-horizon distributional & survival network explicitly forecasts the **entire `1y / 3y / 5y` excess-return quantile fan (`q10, q50, q90`)** plus **cumulative survival probability (`no -35% impairment or dividend cut`)**.
* **Compact Blackwell-Native Architecture (`~28,000` Parameters, 5 Seeds `[42, 137, 256, 512, 1024]`):**
  1. **Weekly-Aggregated Structural Trajectory Input (`L = 52` Weekly Steps = `1` Trailing Year):** For each active stock $i \in \{1, \dots, N_t\}$ on date $t$, sample the `28` core features every `5` trading days ($t - 255, t - 250, \dots, t$), forming tensor $X_t \in \mathbb{R}^{N_t \times 52 \times 28}$—capturing full 1-year structural evolution (drawdown deceleration, yield expansion, volatility cooling) with `5x` less daily noise.
  2. **Shared Per-Stock Temporal Encoder (Zero Stock-ID Embeddings!):** `Linear(28 -> 32) -> GELU -> Dropout(0.30) -> 2-layer Dilated Conv1D + 1-layer GRU(32)` $\implies h_{i,t} \in \mathbb{R}^{32}$. Generalizes zero-shot across `Anchor6`, `CoreKings_20`, `Primary_56`, and `Stress_71`.
  3. **Peer-Cluster Cross-Sectional Self-Attention:** 1-layer, 4-head PyTorch native `scaled_dot_product_attention` across all $N_t$ stocks on date $t$ with a learnable scalar attention bias for same-`peer_cluster` and same-`gics_sector` pairs.
  4. **Joint Multi-Horizon Quantile & Discrete-Time Hazard Heads ($H \in \{252, 756, 1260\}$):**
     - **Quantile Head:** Predicts $\hat{q}_{\tau}^{(h)}(i,t)$ for $\tau \in \{0.10, 0.50, 0.90\}$ and $h \in \{1\text{y}, 3\text{y}, 5\text{y}\}$ with non-crossing parameterization ($\hat{q}_{0.10} = \hat{q}_{0.50} - \text{softplus}(\Delta_{\text{lo}})$, $\hat{q}_{0.90} = \hat{q}_{0.50} + \text{softplus}(\Delta_{\text{hi}})$).
     - **Discrete Survival Hazard Head:** Predicts conditional interval hazard rates $\hat{\lambda}_1 = P(\text{fail in } 0..1\text{y}),\; \hat{\lambda}_2 = P(\text{fail in } 1..3\text{y} \mid \text{surv } 1\text{y}),\; \hat{\lambda}_3 = P(\text{fail in } 3..5\text{y} \mid \text{surv } 3\text{y}) \in (0,1)$, yielding monotonic cumulative survival $\hat{S}^{(3\text{y})}_{i,t} = (1 - \hat{\lambda}_1)(1 - \hat{\lambda}_2)$.
  5. **Leak-Free Per-Horizon Masked Loss:**
     $$\mathcal{L} = \sum_{i, t} \sum_{h \in \{252, 756, 1260\}} m_{t, h} \cdot \left( \sum_{\tau \in \{0.1, 0.5, 0.9\}} \rho_\tau\!\left(y^{\text{rel}, (h)}_{i,t} - \hat{q}_\tau^{(h)}(i,t)\right) + \beta_{\text{surv}} \cdot \text{BCE}\!\left(y^{\text{haz}, (h)}_{i,t},\, 1 - \hat{S}^{(h)}_{i,t}\right) \right)$$
     where $m_{t, h} = \mathbb{I}[t + 1 + h < t_{\text{cutoff}}]$ strictly masks out any horizon head whose forward window touches or crosses the validation/test cutoff, **AND enforces a Cold-Start Minimum-Sample Guard** ($m_{t, 1260} = 0$ on early `2008–2009` WFO folds until $\ge 1,260$ purged `5y`-labeled training dates exist in `2010+`, preventing `3`-year cold-start overfitting on the `5y` head)!
* **Conservative Lower-Bound Monthly Routing & Occam's Razor Gate:**
  - Rank candidates by **Tail-Penalized 3-Year Compounding Score** $C^{(3A)}_{i,t} = 0.60 \cdot \hat{q}_{0.50}^{(756)}(i,t) + 0.40 \cdot \hat{q}_{0.10}^{(756)}(i,t)$ subject to $\hat{S}^{(3\text{y})}_{i,t} \ge 0.90$ and `is_broken_dividend_flag == 0`; route to `SPY` if $\max_i C^{(3A)}_{i,t} \le \delta_{3A}$.
  - **Binding Occam's Razor Gate (Matched `2008–2021` & `2018–2021` Windows):** `Strategy 3A` is promoted over `Strategy 1A/1B/1D` **ONLY IF** it improves `Val (2018–2021)` AND `WFO-PreOOS (2008–2021)` median rolling cohort `XIRR` (evaluated on the **exact same start dates** as `Tier 1`!) by **`>= +40 bps/yr`** with equal or lower worst-decile (`p10`) drawdown. If it ties or beats `Tier 1` by only `5–20 bps`, **the zero-retraining `Tier 1` rule is crowned Champion!**

---

## 6. Cycle 5 — Daily Operational Signal Scanner CLI (`scripts/scan_buy_to_hold_signals.py`)

Regardless of whether a zero-retraining `Tier 1` rule or low-maintenance `Tier 2/3` model wins, Cycle 5 packages the promoted Champion (plus transparent `Tier 1` side-by-side diagnostics) into a `< 2`-second daily CLI inside `good-game`:

```powershell
& "C:\Users\Saulius\anaconda3\envs\good-game\python.exe" scripts/scan_buy_to_hold_signals.py `
    --monthly-deposit-usd 500 `
    --lump-sum-tranche-usd 0 `
    --universe primary_56 `
    --mode broken_moat_guard `
    --tax-lens eu_w8ben_lt `
    --holdings-file configs/smart_dca/sample_holdings.json `
    --refresh-live   # Optional: pulls latest post-2026 yfinance + FRED closes into data/live_cache/ without touching frozen data/clean/!
```
*(When `--refresh-live` is omitted, the CLI runs deterministically offline in `< 2s` from `data/clean/`.)*

### Required Human-Readable & JSON Outputs (`reports/smart_dca/latest_buy_to_hold_scan.md` & `.json`)
1. **Pre-Order Sanity Check Banner:** Verifies latest completed NYSE bar date, `56/56` ticker bar integrity, split/dividend corporate-action checks, and lagged FRED `DTB3` / `DGS10` / `VIXCLS` status.
2. **Macro & Market Context Box:** `SPY` price vs. `SMA_200`, `SPY` 1y drawdown, `VIX`, `10Y Treasury (DGS10)`, `3M T-Bill (DTB3)`, Blue-Chip `% > SMA_200` breadth, and `SHV` sweep rate-gate status (`ACTIVE` if `DTB3 >= 1.00%`, else `RAW_USD`).
3. **"What To Buy Today / This Month" Action Card (`1–2` Exact IBKR Pro Orders):**
   - Exact ticker(s) (`KO`, `PEP`, `PG`, ..., or `SPY` default core, plus optional EU PRIIPs UCITS equivalent note `VUAA` / `IB01` AND an explicit **`"IBKR Cash Auto-FX (0.03% / \$0.15 fee, \$0 min) — NEVER use manual \$2.00 FXCONV"`** execution reminder when `--tax-lens eu_w8ben_lt` is selected), exact dollar allocation (`\$500.00` or `\$250.00 / \$250.00`), last `RawClose` price, `0.0001`-precision IBKR fractional share quantity, estimated IBKR Pro Tiered fee (`\$0.36`), and **plain-English causal explanation** (*e.g., "`PEP`: Clean Div Yield `3.45%` (`91st` 5y pct), `+25 bps` above 10Y Treasury (`78th` 5y spread pct), `5y` Div Growth `+7.4%/yr` (`52` yrs uninterrupted), `-19.4%` off 1y high with Daily Stabilization `3/3` (`Close > SMA_20`, cooling vol `0.89`)"*).
4. **Top-10 Blue-Chip Watchlist Table:** Ranks the next closest blue-chips approaching their Fat-Pitch Buy Zone (showing exact price / yield trigger needed to enter the buy zone).
5. **Existing Holdings Moat-Health & Broken-Moat Monitor:** Audits every ticker in `--holdings-file` against both Two-Key Broken-Moat paths (`HEALTHY`, `WATCH_DIV_FREEZE`, or `BROKEN_MOAT_EXIT_ALERT` with exact replacement order).
