# 03 — Strategy Success Criteria, Validation Architecture & Anti-Overfitting Protocol

**Project:** `good-game` (Phase 1 Blueprint)  
**Scope:** Canonical definition of **"Strategy Success"**, locked chronological splits (`1995-01-03` → `2026-12-08`), execution/cost/tax realism, and statistical anti-overfitting promotion gates.

---

## 1. Research & Definition: What Actually Defines a "Successful" Trading Bot?

In retail backtesting, "success" is routinely misdefined as the highest historical compound annual growth rate (CAGR) or raw Sharpe ratio. Quantitative finance literature demonstrates why that metric fails out-of-sample: high historical Sharpe ratios can arise from **data snooping across trials** (**White 2000**; **Harvey, Liu & Zhu 2016**), **negative skewness / hidden crash risk** (**Bailey & López de Prado 2014**), **unrealistically fragile turnover**, **survivorship bias**, or **after-tax erosion** (**Arnott, Berkin & Ye 2000**).

For `good-game` (long-only daily-bar defensive blue-chips held for **days, weeks, or a few months**), a trading bot is **successful** if and only if it passes **all six pillars** simultaneously:

### Pillar 1 — Risk-Adjusted Outperformance Over In-Universe Buy-and-Hold & Risk Scaling
Every bot is benchmarked on a **dividend-reinvested total-return basis** against:
- **`B1_EW56_TR` (Primary Opportunity-Set Benchmark):** Equal-Weight 56-Stock Primary Universe Total Return (`universe.csv`),
- **`B2_VT_EW56` (Risk-Scaling Hurdle):** Simple 10%-Volatility-Targeted `EW_56` + `DTB3` cash (ensures active stock selection & regime logic beats trivial vol scaling),
- **`B0_SPY_TR` (Broad Market Drawdown/Risk Reference):** S&P 500 Total Return (`SPY`; note that because `universe.csv` intentionally excludes mega-cap AI/tech growth names like `NVDA/MSFT/AAPL/AMZN/META` while `DTB3` averaged `4.2%–5.3%` in `2022–2026`, primary Sharpe alpha is gated against `B1_EW56_TR` and `B2_VT_EW56`—plus diagnostic `NOBL` in `Final-OOS`—while `SPY` serves as a strict drawdown, downside-capture, Calmar, and UPI hurdle).

Core efficiency metrics computed strictly net of transaction costs using daily excess return $e_t = R^{\text{net}}_t - r_{f,t}$ (where $r_{f,t} = \max(0, \text{DTB3}_{t-1}/100)/252$):
* **Annualized Sharpe Ratio:** $\text{SR} = \sqrt{252} \cdot \frac{\bar{e}}{\hat{\sigma}(e)}$
* **Sortino Ratio:** $\text{Sortino} = \sqrt{252} \cdot \frac{\bar{e}}{\sqrt{\frac{1}{T}\sum_t \min(0, e_t)^2}}$ (penalizes only downside volatility)
* **Calmar Ratio:** $\text{Calmar} = \frac{\text{CAGR}}{|\text{MaxDD}|}$
* **Ulcer Index (UI) & Ulcer Performance Index (UPI; Martin & McCann 1989):**
  $$\text{UI} = \sqrt{\frac{1}{T}\sum_{t=1}^T D_t^2}, \qquad \text{UPI} = \frac{\text{CAGR} - \bar{r}_f}{\text{UI}}$$
  where $D_t$ is percentage drawdown from the running equity peak at day `t`. UPI explicitly penalizes **prolonged underwater periods** (psychological capitulation risk), not merely peak-to-trough depth.
* **Information Ratio (IR) vs. `EW_56`:** $\text{IR} = \sqrt{252} \cdot \frac{\overline{R^{\text{net}} - R_{\text{EW56}}}}{\hat{\sigma}(R^{\text{net}} - R_{\text{EW56}})}$.

### Pillar 2 — Material Drawdown & Tail-Risk Reduction
* **Maximum Drawdown (MaxDD):** Peak-to-trough percentage drop. Must be **at least 25% shallower** than the deeper of `SPY` and `EW_56` in the evaluation window.
* **Max Drawdown Duration (Time Under Water):** Must recover previous equity high faster than buy-and-hold benchmarks.
* **Downside Capture Ratio ($\le 0.70$):** Average strategy return during benchmark negative months divided by average benchmark negative-month return; target **Upside Capture / Downside Capture $> 1.25$**.
* **95% Daily Conditional Value-at-Risk (CVaR / Expected Shortfall):** Mean return in the worst 5% of trading days must be strictly less severe than both `SPY` and `EW_56`.

### Pillar 3 — Competitive Total Return & After-Tax Viability
A strategy that achieves high Sharpe only by sitting 85% in T-bills and earning 4% CAGR fails the user's goal of beating buy-and-hold meaningfully.
* **Pre-Tax CAGR Floor:** Must **match or beat `B1_EW56_TR` CAGR** (allowing up to a 100 bps shortfall *only* if annualized volatility is $\ge 35\%$ lower and Sharpe beats `EW_56` by $\ge +0.25$).
* **After-Tax Drag Simulation (Arnott, Berkin & Ye 2000; Israel & Moskowitz 2012):**
  Because buy-and-hold defers capital gains taxes indefinitely and qualifies for lower **Long-Term Capital Gains (LTCG)** rates (15%–20% federal) and **qualified dividend** rates, whereas swing trades held 5–90 days trigger higher **Short-Term Capital Gains (STCG)** rates (32%–37% top marginal brackets) and can disqualify the IRS 60-day qualified-dividend holding window:
  - Phase 2 MUST compute **two parallel equity curves** for every strategy and benchmark (ensuring **only shares held overnight from `t` Close into `t+1` Open** receive and pay tax on day `t+1`'s ex-dividend—never new `t+1` Open entries):
    1. **Tax-Advantaged / Pre-Tax Account** (e.g., IRA / 401k / tax-deferred: 0% ongoing realization tax).
    2. **Taxable Retail Account Simulation:** Modeled conservatively at **32% STCG** ($\le 252$ trading days held), **15% LTCG** ($> 252$ trading days held), **IRS 61-day qualified-dividend rule** (dividends paid during a holding episode of $\ge 43$ trading days taxed at **15% qualified**, else **32% ordinary**; non-recurring spinoff distributions where `Dividends_t / Close_{t-1} > 0.05` exempted from dividend tax), and **24% federal-only ordinary tax on `DTB3` T-bill interest**, with annual capital-loss carryforward and end-of-period liquidation tax mark on unrealized buy-and-hold gains for fair terminal comparison.
  - *Expectation from literature (**Israel & Moskowitz 2012**):* Slow trend/residual-momentum sleeves that let winners compound past 90–252+ days retain far more after-tax alpha than high-turnover mean-reversion sleeves. Every report must explicitly state whether a bot passes in **both** tax-advantaged and taxable accounts!

### Pillar 4 — Holding-Horizon & Anti-Scalping Compliance
To guarantee trades are held for **days, weeks, or months** (zero scalping or hyper-active churn):
* **Canonical Closed-Trade Definition:** A "closed round-trip trade" is strictly defined as a complete **`0 → >0 → 0` ticker holding episode** (entry when ticker weight rises from `0` to `> 1e-6`, exit when weight returns to `0`), so small portfolio-overlay rebalance trims do not fragment single holdings into artificial micro-trades.
* **Median closed-trade holding period:** strictly **$\ge 5$ trading days** (1 calendar week).
* **Mean closed-trade holding period:** strictly **between 10 and 180 trading days** for Tier 1–3 individual sleeves, and **$\ge 10$ trading days (no punitive upper cap provided annual turnover $\le 400\%$ and breadth $\ge 25$ tickers)** for slow momentum sleeves (`T1C`/`T1D`) and Tier 5—avoiding any penalty for letting winning blue-chips compound toward 15% LTCG tax status!
* **One-Way Annual Portfolio Turnover** $\left(\frac{1}{2}\sum_t \|w_t - w_{t-1}\|_1 \cdot \frac{252}{T}\right)$:
  - Tier 1–3 individual sleeves: **$\le 600\%$ / year**.
  - Tier 5 deployable ensemble: **$\le 400\%$ / year**.
* **Profit Factor & Expectancy:** Net profit factor $\ge 1.25$ and mean net episode expectancy $\ge +30\text{ bps}$ per closed `0 → >0 → 0` trade episode.

### Pillar 5 — Statistical Power & Concentration Hygiene
Low-frequency strategies generate fewer trades, increasing the risk that a single lucky stock (e.g., `LLY`) or one lucky year drives the entire backtest:
* **Minimum Closed Independent Trades:** $\ge 150$ across Full Walk-Forward (`2008–2026`) and $\ge 35$ across Final-OOS (`2022–2026`).
* **Cross-Sectional Breadth:** At least **25 distinct tickers** from `universe.csv` must contribute closed trades.
* **Anti-Lucky-Stock Cap:** No single stock may account for **$> 15\%$** of cumulative net strategy P&L (verify via leave-one-stock-out jackknife!).

### Pillar 6 — Execution, Latency, Cost & Survivorship Robustness
* **Timing / Ping Insensitivity (`t+2` Delay Test):** Delaying every trade by **one full additional trading day** (signal at close `t`, execute at `t+2` open instead of `t+1` open) MUST retain **$\ge 75\%$** of baseline Net Sharpe.
* **Cost Stress (25 bps Round-Trip):** Must maintain Net Sharpe $\ge 0.65$ and beat `EW_56` Sharpe even at 2.5x baseline friction.
* **Survivorship Stress (71-Stock Pooled Universe):** Re-running frozen parameters on `universe.csv` + `survivorship_stress_universe.csv` must show $\le 25\%$ relative Sharpe degradation and still beat the 71-stock equal-weight benchmark on Sharpe and MaxDD.

---

## 2. Locked Chronological Data Splits (1995–2026)

All dates below are anchored to the **verified live dataset (`1995-01-03` → `2026-12-08`, 8,037 trading sessions)** and are **permanently locked** prior to Phase 2:

| Split Block | Exact Date Range | Length | Market Regimes Covered | Permitted Usage in Phase 2 |
|---|---|---:|---|---|
| **0. Warm-Up Buffer** | `1995-01-03` → `1999-12-31` | 5.0 yrs | Pre-2000 bull / Asian & LTCM crises | Strictly feature/rolling-window initialization (252d vol/mom/beta); **zero trading metrics scored**. |
| **1. Development & WFO-Dev** | `2000-01-03` → `2017-12-29` | 18.0 yrs | 2000–02 dot-com bust, 2003–07 bull, 2008–09 GFC, 2011 Euro crisis, 2012–17 ZIRP bull | Primary model engineering, feature ablation, **Purged & Embargoed 5-Fold CV**, and **Expanding WFO** (initial train `2000–2007`, 10 annual OOS dev folds `2008–2017`). |
| **2. Validation / Selection (Val-WFO)** | `2018-01-02` → `2021-12-31` | 4.0 yrs | 2018 Q4 Fed selloff, 2019 rally, 2020 COVID crash & V-rebound, 2021 boom | Compare frozen candidate tiers, calibrate Tier 5 ensemble sleeve weights, compute PBO/DSR, and **freeze ALL hyperparameters & weights** before touching Final-OOS. |
| **3. Sacred Final-OOS Holdout** | `2022-01-03` → `2026-12-08` | ~4.9 yrs | 2022 inflation & historic Fed rate-hike bear, 2023–24 AI concentration / staples lag, 2025–26 higher-for-longer & macro volatility | **VAULTED.** Evaluated **ONCE** per frozen tier/ensemble after all Dev & Val gates pass. **Zero hyperparameter tuning allowed after viewing Final-OOS!** |
| **4. LLM / TSFM Prospective Window** | Strictly $>$ Model Release/Cutoff Date | Varies | Post-training real-time history + Phase 3 Paper Trading | Mandatory leak-free window for any pretrained LLM or Time-Series Foundation Model (**Glasserman & Lin 2024**; **Sarkar & Vafa 2024**). |

### Purged & Embargoed K-Fold Cross-Validation Protocol (López de Prado 2018)
Because our ML/DL targets span multi-week to multi-month horizons ($H \in \{20, 60\}$ trading days), standard K-Fold CV leaks future label outcomes directly across fold boundaries:
* **Purging:** For every test fold $[t_{\text{start}}, t_{\text{end}}]$, delete all training samples whose label evaluation span $[t_i, t_i + H + 1]$ overlaps $[t_{\text{start}}, t_{\text{end}}]$.
* **Embargoing:** Delete an additional **5 trading days** immediately *after* $t_{\text{end}}$ from the training set to break residual serial correlation and volatility clustering.
* **Expanding Walk-Forward Refits:** For all ML/DL models (`T2A`, `T2B`, `T3A`, `T3B`), refit annually (every January) using strictly expanding data $\le \text{Dec 31}_{Y-1}$ (with fold-internal scaler fitting & purge buffer before `Jan 1` of year $Y$).

---

## 3. Realistic Execution, Cost & Cash Accounting Model

| Component | Baseline Setting (Locked) | Stress / Sensitivity Tests |
|---|---|---|
| **Signal Timestamp** | Strictly after US market close on trading day `t` (4:00 PM ET) | Verified by automated future-corruption unit test |
| **Fill Price** | Day `t+1` Total-Return-Adjusted Open ($\tilde{O}_{i,t+1}$) | (a) `t+1` VWAP-proxy $(\tilde{O}+\tilde{H}+\tilde{L}+\tilde{C})/4$; (b) Adverse fill ($\tilde{O}_{t+1} \pm 10\text{ bps}$); (c) **`t+2` Open** (full 1-day delay!) |
| **Transaction Cost** | **10 bps round-trip (5 bps per side)** (covers $0 retail commission + ~2 bps large-cap spread + ~3 bps open slippage) | Full sweep: **0, 2, 5, 10, 15, 25 bps round-trip** + report exact **Break-Even Cost (bps)** |
| **Idle Cash Yield** | Daily FRED `DTB3` (lagged 1 day): $\max(0, \text{DTB3}_{t-1}/100)/252$ | Sensitivity with 0% cash yield (proves alpha isn't purely T-bill yield) & `SHV` ETF net return (2007+) |
| **Account Capital & Shares** | Continuous fractional weights (base \$100,000 NAV) | **Dedicated \$10,000 USD Interactive Brokers (`IBKR Pro`) Account Simulation** (fractional vs. whole shares on reconstructed `RawClose`, Tiered vs. Fixed commissions, IBKR `0%` cash tier vs. `SHV`/`SGOV` ETF sweep) + \$100,000 integer-share check |
| **Corporate Actions** | Split + dividend-reinvested total return (cross-checked against explicit cash dividend + share split ledger) | Flag any single-day jump $>20\%$ or adj-factor shift $>15\%$ for QA verification |

### 3.1 Dedicated \$10,000 USD Interactive Brokers (`IBKR Pro`) Real-World Account Simulation
Abstract `10 bps` institutional backtests hide two real-world small-account frictions on **Interactive Brokers (`IBKR Pro`)**: minimum per-order ticket commissions and IBKR's `\$10,000` idle-cash interest exclusion. Phase 2 MUST simulate and report how a real **\$10,000.00 USD** account evolves day-by-day and year-by-year (both across `Full WFO 2008–2026` starting with \$10,000 and fresh on `Final-OOS 2022-01-03 → 2026-12-08` starting with \$10,000) against \$10,000 Buy-and-Hold in `SPY`, `EW_56`, and a classic 6-stock dividend basket (`KO, PEP, PG, JNJ, WMT, MCD`):
1. **Exact IBKR Pro Commission Schedules (Using Reconstructed Unadjusted `RawClose` Share Counts):**
   - **IBKR Pro Tiered (Primary Recommended \$10k Plan):** `\$0.0035 / share`, **minimum `\$0.35` per order**, maximum `1.0%` of trade value, plus `\$0.0020 / share` (min `\$0.01`) exchange/clearing/FINRA TAF pass-through, plus `2.5 bps` one-way half-spread/open slippage.
   - **IBKR Pro Fixed (Comparison Plan):** `\$0.005 / share`, **minimum `\$1.00` per order**, maximum `1.0%` of trade value, plus `2.5 bps` one-way slippage (demonstrating minimum-ticket drag on small accounts).
   - **Minimum Ticket Guard (`min_order_usd = $250`):** Suppress rebalance trades smaller than `max(1.5% NAV, $250)` so \$0.35–\$1.00 minimum commissions never erode small weight adjustments.
2. **Fractional vs. Whole-Share Execution on \$10,000:**
   - **IBKR Fractional Shares (`0.0001` share precision, primary):** Essential on a \$10,000 account where an `8%` single-stock cap (`\$800`) is smaller than 1 whole share of `GWW` (~\$1,503), `LLY` (~\$1,444), `COST` (~\$1,114), or `CAT` (~\$1,065).
   - **Whole-Share-Only Comparison:** Parallel run rounding down to integer shares to quantify exact cash-drag and concentration distortion on \$10,000.
3. **IBKR's Exact \$10,000 Idle-Cash Rule vs. Treasury ETF Sweep:**
   - **Mode A — Raw IBKR USD Cash Balance:** IBKR pays **`0.00%` interest on the first \$10,000 of idle cash** (and scales benchmark minus spread proportionally to `min(1.0, NAV / 100_000)` only on cash *above* \$10,000).
   - **Mode B — IBKR Treasury ETF Sweep (`SHV` / `SGOV`):** Sweeps idle cash ($\ge \$500$ transfer threshold) into short-term Treasury bills earning `max(0, DTB3 - 0.09%)` net of ETF expense ratio, explicitly paying IBKR `\$0.35+` commission + `1 bp` spread on every cash-ETF buy/sell order.
4. **Mandatory Clear Communication, Causal Reasoning & Year-by-Year \$10,000 Ledger:**
   Every evaluation report MUST communicate results in clear, intuitive language alongside institutional statistics:
   - **Why It Works or Fails:** Explicit economic & behavioral diagnosis for *every* Tier 1–5 strategy (which signals added value, why specific ML/DL/NLP models beat or lagged simple rules, which macro regimes helped or hurt, and concrete failure cases).
   - **Head-to-Head vs. Buy-and-Hold:** Plain-English and tabular comparison of terminal wealth (\$), CAGR, MaxDD (\$ and %), longest underwater recovery time, Sharpe/Sortino/UPI, and crash behavior (`2008`, `2020`, `2022`) against \$10,000 Buy-and-Hold (`SPY`, `EW_56`, and `KO/PEP/PG/JNJ/WMT/MCD`).
   - **Year-by-Year \$10,000 IBKR Progression Table & Plot:** Starting \$ balance, ending \$ balance, gross P&L (\$), dividends collected (\$), **exact IBKR commissions & fees paid (\$)**, slippage cost (\$), cash/ETF interest (\$), estimated tax drag (\$), intra-year MaxDD (\$ and %), and order count per year.

---

## 4. Statistical Anti-Overfitting & Hypothesis Testing Suite

Every backtest trial run during Phase 2—including failed prototypes and hyperparameter attempts—MUST be logged automatically to an append-only `experiments/registry.jsonl` so the true trial count $N$ is known with zero self-deception.

1. **Deflated Sharpe Ratio (DSR; Bailey & López de Prado 2014):**
   Computes the probability that the observed **non-annualized daily** Sharpe ratio $\widehat{\text{SR}}_d = \widehat{\text{SR}}_{\text{ann}} / \sqrt{252}$ exceeds the expected maximum false daily Sharpe ratio $\widehat{\text{SR}}_{0,d}$ achievable purely by luck across $N_{\text{eff}}$ effective independent candidate trials, adjusting for daily sample size $T$, skewness $\hat{\gamma}_3$, and **Fisher excess kurtosis $\hat{\gamma}_{4,\text{exc}}$** (`0` for Gaussian, matching `scipy.stats.kurtosis(..., fisher=True)`):
   $$\widehat{\text{DSR}} = \Phi\!\left(\frac{(\widehat{\text{SR}}_d - \widehat{\text{SR}}_{0,d})\sqrt{T-1}}{\sqrt{1 - \hat{\gamma}_3 \widehat{\text{SR}}_d + \frac{\hat{\gamma}_{4,\text{exc}} + 2}{4}\widehat{\text{SR}}_d^2}}\right)$$
   where $N_{\text{eff}} = \max\!\left(1,\; 1 + (N_{\text{cand}} - 1)(1 - \bar{\rho})\right)$ is estimated from the pairwise return correlation $\bar{\rho}$ across all $N_{\text{cand}}$ logged candidate selection runs (tagging local $\pm 20\%$ parameter-plateau diagnostic neighbors with `role="plateau_diagnostic"` so stability checks do not artificially inflate selection bias). **Requirement:** $\widehat{\text{DSR}} \ge 0.95$.
2. **Probability of Backtest Overfitting (PBO via CSCV; Bailey et al. 2014/2017):**
   Construct the stitched OOS daily net return matrix $M \in \mathbb{R}^{T \times K}$ across the $K$ candidate strategy configurations over `2008-01-02` → `2021-12-31` (`Dev-WFO + Val-WFO`, $T \approx 3,525$ trading days, zero model retraining inside combinations); partition $M$ into $S = 16$ equal-length chronological blocks (~220 trading days/block) and evaluate all $\binom{16}{8} = 12,870$ symmetric IS/OOS splits to compute the empirical probability that the IS-optimal strategy ranks below the median OOS. **Requirement:** $\text{PBO} \le 0.30$ (ideal $\le 0.20$).
3. **Stationary Block Bootstrap (Politis & Romano 1994) + Hansen (2005) SPA Test:**
   Using geometric random block lengths (mean block $b = 15$ trading days to preserve multi-week autocorrelation and volatility clustering) with $B = 5,000$ resamples, compute:
   - Bootstrap 95% confidence interval for $(\text{SR}_{\text{bot}} - \text{SR}_{\text{EW56}})$ and $(\text{SR}_{\text{bot}} - \text{SR}_{\text{SPY}})$.
   - **Hansen's SPA p-value** (studentized improvement over **White's 2000** Reality Check) testing the null that *no* tested strategy outperforms `B1_EW56_TR`. **Requirement:** $p_{\text{SPA}} \le 0.05$.
4. **Multiple-Testing Reference Hurdle (Harvey, Liu & Zhu 2016):** Any newly engineered standalone factor or ML feature must exhibit cross-sectional IC $t$-statistic $> 3.0$ in Development before inclusion.
5. **Parameter-Plateau Stability Heatmaps:** For every rule/model hyperparameter, evaluate a $\pm 20\%$ grid around the chosen value; **reject** sharp narrow peaks and require neighboring configurations to retain $\ge 80\%$ of Validation Sharpe.
6. **Regime-Sliced Attribution Matrix:** Report Net Sharpe, CAGR, MaxDD, and Average Cash % separately across 6 explicit macro/market regimes:
   - Bull (`SPY > SMA200`) vs. Bear (`SPY <= SMA200`),
   - Low Vol (`VIXCLS < 15`) vs. Stress Vol (`VIXCLS >= 25`),
   - Rising Rates (63d `DGS10` change $> +50\text{ bps}$) vs. Falling/Stable Rates.

---

## 5. Concrete Numeric Go / Iterate / Reject Scorecard

This table is the **single binding acceptance gate** for promoting a Phase 2 bot to **Phase 3 Paper Trading**:

| Gate Dimension | Metric | **GO (Promote to Paper)** | **ITERATE (Needs Work)** | **REJECT (Discard)** |
|---|---|---|---|---|
| **In-Universe Alpha** | Net Sharpe vs. `EW_56` & `B2_VT_EW56` (Final-OOS & Full WFO) | Beats `EW_56` by $\ge +0.15$ & `B2_VT_EW56` by $\ge +0.05$; Full WFO SR $\ge 0.80$; Final-OOS SR $\ge 0.60$ | Beats `EW_56` by `+0.05..+0.14` or Final-OOS SR in `[0.48, 0.60)` | Underperforms `EW_56` or `B2_VT_EW56`, or Final-OOS SR $< 0.48$ |
| **Downside & Market Efficiency** | Sortino, Calmar & UPI vs. `EW_56` & `SPY` | Sortino $\ge +0.20$ vs `EW_56`; higher Calmar & UPI than BOTH `EW_56` & `SPY` | Beats on 2 of 3 metrics | Worse Sortino, Calmar, or UPI than `EW_56` |
| **Drawdown Protection** | MaxDD & Downside Capture vs. `SPY` & `EW_56` | MaxDD $\ge 25\%$ shallower than deeper benchmark ($<18\%$ OOS, $<25\%$ Full WFO); Downside Capture $\le 0.70$ vs BOTH | MaxDD 10%–24% shallower or Downside Capture `0.71–0.85` | MaxDD worse than `EW_56` or $> 25\%$ OOS |
| **Return & Tax Viability** | Pre-Tax CAGR & After-Tax Sharpe | Pre-tax CAGR $\ge$ `EW_56` (or within 100 bps if vol $\ge 35\%$ lower); After-Tax Sharpe $>$ `EW_56` (or explicitly flagged Tax-Advantaged-Only) | Pre-tax strong, fails taxable after-tax only | Underperforms `EW_56` CAGR by $> 250\text{ bps}$ without $\ge 35\%$ risk cut |
| **Anti-Scalping / Horizon** | Episode Hold Days & One-Way Turnover | Median hold $\ge 5$d; Mean hold `10–180`d (no upper cap on Tier 5 / slow momentum if turnover $\le 400\%$); Turnover $\le 600\%$ (Tier 5 $\le 400\%$) | Turnover `401–600%` for Tier 5 (widen no-trade band) | Median hold $< 5$d or Turnover $> 600\%$ |
| **Latency Insensitivity** | `t+2` Open Fill Stress Test | Retains $\ge 75\%$ of baseline Net Sharpe | Retains `60–74%` | Retains $< 60\%$ (timing-fragile!) |
| **Cost Resilience** | 25 bps Round-Trip Stress | Net Sharpe $\ge 0.55$ (OOS) / $\ge 0.65$ (WFO) and still $>$ `EW_56` | Net Sharpe `0.40–0.54` | Underperforms `EW_56` at 25 bps |
| **Survivorship Resilience** | 71-Stock Pool + 1,000-Run Adversarial Delisting MC | Sharpe drop $\le 25\%$ on 71 stocks & beats `EW_71` Sharpe/MaxDD; Delisting MC (weighted toward worst 126d-return/high-vol decile) median SR retention $\ge 80\%$ & p95 MaxDD $< 25\%$ | Sharpe drop `26–35%` or MC retention `70–79%` | Fails `EW_71` or collapses on fallen Aristocrats |
| **Overfitting & Power** | DSR, PBO, SPA, Breadth | $\text{DSR} \ge 0.95$; $\text{PBO} \le 0.30$; $p_{\text{SPA}} \le 0.05$; $\ge 150$ WFO / $\ge 35$ OOS closed episodes across $\ge 25$ tickers; top-1 stock $\le 15\%$ P&L | One statistical gate borderline (`PBO 0.31–0.40`) | $\text{DSR} < 0.85$ or $\text{PBO} > 0.45$ or single-stock fluke |
