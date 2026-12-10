# `good-game` Phase 2 Final Evaluation Report — Plain-English Conclusions, Real \$10,000 IBKR Audit & Honest Verdict

> **Evaluation Date:** `2026-12-10` | **Locked Final-OOS Window (Evaluated Once):** `2022-01-03` → `2026-12-08` (`1,238` trading days, `4.93` years) | **Full Expanding Walk-Forward Window:** `2008-01-02` → `2026-12-08` (`4,764` trading days, `18.93` years)  
> **Hardware & Isolated Environment:** Conda `good-game` (`Python 3.12.16`, `pandas 3.1.2`, `torch 2.14.1+cu130` on `NVIDIA GeForce RTX 5090 sm_120`) | **Anti-Leakage & Accounting Tests:** `7 / 7 PASSED`  
> **Permanent Experiment Archive:** **251 complete experiment folders** saved in `experiments/runs/<run_id>/` and indexed in `experiments/registry.jsonl`, `experiments/all_experiments_leaderboard.csv`, and `experiments/all_experiments_catalog.md`.

---

## 1. Plain-English Bottom Line (60-Second Summary)

### What We Built and Tested
Over six disciplined engineering cycles, we tested whether an automated daily-bar trading bot—trading only **56 liquid US blue-chip and Dividend Aristocrat stocks** (`KO`, `PEP`, `PG`, `JNJ`, `WMT`, `MCD`, `COST`, `XOM`, `CAT`, `LLY`, etc.) with **no leverage, no options, no penny stocks, and no intraday day-trading**—can genuinely beat simple **Buy-and-Hold** after real **Interactive Brokers (`IBKR Pro`) commissions**, market slippage, and **US retail capital-gains and dividend taxes**.

We progressed step-by-step from simple ideas to state-of-the-art GPU AI across **251 permanently saved experiments**:
1. **Passive Buy-and-Hold Baselines (`Cycle 1`):** Buying and holding the S&P 500 (`SPY`), an equal-weighted basket of all 56 blue-chips (`EW_56`), the `NOBL` Dividend Aristocrats ETF, a classic 6-stock household basket (`KO, PEP, PG, JNJ, WMT, MCD`), and a volatility-scaled 56-stock basket (`VT_EW56`).
2. **Simple, Transparent Rule Strategies (`Cycle 2`):** Buying short-term oversold pullbacks inside long-term uptrends (`T1A_MR_TrendFilter`), switching between peer competitors like `KO` vs. `PEP` (`T1B_PeerCluster_RV`), riding 6–12 month winners with a bear-market cash switch (`T1C_DualMom_VolTarget`), and buying smooth, market-neutral trend leaders (`T1D_ResidMom_LowVol`).
3. **GPU Gradient-Boosted Decision Trees (`Cycle 3`):** `XGBoost` (CUDA), `LightGBM`, and `CatBoost` ranking stocks over 20-to-60-day horizons (`T2A_GBDT_CSRank`), plus a Triple-Barrier trade filter (`T2B_MetaLabel_Filter`).
4. **5-Seed RTX 5090 Deep Neural Networks (`Cycle 4`):** Compact Temporal Convolutional + GRU sequence networks (`T3A_Compact_TCN_GRU`) and a Cross-Stock Peer-Attention portfolio network with a learnable `CASH` allocation (`T3B_CrossStock_PeerAttn`).
5. **Leak-Free Financial NLP & Foundation Time-Series AI (`Cycle 5`):** `ProsusAI/finbert` reading post-2020 SEC `10-K`/`10-Q` corporate filings (`T4A_FinBERT_Overlay`) and Amazon `Chronos` zero-shot volatility forecasting (`T4B_ChronosT5_VolSizer`, strictly after its February 2024 release).
6. **Combined Multi-Strategy Champion (`Cycle 6` — `T5_Orthogonal_Ensemble`):** Before ever touching post-2021 data, we froze our top three distinct sleeves from `2008–2021`: **40.31%** `T1D_ResidMom_LowVol` (smooth trend leaders) + **30.00%** `T1A_MR_TrendFilter` (uptrend dip-buyer) + **29.69%** `T3A_Compact_TCN_GRU` (5-seed GPU neural net), targeting **12% annual volatility** with monthly core rebalancing and sweeping idle cash into 3-month Treasury bills (`DTB3` / `SHV`).

### What Actually Happened When We Unlocked `2022–2026` (Once, With Zero Retuning)
- **Crash Protection Worked Exactly as Designed:** Across the full 19-year walk-forward (`2008–2026`, including the 2008 Global Financial Crisis, 2020 COVID crash, and 2022 rate shock), the frozen `T5` bot cut the worst account drop to **-18.73%**—**64% shallower** than `SPY` (**-51.89%**) and **50% shallower** than owning all 56 blue-chips equally (**-37.36%**). On the untouched `2022–2026` vault, `T5` kept its worst drop to **-11.85%** (**-10.34% / -\$1,042** on a \$10,000 IBKR account) vs. **-24.77%** (**-\$2,466**) for `SPY`. Even when we injected **15 fallen/removed blue-chips** (`GE`, `INTC`, `XRX`, `VFC`, `T`, `MMM`, `BA`, `CVS`, `PFE`, `BMY`, plus delisted names) and ran **1,000 adversarial -60% delisting crash simulations**, the bot sidestepped collapsing stocks cleanly.
- **Total Dollar Growth & Risk-Adjusted Return (`Sharpe`) Lost to Simple Buy-and-Hold:** Prior to 2022 (`2008–2021`, when cash interest rates were near 0%), our GPU models (`T3A` Sharpe **1.020**, `T3B` **0.912**, `T2A` **0.861**) and `T1D` (**1.126** Validation Sharpe) comfortably beat `EW_56` (**0.836**). **However, in `2022–2026`, 3-month Treasury bills jumped to `4.2%–5.3%` while high interest rates caused repeated false pullbacks in defensive staples and utilities.**
  - On a **fresh \$10,000.00 Interactive Brokers (`IBKR Pro Tiered + SHV`) account (`2022–2026`)**, the frozen `T5` bot grew \$10,000 to **\$12,131.79** (**4.00%/yr**, paying **\$384.82** in IBKR commissions across `1,063` orders). Over the exact same 5 years, simply buying and holding the **6-stock household basket (`KO, PEP, PG, JNJ, WMT, MCD`)** grew \$10,000 to **\$15,956.31** (**9.95%/yr**, paying just **\$4.03** in IBKR fees across `10` orders), **`SPY`** grew to **\$15,805.58**, and **`EW_56`** grew to **\$15,116.44**.
  - Over the **full 19 years (`2008–2026`) on \$10,000 IBKR Pro**, `T5` grew \$10,000 to **\$26,987.54** (**\$22,330.82** after taxes, worst drop **-\$2,855**, paying **\$2,127.38** in IBKR commissions), whereas passive **`EW_56`** grew \$10,000 to **\$67,569.32** (**\$63,656.13** after taxes, worst drop **-\$10,075**), **`SPY`** grew to **\$57,161.05**, and the **6-stock basket** grew to **\$51,928.44**.

### Straightforward Recommendation: **`REJECT` (Do Not Deploy Current Active Spec to Live Money)**
> **Binding Phase 2 Verdict: `REJECT` for Live Deployment of the Current Standalone Active Spec.**  
> Active trading across 56 defensive blue-chips successfully **cut crash drawdowns in half**, proved **100% free of data leakage**, and survived **survivorship, delisting, and execution-delay stress tests**, **but it did NOT earn enough extra return to beat passive Buy-and-Hold after real IBKR ticket fees, short-term capital-gains taxes, and a 5% T-bill cash hurdle.**  
> - **If your goal today is growing a \$10,000 IBKR account cleanly:** Put capital into passive **`EW_56` / `NOBL` or the 6-stock Aristocrat basket** rather than paying ~\$80–\$160/year in active rebalancing commissions.  
> - **If you want automated crash protection without sacrificing Buy-and-Hold compounding:** Proceed to a focused **Phase 2.5 Core-Satellite Redesign** (detailed in Section 7: keeping **80% locked in zero-turnover Buy-and-Hold** and running **only a 20% quarterly regime/momentum overlay** while dropping short-term mean reversion).

![Real \$10,000 Interactive Brokers Account Growth (2008–2026 & Fresh 2022–2026)](figures/10k_ibkr_account_growth.png)

---

## 2. Plain-English Metric Guide & Binding 9-Gate Scorecard

Before looking at any table, here is what every technical metric means in **one plain-English sentence**:

| Technical Term | Plain-English Meaning (1-Line Translation) |
|---|---|
| **`CAGR` (Compound Annual Growth Rate)** | Your smooth yearly percentage growth rate—like the annual interest rate on a savings account that ends at the exact same final dollar balance. |
| **`Sharpe Ratio`** | How much extra return you earned **above safe 3-month Treasury bills** for every unit of day-to-day account bounce (higher is smoother; `> 0.50` is solid, `> 0.80` is strong). |
| **`Sortino Ratio`** | Just like the Sharpe Ratio, except it **only penalizes bad downward drops** and ignores harmless upward surges. |
| **`MaxDD` (Maximum Drawdown)** | Your **worst peak-to-bottom stomach drop** (shown in both `%` and real `\$`) if you bought at the worst possible high and looked at the worst bottom. |
| **`Calmar Ratio`** | Your annual growth (`CAGR`) divided by your worst percentage drop (`MaxDD`)—measuring yearly reward per unit of worst-case crash pain. |
| **`Ulcer Index` & `UPI` (Ulcer Performance Index)** | `Ulcer Index` measures **both how deep AND how long** your account stays underwater below an old high; `UPI` divides excess return by that underwater pain. |
| **`Downside Capture`** | When the benchmark (`EW_56` or `SPY`) has a losing month, what fraction of that loss the bot suffered (`0.35` means if `SPY` fell `-10%`, the bot fell `-3.5%`). |
| **`Profit Factor` & `Expectancy`** | `Profit Factor` is total dollars won on winning stock holds divided by total dollars lost on losing holds (`> 1.25` is healthy); `Expectancy` is average net profit per round-trip stock hold (`100 bps = 1.00%`). |
| **`DSR` (Deflated Sharpe Ratio)** | Probability (`0` to `1.00`) that the strategy's track record is genuine skill rather than a lucky fluke after adjusting for fat tails and testing multiple models (`>= 0.95` passes). |
| **`PBO` (Probability of Backtest Overfitting)** | Across `12,870` shuffled historical train/test combinations (`CSCV`), the fraction of times the best in-sample model fell into the bottom half out-of-sample (`<= 0.30` passes). |
| **`Hansen SPA p-value`** | Statistical test asking: *"Did this active bot beat passive `EW_56` by more than random luck?"* (`p <= 0.05` means yes; `p = 1.00` means it trailed `EW_56`). |

### Binding 9-Gate Go / Iterate / Reject Scorecard (`T5_Orthogonal_Ensemble`)

Per `research/03_validation_and_success_criteria.md`, **all 9 gates** were evaluated on frozen `T5_Orthogonal_Ensemble` with **zero post-hoc adjustments**:

| Gate | Plain-English Requirement | Observed Result (`Final-OOS 2022–2026` & `Full WFO 2008–2026`) | Gate Verdict |
|---|---|---|---|
| **1. In-Universe Sharpe Alpha** | Beat passive `EW_56` Sharpe by `>= +0.15` & `VT_EW56` by `>= +0.05`; `WFO SR >= 0.80`, `OOS SR >= 0.60` | **OOS SR = `0.101`** (vs `EW_56` `0.420`, `VT_EW56` `0.365`); **WFO SR = `0.637`** (vs `EW_56` `0.741`, `VT_EW56` `0.860`). *(Note: at 0% cash rate, OOS SR = `0.420`, WFO SR = `0.753`)* | **`REJECT`** |
| **2. Sortino, Calmar & UPI Efficiency** | Downside-adjusted `Sortino >= +0.20` vs `EW_56`; `Calmar` & `UPI` beat both `EW_56` and `SPY` | **OOS Sortino = `0.143`** (`EW_56` `0.609`), **Calmar = `0.39`** (`EW_56` `0.63`, `SPY` `0.41`), **UPI = `0.11`** (`EW_56` `1.08`); WFO Sortino `0.890` vs `1.063` | **`REJECT`** |
| **3. Crash Protection & Downside Capture** | Cut `MaxDD` by `>= 25%` (`< 18%` OOS, `< 25%` WFO) & `Downside Capture <= 0.70` | **OOS MaxDD = `-11.85%`** (**52% shallower** than `SPY` `-24.77%`), **WFO MaxDD = `-18.73%`** (**64% shallower** than `SPY` `-51.89%`, **50% shallower** than `EW_56` `-37.36%`). WFO Downside Capture = **`0.62`** vs `EW_56` / **`0.35`** vs `SPY`; OOS vs `EW_56` = `0.7014` (`+0.0014` above `0.7000`) | **`ITERATE`** *(99.8% met)* |
| **4. Pre-Tax & Taxable Growth** | `CAGR >= EW_56` (or within `1%` if volatility cut `>= 35%`) & After-Tax Sharpe `> EW_56` | Volatility cut **39% OOS / 51% WFO** (`8.12%` vs `16.41%`), **but CAGR trailed by `4.56%` OOS** (`4.56%` vs `9.12%`) and **`6.53%` WFO** (`6.47%` vs `13.00%`); After-Tax OOS SR `0.076` vs `0.391` | **`ITERATE`** |
| **5. Anti-Scalping & Holding Horizon** | Median hold `>= 5d`, Mean `>= 10d`, Turnover `<= 400%`, `Profit Factor >= 1.25`, `Expectancy >= +30 bps` | **Median Hold = `23d` WFO / `22d` OOS**, **Mean Hold = `41.5d` WFO / `37.5d` OOS**, **PF = `1.61` WFO / `1.27` OOS**, **Expectancy = `+162 bps` WFO / `+86 bps` OOS**; Turnover slightly high at **`429%` WFO / `495%` OOS** | **`ITERATE`** |
| **6. Next-Next-Day (`t+2`) Delay Resilience** | Retain `>= 75%` of Net Sharpe if every order is delayed an extra full trading day (`t+2` open) | **Full WFO Retention = `102.1%`** (`0.651` at `t+2` vs `0.637` at `t+1`—confirming slow multi-week alpha!); **OOS Retention = `60.4%`** (`0.061` vs `0.101` on near-zero excess Sharpe denominator) | **`ITERATE`** |
| **7. Double-Cost (`25 bps`) Friction Stress** | Stay above `0.55` OOS / `0.65` WFO Sharpe and beat `EW_56` at `25 bps` (`0.25%`) round-trip cost | At `25 bps` round-trip: **WFO SR = `0.555`** (`5.76%` CAGR), **OOS SR = `0.012`** (`3.79%` CAGR)—remains positive in absolute dollars (`126 bps` WFO breakeven), but below `EW_56` | **`REJECT`** |
| **8. Survivorship & Adversarial Delisting Stress** | 71-stock expanded pool drop `<= 25%`; 1,000-trial `-60%` Delisting MC retains `>= 80%` Sharpe & `p95 MaxDD < 25%` | **71-Stock WFO SR drop = only `10.9%`** (`0.637 -> 0.568`, MaxDD `-19.68%` vs `EW_71` `-40.08%`); **Delisting MC Median Retention = `93.4%`** (`0.596` SR) with **`p95` worst MaxDD = `-20.94%`** (`< 25%` PASS!). *(Trails passive `EW_71` `0.673` SR)* | **`ITERATE`** |
| **9. Statistical Honesty (`DSR`, `PBO`, `SPA` & Breadth)** | `DSR >= 0.95`, `PBO <= 0.30`, `SPA p <= 0.05`, `>= 150` WFO / `>= 35` OOS trades across `>= 25` stocks, Top-1 `< 15%` | **`DSR (WFO) = 0.968` (PASS)**, **`PBO = 0.2997` (PASS)**, **`2,541` WFO / `729` OOS episodes across all `56` stocks (PASS)**, **Top-1 stock `MCD` = `3.94%` of P&L (PASS)**; **`Hansen SPA p = 1.000` (FAIL vs `EW_56`)** | **`ITERATE`** |

**Overall Verdict:** **`REJECT`** (`3 REJECT`, `6 ITERATE`). Every anti-overfitting, crash-protection, holding-period, diversification, and survivorship defense worked as designed, **but active tactical rotation failed the core economic test: beating low-cost Buy-and-Hold in net risk-adjusted and after-tax wealth.**

---

## 3. Head-to-Head Comparison vs. Simple Buy-and-Hold

The most important question any everyday investor asks is:
> *"What if I didn't run any bot at all—and instead just put \$10,000 (or \$100,000) into `SPY`, `NOBL`, all 56 blue-chips equally (`EW_56`), or 6 classic dividend stocks (`KO, PEP, PG, JNJ, WMT, MCD`) and went to the beach?"*

![Equity Curves vs. Passive Buy-and-Hold (2008–2026 & Vaulted 2022–2026)](figures/equity_curves_vs_buy_and_hold.png)

### Table 3A — Untouched `Final-OOS (2022-01-03 → 2026-12-08)` (`4.93` Years, High Interest-Rate Era)

| Strategy / Benchmark | Plain-English Description | Pre-Tax CAGR | After-Tax CAGR | Sharpe (vs T-Bills) | Sortino | Worst Drop (`MaxDD`) | Longest Recovery | \$10,000 IBKR Ending \$ | IBKR Fees Paid \$ | Orders Placed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B0_Anchor6_BH`** | Buy & hold `KO, PEP, PG, JNJ, WMT, MCD` | **10.51%** | **8.73%** | **0.501** | **0.732** | -14.19% | **8.1 mo** | **\$15,956.31** | **\$4.03** | 10 |
| **`B0_SPY_TR`** | Buy & hold S&P 500 ETF (`SPY`) | 10.14% | 8.54% | 0.413 | 0.591 | -24.77% | 23.2 mo | \$15,805.58 | **\$1.81** | 4 |
| **`B1_EW56_TR`** | Equal-weight all 56 blue-chips (passive) | 9.12% | 7.72% | 0.420 | 0.609 | -14.46% | 14.5 mo | \$15,116.44 | \$24.46 | 67 |
| **`B2_VT_EW56`** | `EW_56` + simple 10% volatility throttle | 7.41% | 5.47% | 0.365 | 0.523 | -10.49% | 14.6 mo | \$14,532.28 | \$30.60 | 84 |
| **`B0_NOBL_TR`** | S&P 500 Dividend Aristocrats ETF (`NOBL`) | 6.51% | 5.33% | 0.234 | 0.336 | -17.92% | 18.3 mo | \$13,388.03 | \$2.54 | 4 |
| **`T1C_DualMom_VolTarget`** *(Best Active CAGR)* | 6–12m trend winners + bear cash switch | **6.76%** | **5.11%** | **0.289** | **0.405** | -11.63% | 13.9 mo | \$13,168.80 | \$303.53 | 839 |
| **`T2A_GBDT_CSRank`** *(Best Active ML)* | GPU `XGBoost`+`LightGBM`+`CatBoost` ranker | 6.31% | 4.50% | 0.251 | 0.358 | -10.82% | 15.3 mo | **\$13,207.69** | \$641.63 | 1,761 |
| **`T3B_CrossStock_PeerAttn`** *(Lowest Risk)* | 5-seed RTX 5090 Peer-Attention + Cash net | 5.62% | 4.05% | 0.250 | 0.356 | **-7.90%** | 11.6 mo | \$12,637.35 | \$444.70 | 1,217 |
| **`T5_Orthogonal_Ensemble`** *(Frozen Champion)* | Frozen 3-sleeve blend (`40% T1D / 30% T1A / 30% T3A`) | 4.56% | 3.35% | 0.101 | 0.143 | -11.85% | 25.8 mo | \$12,131.79 | \$384.82 | 1,063 |

### Table 3B — Full 19-Year Expanding Walk-Forward (`2008-01-02 → 2026-12-08`, Including 2008 Crash & 2020 COVID)

| Strategy / Benchmark | Pre-Tax CAGR | After-Tax CAGR | Sharpe | Sortino | Ulcer Index | UPI | Worst Drop (`MaxDD`) | \$100k Institutional End \$ | \$10,000 IBKR Ending \$ | \$10k Worst Drop \$ | IBKR Fees \$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`B1_EW56_TR`** *(Passive 56 Equal-Weight)* | **13.00%** | **11.41%** | 0.741 | 1.063 | 6.21% | 1.860 | -37.36% | **\$1,011,278** | **\$67,569.32** | -\$10,074.80 | \$36.84 |
| **`B0_SPY_TR`** *(S&P 500 Buy & Hold)* | 10.85% | 8.87% | 0.549 | 0.773 | 11.34% | 0.830 | -51.89% | \$703,277 | \$57,161.05 | -\$7,994.90 | **\$5.51** |
| **`B0_Anchor6_BH`** *(6-Stock Dividend Basket)* | 10.58% | 8.32% | 0.657 | 0.953 | 6.29% | 1.451 | -29.21% | \$670,690 | \$51,928.44 | -\$6,072.08 | \$9.97 |
| **`B2_VT_EW56`** *(Vol-Targeted `EW_56`)* | 9.91% | 7.38% | **0.860** | **1.214** | 3.86% | **2.196** | **-14.07%** | \$598,683 | \$47,557.38 | -\$5,784.68 | \$65.76 |
| **`T3A_Compact_TCN_GRU`** *(Best Active WFO)* | **9.66%** | **6.87%** | **0.781** | **1.099** | 5.47% | 1.502 | -15.04% | \$573,453 | **\$55,667.94** | -\$6,761.83 | \$2,311.15 |
| **`T2A_GBDT_CSRank`** *(GPU Tree Ensemble)* | 8.54% | 6.11% | 0.697 | 0.974 | 5.84% | 1.215 | -18.03% | \$472,010 | \$43,744.79 | -\$4,550.75 | \$2,544.18 |
| **`T1C_DualMom_VolTarget`** *(Simple Dual Mom)* | 8.06% | 6.21% | 0.644 | 0.894 | 7.71% | 0.858 | -25.84% | \$433,892 | \$39,179.19 | -\$3,979.25 | \$1,146.76 |
| **`T3B_CrossStock_PeerAttn`** *(Lowest Ulcer)* | 6.68% | 4.72% | 0.751 | 1.075 | **3.31%** | 1.581 | -14.35% | \$339,900 | \$31,200.27 | -\$2,962.43 | \$2,132.03 |
| **`T5_Orthogonal_Ensemble`** *(Frozen Champion)* | 6.47% | 4.68% | 0.637 | 0.890 | 5.75% | 0.874 | -18.73% | \$327,859 | \$26,987.54 | **-\$2,854.63** | \$2,127.38 |

### Honest Answer: Was Active Trading Worth the Effort, Fees, and Taxes?
**No—not as a 100% replacement for Buy-and-Hold.** Here are the three plain-English reasons why passive Buy-and-Hold won:
1. **Defensive Blue-Chips Already Have Built-In Safety:** Owning 56 profitable Dividend Aristocrats (`EW_56`) or 6 household staples (`KO, PEP, PG, JNJ, WMT, MCD`) *already* avoids speculative tech bubbles and compounds rising dividends (`13.00%/yr` over 19 years!). Sitting **34%–37% in cash** on average (`T5`) protected against crashes, but forfeited half of the steady upward compounding during bull years (`Upside Capture = 0.56` vs `EW_56`).
2. **Buying Short-Term Dips Stopped Working When Interest Rates Hit 5% (`2022–2026`):** From `2008` to `2021` (0% interest rates), whenever a staple or utility like `GIS`, `HRL`, `CLX`, or `NEE` dropped sharply over 5 days, institutional buyers stepped in and snapped it back up. In `2022–2026`, when Treasury bills paid `5%`, dividend stocks dropped because investors repriced them lower against bond yields—turning "oversold bounces" (`T1A` and `T1B`) into slow value traps (`0.012` and `-0.134` Sharpe). Because `T1A` held a `30%` weight inside `T5`, it dragged down the combined portfolio.
3. **Commissions & Short-Term Taxes Compound Against Small Accounts:** On a \$10,000 IBKR account, `B0_Anchor6_BH` paid **\$9.97 total commissions over 19 years** and **\$0 in ongoing capital-gains taxes** (deferring gains until retirement). By contrast, `T5` placed `5,839` orders, paying **\$2,127.38 in IBKR commissions** (`21.3%` of starting capital!) plus **32% short-term capital-gains taxes** every year on ~40-day holds.

---

## 4. Plain-Language Walkthrough of Every Experiment ("Why Each Idea Worked or Failed")

Every single model family below has its full daily equity curve, daily weights, closed trade list, \$10k IBKR statement, and `conclusion.md` saved permanently in `experiments/runs/`. Here is what each experiment did and **why it succeeded or failed** in plain language:

### Tier 1 — Simple, Transparent Rule Strategies (`Cycle 2`)
- **`T1A_MR_TrendFilter` (Buy Short-Term Pullbacks Inside Long-Term Uptrends):**
  - *How it works:* Only looks at stocks trading above their 200-day average (`SMA_200`), then buys up to 10 blue-chips that just had a sharp 2-to-20-day selloff (`RSI_2 < 15` or `BB_Z_20 < -1.5`), exiting as soon as the bounce recovers (`RSI_2 > 65`) or after 20 trading days.
  - *SEC Filing & Earnings-Gap Guard Ablation (`T1A_MR_NoFilingGuard`):* Skipping entries right around SEC `10-K`/`10-Q` earnings filings (`[-1, +1]` days) or `-6%` news shocks slightly reduced raw `2008–2021` Sharpe (`0.647 -> 0.615`) because some earnings dips snap back, **but improved `2018–2021` Validation MaxDD by `+2.13%` (`-16.64% -> -14.51%`) and improved \$10k IBKR net wealth (`\$11,957 -> \$12,244`)** by avoiding post-earnings gap knives.
  - *Why it struggled in `2022–2026`:* Earned `0.615` Sharpe (`5.30%` CAGR, `62.2%` win rate across `1,447` WFO trades) in `2008–2021`, **but dropped to `0.012` Sharpe (`3.80%` CAGR) in `2022–2026`**. Under `5%` interest rates, oversold dips in `GIS`, `TGT`, `HRL`, and `BF-B` kept drifting lower rather than snapping back—while sitting `51%` in cash missed big momentum runs in `LLY`, `WMT`, and `CAT`.
- **`T1B_PeerCluster_RV` (Switch From Overheated Stocks Into Lagging Industry Peers):**
  - *How it works:* Groups the 56 blue-chips into 10 peer clusters (e.g., Beverage/Snack Giants `KO, PEP, MDLZ, MNST`; Household Products `PG, CL, KMB, CLX,CHD`) and buys stocks lagging their own peer-cluster median by `> 1.25` standard deviations while avoiding stocks falling below `SMA_200`.
  - *Why it worked in `2008–2017` (`0.829` Sharpe) and failed in `2022–2026` (`-0.134` Sharpe, `2.56%` CAGR):* In calm markets, `KO` and `PEP` rubber-band tightly around each other. In `2022–2026`, GLP-1 weight-loss drugs (`LLY`), AI infrastructure (`IBM`, `CAT`, `ETN`/`EMR`), and retailer share shifts (`WMT` crushing `TGT`) created **permanent winners and losers inside the same cluster**—so selling cluster leaders to buy cluster laggards repeatedly sold winners (`WMT`, `LLY`) to buy laggards (`TGT`, `PFE`, `BMY`).
- **`T1C_DualMom_VolTarget` (Ride 6–12 Month Winners + Park in T-Bills During Bear Markets):**
  - *How it works:* Ranks stocks by 6-month and 12-month momentum (skipping the last month to avoid short-term whip-lash), holds the top 15 winners monthly, and shifts toward safe T-bills whenever the stock's own 12-month return trails T-bills or `SPY` drops below its 200-day trend.
  - *Why it was the **#1 active strategy in `2022–2026`** (`6.76%` CAGR, `0.289` Sharpe, `-11.63%` MaxDD, `1.93` WFO Profit Factor, `+311 bps` average profit per trade over `84.7d` average hold):* Because it rode multi-quarter fundamental winners (`LLY`, `CAH`, `WMT`, `CAT`, `COST`) with low turnover (`293%/yr` WFO) instead of fighting trends! Its main weakness was getting whipsawed during V-shaped bear-to-bull rebounds (`2009` and `April–June 2020`), giving it a `-25.84%` WFO MaxDD.
- **`T1D_ResidMom_LowVol` (Market-Neutral Smooth Trend Leaders):**
  - *How it works:* Strips out general S&P 500 beta over a rolling 252-day regression so it buys stocks steadily outperforming *on their own company merits* (`resid_mom_126` + `resid_mom_252`) rather than high-beta lottery tickets.
  - *Why it dominated `2018–2021` (`1.126` Sharpe, `13.14%` CAGR) and stalled in `2022–2026` (`0.102` Sharpe, `4.59%` CAGR):* Residual momentum excels when leadership rotates smoothly over 6–12 months (`2018–2021`), but suffered two sharp factor reversals in `2022` (energy spike vs staples) and `2023` (defensive unwind when bond yields hit `5%`).

> **Parameter-Plateau Audit (`\pm 20\%` Grid Check):** All four Tier 1 strategies passed our mandatory anti-curve-fitting plateau test (`>= 80%` worst-neighbor Sharpe retention across a 9-cell `\pm 20\%` parameter grid): **`T1A` = `92.4%`**, **`T1B` = `90.8%`**, **`T1C` = `87.4%`**, **`T1D` = `87.0%`**. None of our parameters sat on a fragile lucky spike.

![Tier 1 Parameter-Stability Heatmaps (±20% Neighborhood Grids)](figures/parameter_stability_heatmaps.png)

### Tier 2 — GPU Gradient-Boosted Decision Trees & Meta-Labeling (`Cycle 3`)
- **`T2A_GBDT_CSRank` (`XGBoost CUDA` + `LightGBM` + `CatBoost` Equal-Rank Ensemble):**
  - *How it works:* Tuned **once** on `2000–2017` Purged 5-Fold CV (`max_depth=5`, strong L2 regularization, `min_child_samples=250`) and retrained every January 1 (`2008–2026`, purging overlapping `H+1` label days before every boundary) to predict 20-day and 60-day cross-sectional stock ranks from all 39 technical, volatility, cross-sectional, macro, and SEC filing features.
  - *Why it was the **#2 active strategy in `2022–2026`** (`6.31%` CAGR, `0.251` Sharpe, `-10.82%` MaxDD, `\$13,207.69` on \$10k IBKR; and `8.54%` CAGR / `0.697` Sharpe over `2008–2026`):* Combining `XGBoost`, `LightGBM`, and `CatBoost` allowed non-linear interactions—for example, recognizing when a pullback is healthy inside low macro stress vs. dangerous when credit spreads (`BAA10Y`) and `VIX` widen. However, bi-weekly rank updates generated high turnover (`716%–900%/yr`), costing **\$641.63** in IBKR commissions on \$10k (`2022–2026`).
- **`T2B_MetaLabel_Filter` (Triple-Barrier Trade Veto Filter on `T1A`):**
  - *How it works:* Uses López de Prado's Triple-Barrier method (`+2.0x` daily volatility profit target vs `-1.5x` stop-loss over 20 days) so a tree classifier vetoes low-probability `T1A` dip entries (`prob_thresh = 0.578`).
  - *Why it had tiny risk (`-5.76%` OOS MaxDD, `-6.15%` WFO MaxDD) but failed to grow wealth (`3.67%` OOS CAGR, `-0.120` Sharpe):* The meta-labeler was *too picky*—it vetoed so many trades that the account sat **88.1% in T-bill cash**! Its stock picks had a `58.8%` WFO win rate, **but you cannot beat equities while 88% in cash.**

### Tier 3 — 5-Seed RTX 5090 Deep Learning (`Cycle 4`)
- **`T3A_Compact_TCN_GRU` (`14,049` Parameters, 5-Seed Ensemble `[42, 137, 256, 512, 1024]`):**
  - *How it works:* Reads each stock's trailing **60 trading days** of 16 normalized sequence features through causal dilated convolutions (`TCN`) + a `GRU` memory layer, predicting a multi-task blend of 20-day risk-adjusted rank and downside tail probability.
  - *Did GPU Deep Learning Beat Simple Rules?* **In `2008–2021`, YES—decisively:** `T3A` achieved **`1.020` stitched OOS Sharpe** (`10.74%` CAGR, `-14.59%` MaxDD) and remained the **#1 active strategy over the entire 19-year `2008–2026` WFO** (`9.66%` CAGR, **`0.781` Sharpe**, **`\$55,667.94`** on \$10k IBKR—nearly matching `SPY`'s \$57,161 with **71% less crash drawdown**: `-15.04%` vs `-51.89%`!). **However, in `2022–2026`, `T3A` cooled to `4.46%` CAGR (`0.091` Sharpe)** because 20-day sequence patterns trained predominantly on low-rate years (`2000–2021`) over-traded rate-driven reversals (`814%/yr` turnover, costing \$587.60 on \$10k IBKR).
- **`T3B_CrossStock_PeerAttn` (`35,274` Parameters, Variable-`N_t` Attention + Learnable `CASH` Token):**
  - *How it works:* Looks at **all `N_t` stocks simultaneously** on day `t` via multi-head self-attention (with **zero stock-ID embeddings**, so the exact frozen 56-stock network runs zero-shot on 55-stock jackknife and 71-stock survivorship pools!) and outputs portfolio weights plus a dynamic `CASH` allocation trained end-to-end to maximize **Sortino Ratio minus turnover penalty**.
  - *Why its risk control was remarkable:* Achieved the **lowest drawdown (`-7.90%` OOS, `-14.35%` WFO) and lowest Ulcer Index (`2.78%` OOS, `3.31%` WFO)** of any diversified equity strategy (`5.62%` OOS CAGR, `0.250` OOS Sharpe, `0.751` WFO Sharpe), holding `65.2%` average cash during `2022–2026` storms. Like `T2B`, its heavy cash shield preserved capital beautifully (`-\$1,002` max \$10k dip over 5 years) at the cost of upside growth.

### Tier 4 — Leak-Free Financial NLP (`ProsusAI/finbert`) & Foundation Time-Series AI (`Chronos`, `Cycle 5`)
- **`T4A_FinBERT_Overlay` (Pre-2019 `ProsusAI/finbert` Scoring Post-2020 SEC `10-K`/`10-Q` Filings):**
  - *Strict Anti-Leakage Setup:* Because modern LLMs memorized 2020–2024 stock outcomes during pretraining, we used `ProsusAI/finbert` (weights frozen in **2019**) strictly on `2020+` SEC filings, lagging every score until `filingDate + 1 NYSE trading day`.
  - *Why `2020–2021` Validation Looked Great (`0.964 -> 1.051` Sharpe, `+1.47%` CAGR) Before Failing on `2022–2026` (`-0.036` Sharpe, `3.06%` CAGR):* A classic real-world lesson in scientific validation! During COVID (`2020–2021`), upbeat vs. cautious quarterly `10-Q` filing language strongly separated reopening winners from supply-chain casualties. In `2022–2026`, boilerplate inflation/tariff warnings in `10-K`/`10-Q` filings caused `FinBERT` to penalize resilient blue-chips right before they rallied. Keeping `Final-OOS` locked caught this regime fragility cleanly!
- **`T4B_ChronosT5_VolSizer` (Zero-Shot `amazon/chronos-t5-small` Volatility Quantiles, Strictly `>= 2024-03-01`):**
  - *Strict Post-Release Test:* Evaluated strictly after `chronos-t5-small`'s February 2024 public release (`2024-03-01` → `2026-12-08`, `2.77` years, with all pre-release rows forced to `NaN`). Using `Chronos`'s 90th-percentile 20-day volatility forecast (`q90`) to trim high-uncertainty positions **reduced `T1D`'s worst drawdown from `-10.59%` to `-10.00%`** (and `-\$1,198 -> -\$1,071` on \$10k IBKR), though conservative sizing trimmed CAGR slightly (`7.23% -> 6.18%`).

### Tier 5 — Frozen Multi-Sleeve Champion (`T5_Orthogonal_Ensemble`, `Cycle 6`)
- *Why Sleeve Blending Reduced Risk (`-11.85%` OOS MaxDD) Yet Diluted Return (`4.56%` OOS CAGR):* As shown in the correlation matrix below, our three sleeves had genuinely low cross-correlations (`0.22` between `T1A` Mean Reversion and `T1D` Residual Momentum; `0.45` between `T1A` and `T3A` TCN-GRU). Blending them cut portfolio volatility to **`8.12%`**—half of `EW_56`'s `16.41%`! However, because each sleeve already held cash on uncertain days, averaging their weights left **`34.4%`–`37.4%` idle in cash** even before the 12% volatility cap, and allocating `30%` to `T1A` Mean Reversion diluted `T1D` and `T3A` during `2022–2026`.

![Active Return Correlation Matrix Across Sleeves (2008–2021 Pre-OOS)](figures/sleeve_correlation_matrix.png)

### Concrete Real-World Trade Examples From `T5_Orthogonal_Ensemble`

To see what the bot actually does in everyday terms (not scalping pennies, but holding blue-chips for weeks to a year), here are real closed trade episodes from `trades_episodes.csv`:

#### Top Winning Stock Episodes (Riding Smooth Blue-Chip Trends & Timely Pullbacks)
| Stock | Signal Date → Next-Open Fill | Exit Fill Date | Days Held | Avg Portfolio Weight | Net Stock Return (After Costs) | Portfolio Net Gain Contribution | Why the Bot Bought & Held It |
|---|---|---|---:|---:|---:|---:|---|
| **`JNJ`** *(Johnson & Johnson)* | `2025-06-02` → `2025-06-03` | `2026-06-30` | **269 days** (~13 mo) | 3.41% *(peak 8.65%)* | **+71.32%** | **+2.43%** | Bought steady healthcare relative-strength breakout (`T1D` + `T3A`) and held over a full year as `JNJ` rerated sharply higher. |
| **`CAT`** *(Caterpillar)* | `2025-09-02` → `2025-09-03` | `2026-02-03` | **105 days** (~5 mo) | 2.52% | **+66.76%** | **+1.68%** | Industrial infrastructure leader flagged simultaneously by 6–12m residual momentum (`T1D`) and 60-day `TCN-GRU` sequence momentum (`T3A`). |
| **`COST`** *(Costco)* | `2023-08-21` → `2023-08-22` | `2024-06-04` | **197 days** (~9.5 mo) | 2.51% *(peak 5.78%)* | **+54.69%** | **+1.37%** | Entered on an August 2023 pullback inside `COST`'s dominant long-term uptrend (`T1A`), then handed off seamlessly to trend sleeves (`T1D` + `T3A`). |
| **`LLY`** *(Eli Lilly)* | `2018-07-02` → `2018-07-03` | `2019-03-04` | **166 days** (~8 mo) | 3.67% *(peak 5.65%)* | **+54.38%** | **+1.99%** | Classic low-beta pharma breakout captured cleanly across two quarterly earnings cycles. |
| **`CTAS`** *(Cintas)* | `2023-10-02` → `2023-10-03` | `2025-01-03` | **315 days** (~15 mo) | 2.66% | **+53.16%** | **+1.41%** | Held over a full year—qualifying for favorable 15% long-term capital-gains tax treatment while compounding steadily. |
| **`HRL`** *(Hormel Foods)* | `2010-07-01` → `2010-07-02` | `2011-07-05` | **253 days** (~12 mo) | 3.10% *(peak 7.15%)* | **+48.89%** | **+1.52%** | Post-2009 defensive consumer-staples compounder held calmly for an entire year. |

#### Worst Losing Stock Episodes (And How Position Caps Contained Every Single One `< -0.62%` of Account Value)
| Stock | Signal Date → Next-Open Fill | Exit Fill Date | Days Held | Avg Portfolio Weight | Net Stock Return | Portfolio Net Loss Impact | Plain-English Lesson ("Why It Lost Money") |
|---|---|---|---:|---:|---:|---:|---|
| **`ATO`** *(Atmos Energy)* | `2008-09-02` → `2008-09-03` | `2008-10-10` | 27 days | 2.39% | -22.74% | **-0.54%** | Caught in the September–October 2008 Lehman Brothers forced-liquidation wave before `SMA_200` / vol-target rotated `61%` of the account to T-bills. |
| **`IBM`** | `2026-07-01` → `2026-07-02` | `2026-07-14` | 7 days | 2.27% | -20.13% | **-0.46%** | Sharp July 2026 enterprise-tech air pocket; exited promptly once trend & dip guards tripped, costing less than half a percent of portfolio NAV. |
| **`EMR`** *(Emerson Electric)* | `2020-02-28` → `2020-03-02` | `2020-03-10` | 6 days | 1.90% | -18.71% | **-0.35%** | Bought an initial late-Feb 2020 dip right as COVID lockdowns accelerated; exited after the 5-day minimum hold before the worst mid-March crash days. |
| **`JNJ`** *(Johnson & Johnson)* | `2008-08-01` → `2008-08-04` | `2008-10-10` | 48 days | 3.36% | -18.30% | **-0.62%** | Defensive healthcare held up until October 2008 panic selling hit every stock simultaneously; capped at just `-0.62%` total portfolio damage. |
| **`SYY`** *(Sysco)* | `2026-03-09` → `2026-03-10` | `2026-03-31` | 15 days | 2.40% | -17.96% | **-0.43%** | `T1A` bought an oversold pullback that kept sliding on food-service margin worries and exited cleanly at its 15–20 day time stop. |
| **`GPC`** *(Genuine Parts)* | `2024-10-01` → `2024-10-02` | `2024-10-23` | 15 days | 1.66% | -17.91% | **-0.30%** | Auto-parts earnings guidance cut mid-hold; strict `1.66%` sizing meant a `-18%` single-stock drop cost only **\$30 on a \$10,000 account**! |

---

## 5. Intuitive Risk, Crash Protection, Market Regimes & "Fallen Blue-Chip" Audit

![Underwater Drawdowns in Both Percent (%) and Dollars ($) on $10,000 IBKR](figures/underwater_drawdowns_pct_and_usd.png)

### Worst Account Drops (Both `%` and `\$`) & Safe Cash Shield
- **On a \$10,000 IBKR Account (`2022–2026`):** Your worst peak-to-trough drop with `T5` was **-\$1,042.30 (-10.34%)** vs. **-\$2,465.56 (-24.66%)** in `SPY` and **-\$1,738.93 (-14.01%)** in `Anchor6`. The bot kept `>= 20%` of your account in safe T-bills (`SHV`) on **74.3% of trading days** (`34.4%` average cash).
- **Over 19 Years Including 2008 & COVID (`2008–2026`):** On \$100,000 institutional capital, `T5`'s worst percentage drop was **-18.73%** (`36.5 months` max recovery) vs. **-51.89%** (`39.8 months`) for `SPY` and **-37.36%** (`18.9 months`) for `EW_56`. On a \$10,000 IBKR account starting Jan 2008 right before the Global Financial Crisis, `T5` never lost more than **-\$1,051 (-10.35%)** in 2008, whereas `SPY` cut a \$10,000 account nearly in half!

### Performance Across 6 Distinct Market Regimes (`Full WFO 2008–2026` & `Final-OOS 2022–2026`)

| Market Regime (Lagged Strictly to `t-1` Close) | WFO Days | `T5` WFO Ann. Return | `T5` WFO Sharpe | `EW_56` WFO Sharpe | `T5` WFO Avg Cash | OOS Days | `T5` OOS Ann. Return | `T5` OOS Avg Cash | Plain-English Behavior |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **1. Bull Market (`SPY > SMA_200`)** | 3,743 | **+8.18%** | **0.854** | 0.960 | 31.0% | 956 | +5.40% | 29.0% | Participates steadily (`-12.45%` sub-period MaxDD), trailing `EW_56` due to `~30%` cash reserve. |
| **2. Bear Market (`SPY <= SMA_200`)** | 1,021 | **+0.49%** | -0.048 | 0.599 | **61.0%** | 282 | **+1.85%** | **52.6%** | Shifts **53%–61% into T-bills**, staying **positive in raw dollars** during bear markets (`-5.89%` OOS sub-DD)! |
| **3. Calm Market (`VIX < 15`)** | 1,454 | +4.64% | 0.515 | 0.731 | 25.5% | 276 | +2.41% | 22.4% | Most invested (`75%–78%` stocks), though narrow mega-cap tech rallies in calm `2023–2024` left staples flat. |
| **4. Panic / Crisis (`VIX >= 25`)** | 862 | **+2.54%** | 0.229 | 0.746 | **64.7%** | 180 | **+4.57%** | **50.2%** | Automatically raises T-bill shield to **50%–65%**, earning `+2.5%` to `+4.6%/yr` while markets panic. |
| **5. Surging Bond Yields (`10Y +50 bps / 63d`)** | 600 | +6.86% | 0.671 | 0.976 | 40.8% | 267 | +2.71% | 40.4% | Cuts rate-sensitive utility/staple exposure when 10-year Treasury yields spike rapidly. |
| **6. Falling / Stable Bond Yields** | 4,164 | +6.43% | 0.633 | 0.712 | 36.9% | 971 | +5.10% | 32.8% | Core steady-state compounding environment. |

### Execution Delay (`t+2`), Fee Sweep (`0–25 bps`), `0%` Cash-Rate Diagnosis & Jackknife

![Transaction Cost Sweep & Execution Delay Sensitivity](figures/cost_and_delay_sensitivity.png)

1. **What If You Miss Next Morning's Open by a Full Day (`t+2` Open Fill)?** Over `2008–2026`, delaying every trade by an extra full day (`t+2` open) retained **102.1% of Sharpe** (`0.651` vs `0.637`). Why? Because the bot's median holding period is **23 trading days** (~1 calendar month), not fleeting 5-minute or 1-day microstructure glitches.
2. **Why Did Excess Sharpe Drop From `0.637` (`2008–2026`) to `0.101` (`2022–2026`)? (`0%` Cash-Rate Diagnostic):** When we recompute Sharpe against a `0%` cash rate (`zero_cash_oos_sharpe`), `T5`'s `2022–2026` Sharpe is **`0.420`** (`0.753` over `2008–2026`). In other words, the bot still made steady low-volatility positive returns (`4.56%/yr`), **but when risk-free 3-month Treasury bills pay `4.5%–5.3%` with zero risk, earning `4.56%` produces almost zero excess Sharpe (`0.101`) above T-bills!**
3. **56-Stock Leave-One-Out Jackknife:** Dropping each of the 56 stocks one at a time moved Full WFO Sharpe strictly within **`[0.615, 0.665]`** (median `0.638`; worst single stock dropped = `CAH`). Zero single-stock dependency.

### How Well Did the Bot Avoid "Fallen Blue-Chips" (`71-Stock` Survivorship Pool + `1,000` Delisting Crashes)?
Critics rightly ask: *"Did your backtest only look safe because today's Dividend Aristocrats are winners, ignoring former blue-chips like `GE`, `Intel`, `AT&T`, `3M`, `VF Corp`, `Boeing`, or `Xerox` that crashed or cut their dividends?"*

We tested the **exact frozen `T5` model** on an expanded **71-stock survivorship stress pool** (adding 15 fallen/ex-Aristocrat/laggard blue-chips including `MMM`, `T`, `VFC`, `GE`, `INTC`, `PFE`, `BMY`, `CVS`, `BA`, `XRX`, `WBA`, `LEG`, `UGI`, `LUMN`, `PARA`). **WFO Sharpe dropped only `10.9%` (`0.637 -> 0.568`, MaxDD `-19.68%` vs `-40.08%` for `EW_71`), and `2022–2026` OOS Sharpe actually rose (`0.101 -> 0.145`)!** Here is the exact audit of the 10 headline fallen blue-chips inside `T5` (`2008–2026`):

| Fallen / Troubled Blue-Chip | What Happened to the Company | Bot Avg Portfolio Weight | % of Days Held | Closed Episodes | Net Portfolio P&L Impact | How the Bot Handled It |
|---|---|---:|---:|---:|---:|---|
| **`XRX`** *(Xerox)* | Secular print collapse (`-85%+` multi-year decline) | **0.32%** | 12.9% | 30 | -0.90% | Sidestepped **87.1% of all trading days** via `SMA_200` and negative residual momentum! |
| **`VFC`** *(VF Corp)* | Dividend cut & `-80%` post-2021 retail collapse | **0.46%** | 19.5% | 31 | **+1.26%** | Made money during `VFC`'s `2010–2019` growth years, then stayed completely out during its `2022–2024` collapse! |
| **`INTC`** *(Intel)* | Chip manufacturing delays & dividend suspension | **0.45%** | 18.1% | 47 | **+2.56%** | Held only during confirmed uptrends (`18%` of days), avoiding its `2021–2024` breakdown. |
| **`BA`** *(Boeing)* | 737 MAX groundings, COVID & 2024 quality crisis | **0.57%** | 22.3% | 42 | **+2.19%** | Captured `2013–2018` industrial boom and avoided prolonged post-2019 downtrends. |
| **`GE`** *(General Electric)* | `2008` & `2017–2018` industrial breakup crisis, `2023+` turnaround | **0.67%** | 25.3% | 32 | **+1.32%** | Avoided the `2017–2018` collapse below `SMA_200`, then re-entered during `GE`'s `2023–2026` aerospace surge! |
| **`MMM`** *(3M)* | Litigation overhang & dividend reset | **0.73%** | 30.9% | 43 | **+0.59%** | Trimmed exposure automatically throughout `2021–2023` downtrend. |
| **`CVS`** *(CVS Health)* | Pharmacy reimbursement & Aetna margin squeeze | **0.72%** | 29.0% | 42 | -0.02% | Essentially flat (`-2 bps` over 19 years). |
| **`PFE`** *(Pfizer)* | Post-COVID vaccine revenue cliff (`2022–2025`) | **0.78%** | 30.3% | 52 | **+0.55%** | Captured `2021` surge, exited as `SMA_200` rolled over in early `2023`. |
| **`BMY`** *(Bristol-Myers)* | Patent-cliff valuation slide | **0.77%** | 29.3% | 46 | **+1.08%** | Net positive across 19 years. |
| **`T`** *(AT&T)* | Debt load, media spinoff & dividend cut | **1.12%** | 44.9% | 46 | -0.23% | Contained to `-0.23%` cumulative drag over 19 years. |

Furthermore, across **1,000 Adversarial Delisting Monte Carlo trials** (injecting `3` surprise **`-60%` overnight terminal crash events** per run, weighted `3x` toward our worst-performing and highest-volatility holdings), `T5` retained **93.4% of its median WFO Sharpe (`0.596`)** and capped 95th-percentile worst drawdown at **`-20.94%`** (`< 25%` gate passed!).

---

## 6. Real \$10,000.00 USD Interactive Brokers (`IBKR Pro`) Account Walkthrough

To eliminate unrealistic "frictionless institutional math," we simulated an exact **\$10,000.00 USD `IBKR Pro` account** tracking split-adjusted share counts, exact `IBKR Pro` per-share commissions (`\$0.0035/sh`, `\$0.35` minimum ticket, `1%` cap + SEC/FINRA fees), half-spread + square-root market-impact slippage, overnight ex-dividend cash payouts, `\$250` minimum rebalance tickets, `SHV` Treasury-ETF cash sweeps (`3 bps` expense ratio), and annual IRS taxes (`32%` short-term gains, `15%` long-term gains & qualified dividends, `32%` interest tax).

### Why Account Setup Matters Huge on \$10,000 (4-Mode `IBKR Pro` Comparison)

| IBKR Account Configuration (`T5_Orthogonal_Ensemble`) | Fresh `2022–2026` Ending \$ | `2022–2026` IBKR Fees \$ | `2022–2026` Cash Interest \$ | Full `2008–2026` Ending \$ | `2008–2026` IBKR Fees \$ | Plain-English Lesson for a \$10k Trader |
|---|---:|---:|---:|---:|---:|---|
| **1. `IBKR Pro Tiered` (`\$0.35` min) + Fractional + `SHV` T-Bill Sweep** *(Recommended Setup)* | **\$12,131.79** | **\$384.82** | **\$948.96** | **\$26,987.54** | **\$2,127.38** | Best active \$10k setup: `\$0.35` min ticket + sweeping idle cash into `SHV`/`SGOV` saves **\$1,046–\$6,163**! |
| **2. `IBKR Pro Tiered` + Fractional + Raw IBKR `0%` Cash** *(No `SHV` Sweep)* | \$11,086.04 | \$302.83 | **\$0.00** | \$25,394.33 | \$1,845.88 | **IBKR pays `0.00%` interest on your first \$10,000 of raw cash!** Leaving ~34% cash un-swept cost **\$1,045.75** in `2022–2026` alone! |
| **3. `IBKR Pro Fixed` (`\$1.00` min) + Fractional + `SHV` Sweep** | \$11,305.74 | **\$1,005.00** | \$923.24 | \$20,824.74 | **\$5,576.00** | **Never select `IBKR Fixed` on a \$10k account!** Paying `\$1.00` instead of `\$0.35` per order burned **\$5,576** (over half your starting account!). |
| **4. `IBKR Pro Tiered` + Whole Shares Only + `SHV` Sweep** | \$11,671.27 | \$271.58 | \$1,267.81 | \$24,281.90 | \$1,624.95 | High-priced blue-chips (`LLY ~\$800`, `COST ~\$900`, `SHW ~\$350`) leave extra uninvested cash rounding down to whole shares. *(At **\$100,000** whole shares, CAGR is `6.42%` vs `6.47%` continuous—only `0.05%/yr` rounding gap!)* |

### Table 6A — Fresh \$10,000.00 `IBKR Pro Tiered + SHV` Year-by-Year Statement (`Final-OOS 2022–2026`)

| Year | Starting \$ | Ending \$ (Pre-Tax) | Annual Return % | Stock Price P&L \$ | Cash Dividends \$ | Exact IBKR Commissions \$ | Slippage \$ | `SHV` T-Bill Interest \$ | Est. Annual Tax \$ | Post-Tax Ending \$ | Worst Intra-Year Dip \$ (`%`) | Orders |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2022** | \$10,000.00 | \$9,760.99 | -2.39% | -\$345.06 | \$88.73 | \$89.52 | \$23.82 | \$130.65 | \$47.33 | \$9,713.66 | -\$663.36 (-6.62%) | 247 |
| **2023** | \$9,760.99 | \$9,526.33 | -2.40% | -\$506.75 | \$138.65 | \$69.79 | \$17.51 | \$220.75 | \$77.94 | \$9,401.06 | -\$1,042.30 (-10.34%) | 193 |
| **2024** | \$9,526.33 | \$9,848.97 | +3.39% | +\$32.22 | \$128.12 | \$59.58 | \$14.89 | \$236.76 | \$79.88 | \$9,643.82 | -\$457.90 (-4.46%) | 165 |
| **2025** | \$9,848.97 | \$10,003.00 | +1.56% | -\$64.56 | \$109.02 | \$69.41 | \$18.43 | \$197.41 | \$67.00 | \$9,730.85 | -\$509.88 (-4.95%) | 192 |
| **2026** *(to Dec 8)* | \$10,003.00 | **\$12,131.79** | **+21.28%** | +\$1,955.64 | \$132.11 | \$96.52 | \$25.84 | \$163.39 | \$248.87 | **\$11,610.77** | -\$494.70 (-4.29%) | 266 |
| **Total / Summary** | **\$10,000.00** | **\$12,131.79** | **+4.00%/yr** | **+\$1,071.49** | **\$596.63** | **\$384.82** | **\$100.49** | **\$948.96** | **\$521.02** | **\$11,610.77** | **-\$1,042.30 (-10.34%)** | **1,063** |

### Table 6B — Full 19-Year \$10,000.00 `IBKR Pro Tiered + SHV` Year-by-Year Statement (`2008–2026`)

| Year | Starting \$ | Ending \$ (Pre-Tax) | Annual Return % | Stock Price P&L \$ | Cash Dividends \$ | Exact IBKR Commissions \$ | Slippage \$ | `SHV` T-Bill Interest \$ | Est. Annual Tax \$ | Post-Tax Ending \$ | Worst Intra-Year Dip \$ (`%`) | Orders |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **2008** *(GFC Crash)* | \$10,000.00 | \$9,145.16 | -8.55% | -\$904.67 | \$56.39 | \$62.11 | \$17.87 | \$73.41 | \$27.77 | \$9,117.39 | -\$1,051.08 (-10.35%) | 169 |
| **2009** | \$9,145.16 | \$9,179.76 | +0.38% | +\$16.98 | \$57.12 | \$36.36 | \$8.30 | \$5.17 | \$11.52 | \$9,140.47 | -\$506.13 (-5.53%) | 99 |
| **2010** | \$9,179.76 | \$9,889.39 | +7.73% | +\$630.16 | \$143.72 | \$53.57 | \$13.35 | \$2.66 | \$26.51 | \$9,823.59 | -\$403.00 (-4.25%) | 146 |
| **2011** | \$9,889.39 | \$10,010.63 | +1.23% | +\$83.40 | \$110.23 | \$57.74 | \$15.02 | \$0.36 | \$19.93 | \$9,924.90 | -\$638.77 (-6.10%) | 157 |
| **2012** | \$10,010.63 | \$10,685.98 | +6.75% | +\$593.59 | \$161.71 | \$64.52 | \$15.76 | \$0.33 | \$29.19 | \$10,571.06 | -\$295.32 (-2.80%) | 177 |
| **2013** | \$10,685.98 | \$12,616.09 | +18.06% | +\$1,804.19 | \$210.73 | \$67.95 | \$16.93 | \$0.06 | \$497.81 | \$12,003.37 | -\$479.20 (-4.02%) | 187 |
| **2014** | \$12,616.09 | \$13,808.87 | +9.45% | +\$1,114.97 | \$212.71 | \$106.41 | \$28.48 | \$0.00 | \$328.11 | \$12,868.03 | -\$513.96 (-3.88%) | 293 |
| **2015** | \$13,808.87 | \$13,856.72 | +0.35% | -\$14.88 | \$210.23 | \$116.14 | \$32.07 | \$0.71 | \$74.79 | \$12,841.09 | -\$1,003.77 (-7.10%) | 320 |
| **2016** | \$13,856.72 | \$14,068.14 | +1.53% | +\$151.42 | \$197.91 | \$117.68 | \$32.32 | \$12.09 | \$38.53 | \$13,013.99 | -\$887.26 (-6.05%) | 324 |
| **2017** | \$14,068.14 | \$16,000.17 | +13.73% | +\$1,724.56 | \$304.95 | \$100.75 | \$26.70 | \$29.98 | \$423.60 | \$14,522.42 | -\$312.21 (-2.12%) | 278 |
| **2018** | \$16,000.17 | \$16,692.08 | +4.32% | +\$535.14 | \$244.99 | \$148.57 | \$42.43 | \$102.78 | \$244.08 | \$14,970.25 | -\$1,410.22 (-8.53%) | 409 |
| **2019** | \$16,692.08 | \$20,334.21 | +21.82% | +\$3,417.27 | \$316.33 | \$143.16 | \$47.18 | \$98.86 | \$1,085.57 | \$17,526.80 | -\$568.98 (-3.11%) | 394 |
| **2020** *(COVID Crash)* | \$20,334.21 | \$19,565.21 | -3.78% | -\$787.29 | \$189.77 | \$137.14 | \$48.16 | \$13.82 | \$37.48 | \$16,720.33 | -\$2,638.04 (-12.55%) | 376 |
| **2021** | \$19,565.21 | \$22,254.28 | +13.74% | +\$2,544.94 | \$347.18 | \$149.97 | \$53.08 | \$0.00 | \$588.19 | \$18,821.21 | -\$962.22 (-4.56%) | 412 |
| **2022** *(Rate Shock)* | \$22,254.28 | \$21,223.96 | -4.63% | -\$1,302.13 | \$285.35 | \$170.47 | \$69.43 | \$226.35 | \$105.69 | \$17,685.20 | -\$2,019.39 (-9.05%) | 467 |
| **2023** | \$21,223.96 | \$21,041.15 | -0.86% | -\$684.36 | \$390.82 | \$146.53 | \$55.51 | \$312.77 | \$145.41 | \$17,356.98 | -\$2,480.06 (-11.30%) | 403 |
| **2024** | \$21,041.15 | \$22,463.97 | +6.76% | +\$910.03 | \$449.44 | \$132.61 | \$52.58 | \$248.55 | \$140.55 | \$18,639.25 | -\$1,609.71 (-6.70%) | 365 |
| **2025** | \$22,463.97 | \$22,425.42 | -0.17% | -\$444.55 | \$315.55 | \$157.50 | \$64.74 | \$312.69 | \$131.84 | \$18,468.85 | -\$1,454.92 (-6.19%) | 432 |
| **2026** *(to Dec 8)* | \$22,425.42 | **\$26,987.54** | **+20.34%** | +\$4,153.23 | \$348.05 | \$158.20 | \$74.01 | \$293.05 | \$700.16 | **\$22,330.82** | -\$1,542.55 (-5.88%) | 431 |
| **19-Yr Total** | **\$10,000.00** | **\$26,987.54** | **+5.38%/yr** | **+\$13,544.96** | **\$4,553.18** | **\$2,127.38** | **\$713.92** | **\$1,733.64** | **\$4,656.73** | **\$22,330.82** | **-\$2,854.63 (-14.83%)** | **5,839** |

---

## 7. Concrete Next Step — Plain-English Improvement Plan (`Phase 2.5 Core-Satellite Redesign`)

Because our verdict on the standalone active spec is **`REJECT`**, we **do not** proceed to live IBKR trading with the current 429%-turnover standalone model, and we **do not** peek at `2022–2026` to cherry-pick parameters. Instead, Phase 2 revealed **four clear structural lessons** that point directly to how a blue-chip investor can combine passive compounding with crash protection:

1. **Never Replace a Compounding Blue-Chip Core With `37%` Permanent Idle Cash (`Core-Satellite` Fix):**
   - Instead of trading 100% of the account tactically (which held `37%` average cash and gave up half of bull-market gains), lock **75%–80% of capital permanently in passive Buy-and-Hold** (`NOBL` ETF or the low-fee `Anchor6` / top-20 Dividend Aristocrat basket, paying `< \$10/yr` in IBKR commissions and `\$0` short-term capital-gains tax).
2. **Retire Standalone Short-Term Mean Reversion (`T1A` / `T1B`) in Favor of Multi-Quarter Dual/Cross-Sectional Momentum (`T1C` / `T2A`) + Regime Hedge (`T3B`):**
   - Short-term dip-buying (`T1A`, `T1B`) broke down under `5%` interest rates and generated heavy short-term tax and ticket drag. By contrast, `T1C_DualMom_VolTarget` (`+311 bps` expectancy, `85d` mean hold) and `T3B_CrossStock_PeerAttn` (`-7.90%` OOS MaxDD) proved far more durable.
3. **Cut Annual Turnover Below `80%/yr` (`<= 40` Orders/Year on \$10,000 IBKR):**
   - Rebalancing only the **20%–25% active satellite sleeve quarterly** (or only when `SPY < SMA_200` / `VIX >= 25` triggers a defensive shift into `SHV` Treasury bills) slashes \$10,000 IBKR commissions from **~\$110/year down to `< \$15/year`** and shifts gains from **32% short-term tax** to **15% long-term capital-gains tax** (`> 365` days).
4. **Enforce a Fresh Forward/Paper Holdout Since `2022–2026` Has Now Been Viewed Once:**
   - Because `2022-01-03 → 2026-12-08` has now been unlocked once, any redesigned Phase 2.5 strategy **must** be validated prospectively via **90–180 days of live zero-dollar `IBKR Paper Trading` (`scripts/generate_daily_signals.py`)** rather than claiming `2022–2026` as untouched OOS again.

### Operational Readiness Preserved on Disk
Even though we recommend holding off on live capital deployment, the complete production-grade software stack is tested, frozen, and archived on disk for inspection or paper-mode tracking anytime:
- **Frozen Champion Package:** `models/champion/champion_strategy.pkl`, `models/champion/champion_metadata.json`, `configs/strategies/tier5_champion_frozen.yaml`
- **Next-Open Signal Generator CLI:** `scripts/generate_daily_signals.py --dry-run` (verified exit code `0`, `56/56` tickers checked, outputting `models/champion/latest_dry_run_signals.json`)
- **251 Permanent Experiment Archives:** `experiments/runs/<run_id>/` + `experiments/all_experiments_leaderboard.csv` + `experiments/all_experiments_catalog.md`
- **Automated Anti-Leakage & Dual-Ledger Test Suite:** `tests/test_anti_leakage_and_accounting.py` (`7/7` passing inside `good-game`)
