# 04 — Cash-Flow Validation Metrics, IBKR Pro Execution Optimization & Three-Lens Tax Accounting

**Project:** `good-game` Track B (`research/smart_dca_hold/`)  
**Scope:** Exact mathematical specifications for external cash-flow ledgers (**Track A** & **Track B**), money-weighted vs. time-weighted evaluation metrics, `IBKR Pro Tiered` ticket & `SHV` cash-sweep optimization, **Three-Lens Tax Accounting** (Pre-Tax, US Retail Taxable, and **European `W-8BEN` / Lithuanian *Investicinė sąskaita***), and binding **Occam's Razor Go / Iterate / Reject** promotion gates.

---

## 1. Exact Cash-Flow & Share-Lot Accounting Engine (`dca_engine.py`)

Standard portfolio backtesters assume a closed `\$100,000` Day-1 lump sum with zero external cash flows, causing standard `pct_change()` returns to break completely when `\$500/month` paycheck deposits arrive. Track B defines a dedicated, lot-accurate **Cash-Flow & Share-Lot Portfolio Simulator**:

### 1.1 Parallel Capital Tracks & Strict Cash-Flow Fairness Invariant
Let $\mathcal{D} = \{d_1, d_2, \dots, d_M\}$ be the first NYSE trading days of each month inside an evaluation window $[t_0, t_{T-1}]$ (`t_0 = d_1`):
- **Track A (Pure Monthly Savings Accumulation):**
  $$\text{ExtDeposit}(t) = \begin{cases} \$500.00 & \text{if } t \in \mathcal{D}, \\ \$0.00 & \text{otherwise.} \end{cases} \qquad \text{Total Paid-In Capital: } P_T = 500 \cdot M.$$
- **Track B (Hybrid `\$10,000` Initial Capital + `\$500/mo` Ongoing Deposits):**
  $$\text{ExtDeposit}(t) = \begin{cases} \$10,500.00 & \text{if } t = d_1 \text{ (`\$10,000` initial + Month-1 `\$500`)}, \\ \$500.00 & \text{if } t \in \mathcal{D} \setminus \{d_1\}, \\ \$0.00 & \text{otherwise.} \end{cases} \qquad P_T = 10,000 + 500 \cdot M.$$
- **Strict Cash-Flow Fairness Invariant (Eliminating Hayley 2013 Bias):** Within Track A (and separately within Track B), **every benchmark and active strategy receives the exact same dated external cash deposit vector** $\{(t, \text{ExtDeposit}(t))\}$. External withdrawals prior to terminal evaluation day $t_{T-1}$ are strictly zero (`\$0.00`).

### 1.2 Daily Sequence of Operations on NYSE Day `t`
On every trading session $t \in \{0, \dots, T-1\}$:
1. **Morning Corporate Splits (`09:29 ET`, Pre-Open):** For each asset $j \in \text{Universe} \cup \{\text{SPY}, \text{SHV}\}$ with `stock_splits[t, j] > 0` and `!= 1.0`, scale each held lot's share count by `split` and divide `cost_basis_per_share` by `split` (crediting fractional cash-in-lieu only in whole-share stress mode).
2. **Overnight-Only Ex-Dividend & Spinoff Distribution Credit:** Only shares held overnight from `t-1` Close into `t` Open (`t > 0`) receive `gross_div_usd = shares_held * raw_div[t, j]`:
   - **Corporate Spinoff Guard (`is_spinoff_div[t, j] == True`, e.g., `CAH 2009`, `ABT 2004`, `XRX 2017`):** Apply **`0.0%` tax/withholding across ALL 3 tax lenses** and **immediately re-credit `gross_div_usd / raw_open[t, j]` shares back into stock $j$ at `t` Open (`\$0.00` fee)**, preventing non-taxable corporate spinoffs from suffering artificial 1-month cash drag or fake `15%` `W-8BEN` withholding!
   - **Regular Cash Dividends (`is_spinoff_div[t, j] == False`):** Deduct immediate source withholding if applicable (`15%` in Lens 3 EU `W-8BEN`) and credit net cash into `raw_cash` (pooled automatically into the next scheduled purchase—**zero standalone mini-DRIP orders**!).
3. **External Monthly Deposit Arrival (`09:30 ET` Open on $t \in \mathcal{D}$):** Credit `ExtDeposit(t)` into `raw_cash`.
4. **Open Order Execution (`09:30 ET` at `raw_open[t, j]`):**
   - Execute any scheduled `Mode 2 Broken_Moat_Guard` exits (`100%` lot liquidation) or `SHV` war-chest withdrawals first.
   - Execute scheduled equity buy orders (`1–2` orders on monthly deposit dates or war-chest deployment dates) rounded down to `0.0001` IBKR fractional shares (`floor(shares * 10000) / 10000`; integer floor in whole-share sensitivity test), deducting exact `IBKR Pro Tiered` commission + half-spread slippage.
5. **Rate-Aware `SHV` Sweep Check:** If strategy holds intentional waiting reserve (`Track B` staged deployment or `Strategy 1C` war-chest), sweep excess `raw_cash` (`raw_cash - \$50` buffer $\ge \$500$) into `SHV` **if and only if** `DTB3_lag1[t] >= 1.00%` (paying exact `\$0.36+` IBKR ticket + `1 bp` spread).
6. **EOD Valuation & Cash Interest Accrual (`16:00 ET` Close):**
   - In **`shv_sweep`** mode: `SHV` position marks to market (`SHV` bars `2007-01-11+` or net `max(0, DTB3_lag1 - 0.09%)/252` pre-2007); residual `raw_cash` follows IBKR's tiered rule (`0.00%` on first `\$10,000`, `(DTB3_lag1 - 0.50%) * min(1, NAV/100k)` above `\$10,000`).
   - In **`raw_ibkr_cash`** comparison mode: zero `SHV` purchases; all idle cash sits in raw IBKR USD (`0.00%` interest on the first `\$10,000`).
   - Record EOD total account value $V_t = \text{raw\_cash}_t + V_{\text{SHV}, t} + \sum_j \text{shares}_{j,t} \cdot \text{raw\_close}_{t,j}$.

---

## 2. Exact Mathematical Formulas for Cash-Flow & Cohort Evaluation Metrics

Every experiment and cohort summary computes **eight rigorous metrics** alongside plain-English translations:

1. **Money-Weighted Return (`XIRR` — Exact Dated Internal Rate of Return):**
   Given deposit dates & amounts $\{(d_m, -D_m)\}_{m=1}^M$ and terminal post-fee (and lens-specific post-tax) account value $+V_{T-1}$ on date $t_{T-1}$, solve via Brent's root-finding method (`xtol = 1e-10`) for annualized rate $r_{\text{XIRR}} > -1$:
   $$\sum_{m=1}^{M} \frac{-D_m}{(1 + r_{\text{XIRR}})^{(d_m - d_1)/365.25}} + \frac{V_{T-1}}{(1 + r_{\text{XIRR}})^{(t_{T-1} - d_1)/365.25}} = 0$$
   *Plain-English meaning:* The exact annual compound interest rate an FDIC/bank savings account would have needed to pay on your exact monthly deposits to finish at the exact same final dollar balance.
2. **Total Value to Paid-In Capital (`TVPI` / Wealth Multiple) & Matched Excess Terminal Dollars:**
   $$\text{TVPI} = \frac{V_{T-1}}{\sum_{m=1}^M D_m}, \qquad \Delta V_{\$} = V^{\text{strat}}_{T-1} - V^{\text{bench}}_{T-1}, \qquad \Delta V_{\%} = \frac{V^{\text{strat}}_{T-1}}{V^{\text{bench}}_{T-1}} - 1$$
3. **Rolling Cohort Win Rate & Tail Excess Quantiles (`p50`, `p10`, `p05`):**
   Across all $N_c$ rolling $K$-month cohorts ($K \in \{36, 60, 120\}$):
   $$\text{WinRate}_{\text{vs bench}} = \frac{1}{N_c} \sum_{s=1}^{N_c} \mathbb{I}\!\left[V^{\text{strat}}_{s,K} > V^{\text{bench}}_{s,K}\right], \qquad \Delta\text{XIRR}_{q} = \text{Quantile}_{q}\!\left(\left\{r^{\text{strat}}_{\text{XIRR}, s, K} - r^{\text{bench}}_{\text{XIRR}, s, K}\right\}_{s=1}^{N_c}\right)$$
   *(Evaluated simultaneously against **Blind `SPY` DCA** AND **Blind In-Universe DCA** (`CoreKings_20` / `EW_56` / `EW_71`)!)*
4. **Exact Cash-Flow-Adjusted Time-Weighted Return (`TWR`), `Sharpe`, `Sortino` & `DSR`:**
   External deposits MUST be stripped from daily return calculation before computing volatility, Sharpe, Sortino, or Deflated Sharpe Ratio:
   $$R^{\text{TWR}}_t = \frac{V_t - \text{ExtDeposit}_t}{V_{t-1}} - 1 \quad (t \ge 1), \qquad R^{\text{TWR}}_0 = \frac{V_0}{\text{ExtDeposit}_0} - 1$$
   Daily excess TWR $e_t = R^{\text{TWR}}_t - r_{f,t}$ feeds standard annualized `Sharpe`, `Sortino`, and **Bailey & López de Prado (2014) Deflated Sharpe Ratio (`DSR`)** over correlation-adjusted candidate trial count $N_{\text{eff}}$.
5. **Two Complementary Drawdown & Pain Metrics (Crucial for Accumulators!):**
   - **Time-Weighted Equity Peak Drawdown (`MaxDD_TWR %` & `Ulcer_TWR`):** Drawdown of the cumulative `TWR` wealth index $W^{\text{TWR}}_t = \prod_{u=0}^t (1 + R^{\text{TWR}}_u)$ from its running peak $\max_{s \le t} W^{\text{TWR}}_s$—measuring worst percentage market drop independent of account size.
   - **Dollar Underwater Below Paid-In Principal (`Max_Principal_Deficit_USD` & `%`) and Running Dollar Peak Drop (`MaxDD_USD`):**
     $$\text{Deficit}_t = \min\!\left(0,\; V_t - \sum_{u \le t} \text{ExtDeposit}_u\right), \qquad \text{MaxDD}_{\$} = \min_t \left(V_t - \max_{s \le t} \left[V_s + \sum_{s < u \le t} \text{ExtDeposit}_u\right]\right)$$
     *Note:* Adding $\sum_{s < u \le t} \text{ExtDeposit}_u$ inside the running dollar peak ensures fresh `\$500` deposits cannot artificially "mask" an unrecovered investment loss on previously invested capital!
6. **Passive Income Snowball — Forward Annual Dividend Run-Rate & Yield on Cost (`YoC`):**
   $$\text{FwdAnnDiv}_T = \sum_{j} \text{shares}_{j, T-1} \cdot D^{\text{ann, raw}}_{j, T-1}, \qquad \text{YoC}_T = \frac{\text{FwdAnnDiv}_T}{\sum_{m=1}^M D_m}$$
   *Directly quantifies the retirement dividend paycheck built from total out-of-pocket savings!*
7. **IBKR Friction Drag (`Fee_Drag_PaidIn_Pct` & `Sell_Turnover_Ann`):**
   $$\text{FeeDrag}_{\%} = \frac{\sum_t (\text{Comm}_t + \text{Slip}_t)}{\sum_{m=1}^M D_m}, \qquad \text{SellTurnover}_{\text{ann}} = \frac{252}{T} \sum_{t=1}^{T-1} \frac{\text{EquitySoldUSD}_t}{V_{t-1}}$$
   *(In Mode 1 Never-Sell, `SellTurnover_ann == 0.00%` identically!)*

---

## 3. IBKR Pro Tiered Optimization Proof (`\$500/mo` Empirical Verification)

Direct simulation in `research/smart_dca_hold/verification_summary.json` proved mathematically why monthly DCA on Interactive Brokers (`IBKR Pro Tiered`: `\$0.0035/sh`, `\$0.35` min, `1.0%` max cap + `\$0.01` min pass-through + `2.5 bps` half-spread) **must** concentrate monthly buys into `1–3` orders and gate `SHV` sweeps by `DTB3`:

| Orders / Month (`\$500/mo`) | Order Size | Uncapped `\$0.35` Fee (`%`) | Exact `IBKR Tiered` + `2.5 bps` Slip (`%`) | `IBKR Fixed` Fee (`%`) | 20-Yr Compounded Wealth Lost (`Tiered` / `Uncapped`) | Engineering Rule |
|---:|---:|---:|---:|---:|---:|---|
| **`1` order** | `\$500.00` | `\$0.35` (`0.070%`) | **`\$0.485` (`0.097%`)** | `\$1.00` (`0.200%`) | **`-\$331`** / `-\$324` | **Optimal (`SPY` / top fat pitch)** |
| **`2` orders** | `\$250.00` | `\$0.70` (`0.140%`) | **`\$0.845` (`0.169%`)** | `\$2.00` (`0.400%`) | **`-\$577`** / `-\$563` | **Optimal (`2`-stock monthly split)** |
| **`3` orders** | `\$166.67` | `\$1.05` (`0.210%`) | **`\$1.205` (`0.241%`)** | `\$3.00` (`0.600%`) | **`-\$822`** / `-\$802` | **Upper ceiling (`Track B` tranches)** |
| `6` orders | `\$83.33` | `\$2.10` (`0.420%`) | `\$2.285` (`0.457%`) | `\$5.00` (`1.000%`) | `-\$1,559` / `-\$1,518` | Suboptimal (`4.7x` `1`-order drag) |
| `20` orders | `\$25.00` | `\$7.00` (`1.400%`) | `\$5.125` (`1.025%`) | `\$5.00` (`1.000%`) | `-\$3,497` / `-\$4,862` | **Banned** (hits `1%` fee cap!) |
| `56` orders | `\$8.93` | **`\$19.60` (`3.920%`)** | **`\$5.125` (`1.025%`)** | `\$5.00` (`1.000%`) | **`-\$3,497` / `-\$13,461`** | **Banned** (`10.6x–40x` drag!) |

* **Rate-Aware `SHV` Sweep Rule (`Verification Proof`):** Round-trip `SHV` buy+sell cost on `\$500` is `\$0.82` (`689` trading days to break even at `DTB3 = 0.15%`, vs. `9` days at `DTB3 = 5.00%`). Therefore, `dca_engine.py` sweeps waiting cash into `SHV` **iff `sweep_usd >= \$500` AND `DTB3_lag1 >= 1.00%`**.

---

## 4. Three-Lens Parallel Tax Accounting Specification (`dca_tax_models.py`)

Every strategy and benchmark is evaluated across **all three tax lenses simultaneously**:

| Tax Event / Rule | **Lens 1: Pre-Tax / Tax-Exempt (`IRA / Pension`)** | **Lens 2: US Retail Taxable Account** | **Lens 3: Non-US / EU `W-8BEN` Investment Account (Lithuanian *Investicinė sąskaita*, GPMĮ Art. 12-1)** |
|---|---|---|---|
| **US Stock & `SPY` Cash Dividends** (`overnight-only`, non-spinoff) | `0.0%` tax (`100%` pooled into next monthly buy) | Taxed at year-end: **`15.0%` qualified** (lot episode $\ge 43$ trading days) else **`32.0%` ordinary** | **`15.0%` US treaty withholding deducted immediately at ex-date source** (`0.0%` extra Lithuanian VMI tax via treaty credit!). Net **`85.0%`** cash stays in account **AND increases VMI contribution base $B_{\text{contrib}}$!** |
| **`SHV` / T-Bill Cash Interest** | `0.0%` tax | **`24.0%`** federal ordinary tax settled at year-end | **`0.0%` ongoing tax inside *Investicinė sąskaita*** (especially via accumulating Treasury UCITS `IB01`, or portfolio-interest-exempt T-bills held inside account until withdrawal) |
| **Realized Sales Reinvested Inside Account** (`Mode 2` Broken-Moat exit or `SHV` liquidation) | `0.0%` tax | FIFO lots: **`32.0%` STCG** ($\le 252$ trading days) / **`15.0%` LTCG** ($> 252$ trading days) with unlimited capital-loss carryforward | **`0.0%` ONGOING TAX!** Under Lithuanian *Investicinė sąskaita* rules, selling a stock (`Mode 2` Broken-Moat exit) and reinvesting inside the declared account triggers **zero tax event**! |
| **Ongoing Unsold Compounding (`Mode 1` Hold Forever)** | `0.0%` tax | **`0.0%` annual capital-gains tax** (massive deferral advantage over swing bots!) | **`0.0%` annual capital-gains tax** |
| **Terminal Valuation Metrics Reported** | $V^{\text{pretax}}_T$ | Report **BOTH**: (a) `Ongoing_Hold_NAV` (if held for dividend income / step-up) and (b) `Post_Liquidation_NAV` (after marking `15%` LTCG / `32%` STCG on remaining unrealized gains) | Report **BOTH**: (a) `In_Account_Compounding_NAV` $V^{\text{EU}}_T$ (`0%` withdrawal) and (b) `Post_Withdrawal_Net_Cash`: $$V^{\text{EU, net}}_T = V^{\text{EU}}_T - 0.15 \cdot \max\!\left(0,\; V^{\text{EU}}_T - B_{\text{contrib}, T}\right)$$ where $B_{\text{contrib}, T} = \sum \text{ExtDeposits} + \sum \text{NetAfterW8BENDivs}$! |

### Practical EU / Lithuanian Investor Operational Note (PRIIPs KID, `UCITS` Mapping & `EUR → USD` IBKR Auto-FX)
1. **Individual US Blue-Chip Equities (`KO`, `PEP`, `PG`, `JNJ`, `WMT`, `MCD` — all `56` stocks):** 100% accessible directly to EU/Lithuanian retail investors on Interactive Brokers (`IBKR Ireland / IBIE`) with **zero PRIIPs restriction**; active `W-8BEN` automatically applies the `15%` US treaty dividend rate, and VMI form `GPM311` credits that `15%` against Lithuania's `15%` dividend GPM (`0 EUR` extra tax due).
2. **Avoiding IBKR's `\$2.00` Manual `FXCONV` Trap (`3 bps` Cash Auto-FX Modeled in Lens 3):** When depositing `€500/month` via free SEPA transfer, **never** place a manual `EUR.USD` `FXCONV` trade on IBKR Pro (which charges a **`\$2.00` minimum ticket = `0.40%` instant loss**!). Instead, hold an IBKR **Cash Account** and submit US stock buy orders directly—IBKR automatically converts the required `EUR → USD` at **`0.03%` (`3.0 bps` = `\$0.15` on `\$500`, `\$0.00` minimum fee)**! Lens 3 (`dca_tax_models.py`) explicitly deducts this `3.0 bps` Auto-FX fee on every external `EUR → USD` stock purchase (`0 bps` FX when routing into EUR-listed `VUAA.DE` / `IB01`!).
3. **`SPY` & `SHV` ETF Equivalents Under EU PRIIPs KID Rules:** Because EU retail brokers restrict direct orders in US-domiciled ETFs (`SPY`, `SHV`, `NOBL`) lacking an EU-language PRIIPs KID, a live European *Investicinė sąskaita* investor executes `SPY` routing orders via **`VUAA` / `CSPX` / `SXR8`** (*Vanguard / iShares Core S&P 500 UCITS ETF Acc*, Irish-domiciled: pays `15%` US dividend withholding internally at fund level under the US–Ireland treaty and **accumulates `85%` dividends automatically with zero external dividend filing!**) and executes `SHV` cash sweeps via **`IB01`** (*iShares \$ Treasury Bond 0–1yr UCITS ETF Acc*). Mathematically, `SPY` + `15%` `W-8BEN` dividend withholding + zero-fee pooled reinvestment replicates `VUAA`/`CSPX` total return within `< 3–5 bps/yr`!

---

## 5. Binding Occam's Razor Go / Iterate / Reject Scorecard

A candidate Smart Accumulation Strategy earns **`GO` (Recommended for Live Monthly Accumulation)** on `Final-OOS (2022–2026)` and `Full Rolling Cohorts` **only** by clearing **all 7 gates** without post-hoc retuning:

| Gate | Plain-English Requirement | **`GO` (Adopt Strategy)** | **`ITERATE` (Promising / Partial)** | **`REJECT` (Stick to Blind DCA)** |
|---|---|---|---|---|
| **1. Beats Blind `SPY` DCA & In-Universe DCA** | Must beat passive DCA across rolling cohorts, not just one lucky start date | Rolling `5y` & `10y` **Cohort Win Rate `>= 60%`** vs. BOTH `B0_SPY_DCA` and `B0_Blend50_SPY_Kings` (or `>= 55%` vs. `SPY` AND `>= 65%` vs. `EW_56`/`CoreKings_20`), with **Median Excess `XIRR >= +50 bps/yr`** (after IBKR fees & Lens-3/Lens-2 taxes) | Win rate `52%–59%` or Excess `XIRR +15..+49 bps/yr` | Trails `B0_SPY_DCA` AND `B0_Blend50_SPY_Kings` (`< 50%` win rate or negative excess `XIRR`) |
| **2. High-Rate Era (`2022–2026`) Survival** | Must NOT collapse under `5%` T-bill rates like Phase 2 dip-buyers | Positive excess `TVPI` & `XIRR` vs. `B0_EW56_DCA` on `2022–2026` AND within `-25 bps` (or strictly `> 0`) vs. `B0_Blend50_SPY_Kings` / `B0_SPY_DCA` | Beats `EW_56` DCA, trails `SPY` DCA by `25–100 bps` with `>= 20%` shallower `MaxDD_TWR` | Underperforms both `SPY` DCA and `EW_56` DCA in `2022–2026` |
| **3. Downside & Worst-Cohort (`p10`) Protection** | Protect unlucky investors who start right before crashes | `p10` (worst-decile) Cohort `XIRR` and `TVPI` strictly higher than `B0_SPY_DCA`, AND `MaxDD_TWR` shallower than `SPY` (`Ulcer_TWR` lower) | Beats `SPY` on either `p10 XIRR` or `MaxDD_TWR` | Worse `p10` cohort wealth AND deeper `MaxDD_TWR` than `SPY` DCA |
| **4. Survivorship & Fallen-Aristocrat Immunity (`Stress_71`)** | Adding `15` fallen blue-chips (`XRX, VFC, INTC, GE, T, MMM`) cannot break it | Frozen run on `Stress_71` loses **`<= 20 bps/yr` median `XIRR`** vs. `Primary_56` AND beats `B0_EW71_DCA` in `>= 70%` of rolling cohorts; `10,000`-path `-60%` Delisting MC retains `>= 85%` excess `XIRR` | `Stress_71` drop `21–40 bps/yr` | Collapses on fallen Aristocrats or loses to `B0_EW71_DCA` |
| **5. Ultra-Low IBKR Fee, Turnover & Paycheck-Day Insensitivity** | No stealth swing churn or 1st-of-month calendar fluke | Avg monthly tickets `<= 2.5`; IBKR fee + slip drag **`<= 0.30%` of Paid-In**; `SellTurnover <= 15%/yr` (`0%` in Mode 1); **retains `>= 80%` excess `XIRR` across `1st / 10th / 15th` paycheck days & `t+2` SEPA transfer delay** | Fee drag `0.31%–0.60%`, `SellTurnover 15%–30%/yr`, or paycheck-day retention `65%–79%` | Fee drag `> 0.60%`, `SellTurnover > 30%/yr`, or collapses on mid-month / `t+2` delayed deposits |
| **6. Statistical Honesty & Plateau Stability** | Real edge, not curve-fit noise | Politis-Romano block-bootstrap `p <= 0.05` & Newey-West HAC `t >= 2.0` on cohort excess `XIRR`; `±20%` parameter plateau retains `>= 80%` excess `XIRR` | `0.05 < p <= 0.12` or plateau retention `70%–79%` | `p > 0.12` or fragile needle-peak parameters |
| **7. Occam's Razor Simplicity & Zero-Maintenance Gate** | Complex ML/retraining must genuinely earn its keep on **matched windows** | **Tier 2/3 ML promoted ONLY if beating best Zero-Retraining Tier 1 rule by `>= +40 bps/yr` net `XIRR` on identical `Val (2018–2021)` & `WFO-PreOOS (2008–2021)` cohorts**; periodic retraining kept ONLY if beating `FrozenOnce` (`2000–2014` fit) by `>= +25 bps/yr` | ML beats Tier 1 by `+15..+39 bps/yr` *(keep Tier 1 as primary, log ML as optional research)* | **ML fails `+40 bps` hurdle $\implies$ reject ML complexity and crown Tier 1 Zero-Retraining Rule (or Blind DCA if Tier 1 also fails Gate 1)!** |
