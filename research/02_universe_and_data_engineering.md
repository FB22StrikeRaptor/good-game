# 02 — Stock Universe, Survivorship-Bias Mitigation & Free Data Engineering Specification

**Project:** `good-game` (Phase 1 Blueprint)  
**Machine-Readable Universe Files:** `research/universe.csv` (56 primary tickers) | `research/survivorship_stress_universe.csv` (15 fallen blue-chip tickers)  
**Verified Coverage Window:** `1995-01-03` through `2026-12-08` (**8,037 identical continuous daily trading sessions** across all 71 stocks)

---

## 1. Curated Primary Stock Universe (56 Long-Lived Defensive Blue-Chips)

To balance **cross-sectional statistical power** (preventing low-frequency sample starvation), **tight intra-cluster economic substitutability** (for long-only pairs/peer switching), **macro-regime diversification** (defensive staples + healthcare + regulated utilities + rate-resilient insurance/energy/industrials/enterprise IT), and **100% continuous 31+ year daily history**, we lock **56 US Dividend Aristocrats and long-lived blue-chip giants** spanning **9 GICS sectors** and **13 economic peer clusters**:

| # | Peer Cluster ID | GICS Sector(s) | Count | Tickers (`research/universe.csv`) | Relative-Value & Economic Rationale |
|---|---|---|---:|---|---|
| 1 | `BEVERAGES` | Consumer Staples | 3 | `KO`, `PEP`, `BF-B` | Anchor Coca-Cola / PepsiCo pair + spirits Aristocrat |
| 2 | `HOUSEHOLD_PERSONAL` | Consumer Staples | 5 | `PG`, `CL`, `KMB`, `CLX`, `CHD` | Tightest consumer-essentials substitutability cluster |
| 3 | `PACKAGED_FOOD_DIST` | Consumer Staples | 6 | `GIS`, `HSY`, `HRL`, `MKC`, `SJM`, `SYY` | Mature packaged foods & foodservice dispersion |
| 4 | `DEFENSIVE_RETAIL_QSR` | Staples / Discretionary | 6 | `WMT`, `TGT`, `COST`, `MCD`, `LOW`, `HD` | Big-box (`WMT/TGT/COST`), QSR (`MCD`), home-improvement duopoly (`LOW/HD`) |
| 5 | `PHARMA_HEALTH_DIST` | Health Care | 4 | `JNJ`, `MRK`, `LLY`, `CAH` | Large-cap pharma & defensive healthcare distribution |
| 6 | `MEDTECH_DEVICES` | Health Care | 4 | `ABT`, `MDT`, `BDX`, `WST` | Essential medical devices & hospital consumables Aristocrats |
| 7 | `MULTI_INDUSTRIAL` | Industrials | 5 | `EMR`, `ITW`, `DOV`, `GWW`, `SWK` | Diversified Dividend King industrials (includes real drawdown stock `SWK`) |
| 8 | `INDUSTRIAL_SUPPLY_RAIL` | Industrials | 5 | `CAT`, `GD`, `GPC`, `FAST`, `UNP` | Defense (`GD`), parts/MRO (`GPC/FAST`), rail (`UNP`), heavy equip (`CAT`) |
| 9 | `MATERIALS_CHEMICALS` | Materials | 4 | `SHW`, `PPG`, `APD`, `ECL` | Coatings duopoly (`SHW/PPG`), industrial gases (`APD`), hygiene (`ECL`) |
| 10 | `REGULATED_UTILITIES` | Utilities | 5 | `NEE`, `ED`, `ATO`, `SO`, `DUK` | Rate-sensitive defensive electric & gas utilities |
| 11 | `INSURANCE_FIN_DATA` | Financials | 4 | `CB`, `AFL`, `CINF`, `SPGI` | P&C/supplemental insurance Aristocrats + credit ratings moat; rate-hike beneficiary |
| 12 | `INTEGRATED_ENERGY` | Energy | 2 | `XOM`, `CVX` | Pure integrated oil Aristocrat pair; critical 2022 inflation hedge |
| 13 | `ENTERPRISE_SERVICES` | Industrials / IT | 3 | `ADP`, `CTAS`, `IBM` | Recurring payroll, uniform services, and mature enterprise IT Aristocrats |

**Why every primary stock starts on `1995-01-03`:** Recent spin-offs and newer listings (`ABBV` 2013, `KVUE` 2023, `SOLV` 2024, `KHC` 2015) are intentionally excluded from the primary panel to eliminate staggered-entry NaNs across 1995–2015. The `1995-01-03` → `1999-12-31` window acts as a full 5-year feature warm-up buffer so all 252-day indicators are 100% populated on Day 1 of development (`2000-01-03`).

---

## 2. Survivorship-Bias Mitigation Plan (Critical for Free Data)

### 2.1 Why Dividend Aristocrats Carry Severe Hidden Survivorship Bias
Selecting stocks *in 2026* that maintained 25+ years of uninterrupted dividend increases guarantees by construction that every constituent survived the 2000–2002 dot-com bust, 2008 Global Financial Crisis, 2020 COVID shock, and 2022–2024 inflation/rate cycle without cutting its dividend. Backtesting mean-reversion or buy-the-dip rules exclusively on `universe.csv` will overstate Sharpe ratios and understate tail drawdowns because **losers that broke their streaks were silently excluded**.

### 2.2 Layer 1 — Still-Listed Fallen Blue-Chip Stress Universe (15 Stocks)
Saved in `research/survivorship_stress_universe.csv` (all 15 verified live on Yahoo Finance with identical 8,037 bars `1995-01-03` → `2026-12-08`):
- **Former S&P 500 Dividend Aristocrats Removed After Dividend Cuts:** `MMM` (2024), `T` (Feb 2022), `VFC` (2023).
- **Fallen Dow / Iconic Legacy Blue-Chips & Severe Value Traps:** `GE`, `INTC`, `PFE`, `BMY`, `CVS`, `BA`, `CPB`, `CAG`, `WHR`, `HAS`, `F`, `XRX`.

**Mandatory Phase 2 Protocol:** Every strategy that passes validation on the 56-stock primary universe MUST be re-run without re-tuning hyperparameters on the **Combined 71-Stock Pooled Universe (`56 primary + 15 stress`)**, which expands sector count from 9 to **10 GICS sectors** (`T` adds `Communication Services`). Peer-cluster relative-value signals (`T1B` and Family 4) MUST use **cluster medians** rather than cluster means so a single collapsing stress stock (e.g., `T` in `REGULATED_UTILITIES` or `F` in `INDUSTRIAL_SUPPLY_RAIL`) never distorts spread anchors for healthy peers. We measure:
$$\Delta \text{Sharpe}_{\text{surv}} = \text{Sharpe}_{71} - \text{Sharpe}_{56}$$
A robust strategy must show **$\le 25\%$ relative Sharpe degradation** and still beat the 71-stock equal-weight benchmark (`EW_71`) on both Sharpe and MaxDD (proving trend filters and meta-labeling genuinely avoid catching falling knives!).

### 2.3 Layer 2 — Delisting-Truncation Audit & Synthetic Terminal-Shock Test
Our live December 2026 audit proved a critical limitation of free Yahoo Finance data: **delisted companies disappear or truncate**. Specifically:
- **`WBA` (Walgreens Boots Alliance):** Removed from Dividend Aristocrats in 2024, taken private by Sycamore Partners and **delisted in August 2025** (no longer downloadable via free Yahoo Finance).
- **`K` (Kellanova):** Acquired by Mars and **delisted in December 2025**.
- **`LEG` (Leggett & Platt):** Removed from Dividend Aristocrats in May 2024; Yahoo Finance history in Dec 2026 returns only a single corrupted row (`2026-08-26`).
- Historical bankruptcies/acquisitions (`LEH`, `SHLD`, `KODK`, `HBI`) are similarly absent from free Yahoo Finance.

Because Layer 1 (`survivorship_stress_universe.csv`) only includes *surviving* fallen icons, it represents a **lower bound** on true survivorship bias. Therefore, Phase 2 MUST also run a **Layer 2 Synthetic Delisting Stress Test** on any Tier 5 candidate: randomly inject **2 permanent terminal loss shocks** ($-60\%$ overnight gap-down + forced liquidation at shocked open + **permanent removal of that ticker from the tradable universe on all subsequent dates**) per 10-year window across currently held positions via Monte Carlo (1,000 trials), requiring **median Net Sharpe retention $\ge 80\%$** and **95th-percentile MaxDD $< 25\%$**.

---

## 3. Free / Open Data Source Evaluation & Alignment Rules

All sources below were empirically verified inside the `good-game` Conda environment during Phase 1:

| Data Domain | Selected Primary Free Source | Verified Status (Dec 2026) | Key Nuances & Alignment Rules |
|---|---|---|---|
| **Daily Equity OHLCV + Dividends + Splits** | **Yahoo Finance** via `yfinance` (`auto_adjust=False, actions=True`) | **HTTP 200 — 100% live** (all 71 stocks + 8 benchmarks/ETFs, 1995–2026) | Downloads all 8 columns: `Open, High, Low, Close, Adj Close, Volume, Dividends, Stock Splits`. Cross-check split/dividend ratio continuity automatically. |
| **Secondary Free Equity Source (Audit)** | **Stooq** (`stooq.com/q/d/l/`) — *evaluated & rejected* | **HTTP 404 (Retired/Blocked)** | Anonymous CSV endpoint failed live verification; do **not** depend on Stooq. Use **Alpaca Free Basic API** (`alpaca-py`) as optional Phase 3 live/paper cross-check. |
| **Risk-Free Cash Yield & Macro Regimes** | **FRED Direct CSV** (`https://fred.stlouisfed.org/graph/fredgraph.csv?id=...`) — zero API key required | **HTTP 200 — 100% live** across all 9 selected series | **Live Discovery:** ICE BofA high-yield OAS (`BAMLH0A0HYM2`) truncates to `2023-12-11` on free FRED CSV! Replaced with **Moody's `BAA10Y`** (verified uninterrupted `1986-01-02` → `2026-12-07`, 10,679 rows!). |
| **Point-in-Time Fundamentals & Filings Text** | **SEC EDGAR REST API** (`data.sec.gov/api/xbrl/companyfacts/`, `submissions/`, `sec.gov/files/company_tickers.json`) | **HTTP 200 — 100% live** (`KO` companyfacts = 5.2 MB JSON) | Mandatory descriptive `User-Agent` header (`GoodGameQuantResearch <email>`); throttle to $\le 5$ req/s (SEC ceiling 10 req/s) and cache locally. |

### 3.1 Verified Benchmark & Regime Series List
* **Equity Benchmarks & Reference ETFs (`yfinance`):**
  - `SPY` (`1995-01-03` → `2026-12-08`, primary market benchmark)
  - `^VIX` (`1995-01-03` → `2026-12-09`, equity implied volatility; **calendar note:** CBOE `^VIX` includes 4 non-NYSE dates—including intraday/CBOE-only sessions—so always left-join `^VIX` onto `SPY`'s canonical NYSE trading calendar!)
  - Reference/Diagnostic ETFs (not required prior to inception): `XLP`, `XLV`, `XLU` (`1998-12-22+`), `TLT` (`2002-07-30+`), `SHV` (`2007-01-11+`), `NOBL` (`2013-10-10+`).
* **FRED Macro & Risk-Free Series (9 Verified Long-History Series):**
  1. `DTB3` (3-Month T-Bill Secondary Market Rate, `1954+`) — **Canonical daily idle-cash yield**: $r_{f,t} = \frac{\text{DTB3}_{t-1}/100}{252}$ (clamped $\ge 0$).
  2. `DGS3MO` (3-Month Treasury Constant Maturity, `1981+`) — cross-check for `DTB3`.
  3. `DGS10` (10-Year Treasury Yield, `1962+`) — duration & rate-level regime (crucial for utilities/staples).
  4. `DGS2` (2-Year Treasury Yield, `1976+`) — Fed policy expectations.
  5. `T10Y2Y` (10Y-2Y Yield Curve Slope, `1976+`) — classic recession/cycle indicator.
  6. `T10Y3M` (10Y-3M Yield Curve Slope, `1982+`) — Federal Reserve preferred inversion gauge.
  7. `BAA10Y` (Moody's Baa Corporate Spread over 10Y Treasury, `1986+`) — credit-stress regime indicator.
  8. `VIXCLS` (CBOE VIX Close via FRED, `1990+`) — cross-check for `^VIX`.
  9. `USEPUINDXD` (US Daily Economic Policy Uncertainty Index, `1985+`) — policy/macro shock indicator.

### 3.2 Dual-Price Accounting & Corporate Actions (Dividends, Splits, Spinoffs)
**Golden Rule: NEVER compute signals on dividend-unadjusted prices, and NEVER double-count stock splits in `yfinance`!**
* **Critical `yfinance` Nuance (`auto_adjust=False, actions=True`):**
  - `Open, High, Low, Close` **AND** `Dividends` returned by `yfinance(..., auto_adjust=False)` are **already retroactively adjusted for stock splits and pro-rata spinoffs**—only cash dividends are unadjusted in `Close`!
  - `Adj Close` additionally scales historical prices downward for cash dividends so $\frac{\text{AdjClose}_t}{\text{AdjClose}_{t-1}} - 1$ equals **dividend-reinvested total return**.
* **Consistent Execution, Feature & Dual-Ledger Derivation:**
  1. Compute the dividend-adjustment factor $A_{i,t} = \frac{\text{AdjClose}_{i,t}}{\text{Close}_{i,t}}$.
  2. Construct **Total-Return Equivalent OHLC**:
     $$\tilde{O}_{i,t} = O_{i,t} \cdot A_{i,t}, \quad \tilde{H}_{i,t} = H_{i,t} \cdot A_{i,t}, \quad \tilde{L}_{i,t} = L_{i,t} \cdot A_{i,t}, \quad \tilde{C}_{i,t} = \text{AdjClose}_{i,t}$$
     Buying at $\tilde{O}_{i,t+1}$ and selling at $\tilde{O}_{i,t+k}$ automatically credits exact stock splits, cash dividends (reinvested on ex-date), and corporate spinoffs (`JNJ→KVUE`, `MMM→SOLV`, `GE→GEHC/GEV`).
  3. **Audit Cross-Check (`test_dual_ledger_reconciliation`):** Because `Close` and `Dividends` are already split-adjusted, the explicit dividend-reinvestment ledger computes daily total-return multiplier $\frac{\text{Close}_{i,t} + \text{Dividends}_{i,t}}{\text{Close}_{i,t-1}}$ **without multiplying by `Stock Splits` again**—reconciling against `Adj Close` CAGR within `< 5 bps/yr` across 70/71 tickers (`KO`, `PEP`, `JNJ`, `MMM`, `GE` all match within `< 1 bps/yr`). *Known Yahoo exception:* `XRX` on `2017-01-03` (Conduent spinoff) is dual-recorded by Yahoo in both `Dividends` (`2.98`) and `Stock Splits` (`1.518`), creating a `10.75 bps/yr` discrepancy if uncleaned.
  4. **Spinoff-Coded-as-Dividend Guard (`CAH`, `XRX`, `ABT`):** Any single-day distribution where `Dividends_t / Close_{t-1} > 0.05` (e.g., `CAH` `2009-09-01` CareFusion spinoff coded as `Div = $9.75` = 28.2% of price; `XRX` `2017-01-03`; `ABT` `2004-05-03` Hospira) MUST be flagged as a non-taxable capital/spinoff event—excluded from `div_yield_ttm` and exempt from dividend tax in `tax_model.py`.
  5. **True Historical Unadjusted Share Prices (For Integer-Share Discretization Tests):** Reconstruct actual historical trading prices from future `Stock Splits` ($\text{Split}_s = 1$ when `0`):
     $$\text{RawClose}_{i,t} = \text{Close}_{i,t} \cdot \prod_{s > t} \text{Split}_{i,s}$$
     *(Note: In 2026, `GWW` `~$1,503`, `LLY` `~$1,444`, `COST` `~$1,114`, and `CAT` `~$1,065` exceed `$1,000/share`—representing `4.3%–6.0%` per single share on a `$25,000` account, so `$25k` deployment requires broker fractional shares while `$100k+` supports integer shares cleanly.)*

### 3.3 Strict Point-in-Time Publication-Lag & Complete History Rules (Zero Look-Ahead)
* **Daily Market Bars (`yfinance`):** Signal computed strictly from completed EOD bars available after US market close on trading day `t` (4:00 PM ET) → executed on trading day `t+1` open. **Partial-Bar Guard:** Always cap `yfinance` downloads at the last completed US trading session (`end = last_completed_date + 1 day`, exclusive) and normalize timestamps to timezone-naive `datetime64[ns]` (`index.tz_localize(None).as_unit("ns")` in Pandas 3.1).
* **FRED Daily Series (Exact Alignment Pipeline):** Because `USEPUINDXD` includes 3,333 weekend rows while `DTB3`/`DGS10`/`BAA10Y` contain 262–349 `"."` bond-market holiday gaps (e.g., Columbus Day / Veterans Day when NYSE is open) and publish the *following* afternoon (~4:15 PM ET on `t+1`), execute in this exact order:
  1. Parse `"."` → `NaN` and apply raw calendar `ffill(limit=5)`.
  2. Record `source_date`, reindex onto `SPY`'s canonical NYSE trading calendar, and apply `ffill(limit=5)`.
  3. Shift values **and** `source_date` by **`+1` NYSE trading day (`.shift(1)`)**, guaranteeing row `t` strictly uses `source_date <= previous_nyse_trading_day(t)`. *(Note: `USEPUINDXD` undergoes ~30-day retroactive newspaper revisions, so never use it as a hard regime switch—use unrevised `VIXCLS`, `DTB3`, `DGS10`, `T10Y3M`, and `BAA10Y` for hard gates.)*
* **SEC EDGAR Point-in-Time Indexing, Pagination & Predecessor CIK Stitching:**
  1. **Strict Lag:** Index every SEC filing and XBRL fact by **`filingDate` + 1 NYSE trading day** (never by fiscal `end` date).
  2. **Mandatory Archive Pagination:** `submissions/CIK##########.json` caps `filings.recent` at 1,000 filings (`T` truncates at July 2022; `KO`/`JNJ`/`GE` truncate at 2018–2019). `download_edgar.py` MUST also fetch and merge every JSON listed in `filings.files` (`CIK...-submissions-001.json`, etc.).
  3. **Mandatory Predecessor CIK Map (Mergers / Re-domiciliations / Inversions):** Live audit of all 71 tickers revealed 4 issuers whose current CIK in `company_tickers.json` lacks early history and MUST stitch predecessor CIK submissions:
     - **`XOM`:** Current CIK `0002115436` (`2026-07-01+`) ← stitch legacy **Exxon Mobil CIK `0000034088`** (`1994–2026`).
     - **`MDT`:** Current CIK `0001613103` (`2014-07-14+`) ← stitch legacy **Medtronic Inc. CIK `0000064670`** (`1994–2015`).
     - **`DUK`:** Current CIK `0001326160` (`2005-05-09+`) ← stitch legacy **Duke Energy CIK `0000030371`** (`1994–2005`).
     - **`XRX`:** Current CIK `0001770450` (`2019-03-15+`) ← stitch legacy **Xerox Corp CIK `0000108772`** (`1994–2019`).
  4. **XBRL Coverage Reality:** SEC `companyfacts` XBRL begins in **July 2009** (`NaN` across `1995–2009`). Keep `2000–2026` core features strictly free of XBRL/post-2019 columns so the `2000-01-03+` panel remains 100% dense.

---

## 4. Leak-Free Feature Engineering Dictionary

To minimize overfitting on a 56-stock daily panel, Phase 2 begins with a **parsimonious, economically motivated 40-feature core set** organized into 7 orthogonal families. Every feature uses **strictly trailing data $\le t$**:

| Family | Features | Formula / Definition | Economic Hypothesis |
|---|---|---|---|
| **1. Multi-Horizon Returns & Residual Momentum** (8) | `ret_5d`, `ret_20d`, `ret_63d`, `ret_126d`, `ret_252d_skip21`, `sharpe_63d`, `resid_mom_126d`, `dist_sma200` | Log total returns; skip-month momentum; 126d idiosyncratic residual Sharpe from rolling 252d OLS vs `SPY` & `EW_56`; $(C_t / \text{SMA}_{200}) - 1$ | Intermediate trend persistence & crash-resistant idiosyncratic momentum (Blitz et al. 2011) |
| **2. Short-Term Mean Reversion & Bar Structure** (6) | `rsi_2`, `rsi_5`, `ibs_1d`, `ibs_3d_mean`, `bb_z_20d`, `dist_high_63d` | Wilder/Cutler RSI(2) & RSI(5); $\text{IBS}=(C-L)/(H-L)$ (**set `0.5` when $H-L \le 10^{-8}$**, guarding 141 flat bars across `WST`, `SJM`, `ATO`, `CB`, etc.); 20d Bollinger z-score; drawdown from 63d high | Liquidity-provision oversold exhaustion (Jegadeesh 1990; Nagel 2012) |
| **3. OHLC Volatility & Risk Dynamics** (6) | `gk_vol_20d`, `pk_vol_20d`, `rv_63d`, `vol_ratio_20_63`, `downside_vol_63d`, `beta_spy_126d` | Garman-Klass (1980) & Parkinson (1980) OHLC range volatilities (clamped $\ge 10^{-8}$ inside $\sqrt{\cdot}$); short/medium vol ratio; semi-deviation; rolling market beta | Volatility clustering & low-beta anomaly (Garman & Klass 1980; Moreira & Muir 2017) |
| **4. Peer-Cluster Relative Value** (6) | `cluster_spread_5d`, `cluster_spread_20d`, `cluster_z_20_60`, `cluster_z_252`, `sector_rel_63d`, `ou_halflife_60d` | Stock return minus **peer-cluster median** normalized by 60d spread vol; 252d structural divergence guard; AR(1) Ornstein-Uhlenbeck half-life of log ratio (clamped to `[1, 252]`) | Long-only pairs/cluster convergence without value-trap distortion (Gatev et al. 2006) |
| **5. Liquidity & Dollar-Volume Flow** (4) | `log_adv_20d`, `vol_z_20d`, `amihud_20d`, `clv_vol_5d` | Log 20d avg dollar volume; volume surge z-score; Amihud $|r_t|/\max(\text{DollarVol}_t, \text{ADV}_{20}\cdot 0.05, 10^5)$ (**guards 21 `Volume == 0` bars** in `SJM`, `WST`, `CHD`, `MKC`); volume-weighted CLV (**`0.0` when $H-L \le 10^{-8}$**) | Institutional panic / capitulation vs quiet drift |
| **6. Macro & Market-Wide Regimes** (6) | `vix_lvl_lag1`, `vix_z_63_lag1`, `t10y3m_lag1`, `baa10y_z_252_lag1`, `dgs10_chg_63_lag1`, `ew56_breadth_200` | Lagged FRED macro series (`reindex(SPY) -> ffill(5) -> shift(1)`); 63d rate shock (key for staples/utilities!); fraction of 56 stocks $> \text{SMA}_{200}$ | Crash-avoidance gating & rate-regime conditioning (Faber 2007) |
| **7. Point-in-Time Corporate & Optional Tier 4** (3 core + Tier 4) | `div_yield_ttm`, `days_since_exdiv`, `edgar_filing_age` *(core `2000+`)*; `finbert_mda_delta`, `tsfm_vol_q_width` *(separate Tier 4 table)* | Trailing 252d regular dividend sum (`Div/prev_C <= 0.05`) / `Close`; days since ex-div (capped at 252); days since latest stitched-CIK `10-K`/`10-Q`; post-cutoff NLP/TSFM stored in separate `panel_tier4_features_v1.parquet` | Dividend cycle effects & slow fundamental risk deterioration |

### Fold-Safe Scaling & Normalization Rules
1. **Cross-Sectional Features (Families 1–5):** On each date `t` independently, transform across the 56 stocks via **robust cross-sectional z-score** using median and MAD (or percentile rank mapped to $[-1, +1]$), winsorized at $[-3.0, +3.0]$. *Zero time-series leakage because cross-sectional normalization uses only day `t`!*
2. **Time-Series / Macro Features (Family 6):** Standardize using **expanding or 252-day trailing rolling windows** strictly $\le t$ (or fit `StandardScaler` exclusively inside each training fold and apply frozen parameters to validation/test folds).

---

## 5. ML Target / Label Engineering (Strictly No Raw Price Forecasting)

Raw next-day price prediction ($P_{t+1}$) is explicitly banned. All Tier 2–3 supervised models train on one of three stationary, risk-adjusted target formulations:

1. **Volatility-Normalized Forward Excess Return (`y_vol_excess_H`, $H \in \{20, 60\}$ trading days):**
   $$y^{(H)}_{i,t} = \frac{\ln(\tilde{O}_{i,t+1+H} / \tilde{O}_{i,t+1}) - r^{(H)}_{\text{EW56}, t+1}}{\hat{\sigma}_{i,t}^{(20)} \cdot \sqrt{H}}$$
   *Aligned strictly to `t+1` open entry and `t+1+H` open exit!* Winsorized at $[-3.0, +3.0]$ inside training folds only.
2. **Cross-Sectional Excess Return Rank (`y_cs_rank_H`):** Daily percentile rank $\in [0, 1]$ of $y^{(H)}_{i,t}$ across the 56 stocks on day `t`—ideal for `LambdaRank` and immune to market-beta shocks.
3. **Triple-Barrier Meta-Label (`y_meta_H`; López de Prado 2018):** Triggered only on Tier 1 candidate entry dates `t` (filled at `t+1` open), with dynamic profit barrier $+2.0\hat{\sigma}\sqrt{20}$, stop barrier $-1.5\hat{\sigma}\sqrt{20}$, minimum hold 5 days, vertical expiry 20 days; $y_{\text{meta}} = 1$ iff realized trade return minus cumulative `DTB3` exceeds $+25\text{ bps}$.

---

## 6. Local Parquet Data Architecture & QA Schema

```text
data/
├── raw/
│   ├── yfinance/           # Per-ticker raw unadjusted+adj+actions Parquet snapshots
│   ├── fred/               # Raw FRED CSV/Parquet macro & T-bill series
│   └── edgar/              # Cached SEC company_tickers.json, submissions/, companyfacts/
├── clean/
│   ├── prices_daily.parquet         # Multi-index (date, ticker): OHLCV, adj_close, adj_OHLC, div, split
│   ├── benchmarks_daily.parquet     # SPY, ^VIX, XLP, XLV, XLU, TLT, SHV, NOBL
│   ├── macro_fred_daily.parquet     # Aligned to NYSE trading calendar with explicit +1d publication lag
│   └── edgar_pit_events.parquet     # Strictly indexed by filing_date + 1 trading day
└── features/
    ├── panel_core_features_v1.parquet   # 39 core features + labels (2000-01-03+, strict zero-NaN!)
    └── panel_tier4_features_v1.parquet  # Post-2019 FinBERT & post-2024 TSFM features (Cycle 5)
```

**Mandatory Automated Data QA Assertions (Run before every Phase 2 backtest):**
* Monotonically increasing US trading dates (`datetime64[ns]`) with zero duplicates per `(date, ticker)`.
* Zero `NaN` or `inf` values across all 39 core feature columns in `panel_core_features_v1.parquet` on/after `2000-01-03` (excluding forward labels on the final $H+1$ rows at dataset end).
* Strict OHLC invariants: `Low <= min(Open, Close) + 1e-6` and `High >= max(Open, Close) - 1e-6` and `Volume >= 0`.
* Exact timestamp audit asserting every FRED column at row `t` came from `source_date <= previous_nyse_trading_day(t)` and every SEC feature came from stitched-CIK `filing_date <= previous_nyse_trading_day(t)`.
