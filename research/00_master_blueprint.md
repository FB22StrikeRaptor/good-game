# 00 — Master Research Blueprint (`good-game` — Phase 1)

**Goal:** Design a rigorous, latency-insensitive, evidence-backed daily-bar quantitative & AI trading-bot research program for stable US Dividend Aristocrat & defensive blue-chip equities, establishing an isolated Conda environment (`good-game`) and a complete engineering playbook for Phase 2 autonomous building and multi-cycle testing.

---

## 1. Deliverable Map

| File | Purpose |
|---|---|
| `environment.yml`, `requirements.txt`, `README_ENV.md` | Isolated `good-game` Conda environment spec (Python `3.12.16`) & exact Windows + RTX 5090 Blackwell (`sm_120`) setup instructions. |
| `research/01_strategy_research_and_literature.md` | Citation-backed literature audit (39 verified references), durable edges vs. retail myths, 6-tier testing ladder (Classic Quant → GPU GBDTs → GPU PyTorch → Leak-Free LLMs/TSFMs → Orthogonal Ensemble), and mandatory LLM/TSFM temporal-leakage guardrails. |
| `research/02_universe_and_data_engineering.md` | Exact 56-stock primary universe & 15-stock fallen blue-chip stress universe, 2-layer survivorship mitigation, live-verified free data architecture (Yahoo Finance + FRED + SEC EDGAR), 40-feature leak-free dictionary, ML labels, and Parquet schemas. |
| `research/universe.csv` & `research/survivorship_stress_universe.csv` | Machine-readable stock lists (56 primary across 13 economic peer clusters + 15 fallen Aristocrats/blue-chips = 71 total), 100% live-verified with identical continuous daily bars from `1995-01-03` through `2026-12-08`. |
| `research/03_validation_and_success_criteria.md` | Researched institutional definition of **"Strategy Success"**, locked 1995–2026 splits, Purged & Embargoed CV, execution/cost/after-tax drag simulation, DSR/PBO/Politis-Romano/Hansen SPA gates, and concrete Go / Iterate / Reject thresholds. |
| `research/04_phase2_build_instructions.md` | Local hardware audit (RTX 5090 / i9-12900K / 128 GB RAM), Phase 2 repo architecture, unified backtest engine contract, 7-cycle workflow, 7 mandatory anti-leakage unit tests, Phase 3 paper-trading blueprint, and **ready-to-paste Phase 2 `/goal` command**. |
| `research/verify_data_and_env.py` & `research/verification_report.json` | Automated verification script executed strictly inside `good-game` proving environment isolation, GPU/hardware specs, and 100% live reachability across all 79 Yahoo tickers, 9 FRED series, and 3 SEC EDGAR endpoints. |

---

## 2. Locked Design Decisions (Single Source of Truth)

* **Isolated Python Environment:** Conda environment **`good-game`** (Python `3.12.16`); zero packages installed globally or into `base`.
* **Workstation GPU Advantage:** **NVIDIA GeForce RTX 5090 (Blackwell `sm_120`, 32 GB GDDR7 VRAM, CUDA 13.3 driver)** + **i9-12900K (16C/24T)** + **128 GB RAM**. Phase 2 PyTorch MUST use CUDA **`cu130` (`torch 2.14.1+cu130`, recommended)** or `cu132`/`cu128` wheels with `--extra-index-url` protection (`sm_120` native support; no `xformers`).
* **Universe:** **56 primary blue-chip giants** (`KO`, `PEP`, `PG`, `JNJ`, `WMT`, `MCD`, etc.) in **13 economic peer clusters** across **9 GICS sectors**, plus **15 fallen blue-chips** (`MMM`, `T`, `VFC`, `GE`, `INTC`, `PFE`, `BMY`, `CVS`, `BA`, `CPB`, `CAG`, `WHR`, `HAS`, `F`, `XRX`, expanding combined pool to **10 GICS sectors**) for survivorship-bias testing.
* **Verified Free Data Sources:**
  - **Yahoo Finance (`yfinance`):** Daily split-adjusted OHLC + `Adj Close` (total return) + `Dividends` + `Stock Splits` (verified `1995-01-03` → `2026-12-08`, with reverse-cumulative split reconstruction for true unadjusted prices and `>5%` spinoff-dividend filtering). *(Stooq anonymous CSV verified dead/HTTP 404 and excluded.)*
  - **FRED Direct CSV (no API key):** 9 long-history series (`DTB3`, `DGS3MO`, `DGS10`, `DGS2`, `T10Y2Y`, `T10Y3M`, `BAA10Y`, `VIXCLS`, `USEPUINDXD`), aligned via `reindex(SPY_NYSE) -> ffill(5) -> shift(1)`.
  - **SEC EDGAR REST API:** `company_tickers.json`, paginated `submissions` (`recent` + `files`), predecessor CIK stitching (`XOM`, `MDT`, `DUK`, `XRX`), and `companyfacts` (`2009-07+`) with compliant `User-Agent`, $\le 5$ req/s throttling, and strict `filingDate + 1 NYSE trading day` point-in-time indexing.
* **Account & Execution Rules:** Strictly **long-only + idle cash earning daily FRED `DTB3`**, zero shorting/leverage, daily EOD `t` signal → `t+1` open fill at `10 bps` round-trip base cost, **PLUS a dedicated real-world \$10,000 USD Interactive Brokers (`IBKR Pro`) account simulation** (modeling IBKR Tiered \$0.35 min vs. Fixed \$1.00 min commissions, fractional vs. integer shares on reconstructed `RawClose`, and IBKR's `0%` interest on the first \$10k of raw cash vs. `SHV`/`SGOV` T-bill ETF sweep).
* **Anti-Scalping Horizon Rules:** Complete `0 → >0 → 0` ticker episodes held **days, weeks, or months** — median hold $\ge 5$ trading days, mean hold `10–180` trading days (no punitive upper cap on slow momentum / Tier 5 if turnover $\le 400\%$), minimum 5-day hold lock, 1.5% NAV no-trade band, one-way annual turnover $\le 600\%$ (Tier 5 ensemble $\le 400\%$).
* **Locked Chronological Splits:**
  - Warm-up Buffer: `1995-01-03` → `1999-12-31` (5 yrs, unscored)
  - Development & Purged CV / Expanding WFO-Dev: `2000-01-03` → `2017-12-29` (18 yrs)
  - Validation / Ensemble Selection (`Val-WFO`): `2018-01-02` → `2021-12-31` (4 yrs)
  - Sacred Untouched Final Holdout (`Final-OOS`): `2022-01-03` → `2026-12-08` (~4.9 yrs, evaluated **ONCE** per frozen tier)

---

## 3. Canonical "Strategy Success" Scorecard (GO Promotion Gates)

A candidate bot earns **GO (Promote to Phase 3 Paper Trading)** only by passing **every** gate on frozen `Final-OOS (2022–2026)` and `Full WFO (2008–2026)`:
1. **In-Universe Risk-Adjusted Dominance:** Net Sharpe beats `EW_56` Total Return by $\ge +0.15$ and `B2_VT_EW56` by $\ge +0.05$ (Full WFO SR $\ge 0.80$; Final-OOS SR $\ge 0.60$); Sortino $\ge +0.20$ vs `EW_56`, and Calmar & Ulcer Performance Index strictly higher than BOTH `EW_56` and `SPY`.
2. **Drawdown Protection:** MaxDD at least **25% shallower** than the deeper benchmark ($<18\%$ Final-OOS, $<25\%$ Full WFO) and Downside Capture $\le 0.70$ vs both `SPY` and `EW_56`.
3. **Return & After-Tax Viability:** Pre-tax CAGR $\ge$ `EW_56` (or within 100 bps only if vol is $\ge 35\%$ lower); dual pre-tax & taxable retail after-tax (32% STCG / 15% LTCG / 61-day qualified dividend rule) report explicitly verified.
4. **Anti-Scalping Compliance:** `0 → >0 → 0` episode median hold $\ge 5$d, mean hold `10–180`d (no upper cap on Tier 5 / slow momentum if turnover $\le 400\%$), annual one-way turnover $\le 600\%$ (Tier 5 $\le 400\%$), profit factor $\ge 1.25$, net episode expectancy $\ge +30\text{ bps}$.
5. **Latency, Cost & Survivorship Survival:** Retains $\ge 75\%$ Sharpe under `t+2` full-day execution delay; Net Sharpe $\ge 0.55$ OOS / $\ge 0.65$ WFO at `25 bps` round-trip cost (and beats `EW_56`); $\le 25\%$ Sharpe drop on the 71-stock survivorship pool (and beats `EW_71`); Delisting Monte Carlo median SR retention $\ge 80\%$ and p95 MaxDD $< 25\%$.
6. **Anti-Overfitting & Breadth:** Daily-unit Deflated Sharpe Ratio $\ge 0.95$ (over correlation-adjusted candidate count $N_{\text{eff}}$), PBO (CSCV on `2008–2021` OOS matrix) $\le 0.30$, Hansen SPA / Politis-Romano bootstrap $p \le 0.05$, $\ge 150$ closed WFO episodes ($\ge 35$ OOS) across $\ge 25$ tickers, top-1 stock $\le 15\%$ of net P&L.

---

## 4. Top Key Risks & Phase 1 Mitigations

1. **Survivorship & Delisting Bias in Free Yahoo Data:** Mitigated via 2-layer testing (15-stock fallen Aristocrat stress pool + Monte Carlo $-60\%$ synthetic delisting shocks, explicitly accounting for delisted names like `WBA` and `K`).
2. **LLM / Foundation-Model Pre-Training Leakage:** Mitigated by banning pre-cutoff LLM signals from backtest Sharpe claims, allowing only strictly post-cutoff evaluation (e.g., pre-2019 FinBERT on 2020–2026) or offline LLM research workflows.
3. **Tax Drag on Short-Term Swing Gains vs. Buy-and-Hold:** Mitigated by explicit parallel taxable vs. tax-advantaged accounting and prioritizing low-turnover 40–90d trend/residual-momentum sleeves alongside higher-Sharpe mean-reversion sleeves.
4. **Small-$N$ Deep Learning Overfitting ($N=56$):** Mitigated by strict parameter caps ($<250\text{K}$), Purged & Embargoed CV, 5-seed ensembling, differentiable turnover penalties, and forcing Tier 3 to beat Tier 1/2 baselines on Val-WFO before entering Tier 5.

---

## 5. Next Step: Launching Phase 2

Open `research/04_phase2_build_instructions.md` (Section 8) and copy-paste the self-contained **Phase 2 `/goal` command** into a fresh chat turn to autonomously upgrade `good-game` with Blackwell CUDA PyTorch + GBDTs, build the unified backtesting engine and anti-leakage test suite, run Cycles 0–6, and generate the final Go/No-Go evaluation report.
