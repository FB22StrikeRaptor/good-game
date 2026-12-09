# 01 — Quantitative Strategy Research, AI Technology Audit & Testing Ladder

**Project:** `good-game` (Autonomous Daily-Bar Blue-Chip Trading Bot Research — Phase 1)  
**Universe Scope:** 56 US Dividend Aristocrats & Defensive Blue-Chip Giants (`research/universe.csv`) + 15 Fallen Blue-Chip Stress Universe (`research/survivorship_stress_universe.csv`)  
**Constraints:** Daily OHLCV bars only | Long-only + cash earning FRED `DTB3` T-bill yield | Zero leverage / zero shorting | Zero ping/latency/open-auction dependence | Holding horizon: **days, weeks, or a few months** (strictly no scalping)

---

## 1. Empirical Thesis: Why Stable Blue-Chip Dividend Equities Behave Differently

Designing a reliable trading system on mature companies like **KO, PEP, PG, JNJ, WMT, and MCD** is fundamentally different from trading high-beta technology, small-cap momentum, or crypto markets. Five structural properties define the opportunity set and dictate which strategies survive real-world friction:

1. **High Dividend Share of Total Return (25%–45% of Long-Run Compounding):** Over a 25–30 year horizon, reinvested dividends drive a large share of total return in consumer staples, utilities, and mature healthcare. A trading bot that sits in cash during neutral regimes forfeits dividend yield unless idle cash explicitly earns risk-free short-term Treasury bill yield (FRED `DTB3`) and avoids major drawdowns.
2. **Low-Volatility / Low-Beta Anomaly (Structural Risk-Adjusted Edge):** **Blitz & van Vliet (2007)**, **Baker, Bradley & Wurgler (2011)**, and **Frazzini & Pedersen (2014)** document that low-beta, low-volatility equities consistently earn higher risk-adjusted returns (Sharpe ratios) than high-beta equities because leverage-constrained and benchmark-hugging institutional managers overpay for high-beta stocks. Our 56-stock universe sits directly on top of this structural tailwind—meaning **naive equal-weight buy-and-hold (`EW_56`) is already a formidable benchmark** that weak active strategies fail to beat after costs and taxes.
3. **Strong Intra-Cluster Mean Reversion & Substitutability:** Defensive peers (e.g., `KO↔PEP`, `PG↔CL↔KMB`, `LOW↔HD`, `XOM↔CVX`, `SO↔DUK↔ED`) share common demand drivers, input costs, and interest-rate sensitivities. Temporary institutional rebalancing flows, ETF creations/redemptions, or transitory earnings noise create 5-to-30-day relative price dislocations that mean-revert far more reliably than in speculative growth equities (**Jegadeesh 1990**; **Lehmann 1990**; **Gatev, Goetzmann & Rouwenhorst 2006**; **Nagel 2012**).
4. **Slow-Moving Structural Failure Risk ("Fallen Aristocrat" Value Traps):** Blue-chips rarely go to zero overnight, *but* when a moat erodes (e.g., **MMM, T, VFC, GE, INTC, WBA**), drawdowns unfold over 12–48 months and blind mean-reversion bots repeatedly "catch falling knives." Therefore, **every mean-reversion or relative-value strategy MUST include a trend/structural-health guard or meta-labeling filter**.
5. **Latency & Execution Insensitivity:** Because we harvest multi-day liquidity provision, multi-week peer dispersion, and multi-month trend/volatility regimes—not order-book queue priority—execution at day `t+1` open (computed after day `t` close) incurs negligible alpha decay, which we verify directly via mandatory `t+2` (1-day delay) stress tests.

---

## 2. Evidence Audit: Durable Quantitative Edges vs. Retail Myths

| Category | Strategy / Mechanism | Empirical Evidence & Economic Rationale | Verdict for `good-game` |
|---|---|---|---|
| **Durable Edge** | **Volatility-Managed Exposure & Crash-Avoidance Regime Filter** | **Moreira & Muir (2017)** (*JF*) show volatility is persistent while expected returns do not scale proportionally with variance; cutting exposure during high-vol / downtrend regimes (**Faber 2007**) slashes max drawdown and raises Sharpe. | **Core Tier 0 Benchmark & Tier 1/5 Overlay** |
| **Durable Edge** | **Trend-Filtered Multi-Day Mean Reversion (Liquidity Provision)** | **Jegadeesh (1990)**, **Lehmann (1990)**, **Lo & MacKinlay (1990)**, and **Nagel (2012)** (*RFS*) tie short-term reversals to compensation for liquidity provision when intermediaries pull back. Works on liquid large-caps *only* when filtered against downtrends and constrained to multi-day holds to prevent churn. | **Tier 1 Baseline (`T1A`)** |
| **Durable Edge** | **Long-Only Peer-Cluster Relative-Value ("Pairs Switching")** | **Gatev et al. (2006)** (*RFS*), **Do & Faff (2010, 2012)**, and **Krauss (2017)** show relative-value convergence across close economic substitutes; Do & Faff note pure long/short pairs profits compressed post-2002, but **long-only rotation** among dividend peers avoids short-borrow fees & dividend liability while capturing spread reversion. | **Tier 1 Baseline (`T1B`)** |
| **Durable Edge** | **Residual Momentum & Dual Momentum** | **Moskowitz, Ooi & Pedersen (2012)** (*JFE*) document time-series momentum; **Blitz, Huij & Martens (2011)** (*JEF*) prove idiosyncratic (factor-orthogonalized) momentum cuts crash risk vs. raw momentum; **Israel & Moskowitz (2012)** prove momentum is surprisingly **tax-efficient** (lets winners run, cuts losers). | **Tier 1 Baselines (`T1C`, `T1D`)** |
| **Durable Edge** | **Cross-Sectional Regularized ML & Meta-Labeling** | **Gu, Kelly & Xiu (2020)** (*RFS*) show trees and shallow regularized neural nets outperform linear models on cross-sectional return prediction via nonlinear interactions; **López de Prado (2018)** meta-labeling separates signal direction from bet-sizing/filtering to eliminate false positives. | **Tier 2 (`T2A`, `T2B`)** |
| **Conditional / Careful Edge** | **Compact Cross-Stock Deep Learning & Direct Sharpe Portfolio Nets** | **Zhang, Zohren & Roberts (2020)** (*JFDS*) optimize Sharpe directly with differentiable turnover penalties; **MASTER (Li et al., AAAI 2024)** combines temporal + cross-sectional attention + market-regime gating. High risk of overfitting on $N=56$ daily panel without heavy regularization & ensembling. | **Tier 3 (`T3A`, `T3B`) — Strict Regularization** |
| **Conditional / High Leakage Risk** | **Financial NLP, Local LLMs & Time-Series Foundation Models** | **Huang, Wang & Yang (2023)** (FinBERT), **Lopez-Lira & Tang (2023/2025)** (*JFE*), **Chronos (Ansari et al. 2024/2025)**, **TimesFM (Das et al. 2024)**, **Moirai (Woo et al. 2024)** show genuine NLP/distribution-forecasting value, **BUT Glasserman & Lin (2024)** and **Sarkar & Vafa (2024)** prove severe pre-training look-ahead contamination on historical dates. | **Tier 4 — Strictly Leak-Free Protocols Only** |
| **Retail Trap (REJECTED)** | **Naive Technical Indicator Crossovers (MACD, Golden Cross alone, Stochastics)** | Zero economic moat, high whipsaw in sideways staples markets, degrades below buy-and-hold after costs & taxes. | **Explicitly Rejected** |
| **Retail Trap (REJECTED)** | **Raw Next-Day Price Regression (Deep LSTM/Transformer predicting $P_{t+1}$)** | Non-stationary price levels cause models to merely predict $\hat{P}_{t+1} \approx P_t$ (trivial lag-1 copy) with illusionary $R^2 > 0.98$ and negative trading alpha. | **Explicitly Banned** |
| **Retail Trap (REJECTED)** | **Unconstrained Daily RL Agents (PPO/DQN on raw OHLCV)** | Sample-inefficient on ~5,000 daily bars; notoriously memorizes training crashes and churns daily (violating anti-scalping & turnover caps). | **Deferred / Not Prioritized** |

---

## 3. Complete 6-Tier Strategy Testing Ladder

Every strategy across Tiers 0–5 runs on the **exact same unified backtest engine**, **identical 56-stock universe** (plus 71-stock survivorship stress test), **identical EOD `t` → `t+1` open execution**, **identical `DTB3` idle-cash yield**, and **identical transaction-cost model**.

### Tier 0 — Mandatory Benchmarks
1. **`B0_SPY_TR` (Market Benchmark):** 100% invested in `SPY` (total-return, dividend-reinvested).
2. **`B1_EW56_TR` (Universe Benchmark):** Equal-weight ($1/56$ each) across `universe.csv`, rebalanced monthly (total-return, 10 bps cost on rebalance drift).
3. **`B2_VT_EW56` (Volatility-Managed Universe Benchmark; Moreira & Muir 2017):** Scales `EW_56` gross equity exposure daily (with a 2.5% weight no-trade band to suppress churn):
   $$w_{\text{eq},t} = \min\!\left(1.0,\; \frac{\sigma_{\text{target}}}{\hat{\sigma}_{\text{EW56},t}^{(20)}}\right), \quad w_{\text{cash},t} = 1 - w_{\text{eq},t}$$
   where $\sigma_{\text{target}} = 10\%$ annualized and $\hat{\sigma}_{\text{EW56},t}^{(20)}$ is 20-day realized annualized volatility of `EW_56`. Cash earns daily `DTB3`. *Purpose:* Forces active bots to prove genuine alpha beyond trivial volatility scaling.

---

### Tier 1 — Classic Quantitative & Statistical Baselines (Transparent Rules)

#### `T1A_MR_TrendFilter` — Trend-Filtered Multi-Day Mean Reversion
* **Economic Rationale:** Liquidity-provision rebound after temporary panic/flow selling in healthy blue-chip uptrends (**Jegadeesh 1990**; **Connors & Alvarez 2008**; **Nagel 2012**).
* **Mathematical Signal (evaluated at close `t`):**
  - **Uptrend & Quality Health Filter:** $P_{i,t} > \text{SMA}_{200}(P_i)_t$ **and** trailing 126-day return relative to `EW_56` $> -15\%$ (blocks broken Aristocrats / falling knives).
  - **Oversold Composite Score:**
    $$S^{\text{MR}}_{i,t} = \mathbb{I}\!\left[\text{RSI}_2(i,t) < 15\right] + \mathbb{I}\!\left[\overline{\text{IBS}}_3(i,t) < 0.25\right] + \mathbb{I}\!\left[z^{\text{BB}}_{20}(i,t) < -1.5\right]$$
    where $\text{IBS}_t = \frac{C_t - L_t}{H_t - L_t}$ (**explicitly set to `0.5` whenever $H_t - L_t \le 10^{-8}$** to prevent `0/0` NaNs on flat daily bars; Pagonidis 2014) and $z^{\text{BB}}_{20} = (C_t - \text{SMA}_{20}) / \text{SD}_{20}$.
  - **Entry:** Buy when $S^{\text{MR}}_{i,t} \ge 2$, macro crash circuit-breaker is inactive (`VIXCLS` $< 40$ or 20-day VIX slope turning down), and **earnings/filing gap guard** passes (test ablation skipping entries within 2 trading days after an SEC `10-K`/`10-Q` filing or on $> 3.5\hat{\sigma}_{20}$ single-day gap-downs to avoid Post-Earnings Announcement Drift; Bernard & Thomas 1989). Rank eligible candidates by lowest $z^{\text{BB}}_{20}$, hold up to $K_{\max}=12$ concurrent positions weighted by inverse 20-day Garman-Klass volatility ($\le 8\%$ per stock; uninvested capital stays in `DTB3`).
  - **Exit & Anti-Scalping Hold Rule:** Mandatory **minimum 5-trading-day hold** unless the emergency $-8\%$ EOD stop triggers (**evaluated strictly at day `t` Close: $\tilde{C}_{i,t} / \tilde{O}_{i,\text{entry}} - 1 \le -0.08 \implies$ filled at `t+1` Open**, never assumed filled intraday at exact $-8.0\%$). After day 5, exit when $C_{i,t} > \text{SMA}_{10}(P_i)_t$ **or** $z^{\text{BB}}_{20}(i,t) > +0.5$ **or** time-stop at **20 trading days**.
* **Expected Horizon & Turnover:** Mean hold **8–15 trading days** | One-way annual turnover **~300%–500%**.
* **Failure Modes:** Protracted bear markets where $P_t < \text{SMA}_{200}$ leaves strategy mostly in cash (safe, low drawdown, may lag rapid V-bottom rebounds); multi-month fundamental blowups that dip below $\text{SMA}_{200}$ right after entry.

#### `T1B_PeerCluster_RV` — Long-Only Cross-Sectional Peer-Cluster Relative-Value ("Pairs Switching")
* **Economic Rationale:** Captures relative-value convergence among economically interchangeable blue-chips (**Gatev et al. 2006**; **Do & Faff 2010, 2012**; **Krauss 2017**) without shorting costs, margin risk, or paying dividends on short legs.
* **Mathematical Signal (evaluated at close `t`):**
  - Within each of the **13 peer clusters** $c \in \{1,\dots,13\}$ (e.g., `BEVERAGES`: KO/PEP/BF-B; `HOUSEHOLD_PERSONAL`: PG/CL/KMB/CLX/CHD; `INTEGRATED_ENERGY`: XOM/CVX):
    1. Compute each stock's 20-day log total return minus its **cluster cross-sectional median** $\tilde{r}_{c,t}^{(20)}$ (using median rather than mean so a single collapsing stress-pool stock never corrupts peer spread anchors): $\Delta r_{i,c,t}^{(20)} = r_{i,t}^{(20)} - \tilde{r}_{c,t}^{(20)}$ (set to `0.0` if active cluster size $< 2$).
    2. Normalize by the trailing 60-day standard deviation of that spread:
       $$z^{\text{RV}}_{i,c,t} = \frac{\Delta r_{i,c,t}^{(20)}}{\hat{\sigma}\!\left(\Delta r_{i,c}^{(1)}\right)_{t-59:t} \cdot \sqrt{20}}$$
    3. **Structural Divergence Guard (Anti-Falling-Knife):** Require that stock $i$'s 252-day spread vs. cluster $z^{\text{RV},252}_{i,c,t} > -2.0$ **and** trailing 60-day Ornstein-Uhlenbeck half-life of the log price ratio $\tau_{1/2} \in [5, 50]$ trading days.
    4. **Cluster Macro Gate:** Cluster's equal-weight index must be above its 150-day SMA (otherwise cluster budget parks in `DTB3`).
  - **Long-Only Switching Allocation:** Allocate risk-parity budget across active clusters ($\le 20\%$ per cluster, $\le 8\%$ per single stock—critical in 2-stock clusters like `INTEGRATED_ENERGY`, where any excess above $8\%$ parks in `DTB3` or second peer). Inside each active cluster, overweight/hold the peer(s) with most negative $z^{\text{RV}}_{i,c,t} < -1.0$ (or equal-weight cluster peers if none exceed threshold, tilting weight by $\text{softmax}(-\beta z^{\text{RV}}_{i,c,t})$ with hysteresis).
  - **Exit / Rotation:** Rotate out only once $z^{\text{RV}}_{i,c,t} \ge +0.25$ and after $\ge 10$ trading days held (or 45-day max hold).
* **Expected Horizon & Turnover:** Mean hold **15–35 trading days** | One-way annual turnover **~200%–400%**.
* **Failure Modes:** Permanent structural regime break between two historic peers (e.g., LLY surging on GLP-1 drugs while BMY/PFE decline, or WMT outpacing TGT structurally)—strictly mitigated by the 252-day divergence guard and cluster caps.

#### `T1C_DualMom_VolTarget` — Multi-Month Dual Momentum + Volatility Targeting & Cash Switch
* **Economic Rationale:** Harvests persistent intermediate trends (**Moskowitz, Ooi & Pedersen 2012**; **Antonacci 2014**) while stepping into `DTB3` T-bills during protracted equity bear markets (**Faber 2007**; **Moreira & Muir 2017**). Highly tax-efficient (**Israel & Moskowitz 2012**).
* **Mathematical Signal (evaluated every 10 trading days / bi-weekly or monthly at close `t`):**
  - **Skip-Month Risk-Adjusted Momentum Score:** Combine 63-day, 126-day, and 252-day log total returns *excluding* the most recent 10 trading days (avoiding short-term reversal drag), divided by 63-day realized volatility:
    $$M_{i,t} = \frac{1}{3}\left(\frac{r_{i,t-10:t-73}}{\hat{\sigma}_{i,t}^{(63)}} + \frac{r_{i,t-10:t-136}}{\hat{\sigma}_{i,t}^{(63)}} + \frac{r_{i,t-10:t-262}}{\hat{\sigma}_{i,t}^{(63)}}\right)$$
  - **Absolute Momentum Gate:** Stock $i$ is eligible ONLY if its trailing 126-day total return exceeds cumulative 126-day `DTB3` yield **and** $P_{i,t} > \text{SMA}_{150}(P_i)_t$.
  - **Portfolio Construction & Hysteresis:** Select top $K=18$ passing stocks (keep existing holdings as long as they remain in top 26 and pass the absolute gate—eliminating rank-boundary whipsaw). Size via inverse 63-day volatility, subject to sector cap ($\le 30\%$) and portfolio-level 10% volatility target; remaining weight sits in `DTB3`.
* **Expected Horizon & Turnover:** Mean hold **40–90 trading days** | One-way annual turnover **~100%–220%**.
* **Failure Modes:** Sharp V-shaped reversals (e.g., March–May 2020 COVID rebound) or rapid style rotations (2022→2023) causing temporary lag after exiting to cash.

#### `T1D_ResidMom_LowVol` — Residual Momentum & Low-Volatility Risk-Parity Rotation
* **Economic Rationale:** **Blitz, Huij & Martens (2011)** show that ranking stocks on *factor-orthogonalized (residual)* momentum dramatically reduces momentum crash risk relative to total-return momentum. Pairing it with inverse-volatility weighting (**Blitz & van Vliet 2007**) aligns natively with stable dividend payers.
* **Mathematical Signal (monthly rebalance at close `t`):**
  - Estimate trailing 252-day rolling OLS regression for each stock's daily excess return (over `DTB3`):
    $$r_{i,s} - r_{f,s} = \alpha_{i,t} + \beta_{i,t}^{\text{MKT}}(r_{\text{SPY},s} - r_{f,s}) + \beta_{i,t}^{\text{EW}}(r_{\text{EW56},s} - r_{\text{SPY},s}) + \varepsilon_{i,s}$$
  - Compute **126-day Residual Momentum Score** (skipping last 5 days):
    $$\text{RM}_{i,t} = \frac{\sum_{s=t-130}^{t-5} \hat{\varepsilon}_{i,s}}{\sqrt{126} \cdot \text{SD}(\hat{\varepsilon}_{i,t-130:t-5})}$$
  - **Selection & Weighting:** Hold top $K=20$ stocks with rank hysteresis (hold until rank $> 28$) conditioned on $P_{i,t} > \text{SMA}_{200}(P_i)_t$ or `EW_56` breadth $> 40\%$, weighted by $w_i \propto 1 / \hat{\sigma}_{i,t}^{(63)}$ with portfolio vol scaling to 10% and residual cash in `DTB3`.
* **Expected Horizon & Turnover:** Mean hold **45–90 trading days** | One-way annual turnover **~90%–180%**.
* **Failure Modes:** Narrow mega-cap rallies where cross-sectional idiosyncratic dispersion collapses; prolonged low-volatility underperformance during speculative liquidity surges.

---

### Tier 2 — GPU-Accelerated Tabular ML & Meta-Labeling (RTX 5090)

#### `T2A_GBDT_CSRank` — Cross-Sectional Gradient Boosted Trees (LightGBM / XGBoost / CatBoost)
* **Economic Rationale:** **Gu, Kelly & Xiu (2020)** (*RFS*) demonstrate that boosted trees capture nonlinear interactions between momentum, volatility, reversal, and macro regimes far better than linear factor scores without needing massive sample sizes.
* **Architecture & Training Spec:**
  - Models: Ensemble of **XGBoost** (`tree_method="hist", device="cuda"`), **CatBoost** (`task_type="GPU"`), and **LightGBM** (CPU/GPU histogram, fast on 24-thread i9-12900K).
  - Features: ~35–42 strictly leak-free cross-sectional & macro-regime features defined in `02_universe_and_data_engineering.md`.
  - Target: **20-day and 60-day volatility-normalized cross-sectional excess return** (`Huber` regression and `LambdaRank` cross-sectional ranking across the 56 stocks on each date `t`).
  - Anti-Overfitting Regularization: Shallow trees (`max_depth` $\in [3, 5]$), strong L2 regularization (`reg_lambda` $\in [5, 50]$), high `min_child_samples` ($\ge 200$), column subsampling (`colsample_bytree` $\in [0.5, 0.7]$), trained inside **expanding walk-forward windows** with **Purged & Embargoed 5-Fold CV** (`purge = horizon`, `embargo = 5d`; **López de Prado 2018**).
  - Portfolio Translation: Rebalance weekly/bi-weekly with rank hysteresis (buy top 15, hold until rank $> 24$), inverse-vol weights, and macro cash gate.
* **Expected Horizon & Turnover:** Mean hold **20–55 trading days** | One-way annual turnover **~180%–350%**.
* **Failure Modes:** Feature-importance drift across interest-rate regimes (zero-rate 2010–2021 vs. 4%+ rate 2022–2026); mitigated by expanding refits every 12 months and testing regime-normalized inputs.

#### `T2B_MetaLabel_Filter` — Triple-Barrier Meta-Labeling on Tier 1 Signals (López de Prado 2018)
* **Economic Rationale:** Separating *side* (Tier 1 economic rule proposes buy) from *bet sizing / veto* (ML predicts whether the signal will work in the current volatility/macro/peer context) achieves higher precision and slashes drawdowns on falling-knife events (`MMM`, `VFC`, `INTC`, `T`).
* **Mathematical Spec:**
  - Primary candidates: Union of entry signals from `T1A_MR_TrendFilter` and `T1B_PeerCluster_RV`.
  - **Triple-Barrier Label:** From entry fill at `t+1` open with trailing 20d volatility $\hat{\sigma}_{i,t}$, set upper profit barrier $+2.0\hat{\sigma}_{i,t}\sqrt{H}$, lower stop barrier $-1.5\hat{\sigma}_{i,t}\sqrt{H}$, and vertical holding barrier $H=20$ trading days (after minimum 5-day hold). Binary meta-label $y_m = 1$ if realized trade excess return over `DTB3` exceeds $+25\text{ bps}$ (cost buffer), else $0$.
  - Secondary GPU GBDT classifier outputs calibrated probability $\hat{p}_{i,t}$ (isotonic/Platt calibration inside training fold only).
  - **Bet Sizing:** Execute ONLY if $\hat{p}_{i,t} > 0.55$, scaling base position weight by $\min\!\left(1.0,\; \frac{\hat{p}_{i,t} - 0.50}{0.25}\right)$.
* **Expected Horizon & Turnover:** Mean hold **12–25 trading days** | One-way annual turnover **~180%–320%** (lower than unfiltered Tier 1!).

---

### Tier 3 — GPU-Accelerated Deep Learning & Direct Portfolio Models (PyTorch on RTX 5090)

> **Small-$N$ Panel Warning:** With $N=56$ stocks and ~4,500–6,500 daily training dates, effective independent non-overlapping 20-day blocks number only ~225–325. While **Kelly, Malamud & Zhou (2024)** (*JF*) show overparameterized models can succeed *only under strong ridge/norm shrinkage*, unregularized deep networks severely overfit daily equity panels. Every Tier 3 model therefore enforces **parameter budgets $< 250\text{K}$**, **strong weight decay ($\ge 10^{-2}$)**, **dropout ($\ge 0.3$)**, **gradient clipping**, **cosine annealing**, and **5-seed ensemble averaging**.

#### `T3A_Compact_TCN_GRU` — Sequence Encoder for Multi-Week Return Ranking
* **Architecture:** Shared-weight 2-layer causal Dilated Temporal Convolutional Network (TCN) + 1-layer GRU (`hidden_dim=64`) reading a 60-day rolling window of standardized per-stock + macro features, outputting predicted 20-day volatility-normalized cross-sectional excess return.
* **Loss:** Cross-sectional Spearman/Pearson IC loss (differentiable Pearson correlation on each cross-sectional date `t`) + Huber loss, directly aligning gradient updates with cross-sectional ranking quality rather than noisy market-level beta.
* **Expected Horizon & Turnover:** Weekly/bi-weekly rebalance with hysteresis → mean hold **20–50 trading days** | Turnover **~200%–350%**.

#### `T3B_CrossStock_PeerAttn` — Market-Guided Peer-Graph Portfolio Transformer
* **Architecture:** Inspired by **MASTER (Li et al., AAAI 2024)** and **Deep Learning for Portfolio Optimization (Zhang, Zohren & Roberts 2020, *JFDS*)**:
  1. Per-stock 60-day temporal encoder (`Linear → LayerNorm → 1-layer GRU/Conv1D`, `d=48`), **strictly free of stock-ID embeddings** so the network is permutation-equivariant and generalizes zero-shot to arbitrary universe sizes ($N_t = 56$ primary, $71$ survivorship stress pool, or $55$ leave-one-stock-out!).
  2. **Peer-Cluster-Biased Cross-Sectional Multi-Head Attention:** All $N_t$ active stocks attend to each other on day `t` with a learnable scalar attention bias added for pairs `(i, j)` sharing the same `peer_cluster` or `gics_sector`—explicitly modeling KO↔PEP, PG↔CL, XOM↔CVX co-movement regardless of universe size $N_t$.
  3. **Macro-State Gating & Variable-$N_t$ Portfolio Head:** Macro context vector (`VIXCLS`, `T10Y3M`, `BAA10Y`, `DTB3`, `EW_56` breadth) gates each stock token into a **shared per-stock scalar logit projection** (`Linear(d, 1)`), concatenated with **1 learnable macro-conditioned `CASH_DTB3` logit**, producing an **$(N_t + 1)$-way long-only weight vector** via temperature-scaled Softmax ($w_i \ge 0$, $\sum_{i=1}^{N_t} w_i + w_{\text{cash}} = 1$, plus smooth renormalization clamping $w_i \le 0.08$).
* **Differentiable Objective Function (Anti-Scalping Built Into the Loss!):**
  $$\mathcal{L} = -\widehat{\text{Sortino}}\!\left(\{R^{\text{net}}_t\}\right) + \lambda_{\text{turn}} \cdot \frac{1}{T}\sum_t \|w_t - w_{t-1}\|_1 + \lambda_{\text{conc}} \cdot \frac{1}{T}\sum_t \sum_{i=1}^{56} w_{i,t}^2$$
  where $R^{\text{net}}_t = \sum_i w_{i,t-1} r_{i,t} + w_{\text{cash},t-1} r_{f,t} - c \cdot \|w_t - w_{t-1}\|_1$ ($c = 10\text{ bps}$). Tuning $\lambda_{\text{turn}}$ directly enforces multi-week/multi-month holding smoothness during backpropagation!
* **Expected Horizon & Turnover:** Mean hold **25–65 trading days** | Turnover **~150%–300%**.

---

### Tier 4 — LLMs & Emerging AI Technologies (With Mandatory Leakage Audit)

Your local **NVIDIA RTX 5090 (32 GB GDDR7 VRAM)** and **128 GB RAM** unlock modern AI capabilities completely locally and for free—*provided* we ruthlessly separate genuine signal from temporal look-ahead contamination.

#### Track 4A — Local Financial NLP & Open-Weights LLMs on SEC EDGAR Filings
* **Models Fitting Comfortably on RTX 5090 (32 GB VRAM):**
  - **FinBERT (`ProsusAI/finbert`; Araci 2019, trained strictly on pre-2019 Reuters TRC2 + Financial PhraseBank; uploaded unchanged to HF Hub `2022-03-02`):** 110M params (<1 GB VRAM). Scores `10-K`/`10-Q` filing sentiment/risk shifts strictly on **`2020-01-02+`** as a **post-2020 overlay/veto ablation** (NOT as an input column to `2000–2026` expanding WFO models). Use a bounded, fault-tolerant HTML/text extractor on SEC filing `.htm`/`.txt` archives with automatic fallback to `submissions` filing-cadence/8-K event flags if an issuer's custom iXBRL layout lacks clean Item 1A/7 anchors.
  - **Quantized Local LLMs (27B–32B 4-bit GGUF/AWQ ~17–20 GB VRAM, or 7B–14B BF16 ~14–28 GB VRAM via `llama-cpp-python` / Ollama / `transformers`):** Strictly reserved for **post-cutoff prospective / Phase 3 Paper Trading** structured JSON risk-flag extraction from new SEC `10-K`/`10-Q` filings.
* **Operational Frequency:** Slow-moving quarterly/event signal (4–8 filings/year per stock)—naturally fits multi-week to multi-month holding horizons with near-zero turnover!

#### Track 4B — Pre-Trained Time-Series Foundation Models (TSFMs)
* **Candidate Models & Live-Verified HuggingFace Release Cutoffs:**
  - **`amazon/chronos-t5-small`:** Released **`2024-02-21`** (leak-free strictly on `2024-03-01` → `2026-12-08`).
  - **`google/timesfm-1.0-200m-pytorch` / `timesfm-2.0-500m-pytorch`:** Released **`2024-08-29`** / **`2024-12-24`**.
  - **`amazon/chronos-bolt-small`:** Released **`2024-11-25`**.
  - **`amazon/chronos-2` (`chronos-forecasting==3.0.0`):** Released **`2025-10-30`** (leak-free strictly on `2025-11-01` → `2026-12-08`).
* **Best Quantitative Use Case & Strict Scope Rule:** Because **zero** TSFMs existed prior to `2024-02-21`, TSFMs **CANNOT** be tuned/selected on `Val (2018–2021)` and **CANNOT** enter the frozen `2008–2026` Full-WFO / `2022–2026` Final-OOS Tier 5 ensemble! Instead, evaluate Chronos (`chronos-t5-small` post-`2024-03-01` and/or `chronos-2` post-`2025-11-01`) strictly as a **standalone zero-shot prospective volatility/tail-quantile risk-sizing diagnostic** (forecasting 20-day log-volatility quantiles $q_{0.10}, q_{0.90}$, never raw point returns) for Phase 3 live monitoring.

#### Track 4C — LLM-Assisted Offline Quantitative Research Loop
* **Inspired by RD-Agent (Microsoft Research 2024/2025):** Use LLMs strictly *offline* to propose economically motivated alpha hypotheses, synthesize clean Python feature expressions, audit backtest code for look-ahead bugs, and summarize regime-sliced ablation tables. Because LLM weights never score historical market dates directly, **pre-training leakage is structurally zero** (only standard multiple-testing control via DSR/PBO applies!).

#### MANDATORY Leakage & Temporal-Contamination Audit for LLMs & TSFMs
**Glasserman & Lin (2024)** and **Sarkar & Vafa (2024)** prove that pretrained LLMs memorize corporate outcomes, macro crises, and future news contained in their pre-training corpora, creating **massive artificial alpha** when backtested on pre-cutoff historical dates (even when prompts only contain past headlines or filings!). Similarly, TSFMs trained on public web financial series may have seen historical equity trajectories.

| Use Case / Test Window | Leakage Status | Permitted Role in Phase 2 (`good-game`) |
|---|---|---|
| **Pre-cutoff LLM trading signals** (e.g., 2025-cutoff LLM scoring 2015–2024 SEC filings/news) | **CONTAMINATED (Look-Ahead Bias)** | **FORBIDDEN** from claiming backtest Sharpe/CAGR superiority or entering Tier 5 backtest ensembles. |
| **Anonymized / Entity- & Date-Neutered SEC Text Extraction** (strip company/brand/product names, ticker, dates, dollar scales per Glasserman & Lin 2024) | **Partially Mitigated (Residual Leakage Possible)** | **Diagnostic Ablation Only** — useful to measure raw text-feature plausibility, never sole proof of live alpha. |
| **Pre-2019 FinBERT (`ProsusAI/finbert`, trained on pre-2019 corpora)** tested strictly on **2020–2026** | **Clean Post-Training Corpus (`2020–2026`)** | **Permitted as a standalone post-2020 overlay ablation** (`2020–2021` Val → `2022–2026` Final-OOS); NOT mixed into `2000–2026` Full-WFO base models. |
| **TSFMs (`chronos-t5` Feb 2024, `chronos-bolt` Nov 2024, `chronos-2` Oct 2025) & Modern LLMs** tested strictly **after release date** | **100% Leak-Free Post-Release** | **Standalone Prospective Diagnostic & Phase 3 Live Path** — evaluate strictly after exact HF `createdAt` date (`2024-03+` / `2025-11+`); **excluded from `2018–2021` Val & `2022–2026` Tier 5 ensemble**. |
| **Offline LLM Hypothesis / Code / Ablation Assistant (Track 4C)** | **Zero Weight Leakage** | **Permitted across all phases** — every generated feature/rule still counts toward exact trial count $N$ in Deflated Sharpe Ratio (DSR)! |

---

### Tier 5 — Portfolio Construction, Orthogonal Ensemble & Risk Overlay

Rather than betting capital on a single model family or overfitting unconstrained Markowitz weights to the 4-year COVID-dominated `Val (2018–2021)` window, Tier 5 selects the best surviving candidate per economic family on `Val (2018–2021)` and blends the **3 orthogonal sleeves using constrained inverse-volatility / equal-risk-contribution weights** estimated over the `2008–2021` stitched OOS WFO track record within locked structural risk-budget bounds:
1. **Sleeve A — Defensive Trend / Residual-Momentum Core (~40–50% risk budget):** Best validated winner from `T1C` / `T1D` (slow-moving, 40–90d hold, tax-efficient crash avoidance).
2. **Sleeve B — Mean Reversion / Peer-Cluster Relative Value (~25–30% risk budget):** Best validated winner from `T1A` / `T1B` / `T2B` (meta-labeled pullbacks & KO↔PEP peer switching, 10–30d hold, strong in sideways/choppy markets where trend lags).
3. **Sleeve C — Cross-Sectional GPU ML / Portfolio Net (~25–30% risk budget):** Best validated winner from `T2A` / `T3A` / `T3B` (nonlinear feature interactions & cross-stock attention, 20–60d hold; promoted ONLY if it improves Validation Sharpe/Sortino *and* reduces ensemble correlation below 0.75 vs. Sleeves A & B).

**Mandatory Portfolio Risk & Anti-Scalping Overlay (Applied to Tier 1–5 Active Strategies; Tier 0 Benchmarks Exempt):**
* **Target-Weight Position & Concentration Limits:** At every rebalance/order calculation, clamp target weights to: Single stock $\le 8\%$ NAV | Single peer cluster $\le 20\%$ NAV | Single GICS sector $\le 30\%$ NAV. If fewer than 8 stocks have positive target weight while gross equity target $> 50\%$, scale target equity weights proportionally so $\sum_i w_i = 50\%$ (excess in `DTB3`). *(Note: Between trades, natural market-price drift while positions are held inside the 1.5% no-trade band or 5-day hold lock may temporarily lift drifted weights slightly above target caps—unit tests enforce exact `8%/20%/30%` on emitted target weights and `9.5%/23%/34%` ceiling on drifted EOD weights.)*
* **Inverse-Volatility Sizing & Portfolio Vol Target:** Target 10%–12% annualized volatility using 20-day covariance/diagonal vol estimator; unallocated weight earns `DTB3`.
* **Drawdown Circuit Breaker (Smooth Throttling):** If rolling portfolio drawdown reaches $-10\%$, scale max equity allocation linearly down to $50\%$ at $-15\%$ DD; restore smoothly once portfolio equity crosses back above its 20-day EMA.
* **No-Trade Band & Minimum Hold:** Suppress target weight trades where $|\Delta w_i| < 1.5\%$ of NAV and enforce a 5-trading-day minimum hold per newly entered ticker (except emergency stop/circuit-breaker), keeping Tier 5 annual one-way turnover strictly **$\le 400\%$**.

---

## 4. Verified Academic & Practitioner References

1. **Ansari, A. F., et al. (2024/2025).** *Chronos: Learning the Language of Time Series* & *Chronos-2: From Univariate to Universal Forecasting.* arXiv.
2. **Antonacci, G. (2014).** *Dual Momentum Investing: An Innovative Strategy for Higher Returns with Lower Risk.* McGraw-Hill.
3. **Arnott, R. D., Berkin, A. L., & Ye, J. (2000).** "How Well Have Taxable Investors Been Served in the 1980s and 1990s?" *The Journal of Portfolio Management*, 26(4), 84–93.
4. **Bailey, D. H., Borwein, J., López de Prado, M., & Zhu, Q. J. (2014/2017).** "The Probability of Backtest Overfitting." *Journal of Computational Finance*, 20(4), 39–69.
5. **Bailey, D. H., & López de Prado, M. (2014).** "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality." *Journal of Portfolio Management*, 40(5), 94–107.
6. **Baker, M., Bradley, B., & Wurgler, J. (2011).** "Benchmarks as Limits to Arbitrage: Understanding the Low-Volatility Anomaly." *Financial Analysts Journal*, 67(1), 40–54.
7. **Blitz, D., Huij, J., & Martens, M. (2011).** "Residual Momentum." *Journal of Empirical Finance*, 18(3), 506–521.
8. **Blitz, D., & van Vliet, P. (2007).** "The Volatility Effect: Lower Risk without Lower Return." *Journal of Portfolio Management*, 34(1), 102–113.
9. **Connors, L., & Alvarez, C. (2008).** *Short Term Trading Strategies That Work.* TradingMarkets Publishing.
10. **Das, A., Kong, W., Sen, R., & Zhou, Y. (2024).** "A Decoder-Only Foundation Model for Time-Series Forecasting (TimesFM)." *ICML 2024*.
11. **Do, B., & Faff, R. (2010).** "Are Pairs Trading Profits Declining?" *Financial Analysts Journal*, 66(4), 104–117.
12. **Do, B., & Faff, R. (2012).** "Are Pairs Trading Profits Robust to Trading Costs?" *Journal of Financial Research*, 35(2), 261–287.
13. **Faber, M. T. (2007).** "A Quantitative Approach to Tactical Asset Allocation." *Journal of Wealth Management*, 9(4), 69–79.
14. **Frazzini, A., & Pedersen, L. H. (2014).** "Betting Against Beta." *Journal of Financial Economics*, 111(1), 1–25.
15. **Garman, M. B., & Klass, M. J. (1980).** "On the Estimation of Security Price Volatilities from Historical Data." *Journal of Business*, 53(1), 67–78.
16. **Gatev, E., Goetzmann, W. N., & Rouwenhorst, K. G. (2006).** "Pairs Trading: Performance of a Relative-Value Arbitrage Rule." *Review of Financial Studies*, 19(3), 797–827.
17. **Glasserman, P., & Lin, C. (2024).** "Assessing Look-Ahead Bias in Stock Return Predictions Generated by GPT Sentiment Analysis." Working Paper / arXiv.
18. **Gu, S., Kelly, B., & Xiu, D. (2020).** "Empirical Asset Pricing via Machine Learning." *Review of Financial Studies*, 33(5), 2223–2273.
19. **Hansen, P. R. (2005).** "A Test for Superior Predictive Ability." *Journal of Business & Economic Statistics*, 23(4), 365–380.
20. **Harvey, C. R., Liu, Y., & Zhu, H. (2016).** "...and the Cross-Section of Expected Returns." *Review of Financial Studies*, 29(1), 5–68.
21. **Huang, A. H., Wang, H., & Yang, Y. (2023).** "FinBERT: A Large Language Model for Extracting Information from Financial Text." *Contemporary Accounting Research*, 40(2), 806–841.
22. **Israel, R., & Moskowitz, T. J. (2012/2013).** "How Tax Efficient Are Equity Styles?" *University of Chicago Booth / AQR Working Paper*.
23. **Jegadeesh, N. (1990).** "Evidence of Predictable Behavior of Security Returns." *Journal of Finance*, 45(3), 881–898.
24. **Kelly, B., Malamud, S., & Zhou, K. (2024).** "The Virtue of Complexity in Return Prediction." *Journal of Finance*, 79(1), 459–503.
25. **Krauss, C. (2017).** "Statistical Arbitrage Pairs Trading Strategies: Review and Outlook." *Journal of Economic Surveys*, 31(2), 513–545.
26. **Lehmann, B. N. (1990).** "Fads, Martingales, and Market Efficiency." *Quarterly Journal of Economics*, 105(1), 1–28.
27. **Li, T., Liu, Z., Shen, Y., Wang, X., Chen, H., & Huang, S. (2024).** "MASTER: Market-Guided Stock Transformer for Stock Price Forecasting." *AAAI 2024*.
28. **Lo, A. W., & MacKinlay, A. C. (1990).** "When Are Contrarian Profits Due to Stock Market Overreaction?" *Review of Financial Studies*, 3(2), 175–205.
29. **López de Prado, M. (2018).** *Advances in Financial Machine Learning.* Wiley.
30. **Lopez-Lira, A., & Tang, Y. (2023/2025).** "Can ChatGPT Forecast Stock Price Movements? Return Predictability and Large Language Models." *Journal of Financial Economics* / arXiv.
31. **Martin, P., & McCann, B. (1989).** *The Investor's Guide to Fidelity Funds* (Ulcer Index). Wiley.
32. **Moreira, A., & Muir, T. (2017).** "Volatility-Managed Portfolios." *Journal of Finance*, 72(4), 1611–1644.
33. **Moskowitz, T. J., Ooi, Y. H., & Pedersen, L. H. (2012).** "Time Series Momentum." *Journal of Financial Economics*, 104(2), 228–250.
34. **Nagel, S. (2012).** "Evaporating Liquidity." *Review of Financial Studies*, 25(7), 2085–2121.
35. **Politis, D. N., & Romano, J. P. (1994).** "The Stationary Bootstrap." *Journal of the American Statistical Association*, 89(428), 1303–1313.
36. **Sarkar, S. K., & Vafa, K. (2024).** "Lookahead Bias in Pretrained Language Models." Working Paper / OpenReview.
37. **White, H. (2000).** "A Reality Check for Data Snooping." *Econometrica*, 68(5), 1097–1126.
38. **Woo, G., Liu, C., Kumar, A., Xiong, C., Savarese, S., & Sahoo, D. (2024).** "Unified Training of Universal Time Series Forecasting Transformers (Moirai)." *ICML 2024*.
39. **Zhang, Z., Zohren, S., & Roberts, S. (2020).** "Deep Learning for Portfolio Optimization." *Journal of Financial Data Science*, 2(4), 8–20.
