# Cycle 5 Summary — Tier 4 Leak-Free Financial NLP (`ProsusAI/finbert`) & TSFM (`Chronos`) Audit

> **Strict Anti-Contamination Protocol (Glasserman & Lin 2024; Sarkar & Vafa 2024):**
> 1. `ProsusAI/finbert` (trained strictly on pre-2019 corpora) scored post-2019 SEC `10-K`/`10-Q` filings (`filingDate + 1 NYSE trading day`) into `panel_tier4_features_v1.parquet` and was evaluated strictly on `2020–2021` Validation (`Final-OOS 2022–2026` remains locked until Cycle 6!).
> 2. Zero-shot `amazon/chronos-t5-small` (released `2024-02-21`, scored strictly `>= 2024-03-01`) and `amazon/chronos-2` (released `2025-10-30`, scored strictly `>= 2025-11-01`) forecasted 20-day log-volatility quantiles (`q10, q90`) into `panel_tier4_features_v1.parquet` with **100% `NaN` enforced before release dates**, reserved strictly as standalone post-release prospective diagnostics in Cycle 6 (excluded from `2018–2021` Val & Tier 5 ensemble).

## Post-2020 Validation Ablation (`2020-01-02` -> `2021-12-31`)

| Strategy | Pre-Tax CAGR | Sharpe | MaxDD | Turnover | $10k IBKR End |
|---|---:|---:|---:|---:|---:|
| `T1D_Base_2020_2021` (No NLP) | 10.78% | **0.964** | -14.89% | 300% | $11,684 |
| `T4A_FinBERT_Overlay` (+SEC FinBERT) | 12.25% | **1.051** | -14.68% | 341% | $12,680 |
