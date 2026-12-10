# Plain-English Experiment Conclusion — `T2A_GBDT_CSRank` (`val_2018_2021`)

- **Tier & Role:** `Tier2` | Role: `candidate`
- **Window Tested:** `2018-01-02` to `2021-12-31` (3.99 years, 1008 trading days)

## 1. Plain-Language Bottom Line
- **Compound Annual Growth (CAGR):** **7.73%/yr** pre-tax (**5.42%/yr** after US retail capital-gains & dividend taxes).
- **Sharpe Ratio (return earned above T-bills per unit of total bounce/volatility):** **0.621** pre-tax (**0.443** after tax).
- **Sortino Ratio (return earned per unit of bad downside drops only):** **0.053**.
- **Ulcer Performance Index / UPI (excess return divided by depth-and-duration of underwater pain):** **1.051**.
- **Worst Peak-to-Trough Drop (Max Drawdown):** **-14.76%**, taking at most **14.7 months** (309 trading days) to recover a prior peak.
- **Trading Pace & Anti-Scalping Check:** Median hold **18.5 trading days**, mean hold **28.0 trading days**, one-way annual turnover **784.2%/yr**, sitting **23.3%** on average in safe T-bill cash.

## 2. Real $10,000.00 USD Interactive Brokers (`IBKR Pro Tiered + SHV Sweep`) Result
- Starting with **$10,000.00**, the account finished at **$12,491.98** after collecting **$770.05** in cash dividends and paying **$459.39** in exact Interactive Brokers commissions across **1262** orders.

## 3. Economic & Behavioral Takeaway
Full Tier 2A Ensemble combining GPU XGBoost (Huber + LambdaRank) + LightGBM + CatBoost across 20d & 60d volatility-normalized cross-sectional excess returns, refitted annually with 61-day pre-January purge.
