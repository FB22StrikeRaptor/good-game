# Plain-English Experiment Conclusion — `T2A_GBDT_CSRank` (`stitched_2008_2021`)

- **Tier & Role:** `Tier2` | Role: `candidate`
- **Window Tested:** `2008-01-02` to `2021-12-31` (14.00 years, 3526 trading days)

## 1. Plain-Language Bottom Line
- **Compound Annual Growth (CAGR):** **8.50%/yr** pre-tax (**6.11%/yr** after US retail capital-gains & dividend taxes).
- **Sharpe Ratio (return earned above T-bills per unit of total bounce/volatility):** **0.846** pre-tax (**0.606** after tax).
- **Sortino Ratio (return earned per unit of bad downside drops only):** **0.074**.
- **Ulcer Performance Index / UPI (excess return divided by depth-and-duration of underwater pain):** **1.364**.
- **Worst Peak-to-Trough Drop (Max Drawdown):** **-17.57%**, taking at most **25.9 months** (543 trading days) to recover a prior peak.
- **Trading Pace & Anti-Scalping Check:** Median hold **20.0 trading days**, mean hold **32.8 trading days**, one-way annual turnover **570.2%/yr**, sitting **31.0%** on average in safe T-bill cash.

## 2. Real $10,000.00 USD Interactive Brokers (`IBKR Pro Tiered + SHV Sweep`) Result
- Starting with **$10,000.00**, the account finished at **$25,812.19** after collecting **$4,331.31** in cash dividends and paying **$1,506.44** in exact Interactive Brokers commissions across **4054** orders.

## 3. Economic & Behavioral Takeaway
Full Tier 2A Ensemble combining GPU XGBoost (Huber + LambdaRank) + LightGBM + CatBoost across 20d & 60d volatility-normalized cross-sectional excess returns, refitted annually with 61-day pre-January purge.
