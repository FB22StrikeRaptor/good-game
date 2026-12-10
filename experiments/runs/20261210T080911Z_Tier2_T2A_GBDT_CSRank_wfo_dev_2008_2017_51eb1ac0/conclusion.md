# Plain-English Experiment Conclusion — `T2A_GBDT_CSRank` (`wfo_dev_2008_2017`)

- **Tier & Role:** `Tier2` | Role: `candidate`
- **Window Tested:** `2008-01-02` to `2017-12-29` (9.99 years, 2518 trading days)

## 1. Plain-Language Bottom Line
- **Compound Annual Growth (CAGR):** **9.96%/yr** pre-tax (**7.15%/yr** after US retail capital-gains & dividend taxes).
- **Sharpe Ratio (return earned above T-bills per unit of total bounce/volatility):** **0.970** pre-tax (**0.686** after tax).
- **Sortino Ratio (return earned per unit of bad downside drops only):** **0.086**.
- **Ulcer Performance Index / UPI (excess return divided by depth-and-duration of underwater pain):** **1.574**.
- **Worst Peak-to-Trough Drop (Max Drawdown):** **-17.95%**, taking at most **26.3 months** (553 trading days) to recover a prior peak.
- **Trading Pace & Anti-Scalping Check:** Median hold **20.0 trading days**, mean hold **34.1 trading days**, one-way annual turnover **604.3%/yr**, sitting **25.4%** on average in safe T-bill cash.

## 2. Real $10,000.00 USD Interactive Brokers (`IBKR Pro Tiered + SHV Sweep`) Result
- Starting with **$10,000.00**, the account finished at **$22,319.83** after collecting **$3,075.93** in cash dividends and paying **$1,050.93** in exact Interactive Brokers commissions across **2819** orders.

## 3. Economic & Behavioral Takeaway
Full Tier 2A Ensemble combining GPU XGBoost (Huber + LambdaRank) + LightGBM + CatBoost across 20d & 60d volatility-normalized cross-sectional excess returns, refitted annually with 61-day pre-January purge.
