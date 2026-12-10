# Plain-English Experiment Conclusion — `T2A_XGB_CUDA` (`wfo_dev_2008_2017`)

- **Tier & Role:** `Tier2` | Role: `candidate`
- **Window Tested:** `2008-01-02` to `2017-12-29` (9.99 years, 2518 trading days)

## 1. Plain-Language Bottom Line
- **Compound Annual Growth (CAGR):** **10.07%/yr** pre-tax (**7.24%/yr** after US retail capital-gains & dividend taxes).
- **Sharpe Ratio (return earned above T-bills per unit of total bounce/volatility):** **0.982** pre-tax (**0.695** after tax).
- **Sortino Ratio (return earned per unit of bad downside drops only):** **0.087**.
- **Ulcer Performance Index / UPI (excess return divided by depth-and-duration of underwater pain):** **1.640**.
- **Worst Peak-to-Trough Drop (Max Drawdown):** **-17.69%**, taking at most **21.9 months** (459 trading days) to recover a prior peak.
- **Trading Pace & Anti-Scalping Check:** Median hold **20.0 trading days**, mean hold **33.9 trading days**, one-way annual turnover **607.2%/yr**, sitting **25.2%** on average in safe T-bill cash.

## 2. Real $10,000.00 USD Interactive Brokers (`IBKR Pro Tiered + SHV Sweep`) Result
- Starting with **$10,000.00**, the account finished at **$22,110.33** after collecting **$3,074.81** in cash dividends and paying **$1,051.98** in exact Interactive Brokers commissions across **2825** orders.

## 3. Economic & Behavioral Takeaway
GPU XGBoost (`device='cuda'`) cross-sectional Huber + LambdaRank ranker across 20d/60d excess returns.
