# Plain-English Experiment Conclusion — `T2A_XGB_CUDA` (`val_2018_2021`)

- **Tier & Role:** `Tier2` | Role: `candidate`
- **Window Tested:** `2018-01-02` to `2021-12-31` (3.99 years, 1008 trading days)

## 1. Plain-Language Bottom Line
- **Compound Annual Growth (CAGR):** **6.92%/yr** pre-tax (**4.96%/yr** after US retail capital-gains & dividend taxes).
- **Sharpe Ratio (return earned above T-bills per unit of total bounce/volatility):** **0.554** pre-tax (**0.407** after tax).
- **Sortino Ratio (return earned per unit of bad downside drops only):** **0.047**.
- **Ulcer Performance Index / UPI (excess return divided by depth-and-duration of underwater pain):** **0.832**.
- **Worst Peak-to-Trough Drop (Max Drawdown):** **-15.46%**, taking at most **14.9 months** (314 trading days) to recover a prior peak.
- **Trading Pace & Anti-Scalping Check:** Median hold **14.0 trading days**, mean hold **26.7 trading days**, one-way annual turnover **784.9%/yr**, sitting **22.2%** on average in safe T-bill cash.

## 2. Real $10,000.00 USD Interactive Brokers (`IBKR Pro Tiered + SHV Sweep`) Result
- Starting with **$10,000.00**, the account finished at **$12,125.77** after collecting **$791.99** in cash dividends and paying **$466.25** in exact Interactive Brokers commissions across **1280** orders.

## 3. Economic & Behavioral Takeaway
GPU XGBoost (`device='cuda'`) cross-sectional Huber + LambdaRank ranker across 20d/60d excess returns.
