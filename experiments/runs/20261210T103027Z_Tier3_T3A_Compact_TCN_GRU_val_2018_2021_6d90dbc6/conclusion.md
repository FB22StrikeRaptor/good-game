# Plain-English Experiment Conclusion — `T3A_Compact_TCN_GRU` (`val_2018_2021`)

- **Tier & Role:** `Tier3` | Role: `candidate`
- **Window Tested:** `2018-01-02` to `2021-12-31` (3.99 years, 1008 trading days)

## 1. Plain-Language Bottom Line
- **Compound Annual Growth (CAGR):** **11.79%/yr** pre-tax (**8.37%/yr** after US retail capital-gains & dividend taxes).
- **Sharpe Ratio (return earned above T-bills per unit of total bounce/volatility):** **0.964** pre-tax (**0.679** after tax).
- **Sortino Ratio (return earned per unit of bad downside drops only):** **0.084**.
- **Ulcer Performance Index / UPI (excess return divided by depth-and-duration of underwater pain):** **2.165**.
- **Worst Peak-to-Trough Drop (Max Drawdown):** **-13.37%**, taking at most **12.7 months** (266 trading days) to recover a prior peak.
- **Trading Pace & Anti-Scalping Check:** Median hold **22.0 trading days**, mean hold **33.7 trading days**, one-way annual turnover **593.3%/yr**, sitting **25.2%** on average in safe T-bill cash.

## 2. Real $10,000.00 USD Interactive Brokers (`IBKR Pro Tiered + SHV Sweep`) Result
- Starting with **$10,000.00**, the account finished at **$14,047.63** after collecting **$830.38** in cash dividends and paying **$399.21** in exact Interactive Brokers commissions across **1097** orders.

## 3. Economic & Behavioral Takeaway
5-seed (`[42, 137, 256, 512, 1024]`) Causal Dilated TCN + GRU sequence encoder (14,049 params/seed < 250K cap) trained with differentiable cross-sectional Pearson IC + Huber loss on 60-day rolling panels.
