# Plain-English Experiment Conclusion — `T3A_Compact_TCN_GRU` (`wfo_dev_2008_2017`)

- **Tier & Role:** `Tier3` | Role: `candidate`
- **Window Tested:** `2008-01-02` to `2017-12-29` (9.99 years, 2518 trading days)

## 1. Plain-Language Bottom Line
- **Compound Annual Growth (CAGR):** **10.29%/yr** pre-tax (**7.32%/yr** after US retail capital-gains & dividend taxes).
- **Sharpe Ratio (return earned above T-bills per unit of total bounce/volatility):** **1.045** pre-tax (**0.731** after tax).
- **Sortino Ratio (return earned per unit of bad downside drops only):** **0.093**.
- **Ulcer Performance Index / UPI (excess return divided by depth-and-duration of underwater pain):** **1.978**.
- **Worst Peak-to-Trough Drop (Max Drawdown):** **-14.59%**, taking at most **22.5 months** (473 trading days) to recover a prior peak.
- **Trading Pace & Anti-Scalping Check:** Median hold **23.5 trading days**, mean hold **39.8 trading days**, one-way annual turnover **479.5%/yr**, sitting **28.4%** on average in safe T-bill cash.

## 2. Real $10,000.00 USD Interactive Brokers (`IBKR Pro Tiered + SHV Sweep`) Result
- Starting with **$10,000.00**, the account finished at **$23,308.51** after collecting **$3,095.72** in cash dividends and paying **$895.65** in exact Interactive Brokers commissions across **2405** orders.

## 3. Economic & Behavioral Takeaway
5-seed (`[42, 137, 256, 512, 1024]`) Causal Dilated TCN + GRU sequence encoder (14,049 params/seed < 250K cap) trained with differentiable cross-sectional Pearson IC + Huber loss on 60-day rolling panels.
