# Plain-English Experiment Conclusion — `T3A_Compact_TCN_GRU` (`stitched_2008_2021`)

- **Tier & Role:** `Tier3` | Role: `candidate`
- **Window Tested:** `2008-01-02` to `2021-12-31` (14.00 years, 3526 trading days)

## 1. Plain-Language Bottom Line
- **Compound Annual Growth (CAGR):** **10.74%/yr** pre-tax (**7.64%/yr** after US retail capital-gains & dividend taxes).
- **Sharpe Ratio (return earned above T-bills per unit of total bounce/volatility):** **1.020** pre-tax (**0.717** after tax).
- **Sortino Ratio (return earned per unit of bad downside drops only):** **0.090**.
- **Ulcer Performance Index / UPI (excess return divided by depth-and-duration of underwater pain):** **2.034**.
- **Worst Peak-to-Trough Drop (Max Drawdown):** **-14.59%**, taking at most **22.5 months** (473 trading days) to recover a prior peak.
- **Trading Pace & Anti-Scalping Check:** Median hold **22.0 trading days**, mean hold **38.0 trading days**, one-way annual turnover **511.5%/yr**, sitting **27.5%** on average in safe T-bill cash.

## 2. Real $10,000.00 USD Interactive Brokers (`IBKR Pro Tiered + SHV Sweep`) Result
- Starting with **$10,000.00**, the account finished at **$33,981.96** after collecting **$5,069.11** in cash dividends and paying **$1,387.83** in exact Interactive Brokers commissions across **3713** orders.

## 3. Economic & Behavioral Takeaway
5-seed (`[42, 137, 256, 512, 1024]`) Causal Dilated TCN + GRU sequence encoder (14,049 params/seed < 250K cap) trained with differentiable cross-sectional Pearson IC + Huber loss on 60-day rolling panels.
