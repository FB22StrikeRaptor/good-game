# Cycle 1 Summary — Passive Buy-and-Hold & Volatility-Managed Benchmarks

> **Plain-English Takeaway:** Before testing any active trading rules or AI models, we measured what happens if an investor simply buys and holds the S&P 500 (`B0_SPY_TR`), buys 6 household dividend giants (`KO, PEP, PG, JNJ, WMT, MCD` — `B0_Anchor6_BH`), holds all 56 blue-chips equally (`B1_EW56_TR`), or scales the 56 blue-chips down into T-bills whenever market volatility spikes (`B2_VT_EW56`). **Final-OOS (`2022–2026`) remains strictly locked and untouched.**

## Benchmark Results Across Development & Validation Windows

| Split Window | Strategy | Pre-Tax CAGR | After-Tax CAGR | Sharpe (Return/Bounce) | After-Tax Sharpe | Sortino | UPI | Worst Drop (MaxDD) | Longest Recovery | Turnover/yr | $10k IBKR Ending $ | IBKR Fees $ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_2000_2017` | `B0_SPY_TR` | 5.46% | 4.03% | **0.290** | 0.244 | 0.026 | 0.205 | -55.19% | 78.9 mo | 2.8% | $22,110.03 | $3.71 |
| `dev_2000_2017` | `B0_Anchor6_BH` | 8.04% | 6.13% | **0.491** | 0.416 | 0.045 | 0.767 | -30.19% | 25.9 mo | 2.8% | $25,896.54 | $6.76 |
| `dev_2000_2017` | `B1_EW56_TR` | 12.63% | 11.03% | **0.738** | 0.667 | 0.068 | 1.618 | -38.03% | 24.9 mo | 26.3% | $32,289.19 | $29.94 |
| `dev_2000_2017` | `B2_VT_EW56` | 9.74% | 7.33% | **0.839** | 0.630 | 0.076 | 1.901 | -16.40% | 24.0 mo | 168.5% | $26,891.44 | $42.61 |
| `wfo_dev_2008_2017` | `B0_SPY_TR` | 8.55% | 6.71% | **0.489** | 0.416 | 0.044 | 0.594 | -51.89% | 39.8 mo | 5.0% | $20,730.82 | $2.99 |
| `wfo_dev_2008_2017` | `B0_Anchor6_BH` | 9.97% | 7.70% | **0.730** | 0.608 | 0.068 | 1.394 | -29.21% | 24.1 mo | 5.0% | $21,464.54 | $5.65 |
| `wfo_dev_2008_2017` | `B1_EW56_TR` | 13.40% | 11.75% | **0.822** | 0.733 | 0.075 | 1.826 | -37.36% | 18.9 mo | 26.2% | $24,855.98 | $25.93 |
| `wfo_dev_2008_2017` | `B2_VT_EW56` | 10.54% | 7.98% | **1.053** | 0.790 | 0.095 | 2.962 | -14.07% | 15.9 mo | 162.5% | $22,156.06 | $46.49 |
| `val_2018_2021` | `B0_SPY_TR` | 17.30% | 14.56% | **0.818** | 0.726 | 0.071 | 2.598 | -33.72% | 6.6 mo | 12.5% | $18,463.58 | $1.85 |
| `val_2018_2021` | `B0_Anchor6_BH` | 13.07% | 10.71% | **0.718** | 0.630 | 0.064 | 2.004 | -25.59% | 9.3 mo | 12.5% | $15,881.34 | $4.10 |
| `val_2018_2021` | `B1_EW56_TR` | 17.14% | 14.70% | **0.870** | 0.768 | 0.077 | 3.069 | -32.51% | 6.2 mo | 36.1% | $16,742.11 | $23.38 |
| `val_2018_2021` | `B2_VT_EW56` | 11.73% | 8.47% | **1.034** | 0.740 | 0.088 | 2.464 | -12.53% | 6.6 mo | 188.4% | $14,933.91 | $40.70 |
| `stitched_2008_2021` | `B0_SPY_TR` | 11.04% | 8.84% | **0.588** | 0.513 | 0.052 | 0.863 | -51.89% | 39.8 mo | 3.6% | $36,696.31 | $4.07 |
| `stitched_2008_2021` | `B0_Anchor6_BH` | 10.73% | 8.28% | **0.716** | 0.618 | 0.065 | 1.530 | -29.21% | 24.1 mo | 3.6% | $32,031.94 | $7.09 |
| `stitched_2008_2021` | `B1_EW56_TR` | 14.45% | 12.69% | **0.836** | 0.751 | 0.075 | 2.086 | -37.36% | 18.9 mo | 25.6% | $39,129.02 | $31.73 |
| `stitched_2008_2021` | `B2_VT_EW56` | 10.87% | 8.09% | **1.047** | 0.773 | 0.093 | 2.771 | -14.07% | 15.9 mo | 165.5% | $30,967.92 | $58.79 |

## Key Lessons Setting the Bar for Active Bots (Cycles 2–6)
1. **`EW_56` Beats `SPY` Over Full Cycles (`2000–2017`) Because of the Low-Volatility & Dividend Tail-Wind:** Equal-weight defensive blue-chips avoided the 2000–2002 tech bubble implosion and compounded steady dividends, setting a high bar for active stock-picking.
2. **Simple Volatility Scaling (`B2_VT_EW56`) Slashes Crash Drawdowns Automatically:** Cutting exposure to 10% target volatility during 2008 and March 2020 materially reduces peak-to-trough losses—meaning any complex ML/DL bot MUST beat `B2_VT_EW56` to justify its complexity.
3. **Buy-and-Hold Tax & IBKR Fee Advantage on $10,000:** Notice that `B0_SPY_TR` and `B0_Anchor6_BH` pay almost **$0 in IBKR commissions** and defer capital-gains taxes for decades, whereas monthly rebalancing on a $10,000 account (`B1_EW56_TR`) only trades when individual stock drift exceeds the `$250` minimum ticket guard.
