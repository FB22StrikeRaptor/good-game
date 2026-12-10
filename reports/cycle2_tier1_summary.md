# Cycle 2 Summary — Tier 1 Classic Transparent Rule Strategies & Parameter-Plateau Audit

> **Plain-English Bottom Line:** We built and tested four transparent, economically grounded trading rules (`T1A` Oversold Pullback Buying in Uptrends, `T1B` KO/PEP-style Peer-Cluster Switching, `T1C` Dual Momentum + Cash Switch, and `T1D` Beta-Neutral Residual Momentum) plus an SEC filing/earnings-gap ablation (`T1A_MR_NoFilingGuard`). Every parameter was tested across a +-20% neighborhood grid (`role='plateau_diagnostic'`) to verify broad stability plateaus rather than fragile lucky peaks.

## 1. Tier 1 Performance Table (`Dev 2000–2017`, `WFO-Dev 2008–2017`, `Val 2018–2021`, `Stitched 2008–2021`)

| Split | Strategy | Pre-Tax CAGR | After-Tax CAGR | Sharpe | `EW_56` Sharpe | Sortino | UPI | MaxDD | Turnover | Med/Mean Hold | Avg Cash | $10k IBKR End |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_2000_2017` | `T1A_MR_TrendFilter` | 4.89% | 3.42% | **0.450** | 0.738 | 0.040 | 0.632 | -16.74% | 547% | 19d / 21.2d | 55.6% | $16,598 |
| `wfo_dev_2008_2017` | `T1A_MR_TrendFilter` | 4.92% | 3.39% | **0.650** | 0.822 | 0.058 | 0.738 | -17.96% | 507% | 19d / 21.7d | 57.7% | $14,147 |
| `val_2018_2021` | `T1A_MR_TrendFilter` | 5.87% | 4.08% | **0.527** | 0.870 | 0.046 | 0.868 | -14.51% | 579% | 19d / 20.8d | 53.4% | $12,244 |
| `stitched_2008_2021` | `T1A_MR_TrendFilter` | 5.30% | 3.66% | **0.615** | 0.836 | 0.054 | 0.788 | -17.96% | 530% | 19d / 21.4d | 56.4% | $17,750 |
| `dev_2000_2017` | `T1A_MR_NoFilingGuard` | 5.84% | 4.06% | **0.556** | 0.738 | 0.050 | 0.852 | -16.52% | 570% | 19d / 21.3d | 53.8% | $19,467 |
| `wfo_dev_2008_2017` | `T1A_MR_NoFilingGuard` | 5.28% | 3.63% | **0.680** | 0.822 | 0.061 | 0.797 | -17.95% | 533% | 19d / 21.7d | 55.8% | $14,644 |
| `val_2018_2021` | `T1A_MR_NoFilingGuard` | 5.97% | 4.14% | **0.552** | 0.870 | 0.047 | 0.661 | -16.64% | 602% | 19d / 21.0d | 51.4% | $11,957 |
| `stitched_2008_2021` | `T1A_MR_NoFilingGuard` | 5.58% | 3.86% | **0.647** | 0.836 | 0.057 | 0.767 | -17.95% | 555% | 19d / 21.5d | 54.4% | $17,690 |
| `dev_2000_2017` | `T1B_PeerCluster_RV` | 6.53% | 4.66% | **0.597** | 0.738 | 0.053 | 0.911 | -18.30% | 567% | 22d / 30.5d | 32.8% | $21,398 |
| `wfo_dev_2008_2017` | `T1B_PeerCluster_RV` | 7.42% | 5.23% | **0.829** | 0.822 | 0.074 | 1.292 | -17.81% | 560% | 22d / 31.6d | 32.0% | $17,300 |
| `val_2018_2021` | `T1B_PeerCluster_RV` | 5.49% | 3.89% | **0.457** | 0.870 | 0.038 | 0.682 | -17.97% | 636% | 21d / 27.2d | 31.1% | $11,443 |
| `stitched_2008_2021` | `T1B_PeerCluster_RV` | 6.88% | 4.86% | **0.708** | 0.836 | 0.061 | 1.098 | -17.97% | 582% | 22d / 30.3d | 31.7% | $20,035 |
| `dev_2000_2017` | `T1C_DualMom_VolTarget` | 5.29% | 4.12% | **0.423** | 0.738 | 0.037 | 0.362 | -26.79% | 256% | 42d / 77.0d | 27.4% | $13,078 |
| `wfo_dev_2008_2017` | `T1C_DualMom_VolTarget` | 7.21% | 5.60% | **0.746** | 0.822 | 0.066 | 0.661 | -27.02% | 231% | 44d / 84.7d | 26.3% | $14,922 |
| `val_2018_2021` | `T1C_DualMom_VolTarget` | 8.70% | 6.49% | **0.717** | 0.870 | 0.061 | 1.567 | -12.51% | 263% | 43d / 80.6d | 23.0% | $13,234 |
| `stitched_2008_2021` | `T1C_DualMom_VolTarget` | 7.70% | 5.94% | **0.743** | 0.836 | 0.065 | 0.781 | -27.02% | 236% | 52d / 88.4d | 25.4% | $19,691 |
| `dev_2000_2017` | `T1D_ResidMom_LowVol` | 5.32% | 3.94% | **0.435** | 0.738 | 0.038 | 0.323 | -31.22% | 319% | 41d / 59.5d | 27.8% | $14,853 |
| `wfo_dev_2008_2017` | `T1D_ResidMom_LowVol` | 5.00% | 3.68% | **0.563** | 0.822 | 0.050 | 0.354 | -29.93% | 307% | 40d / 58.4d | 30.6% | $12,612 |
| `val_2018_2021` | `T1D_ResidMom_LowVol` | 13.14% | 9.37% | **1.126** | 0.870 | 0.096 | 2.556 | -12.85% | 295% | 56d / 70.8d | 23.2% | $15,088 |
| `stitched_2008_2021` | `T1D_ResidMom_LowVol` | 7.27% | 5.28% | **0.743** | 0.836 | 0.065 | 0.586 | -29.93% | 301% | 42d / 62.6d | 28.5% | $19,557 |

## 2. +-20% Parameter-Plateau Stability Check (`Val 2018–2021`)

- **`T1A_MR_TrendFilter` (`rsi2_thresh` x `bbz_thresh`):** Center Sharpe = **0.526**, 9-cell grid range = `[0.486, 0.653]`, worst-neighbor retention = **92.4%** -> **BROAD PLATEAU (PASS >= 80%)**.
- **`T1B_PeerCluster_RV` (`entry_z` x `max_hold_days`):** Center Sharpe = **0.457**, 9-cell grid range = `[0.415, 0.463]`, worst-neighbor retention = **90.8%** -> **BROAD PLATEAU (PASS >= 80%)**.
- **`T1C_DualMom_VolTarget` (`k_top` x `target_vol`):** Center Sharpe = **0.717**, 9-cell grid range = `[0.626, 0.760]`, worst-neighbor retention = **87.4%** -> **BROAD PLATEAU (PASS >= 80%)**.
- **`T1D_ResidMom_LowVol` (`k_top` x `target_vol`):** Center Sharpe = **1.126**, 9-cell grid range = `[0.980, 1.183]`, worst-neighbor retention = **87.0%** -> **BROAD PLATEAU (PASS >= 80%)**.
