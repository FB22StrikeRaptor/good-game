from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_six_regime_attribution(
    net_returns: pd.Series,
    cash_weights: pd.Series,
    benchmarks_daily: pd.DataFrame,
    macro_fred_daily: pd.DataFrame,
    ew56_returns: pd.Series | None = None,
) -> pd.DataFrame:
    """
    Compute Net Sharpe, Annualized Return, MaxDD, and Average Cash % across 6 explicit regimes:
      1. Bull Market (`SPY_adj_close > SMA200`, lagged 1d causal state)
      2. Bear Market (`SPY_adj_close <= SMA200`, lagged 1d causal state)
      3. Low Implied Vol (`VIXCLS < 15`, already lagged 1d)
      4. Stress Implied Vol (`VIXCLS >= 25`, already lagged 1d)
      5. Rising Rates (`63d DGS10 change > +0.50%`, already lagged 1d)
      6. Falling / Stable Rates (`63d DGS10 change <= +0.50%`, already lagged 1d)
    """
    idx = net_returns.index
    spy_ac = benchmarks_daily["SPY_adj_close"]
    spy_bull = (spy_ac > spy_ac.rolling(200, min_periods=50).mean()).shift(1).reindex(idx).fillna(True).astype(bool)

    m = macro_fred_daily.reindex(idx)
    vix = m["VIXCLS"]
    dgs10_chg63 = (macro_fred_daily["DGS10"] - macro_fred_daily["DGS10"].shift(63)).reindex(idx).fillna(0.0)
    rf = m["rf_daily"].fillna(0.0)

    regimes: dict[str, pd.Series] = {
        "1_Bull_SPY_gt_SMA200": spy_bull,
        "2_Bear_SPY_le_SMA200": ~spy_bull,
        "3_LowVol_VIX_lt_15": vix < 15.0,
        "4_StressVol_VIX_ge_25": vix >= 25.0,
        "5_RisingRates_DGS10_63d_gt_50bps": dgs10_chg63 > 0.50,
        "6_FallingStableRates_DGS10_63d_le_50bps": dgs10_chg63 <= 0.50,
    }

    rows: list[dict[str, Any]] = []
    for rname, mask in regimes.items():
        sub_r = net_returns[mask]
        sub_rf = rf[mask]
        sub_cash = cash_weights[mask]
        n_d = len(sub_r)
        if n_d < 10:
            rows.append(
                {
                    "regime": rname,
                    "days": n_d,
                    "ann_return": 0.0,
                    "sharpe": 0.0,
                    "ew56_sharpe": 0.0,
                    "max_sub_dd": 0.0,
                    "avg_cash_pct": 0.0,
                }
            )
            continue

        exc = sub_r - sub_rf
        sr = float(np.sqrt(252.0) * exc.mean() / (exc.std(ddof=1) + 1e-12))
        ann_ret = float((1.0 + sub_r).prod() ** (252.0 / n_d) - 1.0)
        eq_sub = (1.0 + sub_r).cumprod()
        mdd_sub = float((eq_sub / eq_sub.cummax() - 1.0).min())

        ew_sr = 0.0
        if ew56_returns is not None:
            ew_exc = ew56_returns.reindex(idx)[mask] - sub_rf
            ew_sr = float(np.sqrt(252.0) * ew_exc.mean() / (ew_exc.std(ddof=1) + 1e-12))

        rows.append(
            {
                "regime": rname,
                "days": int(n_d),
                "ann_return": round(ann_ret, 4),
                "sharpe": round(sr, 4),
                "ew56_sharpe": round(ew_sr, 4),
                "max_sub_dd": round(mdd_sub, 4),
                "avg_cash_pct": round(float(sub_cash.mean()), 4),
            }
        )
    return pd.DataFrame(rows)
