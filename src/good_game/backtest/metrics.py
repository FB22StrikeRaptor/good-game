from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def compute_portfolio_metrics(
    net_returns: pd.Series,
    rf_daily: pd.Series,
    weights_eod: pd.DataFrame,
    trades_df: pd.DataFrame,
    ew56_returns: pd.Series | None = None,
    spy_returns: pd.Series | None = None,
    annual_turnover_override: float | None = None,
    initial_nav: float = 100000.0,
) -> dict[str, Any]:
    """
    Compute canonical institutional & plain-English performance, drawdown, capture,
    and anti-scalping horizon metrics strictly net of costs.
    """
    idx = net_returns.index
    r = net_returns.astype("float64").fillna(0.0)
    rf = rf_daily.reindex(idx).astype("float64").fillna(0.0)
    exc = r - rf

    t_days = len(r)
    if t_days < 2:
        raise ValueError("Need at least 2 trading days to compute metrics")

    nav = initial_nav * (1.0 + r).cumprod()
    years = max(1e-6, (idx[-1] - idx[0]).days / 365.25)
    total_return = float(nav.iloc[-1] / initial_nav - 1.0)
    cagr = float((nav.iloc[-1] / initial_nav) ** (1.0 / years) - 1.0)
    rf_ann = float((1.0 + rf).prod() ** (1.0 / years) - 1.0)

    ann_vol = float(np.sqrt(252.0) * r.std(ddof=1))
    exc_std = float(exc.std(ddof=1))
    sharpe = float(np.sqrt(252.0) * exc.mean() / exc_std) if exc_std > 1e-12 else 0.0

    downside_sq = np.minimum(0.0, exc.to_numpy()) ** 2
    downside_dev_daily = float(np.sqrt(np.mean(downside_sq)))
    sortino = float(np.sqrt(252.0) * exc.mean() / downside_dev_daily) if downside_dev_daily > 1e-12 else 0.0

    peak = nav.cummax()
    dd_pct = (nav / peak) - 1.0
    dd_usd = nav - peak
    max_dd = float(dd_pct.min())
    max_dd_usd = float(dd_usd.min())

    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 1e-9 else 0.0

    # Ulcer Index (Martin & McCann 1989) in decimal units (matching CAGR - rf_ann)
    ulcer_index = float(np.sqrt(np.mean(dd_pct.to_numpy() ** 2)))
    upi = float((cagr - rf_ann) / ulcer_index) if ulcer_index > 1e-9 else 0.0

    # Longest underwater duration in trading days
    underwater = (dd_pct < -1e-9).to_numpy()
    max_uw_days = 0
    cur_uw = 0
    for flag in underwater:
        if flag:
            cur_uw += 1
            if cur_uw > max_uw_days:
                max_uw_days = cur_uw
        else:
            cur_uw = 0

    # 95% Daily CVaR (Expected Shortfall)
    q05 = float(np.percentile(r.to_numpy(), 5.0))
    tail = r.to_numpy()[r.to_numpy() <= q05]
    cvar_95 = float(tail.mean()) if len(tail) > 0 else q05

    # Turnover & cash exposure
    w_mat = weights_eod.to_numpy(dtype=np.float64)
    gross_eq = w_mat.sum(axis=1)
    avg_cash_pct = float(np.mean(1.0 - gross_eq))
    pct_days_gt20_cash = float(np.mean((1.0 - gross_eq) >= 0.20))

    if annual_turnover_override is not None:
        ann_turnover = float(annual_turnover_override)
    else:
        dw = np.abs(np.diff(w_mat, axis=0)).sum(axis=1)
        ann_turnover = float(0.5 * dw.sum() * (252.0 / t_days))

    # Benchmark-relative metrics (Pandas 3.1 strict 'ME' month-end alias!)
    def _monthly_capture(strat_r: pd.Series, bench_r: pd.Series) -> tuple[float, float]:
        s_m = (1.0 + strat_r).resample("ME").prod() - 1.0
        b_m = (1.0 + bench_r.reindex(strat_r.index).fillna(0.0)).resample("ME").prod() - 1.0
        neg = b_m < 0.0
        pos = b_m > 0.0
        dn_cap = float(s_m[neg].mean() / b_m[neg].mean()) if neg.sum() > 0 and abs(b_m[neg].mean()) > 1e-9 else 0.0
        up_cap = float(s_m[pos].mean() / b_m[pos].mean()) if pos.sum() > 0 and abs(b_m[pos].mean()) > 1e-9 else 0.0
        return up_cap, dn_cap

    ir_vs_ew56 = 0.0
    up_cap_ew56, dn_cap_ew56 = 0.0, 0.0
    if ew56_returns is not None:
        ew_r = ew56_returns.reindex(idx).fillna(0.0)
        act = r - ew_r
        act_sd = float(act.std(ddof=1))
        ir_vs_ew56 = float(np.sqrt(252.0) * act.mean() / act_sd) if act_sd > 1e-12 else 0.0
        up_cap_ew56, dn_cap_ew56 = _monthly_capture(r, ew_r)

    up_cap_spy, dn_cap_spy = 0.0, 0.0
    if spy_returns is not None:
        up_cap_spy, dn_cap_spy = _monthly_capture(r, spy_returns)

    # Closed `0 -> >0 -> 0` episode metrics
    closed_ep = trades_df[trades_df["closed"] == True] if not trades_df.empty and "closed" in trades_df.columns else pd.DataFrame()
    n_closed = int(len(closed_ep))
    n_all_ep = int(len(trades_df))
    distinct_tickers = int(trades_df["ticker"].nunique()) if not trades_df.empty else 0

    if n_closed > 0:
        holds = closed_ep["holding_days"].to_numpy(dtype=np.float64)
        median_hold = float(np.median(holds))
        mean_hold = float(np.mean(holds))
        ep_rets = closed_ep["net_return"].to_numpy(dtype=np.float64)
        win_rate = float(np.mean(ep_rets > 0.0))
        expectancy_bps = float(np.mean(ep_rets) * 10000.0)
        gains = float(ep_rets[ep_rets > 0.0].sum())
        losses = float(abs(ep_rets[ep_rets < 0.0].sum()))
        profit_factor = float(gains / losses) if losses > 1e-9 else (99.0 if gains > 0 else 0.0)
    else:
        # Buy-and-hold benchmarks hold open episodes across the entire window
        if not trades_df.empty:
            holds_all = trades_df["holding_days"].to_numpy(dtype=np.float64)
            median_hold = float(np.median(holds_all))
            mean_hold = float(np.mean(holds_all))
        else:
            median_hold = 0.0
            mean_hold = 0.0
        win_rate = 0.0
        expectancy_bps = 0.0
        profit_factor = 0.0

    # Top-1 stock share of net P&L across all episodes
    top1_pnl_share = 0.0
    top1_ticker = ""
    if not trades_df.empty:
        by_tkr = trades_df.groupby("ticker")["net_pnl_contrib"].sum()
        tot_pos_pnl = float(by_tkr[by_tkr > 0].sum())
        if tot_pos_pnl > 1e-9:
            top1_ticker = str(by_tkr.idxmax())
            top1_pnl_share = float(by_tkr.max() / tot_pos_pnl)

    from scipy.stats import kurtosis, skew

    r_np = exc.to_numpy(dtype=np.float64)
    sk = float(skew(r_np, bias=False)) if len(r_np) > 10 else 0.0
    ku_exc = float(kurtosis(r_np, fisher=True, bias=False)) if len(r_np) > 10 else 0.0

    return {
        "trading_days": int(t_days),
        "years": round(years, 4),
        "initial_nav_usd": float(initial_nav),
        "ending_nav_usd": round(float(nav.iloc[-1]), 2),
        "total_return": round(total_return, 6),
        "cagr": round(cagr, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 6),
        "daily_sharpe": round(sharpe / np.sqrt(252.0), 6),
        "sortino": round(sortino, 6),
        "calmar": round(calmar, 6),
        "ulcer_index": round(ulcer_index, 6),
        "upi": round(upi, 6),
        "ir_vs_ew56": round(ir_vs_ew56, 6),
        "max_drawdown": round(max_dd, 6),
        "max_drawdown_usd": round(max_dd_usd, 2),
        "max_underwater_days": int(max_uw_days),
        "max_underwater_months": round(max_uw_days / 21.0, 2),
        "cvar_95_daily": round(cvar_95, 6),
        "upside_capture_ew56": round(up_cap_ew56, 4),
        "downside_capture_ew56": round(dn_cap_ew56, 4),
        "upside_capture_spy": round(up_cap_spy, 4),
        "downside_capture_spy": round(dn_cap_spy, 4),
        "annual_one_way_turnover": round(ann_turnover, 6),
        "avg_cash_weight": round(avg_cash_pct, 4),
        "pct_days_cash_ge_20pct": round(pct_days_gt20_cash, 4),
        "closed_episodes": n_closed,
        "total_episodes": n_all_ep,
        "distinct_tickers_traded": distinct_tickers,
        "median_hold_days": round(median_hold, 2),
        "mean_hold_days": round(mean_hold, 2),
        "win_rate": round(win_rate, 4),
        "profit_factor": round(profit_factor, 4),
        "expectancy_bps": round(expectancy_bps, 2),
        "top1_pnl_ticker": top1_ticker,
        "top1_positive_pnl_share": round(top1_pnl_share, 4),
        "excess_skew": round(sk, 4),
        "excess_kurtosis_fisher": round(ku_exc, 4),
    }
