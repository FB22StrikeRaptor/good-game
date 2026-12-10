from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def reconcile_dual_ledger_ticker(df_ticker: pd.DataFrame, start_date: str = "2000-01-03") -> dict[str, Any]:
    """
    Reconcile Yahoo Finance `Adj Close` total return against explicit split-adjusted
    `(Close_t + Dividends_t) / Close_{t-1}` dividend-reinvestment ledger.
    CRITICAL: Because `yfinance(..., auto_adjust=False)` ALREADY adjusts `Close` and `Dividends`
    for stock splits, do NOT multiply by `Stock Splits` a second time!
    """
    sub = df_ticker.loc[df_ticker.index >= pd.Timestamp(start_date)].copy()
    c = sub["close"].to_numpy(dtype=np.float64)
    ac = sub["adj_close"].to_numpy(dtype=np.float64)
    div = sub["dividends"].to_numpy(dtype=np.float64)

    years = (sub.index[-1] - sub.index[0]).days / 365.25
    cagr_adj = float((ac[-1] / ac[0]) ** (1.0 / years) - 1.0)

    daily_mult = (c[1:] + div[1:]) / c[:-1]
    cum_div_ledger = float(np.prod(daily_mult))
    cagr_div_ledger = float(cum_div_ledger ** (1.0 / years) - 1.0)
    diff_bps_yr = float((cagr_adj - cagr_div_ledger) * 10000.0)

    spinoff_dates = [
        str(d.date())
        for d in sub.index[sub["is_spinoff_div"].astype(bool)]
    ]

    return {
        "rows": int(len(sub)),
        "years": round(years, 4),
        "cagr_adj_close": cagr_adj,
        "cagr_div_reinvest_ledger": cagr_div_ledger,
        "diff_bps_per_yr": round(diff_bps_yr, 4),
        "spinoff_div_dates": spinoff_dates,
    }


def extract_closed_trade_episodes(
    weights_eod: pd.DataFrame,
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    target_weights_eod: pd.DataFrame,
    one_way_cost_bps: float = 5.0,
) -> pd.DataFrame:
    """
    Extract canonical `0 -> >0 -> 0` closed holding episodes per ticker.
    Recall: target weight emitted at day t Close fills at day t+1 Open (`adj_open[t+1]`).
    """
    dates = target_weights_eod.index
    cols = target_weights_eod.columns.tolist()
    tw = target_weights_eod.to_numpy(dtype=np.float64)
    ao = adj_open.reindex(dates).to_numpy(dtype=np.float64)
    ac = adj_close.reindex(dates).to_numpy(dtype=np.float64)
    t_len, n_sym = tw.shape
    c_1way = one_way_cost_bps / 10000.0

    records: list[dict[str, Any]] = []
    for j in range(n_sym):
        sym = cols[j]
        in_ep = False
        entry_sig_idx = -1
        entry_fill_idx = -1
        peak_w = 0.0
        sum_w = 0.0
        hold_days = 0

        for t in range(t_len - 1):
            w_des = tw[t, j]
            if not in_ep and w_des > 1e-6:
                in_ep = True
                entry_sig_idx = t
                entry_fill_idx = t + 1
                peak_w = w_des
                sum_w = w_des
                hold_days = 1
            elif in_ep:
                if w_des > 1e-6:
                    peak_w = max(peak_w, w_des)
                    sum_w += w_des
                    hold_days += 1
                else:
                    exit_fill_idx = t + 1
                    entry_px = ao[entry_fill_idx, j]
                    exit_px = ao[exit_fill_idx, j]
                    gross_ret = (exit_px / entry_px) - 1.0 if entry_px > 0 else 0.0
                    net_ret = (1.0 + gross_ret) * (1.0 - c_1way) / (1.0 + c_1way) - 1.0
                    avg_w = sum_w / max(1, hold_days)
                    records.append(
                        {
                            "ticker": sym,
                            "signal_entry_date": str(dates[entry_sig_idx].date()),
                            "entry_fill_date": str(dates[entry_fill_idx].date()),
                            "exit_fill_date": str(dates[exit_fill_idx].date()),
                            "holding_days": int(exit_fill_idx - entry_fill_idx),
                            "avg_weight": round(float(avg_w), 6),
                            "peak_weight": round(float(peak_w), 6),
                            "gross_return": float(gross_ret),
                            "net_return": float(net_ret),
                            "net_pnl_contrib": float(avg_w * net_ret),
                            "closed": True,
                        }
                    )
                    in_ep = False

        # Note open positions at end of window separately with closed=False (excluded from closed-episode stats)
        if in_ep and entry_fill_idx < t_len:
            entry_px = ao[entry_fill_idx, j]
            mark_px = ac[-1, j]
            gross_ret = (mark_px / entry_px) - 1.0 if entry_px > 0 else 0.0
            net_ret = (1.0 + gross_ret) * (1.0 - c_1way) - 1.0
            avg_w = sum_w / max(1, hold_days)
            records.append(
                {
                    "ticker": sym,
                    "signal_entry_date": str(dates[entry_sig_idx].date()),
                    "entry_fill_date": str(dates[entry_fill_idx].date()),
                    "exit_fill_date": str(dates[-1].date()),
                    "holding_days": int((t_len - 1) - entry_fill_idx + 1),
                    "avg_weight": round(float(avg_w), 6),
                    "peak_weight": round(float(peak_w), 6),
                    "gross_return": float(gross_ret),
                    "net_return": float(net_ret),
                    "net_pnl_contrib": float(avg_w * net_ret),
                    "closed": False,
                }
            )

    if not records:
        return pd.DataFrame(
            columns=[
                "ticker",
                "signal_entry_date",
                "entry_fill_date",
                "exit_fill_date",
                "holding_days",
                "avg_weight",
                "peak_weight",
                "gross_return",
                "net_return",
                "net_pnl_contrib",
                "closed",
            ]
        )
    return pd.DataFrame(records)


def simulate_integer_share_discretization(
    target_weights_eod: pd.DataFrame,
    raw_open: pd.DataFrame,
    raw_close: pd.DataFrame,
    raw_div: pd.DataFrame,
    stock_splits: pd.DataFrame,
    rf_daily: pd.Series,
    initial_nav_usd: float = 100000.0,
    one_way_cost_bps: float = 5.0,
) -> dict[str, float]:
    """
    Simulate exact integer-share discretization using reconstructed historical unadjusted `RawClose`/`RawOpen`
    and actual share splits + overnight-only ex-dividends on a $100,000 (or custom) account.
    """
    dates = target_weights_eod.index
    cols = target_weights_eod.columns
    tw = target_weights_eod.to_numpy(dtype=np.float64)
    ro = raw_open.reindex(dates)[cols].to_numpy(dtype=np.float64)
    rc = raw_close.reindex(dates)[cols].to_numpy(dtype=np.float64)
    rd = raw_div.reindex(dates)[cols].to_numpy(dtype=np.float64)
    sp = stock_splits.reindex(dates)[cols].to_numpy(dtype=np.float64)
    rf = rf_daily.reindex(dates).to_numpy(dtype=np.float64)

    t_len, n_sym = tw.shape
    shares = np.zeros(n_sym, dtype=np.float64)
    cash = float(initial_nav_usd)
    nav_series = np.zeros(t_len, dtype=np.float64)
    c_1way = one_way_cost_bps / 10000.0

    for t in range(t_len):
        if t > 0:
            # 1. Apply share split on morning of day t before open
            for j in range(n_sym):
                if shares[j] > 0 and sp[t, j] > 0.0:
                    shares[j] = np.floor(shares[j] * sp[t, j] + 1e-9)
                    # Cash-in-lieu for fractional split remainder if reverse split
            # 2. Credit overnight ex-dividend ONLY on shares held from t-1 Close into t Open
            div_cash = float(np.sum(shares * rd[t]))
            cash += div_cash

            # 3. Execute day t-1 target weights at day t Open in whole integer shares
            nav_open = cash + float(np.sum(shares * ro[t]))
            desired_w = tw[t - 1]
            prev_w = tw[t - 2] if t >= 2 else np.zeros(n_sym)
            # Sell reductions first to free cash
            for j in range(n_sym):
                if abs(desired_w[j] - prev_w[j]) > 1e-8 or (desired_w[j] == 0.0 and shares[j] > 0):
                    tgt_sh = np.floor((desired_w[j] * nav_open) / max(ro[t, j], 1e-6))
                    diff_sh = tgt_sh - shares[j]
                    if diff_sh < 0:
                        trade_val = abs(diff_sh) * ro[t, j]
                        cash += trade_val * (1.0 - c_1way)
                        shares[j] = tgt_sh
            # Buy additions up to available cash
            for j in range(n_sym):
                if abs(desired_w[j] - prev_w[j]) > 1e-8 and desired_w[j] > 0:
                    tgt_sh = np.floor((desired_w[j] * nav_open) / max(ro[t, j], 1e-6))
                    diff_sh = tgt_sh - shares[j]
                    if diff_sh > 0:
                        cost_per_sh = ro[t, j] * (1.0 + c_1way)
                        max_afford = np.floor(max(0.0, cash) / max(cost_per_sh, 1e-6))
                        buy_sh = min(diff_sh, max_afford)
                        if buy_sh > 0:
                            cash -= buy_sh * cost_per_sh
                            shares[j] += buy_sh

        # Accrue daily DTB3 interest on post-open idle cash
        cash *= 1.0 + rf[t]
        nav_series[t] = cash + float(np.sum(shares * rc[t]))

    rets = pd.Series(nav_series, index=dates).pct_change().fillna(0.0)
    exc = rets - rf_daily.reindex(dates)
    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    cagr = float((nav_series[-1] / initial_nav_usd) ** (1.0 / years) - 1.0)
    sr = float(np.sqrt(252.0) * exc.mean() / (exc.std() + 1e-12))
    dd = nav_series / np.maximum.accumulate(nav_series) - 1.0
    return {
        "initial_nav_usd": float(initial_nav_usd),
        "ending_nav_usd": float(nav_series[-1]),
        "cagr": cagr,
        "sharpe": sr,
        "max_drawdown": float(dd.min()),
    }
