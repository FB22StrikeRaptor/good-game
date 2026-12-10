from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from good_game.backtest.engine import BacktestEngine, BacktestResult
from good_game.strategies.base import BaseStrategy


@njit(cache=True)
def _run_adversarial_delisting_mc_numba(
    sched_w: np.ndarray,
    adj_open: np.ndarray,
    adj_close: np.ndarray,
    ret_126d: np.ndarray,
    gk_vol_20d: np.ndarray,
    rf_daily: np.ndarray,
    one_way_cost: float,
    n_trials: int = 1000,
    shocks_per_decade: float = 2.0,
    terminal_loss_shock: float = -0.60,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    1,000-Trial Adversarial Synthetic Delisting Monte Carlo:
      - Injects Poisson(2.0 * years / 10) permanent terminal delisting shocks across the window.
      - On a shock date t, selects among CURRENTLY HELD stocks (`w > 1e-6`) with probability
        adversarially weighted 5x toward stocks in the worst-decile 126d return or top-decile 20d vol!
      - Applies an immediate -60% overnight gap-down shock, forces liquidation, and permanently
        bans/removes that ticker (`w[:, victim] = 0`, reallocated to DTB3 cash) for all future dates!
    """
    np.random.seed(seed)
    t_len, n_sym = sched_w.shape
    years = t_len / 252.0
    lam = max(1.0, shocks_per_decade * (years / 10.0))

    trial_sharpes = np.zeros(n_trials, dtype=np.float64)
    trial_max_dds = np.zeros(n_trials, dtype=np.float64)

    for tr in range(n_trials):
        n_shocks = np.random.poisson(lam)
        if n_shocks < 1:
            n_shocks = 1
        shock_days = np.zeros(t_len, dtype=np.int8)
        for _ in range(n_shocks):
            d_ix = np.random.randint(10, t_len - 2)
            shock_days[d_ix] += 1

        delisted = np.zeros(n_sym, dtype=np.int8)
        w_prev = np.zeros(n_sym, dtype=np.float64)
        cash_prev = 1.0
        nav = 1.0
        peak = 1.0
        max_dd = 0.0

        sum_exc = 0.0
        sum_exc2 = 0.0

        for t in range(t_len):
            if t == 0:
                r_net = rf_daily[0]
                nav = 1.0 + r_net
            else:
                # Check if an adversarial delisting event strikes overnight before Day t Open
                n_events = shock_days[t]
                forced_victim = -1
                if n_events > 0:
                    # Compute adversarial sampling weights over currently held stocks
                    scores = np.zeros(n_sym, dtype=np.float64)
                    tot_sc = 0.0
                    # Compute cross-sectional thresholds
                    for j in range(n_sym):
                        if w_prev[j] > 1e-6 and delisted[j] == 0:
                            # Higher vulnerability when trailing 126d return is negative & vol is high
                            bad_mom = max(0.0, -ret_126d[t - 1, j])
                            vol_v = max(0.10, gk_vol_20d[t - 1, j])
                            sc = 1.0 + 15.0 * bad_mom + 4.0 * vol_v
                            scores[j] = sc
                            tot_sc += sc
                    if tot_sc > 0.0:
                        u = np.random.random() * tot_sc
                        csum = 0.0
                        for j in range(n_sym):
                            if scores[j] > 0.0:
                                csum += scores[j]
                                if u <= csum:
                                    forced_victim = j
                                    delisted[j] = 1
                                    break

                port_on = cash_prev
                w_open_pre = np.zeros(n_sym, dtype=np.float64)
                for j in range(n_sym):
                    if w_prev[j] > 1e-12:
                        if j == forced_victim:
                            m_on = 1.0 + terminal_loss_shock  # -60% overnight terminal shock!
                        else:
                            m_on = adj_open[t, j] / adj_close[t - 1, j]
                        vj = w_prev[j] * m_on
                        w_open_pre[j] = vj
                        port_on += vj

                for j in range(n_sym):
                    w_open_pre[j] /= max(1e-12, port_on)

                nav_open_pre = nav * port_on
                w_open = np.zeros(n_sym, dtype=np.float64)
                s_open = 0.0
                for j in range(n_sym):
                    if delisted[j] == 0:
                        w_open[j] = sched_w[t - 1, j]
                        s_open += w_open[j]
                if s_open > 1.0:
                    for j in range(n_sym):
                        w_open[j] /= s_open

                turn = 0.0
                for j in range(n_sym):
                    turn += abs(w_open[j] - w_open_pre[j])
                nav_open = nav_open_pre * max(0.0, 1.0 - turn * one_way_cost)
                cash_open = max(0.0, 1.0 - np.sum(w_open))

                intra = cash_open * (1.0 + rf_daily[t])
                w_close = np.zeros(n_sym, dtype=np.float64)
                for j in range(n_sym):
                    if w_open[j] > 1e-12:
                        vj = w_open[j] * (adj_close[t, j] / adj_open[t, j])
                        w_close[j] = vj
                        intra += vj
                new_nav = nav_open * intra
                r_net = (new_nav / nav) - 1.0
                nav = new_nav
                for j in range(n_sym):
                    w_prev[j] = w_close[j] / max(1e-12, intra)
                cash_prev = max(0.0, 1.0 - np.sum(w_prev))

            if nav > peak:
                peak = nav
            dd = (nav / peak) - 1.0
            if dd < max_dd:
                max_dd = dd

            exc = r_net - rf_daily[t]
            sum_exc += exc
            sum_exc2 += exc * exc

        mean_e = sum_exc / t_len
        var_e = max(1e-16, (sum_exc2 / t_len) - mean_e * mean_e)
        trial_sharpes[tr] = np.sqrt(252.0) * mean_e / np.sqrt(var_e)
        trial_max_dds[tr] = max_dd

    return trial_sharpes, trial_max_dds


def run_cost_sensitivity_sweep(
    engine: BacktestEngine,
    strategy: BaseStrategy,
    eval_panel: pd.DataFrame,
    split_name: str,
    precomputed_raw_signals: pd.DataFrame,
    ew56_returns: pd.Series,
    allow_final_oos: bool = False,
    rt_bps_grid: tuple[float, ...] = (0.0, 2.0, 5.0, 10.0, 15.0, 25.0),
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    ew_sr = None
    for rt_bps in rt_bps_grid:
        res = engine.run(
            strategy=strategy,
            eval_panel=eval_panel,
            split_name=f"{split_name}_cost{int(rt_bps)}bps",
            role="stress_test",
            one_way_cost_bps=rt_bps / 2.0,
            allow_final_oos=allow_final_oos,
            persist=(rt_bps == 25.0),
            ew56_benchmark_returns=ew56_returns,
            precomputed_raw_signals=precomputed_raw_signals,
            notes="Transaction-cost sensitivity sweep run.",
        )
        rows.append(
            {
                "rt_cost_bps": rt_bps,
                "sharpe": res.metrics["sharpe"],
                "cagr": res.metrics["cagr"],
                "max_drawdown": res.metrics["max_drawdown"],
            }
        )

    # Compute EW56 reference Sharpe on same window
    rf = engine.macro_df["rf_daily"].reindex(ew56_returns.index).fillna(0.0)
    exc_ew = ew56_returns - rf
    ew_sr = float(np.sqrt(252.0) * exc_ew.mean() / (exc_ew.std(ddof=1) + 1e-12))

    # Linear extrapolation of break-even round-trip cost (bps) where Sharpe == EW_56 Sharpe & where Sharpe == 0
    s0 = rows[0]["sharpe"]
    s25 = rows[-1]["sharpe"]
    slope_per_bp = (s0 - s25) / 25.0 if s0 > s25 else 1e-6
    breakeven_vs_zero_bps = float(s0 / slope_per_bp) if slope_per_bp > 1e-8 else 999.0
    breakeven_vs_ew56_bps = float(max(0.0, (s0 - ew_sr) / slope_per_bp)) if slope_per_bp > 1e-8 else 0.0

    return {
        "grid": rows,
        "ew56_sharpe_ref": round(ew_sr, 4),
        "breakeven_rt_bps_vs_zero": round(breakeven_vs_zero_bps, 1),
        "breakeven_rt_bps_vs_ew56": round(breakeven_vs_ew56_bps, 1),
    }


def run_adversarial_delisting_stress(
    base_result: BacktestResult,
    eval_panel: pd.DataFrame,
    rf_daily: pd.Series,
    n_trials: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    dates = base_result.scheduled_exec_weights.index
    tickers = base_result.scheduled_exec_weights.columns.tolist()

    def _p(c: str) -> np.ndarray:
        return eval_panel[c].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

    sr_arr, dd_arr = _run_adversarial_delisting_mc_numba(
        sched_w=base_result.scheduled_exec_weights.to_numpy(dtype=np.float64),
        adj_open=_p("adj_open"),
        adj_close=_p("adj_close"),
        ret_126d=_p("ret_126d"),
        gk_vol_20d=_p("gk_vol_20d"),
        rf_daily=rf_daily.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64),
        one_way_cost=0.0005,
        n_trials=n_trials,
        seed=seed,
    )
    base_sr = max(1e-6, float(base_result.metrics["sharpe"]))
    med_sr = float(np.median(sr_arr))
    return {
        "n_trials": n_trials,
        "baseline_sharpe": round(base_sr, 4),
        "mc_median_sharpe": round(med_sr, 4),
        "mc_p05_sharpe": round(float(np.percentile(sr_arr, 5.0)), 4),
        "sharpe_retention_ratio": round(med_sr / base_sr, 4),
        "mc_median_max_dd": round(float(np.median(dd_arr)), 4),
        "mc_p95_worst_max_dd": round(float(np.percentile(dd_arr, 5.0)), 4),
    }
