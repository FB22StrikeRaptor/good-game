from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


LABEL_COLS = [
    "y_vol_excess_20",
    "y_cs_rank_20",
    "y_vol_excess_60",
    "y_cs_rank_60",
]


def compute_forward_labels(
    adj_open: pd.DataFrame,
    gk_vol_20d: pd.DataFrame,
    horizons: tuple[int, ...] = (20, 60),
) -> dict[str, pd.DataFrame]:
    """
    Stationary volatility-normalized forward excess returns & cross-sectional ranks:
      y^{(H)}_{i,t} = (ln(AdjOpen_{t+1+H} / AdjOpen_{t+1}) - EW_mean_{t+1, H}) / (daily_vol_{i,t} * sqrt(H))
    Note: Forward labels are NaN on the final H + 1 rows and MUST ONLY be accessed inside
    purged training splits where t_i + H + 1 < eval_start.
    """
    daily_vol = (gk_vol_20d / np.sqrt(252.0)).clip(lower=0.003)
    out: dict[str, pd.DataFrame] = {}

    for h in horizons:
        fwd_ret = np.log(adj_open.shift(-(1 + h)) / adj_open.shift(-1))
        ew_fwd = fwd_ret.mean(axis=1)
        excess_fwd = fwd_ret.sub(ew_fwd, axis=0)
        y_vol = excess_fwd / (daily_vol * np.sqrt(float(h)))
        y_rank = y_vol.rank(axis=1, pct=True)
        out[f"y_vol_excess_{h}"] = y_vol
        out[f"y_cs_rank_{h}"] = y_rank

    return out


@njit(cache=True)
def _triple_barrier_outcomes_matrix(
    adj_open: np.ndarray,
    adj_close: np.ndarray,
    daily_vol: np.ndarray,
    rf_daily: np.ndarray,
    horizon: int = 20,
    min_hold: int = 5,
    pt_mult: float = 2.0,
    sl_mult: float = 1.5,
    cost_hurdle: float = 0.0025,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Causal Triple-Barrier Meta-Labeling (López de Prado 2018):
      - Signal at day t Close -> Entry fill at day t+1 Open (adj_open[t+1]).
      - Barriers evaluated strictly at day t+d Close (d in [1, horizon]) -> Exit fill at day t+d+1 Open!
      - Emergency -8% EOD stop allowed during days 1..min_hold-1; profit/stop barriers active from min_hold..horizon.
      - Binary label = 1.0 iff realized trade net excess return over cumulative DTB3 > +25 bps.
      - Span touched: at most [t, t + horizon + 1].
    """
    t_len, n_sym = adj_open.shape
    labels = np.full((t_len, n_sym), np.nan, dtype=np.float64)
    realized_exc = np.full((t_len, n_sym), np.nan, dtype=np.float64)

    for t in range(t_len - horizon - 1):
        entry_idx = t + 1
        for j in range(n_sym):
            entry_px = adj_open[entry_idx, j]
            if entry_px <= 0.0 or np.isnan(entry_px):
                continue
            sig_h = max(0.003, daily_vol[t, j]) * np.sqrt(float(horizon))
            up_bar = pt_mult * sig_h
            dn_bar = -sl_mult * sig_h

            exit_idx = t + 1 + horizon
            for d in range(1, horizon):
                obs_close_idx = t + d
                eod_ret = (adj_close[obs_close_idx, j] / entry_px) - 1.0
                if d < min_hold:
                    if eod_ret <= -0.08:
                        exit_idx = obs_close_idx + 1
                        break
                else:
                    if eod_ret >= up_bar or eod_ret <= dn_bar or eod_ret <= -0.08:
                        exit_idx = obs_close_idx + 1
                        break

            exit_px = adj_open[exit_idx, j]
            gross_ret = (exit_px / entry_px) - 1.0
            rf_sum = 0.0
            for s in range(entry_idx + 1, exit_idx + 1):
                rf_sum += rf_daily[s]
            exc = gross_ret - rf_sum
            realized_exc[t, j] = exc
            labels[t, j] = 1.0 if exc > cost_hurdle else 0.0

    return labels, realized_exc


def compute_triple_barrier_labels(
    adj_open: pd.DataFrame,
    adj_close: pd.DataFrame,
    gk_vol_20d: pd.DataFrame,
    rf_daily: pd.Series,
    horizon: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    daily_vol = (gk_vol_20d / np.sqrt(252.0)).clip(lower=0.003)
    lbl_mat, exc_mat = _triple_barrier_outcomes_matrix(
        adj_open.to_numpy(dtype=np.float64),
        adj_close.to_numpy(dtype=np.float64),
        daily_vol.to_numpy(dtype=np.float64),
        rf_daily.reindex(adj_open.index).to_numpy(dtype=np.float64),
        horizon=horizon,
    )
    return (
        pd.DataFrame(lbl_mat, index=adj_open.index, columns=adj_open.columns),
        pd.DataFrame(exc_mat, index=adj_open.index, columns=adj_open.columns),
    )
