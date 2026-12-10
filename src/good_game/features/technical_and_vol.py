from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


FAMILY_1_COLS = [
    "ret_5d",
    "ret_20d",
    "ret_63d",
    "ret_126d",
    "ret_252d_skip21",
    "sharpe_63d",
    "resid_mom_126d",
    "dist_sma200",
]

FAMILY_2_COLS = [
    "rsi_2",
    "rsi_5",
    "ibs_1d",
    "ibs_3d_mean",
    "bb_z_20d",
    "dist_high_63d",
]

FAMILY_3_COLS = [
    "gk_vol_20d",
    "pk_vol_20d",
    "rv_63d",
    "vol_ratio_20_63",
    "downside_vol_63d",
    "beta_spy_126d",
]


@njit(cache=True)
def _wilder_rsi_matrix(close_mat: np.ndarray, period: int) -> np.ndarray:
    t_len, n_sym = close_mat.shape
    out = np.full((t_len, n_sym), 50.0, dtype=np.float64)
    alpha = 1.0 / float(period)
    for j in range(n_sym):
        avg_gain = 0.0
        avg_loss = 0.0
        for t in range(1, t_len):
            diff = close_mat[t, j] - close_mat[t - 1, j]
            gain = diff if diff > 0.0 else 0.0
            loss = -diff if diff < 0.0 else 0.0
            if t <= period:
                avg_gain += gain / period
                avg_loss += loss / period
            else:
                avg_gain = (1.0 - alpha) * avg_gain + alpha * gain
                avg_loss = (1.0 - alpha) * avg_loss + alpha * loss
            if t >= period:
                denom = avg_gain + avg_loss
                if denom <= 1e-12:
                    out[t, j] = 50.0
                else:
                    out[t, j] = 100.0 * avg_gain / denom
    return out


@njit(cache=True)
def _rolling_resid_mom_252_126(
    y_exc: np.ndarray,
    x1_mkt: np.ndarray,
    x2_ew: np.ndarray,
) -> np.ndarray:
    """
    Causal rolling 252-day 2-factor OLS at each day t:
        y_exc[s] = a + b1 * x1_mkt[s] + b2 * x2_ew[s] + eps[s],  s in [t-251, t]
    Computes 126-day residual momentum skipping most recent 5 days: s in [t-130, t-5].
    """
    t_len, n_sym = y_exc.shape
    out = np.zeros((t_len, n_sym), dtype=np.float64)
    win = 252
    for t in range(win - 1, t_len):
        s0 = t - win + 1
        # Precompute 3x3 X'X normal matrix for [1, x1, x2] over [s0, t]
        sx1 = 0.0
        sx2 = 0.0
        sx11 = 0.0
        sx22 = 0.0
        sx12 = 0.0
        for s in range(s0, t + 1):
            v1 = x1_mkt[s]
            v2 = x2_ew[s]
            sx1 += v1
            sx2 += v2
            sx11 += v1 * v1
            sx22 += v2 * v2
            sx12 += v1 * v2

        # Ridge-stabilized 3x3 matrix solve
        a00 = float(win)
        a01 = sx1
        a02 = sx2
        a11 = sx11 + 1e-8
        a12 = sx12
        a22 = sx22 + 1e-8

        det = (
            a00 * (a11 * a22 - a12 * a12)
            - a01 * (a01 * a22 - a12 * a02)
            + a02 * (a01 * a12 - a11 * a02)
        )
        if abs(det) < 1e-18:
            continue
        inv00 = (a11 * a22 - a12 * a12) / det
        inv01 = -(a01 * a22 - a12 * a02) / det
        inv02 = (a01 * a12 - a11 * a02) / det
        inv11 = (a00 * a22 - a02 * a02) / det
        inv12 = -(a00 * a12 - a01 * a02) / det
        inv22 = (a00 * a11 - a01 * a01) / det

        for j in range(n_sym):
            sy = 0.0
            sx1y = 0.0
            sx2y = 0.0
            for s in range(s0, t + 1):
                yv = y_exc[s, j]
                sy += yv
                sx1y += x1_mkt[s] * yv
                sx2y += x2_ew[s] * yv

            alpha = inv00 * sy + inv01 * sx1y + inv02 * sx2y
            b1 = inv01 * sy + inv11 * sx1y + inv12 * sx2y
            b2 = inv02 * sy + inv12 * sx1y + inv22 * sx2y

            # Evaluate residuals strictly inside [t-130, t-5] (126 days)
            r_sum = 0.0
            r_sq = 0.0
            cnt = 126
            for s in range(t - 130, t - 4):
                eps = y_exc[s, j] - (alpha + b1 * x1_mkt[s] + b2 * x2_ew[s])
                r_sum += eps
                r_sq += eps * eps
            mean_e = r_sum / cnt
            var_e = max(0.0, (r_sq / cnt) - mean_e * mean_e)
            sd_e = np.sqrt(var_e + 1e-12)
            out[t, j] = r_sum / (np.sqrt(126.0) * sd_e)
    return out


def compute_families_1_to_3(
    adj_open: pd.DataFrame,
    adj_high: pd.DataFrame,
    adj_low: pd.DataFrame,
    adj_close: pd.DataFrame,
    spy_adj_close: pd.Series,
    rf_daily: pd.Series,
) -> dict[str, pd.DataFrame]:
    """Compute Families 1–3 as (T, N) DataFrames strictly causal <= t."""
    idx = adj_close.index
    cols = adj_close.columns

    log_c = np.log(adj_close)
    ret_1d = log_c.diff().fillna(0.0)
    spy_ret_1d = np.log(spy_adj_close).diff().fillna(0.0)
    ew_ret_1d = ret_1d.mean(axis=1)

    ret_5d = log_c.diff(5)
    ret_20d = log_c.diff(20)
    ret_63d = log_c.diff(63)
    ret_126d = log_c.diff(126)
    ret_252d_skip21 = log_c.shift(21) - log_c.shift(252)

    exc_1d = ret_1d.sub(rf_daily, axis=0)
    exc_mean_63 = exc_1d.rolling(63, min_periods=20).mean()
    exc_std_63 = exc_1d.rolling(63, min_periods=20).std()
    sharpe_63d = np.sqrt(252.0) * exc_mean_63 / (exc_std_63 + 1e-8)

    y_exc_mat = exc_1d.to_numpy(dtype=np.float64)
    x1_mkt = (spy_ret_1d - rf_daily).to_numpy(dtype=np.float64)
    x2_ew = (ew_ret_1d - spy_ret_1d).to_numpy(dtype=np.float64)
    resid_mom_mat = _rolling_resid_mom_252_126(y_exc_mat, x1_mkt, x2_ew)
    resid_mom_126d = pd.DataFrame(resid_mom_mat, index=idx, columns=cols)

    sma_200 = adj_close.rolling(200, min_periods=50).mean()
    dist_sma200 = (adj_close / sma_200) - 1.0

    # Family 2: Short-term mean reversion & bar structure
    c_mat = adj_close.to_numpy(dtype=np.float64)
    rsi_2 = pd.DataFrame(_wilder_rsi_matrix(c_mat, 2), index=idx, columns=cols)
    rsi_5 = pd.DataFrame(_wilder_rsi_matrix(c_mat, 5), index=idx, columns=cols)

    hl_range = (adj_high - adj_low).to_numpy(dtype=np.float64)
    cl_diff = (adj_close - adj_low).to_numpy(dtype=np.float64)
    # Explicit flat-bar guard: IBS = 0.5 whenever H - L <= 1e-8
    ibs_mat = np.where(hl_range <= 1e-8, 0.5, np.clip(cl_diff / np.where(hl_range <= 1e-8, 1.0, hl_range), 0.0, 1.0))
    ibs_1d = pd.DataFrame(ibs_mat, index=idx, columns=cols)
    ibs_3d_mean = ibs_1d.rolling(3, min_periods=1).mean()

    sma_20 = adj_close.rolling(20, min_periods=5).mean()
    sd_20 = adj_close.rolling(20, min_periods=5).std()
    bb_z_20d = (adj_close - sma_20) / (sd_20 + 1e-8)

    high_63 = adj_high.rolling(63, min_periods=10).max()
    dist_high_63d = (adj_close / high_63) - 1.0

    # Family 3: OHLC volatility & risk dynamics
    log_hl = np.log(adj_high / adj_low.clip(lower=1e-8))
    log_co = np.log(adj_close / adj_open.clip(lower=1e-8))
    gk_daily_var = (0.5 * (log_hl**2) - (2.0 * np.log(2.0) - 1.0) * (log_co**2)).clip(lower=1e-10)
    gk_vol_20d = np.sqrt(252.0 * gk_daily_var.rolling(20, min_periods=5).mean().clip(lower=1e-10))

    pk_daily_var = ((log_hl**2) / (4.0 * np.log(2.0))).clip(lower=1e-10)
    pk_vol_20d = np.sqrt(252.0 * pk_daily_var.rolling(20, min_periods=5).mean().clip(lower=1e-10))

    rv_63d = (np.sqrt(252.0) * ret_1d.rolling(63, min_periods=20).std()).clip(lower=1e-4)
    vol_ratio_20_63 = gk_vol_20d / (rv_63d + 1e-6)

    neg_ret_sq = np.minimum(0.0, ret_1d) ** 2
    downside_vol_63d = np.sqrt(252.0 * neg_ret_sq.rolling(63, min_periods=20).mean() + 1e-10)

    # Rolling 126d market beta vs SPY
    spy_var_126 = spy_ret_1d.rolling(126, min_periods=30).var() + 1e-10
    cov_126 = ret_1d.rolling(126, min_periods=30).cov(spy_ret_1d)
    beta_spy_126d = cov_126.div(spy_var_126, axis=0)

    return {
        "ret_5d": ret_5d,
        "ret_20d": ret_20d,
        "ret_63d": ret_63d,
        "ret_126d": ret_126d,
        "ret_252d_skip21": ret_252d_skip21,
        "sharpe_63d": sharpe_63d,
        "resid_mom_126d": resid_mom_126d,
        "dist_sma200": dist_sma200,
        "rsi_2": rsi_2,
        "rsi_5": rsi_5,
        "ibs_1d": ibs_1d,
        "ibs_3d_mean": ibs_3d_mean,
        "bb_z_20d": bb_z_20d,
        "dist_high_63d": dist_high_63d,
        "gk_vol_20d": gk_vol_20d,
        "pk_vol_20d": pk_vol_20d,
        "rv_63d": rv_63d,
        "vol_ratio_20_63": vol_ratio_20_63,
        "downside_vol_63d": downside_vol_63d,
        "beta_spy_126d": beta_spy_126d,
    }
