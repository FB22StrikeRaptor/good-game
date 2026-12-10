from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


FAMILY_4_COLS = [
    "cluster_spread_5d",
    "cluster_spread_20d",
    "cluster_z_20_60",
    "cluster_z_252",
    "sector_rel_63d",
    "ou_halflife_60d",
]

FAMILY_5_COLS = [
    "log_adv_20d",
    "vol_z_20d",
    "amihud_20d",
    "clv_vol_5d",
]


@njit(cache=True)
def _ou_halflife_60d_matrix(spread_lvl: np.ndarray, cluster_sizes: np.ndarray) -> np.ndarray:
    """
    Trailing 60-day AR(1) Ornstein-Uhlenbeck half-life of log price spread vs peer cluster median.
    Clamped strictly to [1.0, 252.0]. Sets 252.0 if cluster size < 2 or non-mean-reverting.
    """
    t_len, n_sym = spread_lvl.shape
    out = np.full((t_len, n_sym), 252.0, dtype=np.float64)
    win = 60
    ln2 = np.log(2.0)

    for j in range(n_sym):
        if cluster_sizes[j] < 2:
            continue
        for t in range(win, t_len):
            # Regress ds[s] = s[s] - s[s-1] on s[s-1] for s in [t - win + 1, t]
            mean_x = 0.0
            mean_y = 0.0
            for s in range(t - win + 1, t + 1):
                x = spread_lvl[s - 1, j]
                y = spread_lvl[s, j] - x
                mean_x += x
                mean_y += y
            mean_x /= win
            mean_y /= win

            cov_xy = 0.0
            var_x = 0.0
            for s in range(t - win + 1, t + 1):
                dx = spread_lvl[s - 1, j] - mean_x
                dy = (spread_lvl[s, j] - spread_lvl[s - 1, j]) - mean_y
                cov_xy += dx * dy
                var_x += dx * dx

            if var_x <= 1e-12:
                out[t, j] = 252.0
                continue
            phi = cov_xy / var_x
            if phi >= -1e-4:
                out[t, j] = 252.0
            else:
                ar_coef = max(1e-4, 1.0 + phi)
                hl = -ln2 / np.log(ar_coef)
                if hl < 1.0:
                    hl = 1.0
                elif hl > 252.0:
                    hl = 252.0
                out[t, j] = hl
    return out


def _group_median_broadcast(df: pd.DataFrame, group_map: dict[str, str]) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute per-date cross-sectional median within each group without mean distortion."""
    cols = df.columns.tolist()
    groups: dict[str, list[int]] = {}
    for idx_c, sym in enumerate(cols):
        g = group_map[sym]
        groups.setdefault(g, []).append(idx_c)

    mat = df.to_numpy(dtype=np.float64)
    med_mat = np.zeros_like(mat)
    sizes = np.zeros(len(cols), dtype=np.int64)

    for g, col_indices in groups.items():
        sz = len(col_indices)
        sub = np.nan_to_num(mat[:, col_indices], nan=0.0)
        med = np.median(sub, axis=1)
        for c_i in col_indices:
            med_mat[:, c_i] = med
            sizes[c_i] = sz

    return pd.DataFrame(med_mat, index=df.index, columns=df.columns), sizes


def compute_families_4_and_5(
    close: pd.DataFrame,
    adj_high: pd.DataFrame,
    adj_low: pd.DataFrame,
    adj_close: pd.DataFrame,
    volume: pd.DataFrame,
    peer_cluster_map: dict[str, str],
    sector_map: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Compute Family 4 (peer-cluster relative value) & Family 5 (liquidity & flow)."""
    idx = adj_close.index
    cols = adj_close.columns

    log_c = np.log(adj_close)
    ret_1d = log_c.diff().fillna(0.0)
    ret_5d = log_c.diff(5)
    ret_20d = log_c.diff(20)
    ret_63d = log_c.diff(63)
    ret_252d = log_c.diff(252)

    med_1d, cluster_sizes = _group_median_broadcast(ret_1d, peer_cluster_map)
    med_5d, _ = _group_median_broadcast(ret_5d, peer_cluster_map)
    med_20d, _ = _group_median_broadcast(ret_20d, peer_cluster_map)
    med_252d, _ = _group_median_broadcast(ret_252d, peer_cluster_map)
    med_log_c, _ = _group_median_broadcast(log_c, peer_cluster_map)
    sec_med_63d, sec_sizes = _group_median_broadcast(ret_63d, sector_map)

    single_cluster_mask = cluster_sizes < 2
    single_sector_mask = sec_sizes < 2

    spread_1d = ret_1d - med_1d
    cluster_spread_5d = ret_5d - med_5d
    cluster_spread_20d = ret_20d - med_20d
    spread_252d = ret_252d - med_252d

    if np.any(single_cluster_mask):
        for col_i in np.where(single_cluster_mask)[0]:
            sym = cols[col_i]
            spread_1d.loc[:, sym] = 0.0
            cluster_spread_5d.loc[:, sym] = 0.0
            cluster_spread_20d.loc[:, sym] = 0.0
            spread_252d.loc[:, sym] = 0.0

    sd_spread_60 = spread_1d.rolling(60, min_periods=20).std()
    sd_spread_252 = spread_1d.rolling(252, min_periods=60).std()

    cluster_z_20_60 = cluster_spread_20d / (sd_spread_60 * np.sqrt(20.0) + 1e-6)
    cluster_z_252 = spread_252d / (sd_spread_252 * np.sqrt(252.0) + 1e-6)
    if np.any(single_cluster_mask):
        for col_i in np.where(single_cluster_mask)[0]:
            sym = cols[col_i]
            cluster_z_20_60.loc[:, sym] = 0.0
            cluster_z_252.loc[:, sym] = 0.0

    sector_rel_63d = ret_63d - sec_med_63d
    if np.any(single_sector_mask):
        for col_i in np.where(single_sector_mask)[0]:
            sector_rel_63d.loc[:, cols[col_i]] = 0.0

    log_spread_lvl = (log_c - med_log_c).fillna(0.0).to_numpy(dtype=np.float64)
    ou_mat = _ou_halflife_60d_matrix(log_spread_lvl, cluster_sizes)
    ou_halflife_60d = pd.DataFrame(ou_mat, index=idx, columns=cols)

    # Family 5: Liquidity & Dollar-Volume Flow
    dollar_vol = (close * volume).clip(lower=0.0)
    adv_20 = dollar_vol.rolling(20, min_periods=5).mean().clip(lower=1e5)
    log_adv_20d = np.log(adv_20)

    log_vol = np.log1p(volume.clip(lower=0.0))
    vol_mean_20 = log_vol.rolling(20, min_periods=5).mean()
    vol_sd_20 = log_vol.rolling(20, min_periods=5).std()
    vol_z_20d = (log_vol - vol_mean_20) / (vol_sd_20 + 1e-6)

    # Amihud illiquidity with DollarVol floor guarding Volume == 0 days
    eff_dvol = np.maximum(dollar_vol, np.maximum(0.05 * adv_20, 1e5))
    daily_amihud = 1e6 * ret_1d.abs() / eff_dvol
    amihud_20d = daily_amihud.rolling(20, min_periods=5).mean()

    # Volume-weighted 5d CLV (explicitly 0.0 when H - L <= 1e-8)
    hl = (adj_high - adj_low).to_numpy(dtype=np.float64)
    clv_num = ((adj_close - adj_low) - (adj_high - adj_close)).to_numpy(dtype=np.float64)
    clv_1d_mat = np.where(hl <= 1e-8, 0.0, np.clip(clv_num / np.where(hl <= 1e-8, 1.0, hl), -1.0, 1.0))
    clv_1d = pd.DataFrame(clv_1d_mat, index=idx, columns=cols)
    clv_vol_5d = (clv_1d * volume).rolling(5, min_periods=1).sum() / (volume.rolling(5, min_periods=1).sum() + 1.0)

    return {
        "cluster_spread_5d": cluster_spread_5d,
        "cluster_spread_20d": cluster_spread_20d,
        "cluster_z_20_60": cluster_z_20_60,
        "cluster_z_252": cluster_z_252,
        "sector_rel_63d": sector_rel_63d,
        "ou_halflife_60d": ou_halflife_60d,
        "log_adv_20d": log_adv_20d,
        "vol_z_20d": vol_z_20d,
        "amihud_20d": amihud_20d,
        "clv_vol_5d": clv_vol_5d,
    }
