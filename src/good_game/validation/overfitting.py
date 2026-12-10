from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from numba import njit
from scipy.stats import kurtosis, norm, skew


EULER_GAMMA = 0.5772156649015329


def compute_effective_trial_count(candidate_excess_returns: pd.DataFrame) -> tuple[float, float]:
    """
    Estimate correlation-adjusted effective independent trial count:
      N_eff = max(1.0, 1 + (N_cand - 1) * (1 - rho_bar))
    """
    n_cand = candidate_excess_returns.shape[1]
    if n_cand <= 1:
        return 1.0, 1.0
    corr = candidate_excess_returns.corr().to_numpy(dtype=np.float64)
    mask = ~np.eye(n_cand, dtype=bool)
    off_diag = corr[mask]
    off_diag = off_diag[np.isfinite(off_diag)]
    rho_bar = float(np.clip(np.mean(off_diag), 0.0, 0.999)) if len(off_diag) > 0 else 0.0
    n_eff = max(1.0, 1.0 + (n_cand - 1.0) * (1.0 - rho_bar))
    return float(n_eff), rho_bar


def compute_deflated_sharpe_ratio(
    target_excess_returns: pd.Series,
    candidate_excess_returns: pd.DataFrame,
) -> dict[str, float]:
    """
    Daily-unit Deflated Sharpe Ratio (Bailey & López de Prado 2014) using Fisher excess kurtosis:
      denom = sqrt(1 - skew * SR_d + ((kurt_fisher + 2) / 4) * SR_d^2)
    """
    e = target_excess_returns.dropna().to_numpy(dtype=np.float64)
    t_len = len(e)
    if t_len < 30:
        raise ValueError("Insufficient observations for DSR")

    sd = float(np.std(e, ddof=1))
    sr_d = float(np.mean(e) / sd) if sd > 1e-12 else 0.0
    sr_ann = float(sr_d * np.sqrt(252.0))

    sk = float(skew(e, bias=False))
    ku_exc = float(kurtosis(e, fisher=True, bias=False))

    n_cand = int(candidate_excess_returns.shape[1])
    n_eff, rho_bar = compute_effective_trial_count(candidate_excess_returns)

    cand_np = candidate_excess_returns.fillna(0.0).to_numpy(dtype=np.float64)
    cand_sds = np.std(cand_np, axis=0, ddof=1)
    cand_sr_d = np.where(cand_sds > 1e-12, np.mean(cand_np, axis=0) / cand_sds, 0.0)
    sigma_sr_d = max(float(np.std(cand_sr_d, ddof=1)) if n_cand > 1 else 0.0, 1.0 / np.sqrt(float(t_len)))

    if n_eff <= 1.01:
        sr0_d = 0.0
    else:
        z1 = float(norm.ppf(1.0 - 1.0 / n_eff))
        z2 = float(norm.ppf(1.0 - 1.0 / (n_eff * np.e)))
        sr0_d = sigma_sr_d * ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2)

    denom_var = max(1e-8, 1.0 - sk * sr_d + ((ku_exc + 2.0) / 4.0) * (sr_d**2))
    z_dsr = ((sr_d - sr0_d) * np.sqrt(float(t_len - 1))) / np.sqrt(denom_var)
    dsr = float(norm.cdf(z_dsr))

    return {
        "dsr": round(dsr, 6),
        "z_dsr": round(float(z_dsr), 4),
        "sr_daily": round(sr_d, 6),
        "sr_annualized": round(sr_ann, 4),
        "sr0_daily_hurdle": round(float(sr0_d), 6),
        "sr0_annualized_hurdle": round(float(sr0_d * np.sqrt(252.0)), 4),
        "n_candidates": n_cand,
        "avg_pairwise_corr": round(rho_bar, 4),
        "n_eff": round(n_eff, 4),
        "skew": round(sk, 4),
        "excess_kurtosis_fisher": round(ku_exc, 4),
        "sample_days": t_len,
    }


def compute_pbo_cscv(stitched_excess_matrix: pd.DataFrame, n_blocks: int = 16) -> dict[str, Any]:
    """
    Probability of Backtest Overfitting via Combinatorially Symmetric Cross-Validation (CSCV)
    (Bailey, Borwein, López de Prado & Zhu 2014/2017) with S=16 chronological blocks (12,870 splits).
    Vectorized over block sufficient statistics (count, sum, sum-of-squares) for exact sub-second runtime.
    """
    if n_blocks % 2 != 0:
        raise ValueError("n_blocks must be even")
    mat = stitched_excess_matrix.fillna(0.0).to_numpy(dtype=np.float64)
    t_len, k_cands = mat.shape
    if k_cands < 2:
        return {"pbo": 0.0, "median_logit": 0.0, "n_splits": 0, "n_candidates": k_cands}

    blocks = np.array_split(mat, n_blocks, axis=0)
    b_cnt = np.array([b.shape[0] for b in blocks], dtype=np.float64)  # (S,)
    b_sum = np.array([b.sum(axis=0) for b in blocks], dtype=np.float64)  # (S, K)
    b_sq = np.array([(b**2).sum(axis=0) for b in blocks], dtype=np.float64)  # (S, K)

    half = n_blocks // 2
    all_idx = set(range(n_blocks))
    logits: list[float] = []
    under_median_count = 0
    n_splits = 0

    for is_tuple in combinations(range(n_blocks), half):
        is_idx = list(is_tuple)
        oos_idx = list(all_idx.difference(is_idx))

        n_is = b_cnt[is_idx].sum()
        mean_is = b_sum[is_idx].sum(axis=0) / n_is
        var_is = np.maximum(1e-16, (b_sq[is_idx].sum(axis=0) / n_is) - mean_is**2)
        sr_is = mean_is / np.sqrt(var_is)

        n_oos = b_cnt[oos_idx].sum()
        mean_oos = b_sum[oos_idx].sum(axis=0) / n_oos
        var_oos = np.maximum(1e-16, (b_sq[oos_idx].sum(axis=0) / n_oos) - mean_oos**2)
        sr_oos = mean_oos / np.sqrt(var_oos)

        best_k = int(np.argmax(sr_is))
        # Relative rank of IS-winner inside OOS in (0, 1)
        rank_pos = float(np.sum(sr_oos <= sr_oos[best_k]))
        w_bar = np.clip(rank_pos / (k_cands + 1.0), 1e-6, 1.0 - 1e-6)
        logit = float(np.log(w_bar / (1.0 - w_bar)))
        logits.append(logit)
        if logit < 0.0:
            under_median_count += 1
        n_splits += 1

    pbo = float(under_median_count / max(1, n_splits))
    return {
        "pbo": round(pbo, 6),
        "median_logit": round(float(np.median(logits)), 4),
        "mean_logit": round(float(np.mean(logits)), 4),
        "n_splits": n_splits,
        "n_blocks": n_blocks,
        "n_candidates": k_cands,
    }


@njit(cache=True)
def _stationary_bootstrap_indices(t_len: int, n_boot: int, mean_block: float, seed: int) -> np.ndarray:
    np.random.seed(seed)
    p = 1.0 / mean_block
    idx_mat = np.empty((n_boot, t_len), dtype=np.int64)
    for b in range(n_boot):
        cur = np.random.randint(0, t_len)
        for t in range(t_len):
            if t > 0:
                if np.random.random() < p:
                    cur = np.random.randint(0, t_len)
                else:
                    cur = (cur + 1) % t_len
            idx_mat[b, t] = cur
    return idx_mat


@njit(cache=True)
def _bootstrap_sharpe_diffs_numba(
    bot_exc: np.ndarray,
    ew_exc: np.ndarray,
    spy_exc: np.ndarray,
    idx_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_boot, t_len = idx_mat.shape
    diff_ew = np.empty(n_boot, dtype=np.float64)
    diff_spy = np.empty(n_boot, dtype=np.float64)
    ann = np.sqrt(252.0)

    for b in range(n_boot):
        sb = 0.0
        sb2 = 0.0
        se = 0.0
        se2 = 0.0
        ss = 0.0
        ss2 = 0.0
        for t in range(t_len):
            ix = idx_mat[b, t]
            vb = bot_exc[ix]
            ve = ew_exc[ix]
            vs = spy_exc[ix]
            sb += vb
            sb2 += vb * vb
            se += ve
            se2 += ve * ve
            ss += vs
            ss2 += vs * vs

        mb = sb / t_len
        vb_var = max(1e-16, sb2 / t_len - mb * mb)
        sr_b = ann * mb / np.sqrt(vb_var)

        me = se / t_len
        ve_var = max(1e-16, se2 / t_len - me * me)
        sr_e = ann * me / np.sqrt(ve_var)

        ms = ss / t_len
        vs_var = max(1e-16, ss2 / t_len - ms * ms)
        sr_s = ann * ms / np.sqrt(vs_var)

        diff_ew[b] = sr_b - sr_e
        diff_spy[b] = sr_b - sr_s

    return diff_ew, diff_spy


def compute_bootstrap_and_hansen_spa(
    bot_net_returns: pd.Series,
    ew56_returns: pd.Series,
    spy_returns: pd.Series,
    rf_daily: pd.Series,
    candidate_net_returns_df: pd.DataFrame,
    n_boot: int = 5000,
    mean_block: float = 15.0,
    seed: int = 42,
) -> dict[str, Any]:
    """
    Politis & Romano (1994) Stationary Block Bootstrap (`B=5,000`, mean block `b=15` days)
    + Hansen (2005) Studentized Test for Superior Predictive Ability (SPA) vs `B1_EW56_TR`.
    """
    idx = bot_net_returns.index
    rf = rf_daily.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    bot_r = bot_net_returns.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    ew_r = ew56_returns.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    spy_r = spy_returns.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)

    t_len = len(idx)
    idx_mat = _stationary_bootstrap_indices(t_len, n_boot, mean_block, seed)

    diff_ew, diff_spy = _bootstrap_sharpe_diffs_numba(
        bot_r - rf,
        ew_r - rf,
        spy_r - rf,
        idx_mat,
    )
    ci_ew = (float(np.percentile(diff_ew, 2.5)), float(np.percentile(diff_ew, 97.5)))
    ci_spy = (float(np.percentile(diff_spy, 2.5)), float(np.percentile(diff_spy, 97.5)))
    pval_sr_vs_ew = float(np.mean(diff_ew <= 0.0))

    # Hansen (2005) Studentized SPA test across all candidate daily return differentials vs EW_56
    cand_mat = candidate_net_returns_df.reindex(idx).fillna(0.0).to_numpy(dtype=np.float64)
    d_mat = cand_mat - ew_r[:, None]  # (T, K)
    d_bar = d_mat.mean(axis=0)  # (K,)

    # Bootstrap mean differentials for each candidate k
    k_cands = d_mat.shape[1]
    boot_means = np.empty((n_boot, k_cands), dtype=np.float64)
    for b in range(n_boot):
        boot_means[b] = d_mat[idx_mat[b]].mean(axis=0)

    # Bootstrap standard error omega_k / sqrt(T)
    se_k = np.maximum(1e-10, boot_means.std(axis=0, ddof=1))
    t_obs_vec = d_bar / se_k
    t_spa_obs = float(max(0.0, np.max(t_obs_vec)))

    # Hansen (2005) recentering threshold preventing severely negative strategies from biasing null
    thresh = -np.sqrt(max(1.0, 2.0 * np.log(max(1.1, np.log(float(t_len))))))
    mu_center = np.where(t_obs_vec <= thresh, 0.0, d_bar)

    t_spa_boot = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        z_b = (boot_means[b] - mu_center) / se_k
        m_z = float(np.max(z_b))
        t_spa_boot[b] = m_z if m_z > 0.0 else 0.0

    p_spa = float(np.mean(t_spa_boot >= t_spa_obs))

    return {
        "n_boot": n_boot,
        "mean_block_days": mean_block,
        "sr_diff_vs_ew56_ci95": [round(ci_ew[0], 4), round(ci_ew[1], 4)],
        "sr_diff_vs_spy_ci95": [round(ci_spy[0], 4), round(ci_spy[1], 4)],
        "bootstrap_pval_sr_vs_ew56": round(pval_sr_vs_ew, 6),
        "hansen_spa_stat": round(t_spa_obs, 4),
        "hansen_spa_pvalue": round(p_spa, 6),
    }
