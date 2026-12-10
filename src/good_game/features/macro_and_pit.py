from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit


FAMILY_6_COLS = [
    "vix_lvl_lag1",
    "vix_z_63_lag1",
    "t10y3m_lag1",
    "baa10y_z_252_lag1",
    "dgs10_chg_63_lag1",
    "ew56_breadth_200",
]

FAMILY_7_CORE_COLS = [
    "div_yield_ttm",
    "days_since_exdiv",
    "edgar_filing_age",
]

PERIODIC_FORMS = {"10-K", "10-Q", "10-K405", "10-KSB", "10-QSB", "10-K/A", "10-Q/A"}


@njit(cache=True)
def _days_since_event_matrix(event_flag: np.ndarray, cap: float = 252.0) -> np.ndarray:
    t_len, n_sym = event_flag.shape
    out = np.full((t_len, n_sym), cap, dtype=np.float64)
    for j in range(n_sym):
        age = cap
        for t in range(t_len):
            if event_flag[t, j] > 0:
                age = 0.0
            else:
                age = min(cap, age + 1.0)
            out[t, j] = age
    return out


def compute_families_6_and_7(
    close: pd.DataFrame,
    regular_div: pd.DataFrame,
    dist_sma200: pd.DataFrame,
    macro_fred_daily: pd.DataFrame,
    edgar_pit_events: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """
    Compute Family 6 (lagged FRED macro & market breadth) and Family 7 (point-in-time corporate).
    Note: macro_fred_daily columns are ALREADY shifted by +1 NYSE trading day, and edgar_pit_events
    are indexed strictly by pit_date = filing_date + 1 NYSE trading day.
    """
    idx = close.index
    cols = close.columns

    m = macro_fred_daily.reindex(idx)
    vix = m["VIXCLS"]
    vix_z_63 = (vix - vix.rolling(63, min_periods=20).mean()) / (vix.rolling(63, min_periods=20).std() + 1e-6)
    t10y3m = m["T10Y3M"]
    baa = m["BAA10Y"]
    baa_z_252 = (baa - baa.rolling(252, min_periods=60).mean()) / (baa.rolling(252, min_periods=60).std() + 1e-6)
    dgs10_chg_63 = m["DGS10"] - m["DGS10"].shift(63)
    breadth_200 = (dist_sma200 > 0.0).mean(axis=1)

    def _broadcast_series(s: pd.Series) -> pd.DataFrame:
        arr = np.repeat(s.to_numpy(dtype=np.float64)[:, None], len(cols), axis=1)
        return pd.DataFrame(arr, index=idx, columns=cols)

    # Family 7: Regular TTM dividend yield (spinoffs > 5% already excluded in regular_div!)
    reg_div_ttm = regular_div.rolling(252, min_periods=1).sum()
    div_yield_ttm = reg_div_ttm / close.clip(lower=1e-6)

    exdiv_flag = (regular_div.to_numpy(dtype=np.float64) > 0.0).astype(np.int8)
    days_since_exdiv = pd.DataFrame(_days_since_event_matrix(exdiv_flag, 252.0), index=idx, columns=cols)

    # SEC EDGAR stitched-CIK 10-K/10-Q filing age (pit_date <= t)
    mat_f = np.zeros((len(idx), len(cols)), dtype=np.int8)
    mat_8 = np.zeros((len(idx), len(cols)), dtype=np.int8)
    if not edgar_pit_events.empty:
        sub_e = edgar_pit_events[
            edgar_pit_events["ticker"].isin(cols) & edgar_pit_events["pit_date"].isin(idx)
        ]
        periodic = sub_e[sub_e["form"].isin(PERIODIC_FORMS)]
        if not periodic.empty:
            pairs = periodic[["pit_date", "ticker"]].drop_duplicates()
            date_pos = pd.Series(np.arange(len(idx)), index=idx).reindex(pairs["pit_date"]).to_numpy()
            col_pos = pd.Series(np.arange(len(cols)), index=cols).reindex(pairs["ticker"]).to_numpy()
            mat_f[date_pos, col_pos] = 1

        eight_k = sub_e[sub_e["form"].isin({"8-K", "8-K/A"})]
        if not eight_k.empty:
            pairs8 = eight_k[["pit_date", "ticker"]].drop_duplicates()
            d8 = pd.Series(np.arange(len(idx)), index=idx).reindex(pairs8["pit_date"]).to_numpy()
            c8 = pd.Series(np.arange(len(cols)), index=cols).reindex(pairs8["ticker"]).to_numpy()
            mat_8[d8, c8] = 1

    edgar_filing_age = pd.DataFrame(
        _days_since_event_matrix(mat_f, 252.0),
        index=idx,
        columns=cols,
    )
    edgar_8k_age = pd.DataFrame(
        _days_since_event_matrix(mat_8, 252.0),
        index=idx,
        columns=cols,
    )

    return {
        "vix_lvl_lag1": _broadcast_series(vix),
        "vix_z_63_lag1": _broadcast_series(vix_z_63),
        "t10y3m_lag1": _broadcast_series(t10y3m),
        "baa10y_z_252_lag1": _broadcast_series(baa_z_252),
        "dgs10_chg_63_lag1": _broadcast_series(dgs10_chg_63),
        "ew56_breadth_200": _broadcast_series(breadth_200),
        "div_yield_ttm": div_yield_ttm,
        "days_since_exdiv": days_since_exdiv,
        "edgar_filing_age": edgar_filing_age,
        "edgar_8k_age": edgar_8k_age,
    }
