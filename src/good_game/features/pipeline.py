from __future__ import annotations

import numpy as np
import pandas as pd

from good_game.config import FEATURES_DATA_DIR
from good_game.features.cross_sectional import (
    FAMILY_4_COLS,
    FAMILY_5_COLS,
    compute_families_4_and_5,
)
from good_game.features.labels import (
    LABEL_COLS,
    compute_forward_labels,
    compute_triple_barrier_labels,
)
from good_game.features.macro_and_pit import (
    FAMILY_6_COLS,
    FAMILY_7_CORE_COLS,
    compute_families_6_and_7,
)
from good_game.features.technical_and_vol import (
    FAMILY_1_COLS,
    FAMILY_2_COLS,
    FAMILY_3_COLS,
    compute_families_1_to_3,
)


CROSS_SECTIONAL_FEATURE_COLS: list[str] = (
    FAMILY_1_COLS
    + FAMILY_2_COLS
    + FAMILY_3_COLS
    + FAMILY_4_COLS
    + FAMILY_5_COLS
    + FAMILY_7_CORE_COLS
)

MACRO_FEATURE_COLS: list[str] = FAMILY_6_COLS

CORE_FEATURE_COLS: list[str] = (
    FAMILY_1_COLS
    + FAMILY_2_COLS
    + FAMILY_3_COLS
    + FAMILY_4_COLS
    + FAMILY_5_COLS
    + FAMILY_6_COLS
    + FAMILY_7_CORE_COLS
)
assert len(CORE_FEATURE_COLS) == 39, f"Expected 39 core features, got {len(CORE_FEATURE_COLS)}"


def robust_cross_sectional_zscore_df(df: pd.DataFrame, clip: float = 3.0) -> pd.DataFrame:
    """
    Zero-time-leakage per-date cross-sectional robust z-score using median & MAD,
    winsorized strictly to [-clip, +clip].
    """
    mat = np.nan_to_num(df.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    med = np.median(mat, axis=1, keepdims=True)
    mad = np.median(np.abs(mat - med), axis=1, keepdims=True)
    scale = 1.4826 * mad
    # Fallback to cross-sectional std if MAD is zero (e.g., discrete days_since_exdiv ties)
    std = np.std(mat, axis=1, keepdims=True)
    denom = np.where(scale > 1e-8, scale, np.where(std > 1e-8, std, 1.0))
    z = np.clip((mat - med) / denom, -clip, clip)
    z = np.nan_to_num(z, nan=0.0, posinf=clip, neginf=-clip)
    return pd.DataFrame(z, index=df.index, columns=df.columns)


def build_feature_panel(
    prices_daily: pd.DataFrame,
    benchmarks_daily: pd.DataFrame,
    macro_fred_daily: pd.DataFrame,
    edgar_pit_events: pd.DataFrame,
    tickers: list[str] | None = None,
    panel_start_date: str = "2000-01-03",
    include_labels: bool = True,
) -> pd.DataFrame:
    """
    Build leak-free feature + execution + optional label panel for any arbitrary ticker subset
    (56 primary, 71 stress pool, or 55 leave-one-out). Uses full 1995+ history for rolling warm-up
    before slicing to >= panel_start_date.
    """
    if tickers is not None:
        sub_px = prices_daily[prices_daily.index.get_level_values("ticker").isin(tickers)]
    else:
        sub_px = prices_daily

    def _pivot(col: str) -> pd.DataFrame:
        p = sub_px[col].unstack("ticker")
        if tickers is not None:
            p = p[[t for t in tickers if t in p.columns]]
        return p.sort_index()

    close = _pivot("close")
    open_ = _pivot("open")
    adj_open = _pivot("adj_open")
    adj_high = _pivot("adj_high")
    adj_low = _pivot("adj_low")
    adj_close = _pivot("adj_close")
    volume = _pivot("volume")
    dividends = _pivot("dividends")
    regular_div = _pivot("regular_div")
    is_spinoff_div = _pivot("is_spinoff_div")
    raw_open = _pivot("raw_open")
    raw_close = _pivot("raw_close")
    raw_div = _pivot("raw_div")
    raw_regular_div = _pivot("raw_regular_div")
    stock_splits = _pivot("stock_splits")

    idx = adj_close.index
    cols = adj_close.columns.tolist()

    # Extract static peer_cluster & gics_sector per ticker
    first_rows = sub_px.groupby(level="ticker")[["peer_cluster", "gics_sector", "universe_group"]].first()
    peer_cluster_map = first_rows["peer_cluster"].to_dict()
    sector_map = first_rows["gics_sector"].to_dict()
    group_map = first_rows["universe_group"].to_dict()

    spy_adj_close = benchmarks_daily["SPY_adj_close"].reindex(idx)
    rf_daily = macro_fred_daily["rf_daily"].reindex(idx)

    f13 = compute_families_1_to_3(
        adj_open=adj_open,
        adj_high=adj_high,
        adj_low=adj_low,
        adj_close=adj_close,
        spy_adj_close=spy_adj_close,
        rf_daily=rf_daily,
    )
    f45 = compute_families_4_and_5(
        close=close,
        adj_high=adj_high,
        adj_low=adj_low,
        adj_close=adj_close,
        volume=volume,
        peer_cluster_map=peer_cluster_map,
        sector_map=sector_map,
    )
    f67 = compute_families_6_and_7(
        close=close,
        regular_div=regular_div,
        dist_sma200=f13["dist_sma200"],
        macro_fred_daily=macro_fred_daily,
        edgar_pit_events=edgar_pit_events,
    )

    all_feat_dfs: dict[str, pd.DataFrame] = {}
    all_feat_dfs.update(f13)
    all_feat_dfs.update(f45)
    all_feat_dfs.update(f67)

    # Helpful causal Tier 1 indicators precomputed with 1995-1999 warm-up so Day 1 (2000-01-03) is exact
    sma_10 = adj_close.rolling(10, min_periods=3).mean()
    sma_150 = adj_close.rolling(150, min_periods=40).mean()
    all_feat_dfs["dist_sma10"] = (adj_close / sma_10) - 1.0
    all_feat_dfs["dist_sma150"] = (adj_close / sma_150) - 1.0
    log_ac = np.log(adj_close)
    all_feat_dfs["ret_63d_skip10"] = (log_ac.shift(10) - log_ac.shift(73)).fillna(0.0)
    all_feat_dfs["ret_126d_skip10"] = (log_ac.shift(10) - log_ac.shift(136)).fillna(0.0)
    all_feat_dfs["ret_252d_skip10"] = (log_ac.shift(10) - log_ac.shift(262)).fillna(0.0)

    # Overnight + intraday single-day shock in units of 20d daily vol (for T1A PEAD / gap-down guard)
    ret_1d_simple = (adj_close / adj_close.shift(1)) - 1.0
    daily_gk_sig = (f13["gk_vol_20d"] / np.sqrt(252.0)).clip(lower=0.004)
    all_feat_dfs["ret_1d_sigma"] = (ret_1d_simple / daily_gk_sig).fillna(0.0)

    # Cluster equal-weight index > SMA_150 gate for T1B
    log_ret_1d = np.log(adj_close).diff().fillna(0.0)
    cluster_above_150 = pd.DataFrame(0.0, index=idx, columns=cols)
    clusters_inv: dict[str, list[str]] = {}
    for s_tkr, c_name in peer_cluster_map.items():
        if s_tkr in cols:
            clusters_inv.setdefault(c_name, []).append(s_tkr)
    for c_name, syms in clusters_inv.items():
        c_idx_lvl = np.exp(log_ret_1d[syms].mean(axis=1).cumsum())
        c_sma150 = c_idx_lvl.rolling(150, min_periods=40).mean()
        gate = (c_idx_lvl > c_sma150).astype("float64")
        for s_tkr in syms:
            cluster_above_150.loc[:, s_tkr] = gate
    all_feat_dfs["cluster_above_sma150"] = cluster_above_150

    # Cumulative 126d DTB3 risk-free return for T1C absolute momentum gate
    cum_rf_126 = rf_daily.rolling(126, min_periods=20).sum()
    all_feat_dfs["cum_rf_126d"] = pd.DataFrame(
        np.repeat(cum_rf_126.to_numpy(dtype=np.float64)[:, None], len(cols), axis=1),
        index=idx,
        columns=cols,
    )

    # Cross-sectional robust z-scored versions of the 33 stock-level features (`_csz`) for ML/DL
    for fcol in CROSS_SECTIONAL_FEATURE_COLS:
        all_feat_dfs[f"{fcol}_csz"] = robust_cross_sectional_zscore_df(all_feat_dfs[fcol])

    # Execution & accounting columns carried cleanly alongside features
    exec_dfs = {
        "open": open_,
        "close": close,
        "adj_open": adj_open,
        "adj_high": adj_high,
        "adj_low": adj_low,
        "adj_close": adj_close,
        "volume": volume,
        "dividends": dividends,
        "regular_div": regular_div,
        "is_spinoff_div": is_spinoff_div.astype("float64"),
        "raw_open": raw_open,
        "raw_close": raw_close,
        "raw_div": raw_div,
        "raw_regular_div": raw_regular_div,
        "stock_splits": stock_splits,
    }
    all_feat_dfs.update(exec_dfs)

    if include_labels:
        lbls = compute_forward_labels(adj_open=adj_open, gk_vol_20d=f13["gk_vol_20d"], horizons=(20, 60))
        tb_y, tb_exc = compute_triple_barrier_labels(
            adj_open=adj_open,
            adj_close=adj_close,
            gk_vol_20d=f13["gk_vol_20d"],
            rf_daily=rf_daily,
            horizon=20,
        )
        all_feat_dfs.update(lbls)
        all_feat_dfs["y_meta_20"] = tb_y
        all_feat_dfs["y_meta_exc_20"] = tb_exc

    # Slice >= panel_start_date and stack cleanly into (date, ticker) MultiIndex
    start_ts = pd.Timestamp(panel_start_date)
    sliced_idx = idx[idx >= start_ts]

    stacked_cols: dict[str, np.ndarray] = {}
    n_t = len(sliced_idx)
    n_s = len(cols)
    for k, df_val in all_feat_dfs.items():
        arr = df_val.loc[sliced_idx, cols].to_numpy()
        stacked_cols[k] = arr.reshape(n_t * n_s)

    mi = pd.MultiIndex.from_product([sliced_idx, cols], names=["date", "ticker"])
    panel = pd.DataFrame(stacked_cols, index=mi)
    tkr_level = panel.index.get_level_values("ticker")
    panel["peer_cluster"] = tkr_level.map(peer_cluster_map)
    panel["gics_sector"] = tkr_level.map(sector_map)
    panel["universe_group"] = tkr_level.map(group_map)
    return panel


def save_core_feature_panels(
    prices_daily: pd.DataFrame,
    benchmarks_daily: pd.DataFrame,
    macro_fred_daily: pd.DataFrame,
    edgar_pit_events: pd.DataFrame,
    primary_tickers: list[str],
    all_71_tickers: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    FEATURES_DATA_DIR.mkdir(parents=True, exist_ok=True)
    panel_56 = build_feature_panel(
        prices_daily=prices_daily,
        benchmarks_daily=benchmarks_daily,
        macro_fred_daily=macro_fred_daily,
        edgar_pit_events=edgar_pit_events,
        tickers=primary_tickers,
        panel_start_date="2000-01-03",
        include_labels=True,
    )
    panel_56.to_parquet(FEATURES_DATA_DIR / "panel_core_features_v1.parquet")

    panel_71 = build_feature_panel(
        prices_daily=prices_daily,
        benchmarks_daily=benchmarks_daily,
        macro_fred_daily=macro_fred_daily,
        edgar_pit_events=edgar_pit_events,
        tickers=all_71_tickers,
        panel_start_date="2000-01-03",
        include_labels=True,
    )
    panel_71.to_parquet(FEATURES_DATA_DIR / "panel_core_features_71_v1.parquet")
    return panel_56, panel_71
