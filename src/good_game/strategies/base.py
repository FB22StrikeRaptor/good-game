from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numba import njit


@dataclass
class OverlayConfig:
    max_stock_weight: float = 0.08
    max_cluster_weight: float = 0.20
    max_sector_weight: float = 0.30
    drift_ceiling_stock: float = 0.095
    drift_ceiling_cluster: float = 0.23
    drift_ceiling_sector: float = 0.34
    min_active_stocks_full_invest: int = 8
    low_breadth_max_gross_equity: float = 0.50
    no_trade_band_nav: float = 0.015
    min_position_weight: float = 0.016
    min_hold_days: int = 5
    emergency_stop_eod_pct: float = -0.08
    max_portfolio_vol_ann: float = 0.15
    dd_throttle_start: float = -0.10
    dd_throttle_full: float = -0.15
    dd_throttle_min_gross_equity: float = 0.50
    dd_recovery_ema_days: int = 20


@njit(cache=True)
def project_target_caps_numba(
    raw_w: np.ndarray,
    cluster_ids: np.ndarray,
    n_clusters: int,
    sector_ids: np.ndarray,
    n_sectors: int,
    max_stock: float = 0.08,
    max_cluster: float = 0.20,
    max_sector: float = 0.30,
    min_pos_w: float = 0.016,
    min_breadth: int = 8,
    low_breadth_cap: float = 0.50,
    gross_cap: float = 1.0,
) -> np.ndarray:
    """
    Water-filling deterministic projection onto institutional concentration caps:
      1. Non-negative & drop dust < min_pos_w.
      2. Iteratively enforces single-stock <= 8%, cluster <= 20%, sector <= 30% while
         redistributing capped excess across uncapped holdings so desired gross equity
         is not stranded in dead cash when Consumer Staples hits its 30% sector cap!
      3. Final strict clamp pass guarantees exact <= 8% / <= 20% / <= 30% / <= gross_cap.
    """
    n = len(raw_w)
    w = np.zeros(n, dtype=np.float64)
    raw_desired_sum = 0.0
    active_cnt = 0
    for i in range(n):
        v = raw_w[i]
        if v >= min_pos_w:
            w[i] = v
            raw_desired_sum += v
            active_cnt += 1

    eff_gross_cap = gross_cap
    if 0 < active_cnt < min_breadth and eff_gross_cap > low_breadth_cap:
        eff_gross_cap = low_breadth_cap
    target_gross = min(eff_gross_cap, raw_desired_sum)

    c_sums = np.zeros(n_clusters, dtype=np.float64)
    s_sums = np.zeros(n_sectors, dtype=np.float64)

    for _it in range(4):
        for i in range(n):
            if w[i] > max_stock:
                w[i] = max_stock

        c_sums[:] = 0.0
        for i in range(n):
            c_sums[cluster_ids[i]] += w[i]
        for i in range(n):
            cs = c_sums[cluster_ids[i]]
            if cs > max_cluster + 1e-12:
                w[i] *= max_cluster / cs

        s_sums[:] = 0.0
        for i in range(n):
            s_sums[sector_ids[i]] += w[i]
        for i in range(n):
            ss = s_sums[sector_ids[i]]
            if ss > max_sector + 1e-12:
                w[i] *= max_sector / ss

        # Recompute sums & water-fill deficit into uncapped holdings on iterations 0..2
        if _it < 3:
            c_sums[:] = 0.0
            s_sums[:] = 0.0
            cur_tot = 0.0
            for i in range(n):
                c_sums[cluster_ids[i]] += w[i]
                s_sums[sector_ids[i]] += w[i]
                cur_tot += w[i]
            deficit = target_gross - cur_tot
            if deficit > 1e-4:
                free_sum = 0.0
                for i in range(n):
                    if (
                        w[i] > 1e-8
                        and w[i] < max_stock - 1e-4
                        and c_sums[cluster_ids[i]] < max_cluster - 1e-4
                        and s_sums[sector_ids[i]] < max_sector - 1e-4
                    ):
                        free_sum += w[i]
                if free_sum > 1e-8:
                    mult = 1.0 + (deficit / free_sum)
                    for i in range(n):
                        if (
                            w[i] > 1e-8
                            and w[i] < max_stock - 1e-4
                            and c_sums[cluster_ids[i]] < max_cluster - 1e-4
                            and s_sums[sector_ids[i]] < max_sector - 1e-4
                        ):
                            w[i] *= mult

    tot = 0.0
    for i in range(n):
        if 0.0 < w[i] < min_pos_w:
            w[i] = 0.0
        tot += w[i]
    if tot > eff_gross_cap + 1e-12:
        scale = eff_gross_cap / tot
        for i in range(n):
            w[i] *= scale

    return w


class BaseStrategy(ABC):
    """
    Unified base class for all Tier 0-5 strategies.
    Enforces strict separation between vectorized causal signal generation (`precompute_signals`)
    and single-date causal inference (`target_weights`) verified by `test_future_perturbation_invariance`.
    """

    name: str = "BaseStrategy"
    tier: str = "Tier0"
    family: str = "benchmark"
    apply_overlay: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def __init__(self, **kwargs: Any) -> None:
        self.params = dict(kwargs)

    def fit(self, train_panel: pd.DataFrame, macro_df: pd.DataFrame) -> None:
        """Fit model parameters strictly on purged training panel (no-op for rule-based Tiers 0-1)."""
        return None

    @abstractmethod
    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute causal unconstrained daily desired weights shape (T, N_t) indexed by date,
        columns = sorted/active tickers. Row t MUST depend strictly on data <= t.
        """
        raise NotImplementedError

    def target_weights(
        self,
        asof_date: pd.Timestamp,
        history_panel: pd.DataFrame,
        macro_row: pd.Series,
        current_weights: dict[str, float],
        days_held: dict[str, int],
        overlay_cfg: OverlayConfig | None = None,
    ) -> dict[str, float]:
        """
        Single-date causal inference at close of `asof_date` (used by leakage tests & Phase 3 live CLI).
        Guaranteed to receive only `history_panel` with `date <= asof_date`.
        """
        asof_ts = pd.Timestamp(asof_date)
        hist_strict = history_panel.loc[history_panel.index.get_level_values("date") <= asof_ts]
        dates_u = hist_strict.index.get_level_values("date").unique().sort_values()
        # Construct single-row or matching macro_df slice strictly <= asof_ts
        macro_df = pd.DataFrame([macro_row], index=[asof_ts]).reindex(dates_u).ffill().bfill()

        raw_df = self.precompute_signals(hist_strict, macro_df)
        tickers = raw_df.columns.tolist()
        raw_w = raw_df.loc[asof_ts].to_numpy(dtype=np.float64)

        if not self.apply_overlay:
            cur_arr = np.array([float(current_weights.get(t, 0.0)) for t in tickers], dtype=np.float64)
            raw_w = np.where(raw_w < -0.5, cur_arr, np.clip(raw_w, 0.0, 1.0))
            s = float(raw_w.sum())
            if s > 1.0 + 1e-9:
                raw_w = raw_w / s
            return {tkr: float(raw_w[i]) for i, tkr in enumerate(tickers)}

        cfg = overlay_cfg or OverlayConfig()
        last_slice = hist_strict.xs(asof_ts, level="date").reindex(tickers)
        clusters = last_slice["peer_cluster"].astype(str).tolist()
        sectors = last_slice["gics_sector"].astype(str).tolist()
        c_uniq = {c: idx for idx, c in enumerate(sorted(set(clusters)))}
        s_uniq = {s: idx for idx, s in enumerate(sorted(set(sectors)))}
        c_ids = np.array([c_uniq[c] for c in clusters], dtype=np.int64)
        s_ids = np.array([s_uniq[s] for s in sectors], dtype=np.int64)

        # Apply hold-lock before cap projection if current positions < min_hold_days
        cur_w = np.array([float(current_weights.get(t, 0.0)) for t in tickers], dtype=np.float64)
        held_d = np.array([int(days_held.get(t, 0)) for t in tickers], dtype=np.int64)

        des = raw_w.copy()
        for i in range(len(tickers)):
            if cur_w[i] > 1e-6 and 0 < held_d[i] < cfg.min_hold_days:
                des[i] = max(des[i], min(cur_w[i], cfg.max_stock_weight))

        capped = project_target_caps_numba(
            des,
            c_ids,
            len(c_uniq),
            s_ids,
            len(s_uniq),
            max_stock=cfg.max_stock_weight,
            max_cluster=cfg.max_cluster_weight,
            max_sector=cfg.max_sector_weight,
            min_pos_w=cfg.min_position_weight,
            min_breadth=cfg.min_active_stocks_full_invest,
            low_breadth_cap=cfg.low_breadth_max_gross_equity,
            gross_cap=1.0,
        )

        # Apply 1.5% NAV no-trade band
        final_w = cur_w.copy()
        for i in range(len(tickers)):
            if cur_w[i] > 1e-6 and 0 < held_d[i] < cfg.min_hold_days:
                final_w[i] = cur_w[i]
            elif abs(capped[i] - cur_w[i]) >= cfg.no_trade_band_nav:
                final_w[i] = capped[i]

        tot_f = float(final_w.sum())
        if tot_f > 1.0:
            final_w /= tot_f
        return {tkr: float(final_w[i]) for i, tkr in enumerate(tickers)}
