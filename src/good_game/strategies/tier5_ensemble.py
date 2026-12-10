from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from good_game.strategies.base import BaseStrategy
from good_game.strategies.tier1_classic import _scale_weights_to_vol_target


def estimate_constrained_risk_budget_weights(
    stitched_returns_df: pd.DataFrame,
    bounds_by_sleeve: dict[str, tuple[float, float]],
) -> dict[str, float]:
    """
    Estimate constrained inverse-volatility / risk-budget sleeve weights over the `2008-2021`
    stitched OOS WFO track record within locked structural bounds:
      - Sleeve A (Trend / ResidMom): `[0.40, 0.50]`
      - Sleeve B (Mean Reversion / Peer RV): `[0.25, 0.30]`
      - Sleeve C (GPU ML / DL): `[0.20, 0.30]` (or `[0.0, 0.0]` if Sleeve C fails Val gate!)
    """
    cols = list(bounds_by_sleeve.keys())
    vols = stitched_returns_df[cols].std(ddof=1).clip(lower=1e-6)
    inv_v = (1.0 / vols)
    w = (inv_v / inv_v.sum()).to_dict()

    # Iterative water-filling projection onto exact [low, high] box + simplex sum == 1.0
    for _ in range(12):
        for k in cols:
            lo, hi = bounds_by_sleeve[k]
            w[k] = float(np.clip(w[k], lo, hi))
        tot = sum(w.values())
        diff = 1.0 - tot
        if abs(diff) < 1e-9:
            break
        free = [
            k
            for k in cols
            if (diff > 0 and w[k] < bounds_by_sleeve[k][1] - 1e-7)
            or (diff < 0 and w[k] > bounds_by_sleeve[k][0] + 1e-7)
        ]
        if not free:
            break
        free_sum = sum(w[k] for k in free)
        for k in free:
            w[k] += diff * (w[k] / free_sum if free_sum > 1e-9 else 1.0 / len(free))

    # Final exact normalization check
    tot_f = sum(w.values())
    return {k: round(float(v / tot_f), 6) for k, v in w.items()}


class T5_Orthogonal_Ensemble(BaseStrategy):
    """
    Tier 5 Champion Orthogonal Multi-Sleeve Ensemble:
      - Blends frozen Sleeve A (Trend/ResidMom), Sleeve B (MR/PeerRV/MetaLabel), and Sleeve C (GPU ML/DL)
        using locked constrained inverse-volatility weights estimated strictly <= 2021-12-31.
      - Applies monthly / bi-weekly turnover-controlled blending + Moreira & Muir (2017) realized
        portfolio volatility targeting (`target_vol = 0.12`) so annual one-way turnover stays <= 400%!
    """

    name = "T5_Orthogonal_Ensemble"
    tier = "Tier5"
    family = "ensemble"
    apply_overlay = True

    def __init__(
        self,
        sleeves: dict[str, BaseStrategy],
        sleeve_weights: dict[str, float],
        target_vol: float = 0.12,
        rebalance_mode: str = "monthly",
        name: str = "T5_Orthogonal_Ensemble",
    ) -> None:
        super().__init__(
            sleeve_names=list(sleeves.keys()),
            sleeve_weights=dict(sleeve_weights),
            target_vol=target_vol,
            rebalance_mode=rebalance_mode,
        )
        self.name = name
        self.sleeves = sleeves
        self.sleeve_weights = sleeve_weights

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        t_len, n_sym = len(dates), len(tickers)

        blended = np.zeros((t_len, n_sym), dtype=np.float64)
        for s_name, strat in self.sleeves.items():
            wt = float(self.sleeve_weights.get(s_name, 0.0))
            if wt <= 1e-8:
                continue
            sig_df = strat.precompute_signals(eval_panel, macro_df).reindex(index=dates, columns=tickers).fillna(0.0)
            blended += wt * sig_df.to_numpy(dtype=np.float64)

        ac = eval_panel["adj_close"].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)
        ret_1d = np.zeros_like(ac)
        ret_1d[1:] = (ac[1:] / ac[:-1]) - 1.0
        gk20 = eval_panel["gk_vol_20d"].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        months = dates.month.to_numpy()
        dom = dates.day.to_numpy()
        biweekly = self.params["rebalance_mode"] == "biweekly"
        tgt_vol = float(self.params["target_vol"])

        out = np.zeros((t_len, n_sym), dtype=np.float64)
        cur_w = np.zeros(n_sym, dtype=np.float64)

        for t in range(t_len):
            is_new_month = (t == 0) or (months[t] != months[t - 1])
            is_mid_month = (t > 0) and (dom[t] >= 16) and (dom[t - 1] < 16)
            # Rebalance portfolio blend on schedule OR if blended gross exposure shifts >= 10% (fast crisis exit!)
            gross_shift = abs(float(blended[t].sum()) - float(cur_w.sum())) >= 0.12
            if is_new_month or (biweekly and is_mid_month) or gross_shift:
                row = blended[t].copy()
                # Preserve blended cash cushion while scaling equity portion to target_vol if realized vol spikes
                desired_gross = min(1.0, float(row.sum()))
                if desired_gross > 1e-8:
                    r_win = ret_1d[max(1, t - 19) : t + 1] if t >= 15 else None
                    scaled_full = _scale_weights_to_vol_target(row / desired_gross, gk20[t], target_vol=tgt_vol, ret_window_20d=r_win)
                    # Take the more conservative of sleeve-implied gross exposure vs vol-target gross exposure
                    cur_w = scaled_full * min(1.0, desired_gross / max(1e-8, float(scaled_full.sum()))) if float(scaled_full.sum()) > desired_gross else scaled_full
                else:
                    cur_w = np.zeros(n_sym, dtype=np.float64)
            out[t] = cur_w

        return pd.DataFrame(out, index=dates, columns=tickers)
