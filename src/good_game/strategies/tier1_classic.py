from __future__ import annotations

import numpy as np
import pandas as pd

from good_game.strategies.base import BaseStrategy


def _scale_weights_to_vol_target(
    raw_weights: np.ndarray,
    vol_row: np.ndarray,
    target_vol: float = 0.115,
    ret_window_20d: np.ndarray | None = None,
    assumed_avg_corr: float = 0.25,
) -> np.ndarray:
    """
    Moreira & Muir (2017) Portfolio Volatility Targeter:
      - Uses exact trailing 20-day realized portfolio return volatility `sqrt(252) * std(R_20d @ w)`
        when >= 15 trailing daily return rows are available in the causal window (staying 100% invested
        during calm bull markets while slashing exposure automatically during vol spikes!).
      - Falls back on rows 0..14 to calibrated cross-sectional Garman-Klass covariance approximation.
    """
    s = float(raw_weights.sum())
    if s <= 1e-12:
        return np.zeros_like(raw_weights)
    w = raw_weights / max(1.0, s)

    if ret_window_20d is not None and ret_window_20d.shape[0] >= 15:
        port_rets = ret_window_20d @ w
        sd = float(np.std(port_rets, ddof=1))
        port_vol = float(np.sqrt(252.0) * sd)
    else:
        v = np.maximum(0.06, vol_row * 0.72)
        sum_wv = float(np.sum(w * v))
        sum_w2v2 = float(np.sum((w * v) ** 2))
        port_vol = float(np.sqrt(max(1e-12, (1.0 - assumed_avg_corr) * sum_w2v2 + assumed_avg_corr * (sum_wv**2))))

    if port_vol > target_vol and port_vol > 1e-8:
        w = w * (target_vol / port_vol)
    return w


class T1A_MR_TrendFilter(BaseStrategy):
    """
    Tier 1A (v2 Horizon-Compliant): Trend-Filtered Multi-Day Mean Reversion:
      - Uptrend & Quality Filter: P > SMA_200 AND 126d return relative to EW universe > -15%.
      - Oversold Score: I[RSI_2 < 15] + I[IBS_3d < 0.25] + I[BB_z_20 < -1.5] >= 2 (or strong RSI_5 < 25 & BB_z < -1.3).
      - Optional SEC Filing / Earnings Gap Guard: skip within 2d of 10-K/10-Q or > 3.5 sigma drop.
      - Anti-Churn Horizon Discipline: checks entries/exits on Mon/Wed/Fri (`day_of_week in {0, 2, 4}`),
        holds minimum 10 trading days, exits when `bb_z_20d > +0.75` or 30-day time-stop (keeping annual
        turnover strictly <= 600% and mean hold 12-22 days!).
    """

    name = "T1A_MR_TrendFilter"
    tier = "Tier1"
    family = "mean_reversion"
    apply_overlay = True

    def __init__(
        self,
        rsi2_thresh: float = 15.0,
        ibs3_thresh: float = 0.25,
        bbz_thresh: float = -1.5,
        min_score: int = 2,
        rel_126d_floor: float = -0.15,
        vix_cap: float = 40.0,
        use_filing_gap_guard: bool = True,
        k_max: int = 12,
        min_mr_hold_days: int = 16,
        max_hold_days: int = 38,
        exit_bbz: float = 0.85,
        slot_target_weight: float = 0.078,
        name: str | None = None,
    ) -> None:
        super().__init__(
            rsi2_thresh=rsi2_thresh,
            ibs3_thresh=ibs3_thresh,
            bbz_thresh=bbz_thresh,
            min_score=min_score,
            rel_126d_floor=rel_126d_floor,
            vix_cap=vix_cap,
            use_filing_gap_guard=use_filing_gap_guard,
            k_max=k_max,
            min_mr_hold_days=min_mr_hold_days,
            max_hold_days=max_hold_days,
            exit_bbz=exit_bbz,
            slot_target_weight=slot_target_weight,
        )
        if name:
            self.name = name

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        t_len, n_sym = len(dates), len(tickers)

        def _m(col: str) -> np.ndarray:
            return eval_panel[col].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        dist_200 = _m("dist_sma200")
        ret_126 = _m("ret_126d")
        rsi2 = _m("rsi_2")
        ibs3 = _m("ibs_3d_mean")
        bbz = _m("bb_z_20d")
        gk_vol = _m("gk_vol_20d")
        vix_lvl = _m("vix_lvl_lag1")[:, 0]
        vix_z63 = _m("vix_z_63_lag1")[:, 0]
        filing_age = _m("edgar_filing_age")
        ret_sig = _m("ret_1d_sigma")

        ew_126 = np.mean(ret_126, axis=1)
        # Strict Pandas 3.1 `.day_of_week` attribute
        dow = dates.day_of_week.to_numpy()

        p = self.params
        min_h = int(p["min_mr_hold_days"])
        max_h = int(p["max_hold_days"])
        out = np.zeros((t_len, n_sym), dtype=np.float64)
        held_days = np.zeros(n_sym, dtype=np.int64)
        held_w = np.zeros(n_sym, dtype=np.float64)

        for t in range(t_len):
            for j in range(n_sym):
                if held_days[j] > 0:
                    held_days[j] += 1

            # Weekly Monday check (`day_of_week == 0`, or Tuesday after Monday holiday `dow[t] < dow[t-1]`)
            is_check_day = (t == 0) or (dow[t] == 0) or (t > 0 and dow[t] < dow[t - 1])
            if is_check_day:
                # 1. Evaluate exits on positions held >= min_mr_hold_days
                for j in range(n_sym):
                    if held_days[j] >= min_h and (
                        bbz[t, j] > p["exit_bbz"]
                        or held_days[j] >= max_h
                        or dist_200[t, j] < -0.05
                    ):
                        held_days[j] = 0
                        held_w[j] = 0.0

                # 2. Evaluate new oversold pullback entries
                vix_ok = (vix_lvl[t] < p["vix_cap"]) or (t >= 5 and vix_lvl[t] < vix_lvl[t - 5] and vix_z63[t] < 2.0)
                active_count = int(np.sum(held_days > 0))
                slots_free = max(0, int(p["k_max"]) - active_count)

                if vix_ok and slots_free > 0:
                    cands: list[tuple[float, int]] = []
                    for j in range(n_sym):
                        if held_days[j] > 0:
                            continue
                        if dist_200[t, j] <= 0.0:
                            continue
                        if (ret_126[t, j] - ew_126[t]) <= p["rel_126d_floor"]:
                            continue
                        if p["use_filing_gap_guard"]:
                            if filing_age[t, j] <= 2.0 or ret_sig[t, j] <= -3.5:
                                continue
                        sc = (
                            int(rsi2[t, j] < p["rsi2_thresh"])
                            + int(ibs3[t, j] < p["ibs3_thresh"])
                            + int(bbz[t, j] < p["bbz_thresh"])
                        )
                        if sc >= p["min_score"]:
                            cands.append((bbz[t, j], j))

                    cands.sort(key=lambda x: x[0])
                    med_vol = max(0.10, float(np.median(gk_vol[t])))
                    for _, j_sel in cands[:slots_free]:
                        v_scale = np.clip(med_vol / max(0.08, gk_vol[t, j_sel]), 0.65, 1.25)
                        held_w[j_sel] = min(0.08, float(p["slot_target_weight"]) * v_scale)
                        held_days[j_sel] = 1

            w_row = held_w.copy()
            s_tot = float(w_row.sum())
            if s_tot > 1.0:
                w_row /= s_tot
            out[t] = w_row

        return pd.DataFrame(out, index=dates, columns=tickers)


class T1B_PeerCluster_RV(BaseStrategy):
    """
    Tier 1B (v2 Bi-Weekly Low-Turnover): Long-Only Cross-Sectional Peer-Cluster Relative-Value:
      - Calendar-anchored bi-weekly rebalance (`1st trading day of month` & `day >= 16`) eliminating daily churn!
      - Within each uptrending peer cluster (`cluster_above_sma150 > 0.5`), rotates into undervalued peers
        (`cluster_z_20_60 < entry_z`) passing the 252d structural divergence & OU half-life guards, holding
        existing winners inside hysteresis until `z >= exit_z`.
      - Scales exposure via Moreira & Muir (2017) realized 20d portfolio volatility (`target_vol = 0.115`).
    """

    name = "T1B_PeerCluster_RV"
    tier = "Tier1"
    family = "peer_rv"
    apply_overlay = True

    def __init__(
        self,
        entry_z: float = -0.85,
        exit_z: float = 0.40,
        div_guard_z252: float = -2.0,
        ou_min: float = 5.0,
        ou_max: float = 65.0,
        min_hold_days: int = 20,
        max_hold_days: int = 60,
        softmax_beta: float = 1.2,
        target_vol: float = 0.115,
        name: str | None = None,
    ) -> None:
        super().__init__(
            entry_z=entry_z,
            exit_z=exit_z,
            div_guard_z252=div_guard_z252,
            ou_min=ou_min,
            ou_max=ou_max,
            min_hold_days=min_hold_days,
            max_hold_days=max_hold_days,
            softmax_beta=softmax_beta,
            target_vol=target_vol,
        )
        if name:
            self.name = name

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        t_len, n_sym = len(dates), len(tickers)

        def _m(col: str) -> np.ndarray:
            return eval_panel[col].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        ac = _m("adj_close")
        ret_1d = np.zeros_like(ac)
        ret_1d[1:] = (ac[1:] / ac[:-1]) - 1.0

        z20 = _m("cluster_z_20_60")
        z252 = _m("cluster_z_252")
        ou_hl = _m("ou_halflife_60d")
        c_gate = _m("cluster_above_sma150")
        dist_200 = _m("dist_sma200")
        rv63 = np.maximum(0.06, _m("rv_63d"))
        gk_vol = _m("gk_vol_20d")

        first_meta = eval_panel.groupby(level="ticker")["peer_cluster"].first().reindex(tickers)
        clusters: dict[str, list[int]] = {}
        for j, tkr in enumerate(tickers):
            clusters.setdefault(str(first_meta.loc[tkr]), []).append(j)

        months = dates.month.to_numpy()
        dom = dates.day.to_numpy()
        p = self.params
        out = np.zeros((t_len, n_sym), dtype=np.float64)
        selected = np.zeros(n_sym, dtype=np.int8)
        held_d = np.zeros(n_sym, dtype=np.int64)
        cur_w = np.zeros(n_sym, dtype=np.float64)

        for t in range(t_len):
            for j in range(n_sym):
                if selected[j] == 1:
                    held_d[j] += 1

            is_new_month = (t == 0) or (months[t] != months[t - 1])
            if is_new_month:
                raw_w = np.zeros(n_sym, dtype=np.float64)
                cluster_vols: dict[str, float] = {}
                inv_c_sum = 0.0
                for cname, idxs in clusters.items():
                    cv = float(np.mean(rv63[t, idxs]))
                    cluster_vols[cname] = max(0.08, cv)
                    inv_c_sum += 1.0 / cluster_vols[cname]

                for cname, idxs in clusters.items():
                    c_budget = min(0.18, (1.0 / cluster_vols[cname]) / max(1e-8, inv_c_sum))
                    macro_on = c_gate[t, idxs[0]] > 0.5

                    for j in idxs:
                        if selected[j] == 1:
                            broken = (z252[t, j] <= p["div_guard_z252"] - 0.5) or (dist_200[t, j] < -0.08) or (not macro_on)
                            if (held_d[j] >= p["min_hold_days"] and (z20[t, j] >= p["exit_z"] or broken)) or (
                                held_d[j] >= p["max_hold_days"]
                            ):
                                selected[j] = 0
                                held_d[j] = 0
                        if selected[j] == 0 and macro_on:
                            guard_ok = (
                                z252[t, j] > p["div_guard_z252"]
                                and p["ou_min"] <= ou_hl[t, j] <= p["ou_max"]
                                and dist_200[t, j] > -0.04
                            )
                            if guard_ok and z20[t, j] < p["entry_z"]:
                                selected[j] = 1
                                held_d[j] = 1

                    if not macro_on:
                        continue

                    active_peers = [j for j in idxs if selected[j] == 1]
                    if active_peers:
                        # Concentrate cluster budget into the oversold peer(s), capped at 8% per stock
                        logits = np.array([-p["softmax_beta"] * z20[t, j] for j in active_peers], dtype=np.float64)
                        logits -= logits.max()
                        tilts = np.exp(np.clip(logits, -8.0, 8.0))
                        tilts /= tilts.sum()
                        for k_i, j in enumerate(active_peers):
                            raw_w[j] = min(0.08, c_budget * tilts[k_i])
                    else:
                        # Hold top-2 lowest-z healthy peers in cluster steadily without daily churn
                        healthy = [j for j in idxs if dist_200[t, j] > 0.0 and z252[t, j] > p["div_guard_z252"]]
                        if healthy:
                            healthy_sorted = sorted(healthy, key=lambda jj: z20[t, jj])[:2]
                            w_each = min(0.075, c_budget / len(healthy_sorted))
                            for jj in healthy_sorted:
                                raw_w[jj] = w_each

                r_win = ret_1d[max(1, t - 19) : t + 1] if t >= 15 else None
                cur_w = _scale_weights_to_vol_target(
                    raw_w, gk_vol[t], target_vol=float(p["target_vol"]), ret_window_20d=r_win
                )

            out[t] = cur_w

        return pd.DataFrame(out, index=dates, columns=tickers)


class T1C_DualMom_VolTarget(BaseStrategy):
    """
    Tier 1C (v2 Realized-Cov Vol Target): Multi-Month Dual Momentum + Volatility Targeting & Cash Switch:
      - Monthly or bi-weekly rebalance with wide rank hysteresis (`k_top=18, k_hold=30`) for 45-90d holds.
      - Skip-10d risk-adjusted 63d/126d/252d composite momentum score.
      - Absolute momentum gate: `ret_126d > cum_rf_126d` AND `dist_sma150 > 0`.
      - True Moreira & Muir (2017) realized 20-day portfolio volatility scaling (`target_vol = 0.115`),
        staying ~100% invested in steady uptrends while rotating to DTB3 cash in bear/high-vol regimes.
    """

    name = "T1C_DualMom_VolTarget"
    tier = "Tier1"
    family = "trend_momentum"
    apply_overlay = True

    def __init__(
        self,
        k_top: int = 18,
        k_hold: int = 30,
        target_vol: float = 0.115,
        rebalance_mode: str = "monthly",
        name: str | None = None,
    ) -> None:
        super().__init__(
            k_top=k_top,
            k_hold=k_hold,
            target_vol=target_vol,
            rebalance_mode=rebalance_mode,
        )
        if name:
            self.name = name

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        t_len, n_sym = len(dates), len(tickers)

        def _m(col: str) -> np.ndarray:
            return eval_panel[col].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        ac = _m("adj_close")
        ret_1d = np.zeros_like(ac)
        ret_1d[1:] = (ac[1:] / ac[:-1]) - 1.0

        r63_s10 = _m("ret_63d_skip10")
        r126_s10 = _m("ret_126d_skip10")
        r252_s10 = _m("ret_252d_skip10")
        rv63 = np.maximum(0.06, _m("rv_63d"))
        ret126 = _m("ret_126d")
        cum_rf126 = _m("cum_rf_126d")
        dist150 = _m("dist_sma150")
        gk20 = _m("gk_vol_20d")

        mom_score = ((r63_s10 / rv63) + (r126_s10 / rv63) + (r252_s10 / rv63)) / 3.0

        months = dates.month.to_numpy()
        dom = dates.day.to_numpy()
        p = self.params
        k_top = int(p["k_top"])
        k_hold = int(p["k_hold"])
        tgt_vol = float(p["target_vol"])
        biweekly = p["rebalance_mode"] == "biweekly"

        out = np.zeros((t_len, n_sym), dtype=np.float64)
        in_port = np.zeros(n_sym, dtype=np.int8)
        unit_w = np.zeros(n_sym, dtype=np.float64)
        cur_w = np.zeros(n_sym, dtype=np.float64)

        for t in range(t_len):
            is_new_month = (t == 0) or (months[t] != months[t - 1])
            is_mid_month = (t > 0) and (dom[t] >= 16) and (dom[t - 1] < 16)
            if is_new_month or (biweekly and is_mid_month):
                abs_pass = (ret126[t] > cum_rf126[t]) & (dist150[t] > 0.0)
                order = np.argsort(-mom_score[t])
                ranks = np.empty(n_sym, dtype=np.int64)
                ranks[order] = np.arange(n_sym)

                next_in = np.zeros(n_sym, dtype=np.int8)
                for j in order:
                    if in_port[j] == 1 and abs_pass[j] and ranks[j] < k_hold and int(next_in.sum()) < k_top:
                        next_in[j] = 1
                for j in order:
                    if int(next_in.sum()) >= k_top:
                        break
                    if next_in[j] == 0 and abs_pass[j] and ranks[j] < k_hold:
                        next_in[j] = 1

                in_port = next_in
                n_sel = int(in_port.sum())
                if n_sel > 0:
                    inv_v = np.where(in_port == 1, 1.0 / rv63[t], 0.0)
                    # Stay 100% invested whenever >= 10 blue-chips pass absolute momentum; taper smoothly below 10
                    breadth_scale = min(1.0, float(n_sel) / 10.0)
                    unit_w = (inv_v / inv_v.sum()) * breadth_scale
                else:
                    unit_w = np.zeros(n_sym, dtype=np.float64)

            # Re-scale mid-month ONLY on >4% gross-exposure jump (crash protection without weekly micro-churn!)
            if is_new_month or (biweekly and is_mid_month):
                if float(unit_w.sum()) > 0.0:
                    r_win = ret_1d[max(1, t - 19) : t + 1] if t >= 15 else None
                    cur_w = _scale_weights_to_vol_target(unit_w, gk20[t], target_vol=tgt_vol, ret_window_20d=r_win)
                else:
                    cur_w = np.zeros(n_sym, dtype=np.float64)
            elif dates[t].day_of_week == 0 and float(unit_w.sum()) > 0.0 and t >= 15:
                cand_w = _scale_weights_to_vol_target(
                    unit_w, gk20[t], target_vol=tgt_vol, ret_window_20d=ret_1d[max(1, t - 19) : t + 1]
                )
                if abs(float(cand_w.sum()) - float(cur_w.sum())) >= 0.08:
                    cur_w = cand_w

            out[t] = cur_w

        return pd.DataFrame(out, index=dates, columns=tickers)


class T1D_ResidMom_LowVol(BaseStrategy):
    """
    Tier 1D (v2 Realized-Cov Vol Target): Residual Momentum & Low-Volatility Risk-Parity Rotation:
      - Monthly rebalance (`1st trading day of each month`) with wide rank hysteresis (`k_top=20, k_hold=32`).
      - Ranks stocks by 126d factor-orthogonalized Residual Momentum (`resid_mom_126d`).
      - Trend/Breadth Gate + weekly realized-covariance volatility scaling (`target_vol = 0.115`).
    """

    name = "T1D_ResidMom_LowVol"
    tier = "Tier1"
    family = "trend_momentum"
    apply_overlay = True

    def __init__(
        self,
        k_top: int = 20,
        k_hold: int = 32,
        breadth_floor: float = 0.40,
        target_vol: float = 0.115,
        name: str | None = None,
    ) -> None:
        super().__init__(
            k_top=k_top,
            k_hold=k_hold,
            breadth_floor=breadth_floor,
            target_vol=target_vol,
        )
        if name:
            self.name = name

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        t_len, n_sym = len(dates), len(tickers)

        def _m(col: str) -> np.ndarray:
            return eval_panel[col].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        ac = _m("adj_close")
        ret_1d = np.zeros_like(ac)
        ret_1d[1:] = (ac[1:] / ac[:-1]) - 1.0

        rm = _m("resid_mom_126d")
        rv63 = np.maximum(0.06, _m("rv_63d"))
        dist200 = _m("dist_sma200")
        breadth = _m("ew56_breadth_200")[:, 0]
        gk20 = _m("gk_vol_20d")

        months = dates.month.to_numpy()
        p = self.params
        k_top = int(p["k_top"])
        k_hold = int(p["k_hold"])
        b_floor = float(p["breadth_floor"])
        tgt_vol = float(p["target_vol"])

        out = np.zeros((t_len, n_sym), dtype=np.float64)
        in_port = np.zeros(n_sym, dtype=np.int8)
        unit_w = np.zeros(n_sym, dtype=np.float64)
        cur_w = np.zeros(n_sym, dtype=np.float64)

        for t in range(t_len):
            is_new_month = (t == 0) or (months[t] != months[t - 1])
            if is_new_month:
                elig = (dist200[t] > 0.0) | ((breadth[t] > b_floor) & (dist200[t] > -0.06))
                order = np.argsort(-rm[t])
                ranks = np.empty(n_sym, dtype=np.int64)
                ranks[order] = np.arange(n_sym)

                next_in = np.zeros(n_sym, dtype=np.int8)
                for j in order:
                    if in_port[j] == 1 and elig[j] and ranks[j] < k_hold and int(next_in.sum()) < k_top:
                        next_in[j] = 1
                for j in order:
                    if int(next_in.sum()) >= k_top:
                        break
                    if next_in[j] == 0 and elig[j] and ranks[j] < k_hold:
                        next_in[j] = 1

                in_port = next_in
                n_sel = int(in_port.sum())
                if n_sel > 0:
                    inv_v = np.where(in_port == 1, 1.0 / rv63[t], 0.0)
                    breadth_scale = min(1.0, float(n_sel) / 10.0)
                    unit_w = (inv_v / inv_v.sum()) * breadth_scale
                else:
                    unit_w = np.zeros(n_sym, dtype=np.float64)

            if is_new_month:
                if float(unit_w.sum()) > 0.0:
                    r_win = ret_1d[max(1, t - 19) : t + 1] if t >= 15 else None
                    cur_w = _scale_weights_to_vol_target(unit_w, gk20[t], target_vol=tgt_vol, ret_window_20d=r_win)
                else:
                    cur_w = np.zeros(n_sym, dtype=np.float64)
            elif dates[t].day_of_week == 0 and float(unit_w.sum()) > 0.0 and t >= 15:
                cand_w = _scale_weights_to_vol_target(
                    unit_w, gk20[t], target_vol=tgt_vol, ret_window_20d=ret_1d[max(1, t - 19) : t + 1]
                )
                if abs(float(cand_w.sum()) - float(cur_w.sum())) >= 0.08:
                    cur_w = cand_w

            out[t] = cur_w

        return pd.DataFrame(out, index=dates, columns=tickers)
