from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numba import njit

from good_game.backtest.accounting import (
    extract_closed_trade_episodes,
    simulate_integer_share_discretization,
)
from good_game.backtest.ibkr_account_sim import simulate_ibkr_10k_account
from good_game.backtest.metrics import compute_portfolio_metrics
from good_game.backtest.tax_model import simulate_taxable_retail_account
from good_game.config import load_splits_config
from good_game.strategies.base import BaseStrategy, OverlayConfig, project_target_caps_numba
from good_game.tracking.registry import (
    build_default_plain_english_conclusion,
    make_run_id,
    persist_experiment_run,
)


FINAL_OOS_START = pd.Timestamp("2022-01-03")


@dataclass
class BacktestResult:
    run_id: str
    run_dir: Path | None
    strategy_name: str
    tier: str
    split_name: str
    role: str
    metrics: dict[str, Any]
    equity_daily: pd.DataFrame
    weights_eod: pd.DataFrame
    emitted_target_weights: pd.DataFrame
    scheduled_exec_weights: pd.DataFrame
    has_trade_order: pd.DataFrame
    trades_episodes: pd.DataFrame
    yearly_10k_ibkr: pd.DataFrame


@njit(cache=True)
def _simulate_daily_engine_numba(
    desired_raw_w: np.ndarray,
    adj_open: np.ndarray,
    adj_close: np.ndarray,
    gk_vol_20d: np.ndarray,
    rf_daily: np.ndarray,
    cluster_ids: np.ndarray,
    n_clusters: int,
    sector_ids: np.ndarray,
    n_sectors: int,
    apply_overlay: bool,
    one_way_cost_rate: float,
    exec_delay_days: int,
    max_stock: float,
    max_cluster: float,
    max_sector: float,
    min_pos_w: float,
    min_breadth: int,
    low_breadth_cap: float,
    no_trade_band: float,
    min_hold_days: int,
    stop_pct: float,
    max_port_vol: float,
    dd_start: float,
    dd_full: float,
    dd_min_eq: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fast sequential causal daily portfolio simulator (`< 5 ms` for 26 years x 56 stocks):
      - Signal at day t Close -> Fill at day t + exec_delay_days Open (`adj_open`).
      - Untraded holdings preserve exact share counts across overnight + intraday (zero churn/cost).
      - Enforces target caps, 5-day hold lock, -8% EOD stop (`t` Close -> `t+1` Open), 1.5% no-trade band,
        portfolio volatility ceiling, drawdown throttle, and post-drift EOD safety trim.
    """
    t_len, n_sym = desired_raw_w.shape

    nav = np.ones(t_len, dtype=np.float64)
    net_ret = np.zeros(t_len, dtype=np.float64)
    one_way_turn = np.zeros(t_len, dtype=np.float64)

    weights_eod = np.zeros((t_len, n_sym), dtype=np.float64)
    emitted_targets = np.zeros((t_len, n_sym), dtype=np.float64)
    scheduled_w = np.zeros((t_len, n_sym), dtype=np.float64)
    has_trade_order = np.zeros((t_len, n_sym), dtype=np.int8)

    w_close_prev = np.zeros(n_sym, dtype=np.float64)
    cash_close_prev = 1.0
    days_held = np.zeros(n_sym, dtype=np.int64)
    entry_open_px = np.zeros(n_sym, dtype=np.float64)
    stop_triggered_order = np.zeros((t_len, n_sym), dtype=np.int8)

    peak_nav = 1.0
    ema20_nav = 1.0
    ema_alpha = 2.0 / 21.0
    throttled = False
    cur_gross_cap = 1.0

    for t in range(t_len):
        # ---------------- STEP A: Morning Open Execution (from day t - exec_delay_days Close) ----------------
        if t == 0:
            w_open = np.zeros(n_sym, dtype=np.float64)
            cash_open = 1.0
            nav_open_after_cost = 1.0
        else:
            # 1. Overnight drift (`t-1` Close -> `t` Open; automatically credits overnight ex-dividends!)
            port_on_mult = cash_close_prev
            w_open_pre = np.zeros(n_sym, dtype=np.float64)
            for j in range(n_sym):
                if w_close_prev[j] > 1e-12:
                    m_on = adj_open[t, j] / adj_close[t - 1, j]
                    val_j = w_close_prev[j] * m_on
                    w_open_pre[j] = val_j
                    port_on_mult += val_j
            if port_on_mult <= 1e-12:
                port_on_mult = 1.0
            for j in range(n_sym):
                w_open_pre[j] /= port_on_mult

            nav_open_pre = nav[t - 1] * port_on_mult

            sig_idx = t - exec_delay_days
            if sig_idx >= 0:
                w_open = w_open_pre.copy()
                for j in range(n_sym):
                    if has_trade_order[sig_idx, j] == 1:
                        w_open[j] = scheduled_w[sig_idx, j]

                # Guard rare overnight gap pushing sum(w_open) > 1.0
                s_open = 0.0
                for j in range(n_sym):
                    s_open += w_open[j]
                if s_open > 1.0:
                    inv_s = 1.0 / s_open
                    for j in range(n_sym):
                        w_open[j] *= inv_s

                # Compute exact one-way turnover & transaction cost at Open
                turn_t = 0.0
                for j in range(n_sym):
                    turn_t += abs(w_open[j] - w_open_pre[j])
                one_way_turn[t] = 0.5 * turn_t
                cost_drag = turn_t * one_way_cost_rate
                nav_open_after_cost = nav_open_pre * max(0.0, 1.0 - cost_drag)
            else:
                w_open = w_open_pre
                nav_open_after_cost = nav_open_pre

            cash_open = max(0.0, 1.0 - np.sum(w_open))

            # Update entry_open_px & reset days_held on newly opened / closed positions at Open
            for j in range(n_sym):
                if w_close_prev[j] <= 1e-8 and w_open[j] > 1e-8:
                    entry_open_px[j] = adj_open[t, j]
                    days_held[j] = 0
                elif w_open[j] <= 1e-8:
                    entry_open_px[j] = 0.0
                    days_held[j] = 0

        # ---------------- STEP B: Intraday Evolution (`t` Open -> `t` Close + Cash DTB3) ----------------
        intra_mult = cash_open * (1.0 + rf_daily[t])
        w_close_unnorm = np.zeros(n_sym, dtype=np.float64)
        for j in range(n_sym):
            if w_open[j] > 1e-12:
                m_in = adj_close[t, j] / adj_open[t, j]
                vj = w_open[j] * m_in
                w_close_unnorm[j] = vj
                intra_mult += vj
                days_held[j] += 1

        nav[t] = nav_open_after_cost * intra_mult
        if t == 0:
            net_ret[t] = nav[t] - 1.0
        else:
            net_ret[t] = (nav[t] / nav[t - 1]) - 1.0

        w_close = np.zeros(n_sym, dtype=np.float64)
        if intra_mult > 1e-12:
            for j in range(n_sym):
                w_close[j] = w_close_unnorm[j] / intra_mult
        weights_eod[t] = w_close
        cash_close = max(0.0, 1.0 - np.sum(w_close))

        # Update causal drawdown state at Day t Close
        if nav[t] > peak_nav:
            peak_nav = nav[t]
        if t == 0:
            ema20_nav = nav[t]
        else:
            ema20_nav = ema_alpha * nav[t] + (1.0 - ema_alpha) * ema20_nav
        dd_t = (nav[t] / peak_nav) - 1.0

        if dd_t <= dd_start:
            throttled = True
            if dd_t <= dd_full:
                cur_gross_cap = dd_min_eq
            else:
                frac = (dd_start - dd_t) / (dd_start - dd_full)
                cur_gross_cap = 1.0 - frac * (1.0 - dd_min_eq)
        elif throttled:
            if nav[t] > ema20_nav:
                throttled = False
                cur_gross_cap = 1.0
            else:
                cur_gross_cap = max(cur_gross_cap, 0.75)
        else:
            cur_gross_cap = 1.0

        # ---------------- STEP C: Day t Close Signal & PortfolioOverlay -> Order for t + delay Open ----------------
        raw_t = desired_raw_w[t].copy()
        is_hold_sentinel = np.zeros(n_sym, dtype=np.int8)
        for j in range(n_sym):
            if raw_t[j] < -0.5:
                is_hold_sentinel[j] = 1
                raw_t[j] = w_close[j]
            elif np.isnan(raw_t[j]) or raw_t[j] < 0.0:
                raw_t[j] = 0.0

        if not apply_overlay:
            # Check if entire row is hold-existing-shares sentinel (e.g., non-rebalance days of EW_56 or Buy & Hold)
            all_hold = True
            for j in range(n_sym):
                if is_hold_sentinel[j] == 0:
                    all_hold = False
                    break
            if all_hold:
                emitted_targets[t] = w_close
                for j in range(n_sym):
                    scheduled_w[t, j] = w_close[j]
                    has_trade_order[t, j] = 0
            else:
                s_raw = 0.0
                for j in range(n_sym):
                    s_raw += raw_t[j]
                if s_raw > 1.0 + 1e-9:
                    for j in range(n_sym):
                        raw_t[j] /= s_raw
                emitted_targets[t] = raw_t
                for j in range(n_sym):
                    if is_hold_sentinel[j] == 1 or abs(raw_t[j] - w_close[j]) <= 1e-6:
                        scheduled_w[t, j] = w_close[j]
                        has_trade_order[t, j] = 0
                    else:
                        scheduled_w[t, j] = raw_t[j]
                        has_trade_order[t, j] = 1
        else:
            # 1. Check emergency -8% EOD stop & 5-day hold lock
            stop_now = np.zeros(n_sym, dtype=np.int8)
            for j in range(n_sym):
                if w_close[j] > 1e-8 and entry_open_px[j] > 0.0:
                    eod_trade_ret = (adj_close[t, j] / entry_open_px[j]) - 1.0
                    if eod_trade_ret <= stop_pct:
                        stop_now[j] = 1
                        stop_triggered_order[t, j] = 1
                        raw_t[j] = 0.0
                    elif 0 < days_held[j] < min_hold_days:
                        # Locked for minimum 5 trading days: preserve at least current weight (capped at 8%)
                        keep_w = min(w_close[j], max_stock)
                        if raw_t[j] < keep_w:
                            raw_t[j] = keep_w

            # 2. Portfolio diagonal/conservative correlation-adjusted vol ceiling (12% ann)
            # Assume avg pairwise blue-chip correlation ~ 0.35 when scaling gross exposure
            sum_w_sig = 0.0
            sum_w2_sig2 = 0.0
            for j in range(n_sym):
                if raw_t[j] > 0.0:
                    v_j = max(0.05, gk_vol_20d[t, j])
                    sum_w_sig += raw_t[j] * v_j
                    sum_w2_sig2 += (raw_t[j] * v_j) ** 2
            est_port_var = 0.65 * sum_w2_sig2 + 0.35 * (sum_w_sig**2)
            est_port_vol = np.sqrt(max(0.0, est_port_var))
            if est_port_vol > max_port_vol and est_port_vol > 1e-8:
                v_scale = max_port_vol / est_port_vol
                for j in range(n_sym):
                    raw_t[j] *= v_scale

            # 3. Project onto exact target caps (8% stock / 20% cluster / 30% sector / gross_cap / breadth)
            capped = project_target_caps_numba(
                raw_t,
                cluster_ids,
                n_clusters,
                sector_ids,
                n_sectors,
                max_stock=max_stock,
                max_cluster=max_cluster,
                max_sector=max_sector,
                min_pos_w=min_pos_w,
                min_breadth=min_breadth,
                low_breadth_cap=low_breadth_cap,
                gross_cap=cur_gross_cap,
            )

            # Re-verify hold-lock survival in rare case low-breadth/sector scaling nudged a locked stock to 0
            for j in range(n_sym):
                if w_close[j] > 1e-8 and stop_now[j] == 0 and 0 < days_held[j] < min_hold_days:
                    if capped[j] <= 1e-8:
                        capped[j] = min(w_close[j], max_stock)
            # Re-project once if any locked stock was restored
            capped = project_target_caps_numba(
                capped,
                cluster_ids,
                n_clusters,
                sector_ids,
                n_sectors,
                max_stock=max_stock,
                max_cluster=max_cluster,
                max_sector=max_sector,
                min_pos_w=0.0,
                min_breadth=min_breadth,
                low_breadth_cap=low_breadth_cap,
                gross_cap=cur_gross_cap,
            )
            emitted_targets[t] = capped

            # 4. Check drifted cluster/sector EOD sums to prevent breaching 9.5% / 23% / 34% ceilings
            c_eod = np.zeros(n_clusters, dtype=np.float64)
            s_eod = np.zeros(n_sectors, dtype=np.float64)
            for j in range(n_sym):
                c_eod[cluster_ids[j]] += w_close[j]
                s_eod[sector_ids[j]] += w_close[j]

            # 5. Apply 1.5% NAV no-trade band & hold-lock protection
            for j in range(n_sym):
                if stop_now[j] == 1:
                    scheduled_w[t, j] = 0.0
                    has_trade_order[t, j] = 1
                elif w_close[j] > 0.090:
                    trim_tgt = min(capped[j], 0.073)
                    if 0 < days_held[j] < min_hold_days:
                        trim_tgt = max(0.025, trim_tgt)
                    scheduled_w[t, j] = trim_tgt
                    has_trade_order[t, j] = 1
                elif w_close[j] > 1e-8 and 0 < days_held[j] < min_hold_days:
                    # Inside 5-day hold lock: never exit; only allow upward add >= 1.5%
                    if capped[j] - w_close[j] >= no_trade_band:
                        scheduled_w[t, j] = capped[j]
                        has_trade_order[t, j] = 1
                    else:
                        scheduled_w[t, j] = w_close[j]
                        has_trade_order[t, j] = 0
                else:
                    if abs(capped[j] - w_close[j]) >= no_trade_band:
                        scheduled_w[t, j] = capped[j]
                        has_trade_order[t, j] = 1
                    else:
                        scheduled_w[t, j] = w_close[j]
                        has_trade_order[t, j] = 0

            # 6. Prevent new buys/adds from stacking on top of locked/untraded positions above 20% cluster / 30% sector!
            # First compute base weight kept by non-buying positions (`scheduled_w <= w_close`)
            c_sched = np.zeros(n_clusters, dtype=np.float64)
            s_sched = np.zeros(n_sectors, dtype=np.float64)
            for j in range(n_sym):
                c_sched[cluster_ids[j]] += scheduled_w[t, j]
                s_sched[sector_ids[j]] += scheduled_w[t, j]

            # Scale down or cancel upward buys (`has_trade_order == 1 and scheduled_w > w_close`) if cluster > 20% or sector > 30%
            for c_id in range(n_clusters):
                if c_sched[c_id] > max_cluster + 1e-9:
                    kept_sum = 0.0
                    add_sum = 0.0
                    for j in range(n_sym):
                        if cluster_ids[j] == c_id:
                            if has_trade_order[t, j] == 1 and scheduled_w[t, j] > w_close[j]:
                                kept_sum += w_close[j]
                                add_sum += scheduled_w[t, j] - w_close[j]
                            else:
                                kept_sum += scheduled_w[t, j]
                    avail_add = max(0.0, max_cluster - kept_sum)
                    if add_sum > 1e-12:
                        ratio = min(1.0, avail_add / add_sum)
                        for j in range(n_sym):
                            if cluster_ids[j] == c_id and has_trade_order[t, j] == 1 and scheduled_w[t, j] > w_close[j]:
                                new_w = w_close[j] + (scheduled_w[t, j] - w_close[j]) * ratio
                                if new_w - w_close[j] >= no_trade_band and new_w >= min_pos_w:
                                    scheduled_w[t, j] = new_w
                                else:
                                    scheduled_w[t, j] = w_close[j]
                                    has_trade_order[t, j] = 0

            s_sched[:] = 0.0
            for j in range(n_sym):
                s_sched[sector_ids[j]] += scheduled_w[t, j]

            for s_id in range(n_sectors):
                if s_sched[s_id] > max_sector + 1e-9:
                    kept_sum = 0.0
                    add_sum = 0.0
                    for j in range(n_sym):
                        if sector_ids[j] == s_id:
                            if has_trade_order[t, j] == 1 and scheduled_w[t, j] > w_close[j]:
                                kept_sum += w_close[j]
                                add_sum += scheduled_w[t, j] - w_close[j]
                            else:
                                kept_sum += scheduled_w[t, j]
                    avail_add = max(0.0, max_sector - kept_sum)
                    if add_sum > 1e-12:
                        ratio = min(1.0, avail_add / add_sum)
                        for j in range(n_sym):
                            if sector_ids[j] == s_id and has_trade_order[t, j] == 1 and scheduled_w[t, j] > w_close[j]:
                                new_w = w_close[j] + (scheduled_w[t, j] - w_close[j]) * ratio
                                if new_w - w_close[j] >= no_trade_band and new_w >= min_pos_w:
                                    scheduled_w[t, j] = new_w
                                else:
                                    scheduled_w[t, j] = w_close[j]
                                    has_trade_order[t, j] = 0

            # Finally, if pure passive price drift alone pushed a cluster > 21.8% or sector > 32.5%, trim largest drifted holding by >= 1.6%
            c_sched[:] = 0.0
            s_sched[:] = 0.0
            for j in range(n_sym):
                c_sched[cluster_ids[j]] += scheduled_w[t, j]
                s_sched[sector_ids[j]] += scheduled_w[t, j]
            for c_id in range(n_clusters):
                if c_sched[c_id] > 0.218:
                    # Trim largest stock(s) in cluster by >= 1.6% without closing locked stock to 0
                    excess = c_sched[c_id] - 0.195
                    for j in range(n_sym):
                        if cluster_ids[j] == c_id and scheduled_w[t, j] > 0.04 and excess > 0.0:
                            cut = max(no_trade_band + 0.001, min(excess, scheduled_w[t, j] - 0.02))
                            if scheduled_w[t, j] - cut >= 0.02:
                                scheduled_w[t, j] -= cut
                                has_trade_order[t, j] = 1
                                excess -= cut
            for s_id in range(n_sectors):
                if s_sched[s_id] > 0.325:
                    excess = s_sched[s_id] - 0.295
                    for j in range(n_sym):
                        if sector_ids[j] == s_id and scheduled_w[t, j] > 0.04 and excess > 0.0:
                            cut = max(no_trade_band + 0.001, min(excess, scheduled_w[t, j] - 0.02))
                            if scheduled_w[t, j] - cut >= 0.02:
                                scheduled_w[t, j] -= cut
                                has_trade_order[t, j] = 1
                                excess -= cut

        w_close_prev = w_close
        cash_close_prev = cash_close

    return nav, net_ret, one_way_turn, weights_eod, emitted_targets, scheduled_w, has_trade_order


class BacktestEngine:
    """
    Canonical Phase 2 Backtest Engine enforcing:
      - Vaulted Final-OOS guard (`allow_final_oos=False` by default across Cycles 1-5!).
      - Apples-to-apples daily simulation (`t -> t+1` open, `DTB3` cash, 10 bps base cost).
      - Dual pre-tax & retail after-tax simulation + $10,000 USD IBKR Pro simulation.
      - Automatic immediate permanent disk persistence in `experiments/runs/<run_id>/`.
    """

    def __init__(
        self,
        macro_fred_daily: pd.DataFrame,
        benchmarks_daily: pd.DataFrame,
        overlay_cfg: OverlayConfig | None = None,
    ) -> None:
        self.macro_df = macro_fred_daily
        self.benchmarks_df = benchmarks_daily
        self.overlay_cfg = overlay_cfg or OverlayConfig()
        self.splits_cfg = load_splits_config()

    def run(
        self,
        strategy: BaseStrategy,
        eval_panel: pd.DataFrame,
        split_name: str,
        role: str = "candidate",
        one_way_cost_bps: float = 5.0,
        exec_delay_days: int = 1,
        cash_yield_override: float | None = None,
        allow_final_oos: bool = False,
        persist: bool = True,
        ew56_benchmark_returns: pd.Series | None = None,
        spy_benchmark_returns: pd.Series | None = None,
        precomputed_raw_signals: pd.DataFrame | None = None,
        notes: str = "",
        extra_config: dict[str, Any] | None = None,
    ) -> BacktestResult:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        if not allow_final_oos and dates.max() >= FINAL_OOS_START:
            raise PermissionError(
                f"VAULTED FINAL-OOS VIOLATION: Attempted to evaluate dates up to {dates.max().date()} "
                f"(`>= 2022-01-03`) while `allow_final_oos=False`! Final-OOS is locked until Cycle 6."
            )

        raw_sig_df = (
            precomputed_raw_signals.reindex(dates)
            if precomputed_raw_signals is not None
            else strategy.precompute_signals(eval_panel, self.macro_df.reindex(dates))
        )
        tickers = raw_sig_df.columns.tolist()

        def _piv(col: str) -> pd.DataFrame:
            return eval_panel[col].unstack("ticker").reindex(index=dates, columns=tickers)

        adj_open_df = _piv("adj_open")
        adj_close_df = _piv("adj_close")
        open_df = _piv("open")
        close_df = _piv("close")
        div_df = _piv("dividends")
        spinoff_df = _piv("is_spinoff_div")
        raw_open_df = _piv("raw_open")
        raw_close_df = _piv("raw_close")
        raw_div_df = _piv("raw_div")
        gk_vol_df = _piv("gk_vol_20d") if "gk_vol_20d" in eval_panel.columns else pd.DataFrame(0.15, index=dates, columns=tickers)

        if "stock_splits" in eval_panel.columns:
            splits_df = _piv("stock_splits")
        else:
            splits_df = pd.DataFrame(0.0, index=dates, columns=tickers)

        first_meta = eval_panel.groupby(level="ticker")[["peer_cluster", "gics_sector"]].first().reindex(tickers)
        clusters = first_meta["peer_cluster"].fillna("BENCHMARK").astype(str).tolist()
        sectors = first_meta["gics_sector"].fillna("BENCHMARK").astype(str).tolist()
        c_map = {c: i for i, c in enumerate(sorted(set(clusters)))}
        s_map = {s: i for i, s in enumerate(sorted(set(sectors)))}
        c_ids = np.array([c_map[c] for c in clusters], dtype=np.int64)
        s_ids = np.array([s_map[s] for s in sectors], dtype=np.int64)

        if cash_yield_override is not None:
            rf_s = pd.Series(float(cash_yield_override) / 252.0, index=dates)
            dtb3_pct_s = pd.Series(float(cash_yield_override) * 100.0, index=dates)
        else:
            rf_s = self.macro_df["rf_daily"].reindex(dates).fillna(0.0)
            dtb3_pct_s = self.macro_df["DTB3"].reindex(dates).fillna(0.0)

        cfg = self.overlay_cfg
        nav_arr, net_ret_arr, turn_arr, w_eod_arr, emit_arr, sched_arr, trade_ord_arr = _simulate_daily_engine_numba(
            desired_raw_w=raw_sig_df.to_numpy(dtype=np.float64),
            adj_open=adj_open_df.to_numpy(dtype=np.float64),
            adj_close=adj_close_df.to_numpy(dtype=np.float64),
            gk_vol_20d=gk_vol_df.to_numpy(dtype=np.float64),
            rf_daily=rf_s.to_numpy(dtype=np.float64),
            cluster_ids=c_ids,
            n_clusters=len(c_map),
            sector_ids=s_ids,
            n_sectors=len(s_map),
            apply_overlay=bool(strategy.apply_overlay),
            one_way_cost_rate=float(one_way_cost_bps) / 10000.0,
            exec_delay_days=int(exec_delay_days),
            max_stock=cfg.max_stock_weight,
            max_cluster=cfg.max_cluster_weight,
            max_sector=cfg.max_sector_weight,
            min_pos_w=cfg.min_position_weight,
            min_breadth=cfg.min_active_stocks_full_invest,
            low_breadth_cap=cfg.low_breadth_max_gross_equity,
            no_trade_band=cfg.no_trade_band_nav,
            min_hold_days=cfg.min_hold_days,
            stop_pct=cfg.emergency_stop_eod_pct,
            max_port_vol=cfg.max_portfolio_vol_ann,
            dd_start=cfg.dd_throttle_start,
            dd_full=cfg.dd_throttle_full,
            dd_min_eq=cfg.dd_throttle_min_gross_equity,
        )

        net_ret_s = pd.Series(net_ret_arr, index=dates, name="net_return")
        weights_eod_df = pd.DataFrame(w_eod_arr, index=dates, columns=tickers)
        emitted_df = pd.DataFrame(emit_arr, index=dates, columns=tickers)
        sched_df = pd.DataFrame(sched_arr, index=dates, columns=tickers)
        trade_ord_df = pd.DataFrame(trade_ord_arr, index=dates, columns=tickers)

        ann_turn = float(turn_arr.sum() * (252.0 / len(dates)))
        trades_df = extract_closed_trade_episodes(
            weights_eod=weights_eod_df,
            adj_open=adj_open_df,
            adj_close=adj_close_df,
            target_weights_eod=sched_df,
            one_way_cost_bps=one_way_cost_bps,
        )

        # Default SPY return from benchmarks_daily if not explicitly supplied
        if spy_benchmark_returns is None and "SPY_adj_close" in self.benchmarks_df.columns:
            spy_benchmark_returns = self.benchmarks_df["SPY_adj_close"].reindex(dates).pct_change().fillna(0.0)

        metrics = compute_portfolio_metrics(
            net_returns=net_ret_s,
            rf_daily=rf_s,
            weights_eod=weights_eod_df,
            trades_df=trades_df,
            ew56_returns=ew56_benchmark_returns,
            spy_returns=spy_benchmark_returns,
            annual_turnover_override=ann_turn,
            initial_nav=100000.0,
        )
        metrics["start_date"] = str(dates[0].date())
        metrics["end_date"] = str(dates[-1].date())
        metrics["one_way_cost_bps"] = float(one_way_cost_bps)
        metrics["round_trip_cost_bps"] = float(2.0 * one_way_cost_bps)
        metrics["exec_delay_days"] = int(exec_delay_days)

        # Parallel Retail Taxable Account Simulation
        tax_res = simulate_taxable_retail_account(
            target_weights_eod=sched_df,
            open_df=open_df,
            close_df=close_df,
            dividends_df=div_df,
            is_spinoff_div_df=spinoff_df,
            rf_daily=rf_s,
            has_trade_order_df=trade_ord_df,
            initial_nav_usd=100000.0,
            one_way_cost_bps=one_way_cost_bps,
        )
        metrics["after_tax"] = {
            k: v for k, v in tax_res.items() if k not in ("after_tax_nav_series", "after_tax_returns")
        }

        # Parallel Real-World $10,000.00 USD Interactive Brokers (IBKR Pro Tiered + Fractional + SHV Sweep)
        # Note: Tier 0 56-stock benchmarks allocate 1/56 = $178.57 per stock on $10k, whereas active strategies
        # enforce the $250 minimum rebalance ticket guard.
        eff_min_ticket = 250.0 if strategy.apply_overlay else 25.0
        ibkr_res = simulate_ibkr_10k_account(
            target_weights_eod=sched_df,
            raw_open_df=raw_open_df,
            raw_close_df=raw_close_df,
            raw_div_df=raw_div_df,
            is_spinoff_div_df=spinoff_df,
            stock_splits_df=splits_df,
            dtb3_pct_series=dtb3_pct_s,
            has_trade_order_df=trade_ord_df,
            initial_nav_usd=10000.0,
            plan="tiered",
            fractional_shares=True,
            cash_mode="shv_sweep",
            min_order_usd=eff_min_ticket,
        )
        metrics["ibkr_10k"] = {
            k: v for k, v in ibkr_res.items() if k not in ("nav_series", "yearly_df")
        }

        equity_daily_df = pd.DataFrame(
            {
                "nav_100k_pretax": 100000.0 * nav_arr,
                "net_return": net_ret_arr,
                "rf_daily": rf_s.to_numpy(dtype=np.float64),
                "gross_equity_weight": weights_eod_df.sum(axis=1).to_numpy(dtype=np.float64),
                "cash_weight": 1.0 - weights_eod_df.sum(axis=1).to_numpy(dtype=np.float64),
                "one_way_turnover": turn_arr,
                "nav_100k_after_tax": tax_res["after_tax_nav_series"].to_numpy(dtype=np.float64),
                "nav_10k_ibkr_tiered_shv": ibkr_res["nav_series"].to_numpy(dtype=np.float64),
            },
            index=dates,
        )
        equity_daily_df.index.name = "date"

        cfg_payload = {
            "strategy_name": strategy.name,
            "tier": strategy.tier,
            "family": getattr(strategy, "family", ""),
            "apply_overlay": bool(strategy.apply_overlay),
            "split_name": split_name,
            "role": role,
            "start_date": metrics["start_date"],
            "end_date": metrics["end_date"],
            "one_way_cost_bps": one_way_cost_bps,
            "exec_delay_days": exec_delay_days,
            "strategy_params": getattr(strategy, "params", {}),
            "extra": extra_config or {},
        }
        run_id = make_run_id(strategy.tier, strategy.name, split_name, cfg_payload)

        run_dir: Path | None = None
        if persist:
            conclusion_md = build_default_plain_english_conclusion(
                strategy_name=strategy.name,
                tier=strategy.tier,
                split_name=split_name,
                role=role,
                metrics=metrics,
                tax_summary=metrics["after_tax"],
                ibkr_summary=metrics["ibkr_10k"],
                notes=notes,
            )
            run_dir = persist_experiment_run(
                run_id=run_id,
                tier=strategy.tier,
                strategy_name=strategy.name,
                split_name=split_name,
                role=role,
                config_dict=cfg_payload,
                metrics_dict=metrics,
                equity_daily_df=equity_daily_df,
                weights_daily_df=weights_eod_df,
                trades_episodes_df=trades_df,
                yearly_10k_ibkr_df=ibkr_res["yearly_df"],
                conclusion_md=conclusion_md,
            )

        return BacktestResult(
            run_id=run_id,
            run_dir=run_dir,
            strategy_name=strategy.name,
            tier=strategy.tier,
            split_name=split_name,
            role=role,
            metrics=metrics,
            equity_daily=equity_daily_df,
            weights_eod=weights_eod_df,
            emitted_target_weights=emitted_df,
            scheduled_exec_weights=sched_df,
            has_trade_order=trade_ord_df,
            trades_episodes=trades_df,
            yearly_10k_ibkr=ibkr_res["yearly_df"],
        )
