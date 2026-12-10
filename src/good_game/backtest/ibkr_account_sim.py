from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def _ibkr_commission_and_slippage(
    abs_shares: float,
    trade_usd: float,
    plan: str = "tiered",
    slippage_bps: float = 2.5,
) -> tuple[float, float]:
    if trade_usd <= 1e-6 or abs_shares <= 1e-9:
        return 0.0, 0.0
    max_cap = 0.01 * trade_usd
    if plan == "tiered":
        base = max(0.35, 0.0035 * abs_shares)
        passthrough = max(0.01, 0.0020 * abs_shares)
        comm = min(max_cap, base + passthrough)
    elif plan == "fixed":
        comm = min(max_cap, max(1.00, 0.0050 * abs_shares))
    else:
        raise ValueError(f"Unknown IBKR plan: {plan}")
    slip = trade_usd * (slippage_bps / 10000.0)
    return float(comm), float(slip)


def simulate_ibkr_10k_account(
    target_weights_eod: pd.DataFrame,
    raw_open_df: pd.DataFrame,
    raw_close_df: pd.DataFrame,
    raw_div_df: pd.DataFrame,
    is_spinoff_div_df: pd.DataFrame,
    stock_splits_df: pd.DataFrame,
    dtb3_pct_series: pd.Series,
    has_trade_order_df: pd.DataFrame | None = None,
    initial_nav_usd: float = 10000.0,
    plan: str = "tiered",
    fractional_shares: bool = True,
    cash_mode: str = "shv_sweep",
    min_order_usd: float = 250.0,
    min_order_nav_frac: float = 0.015,
) -> dict[str, Any]:
    """
    Realistic $10,000.00 USD Interactive Brokers (`IBKR Pro`) Account Simulator:
      - Reconstructed historical unadjusted share prices (`raw_open`, `raw_close`, `raw_div`) + exact splits.
      - IBKR Pro Tiered ($0.0035/sh, $0.35 min + pass-through) vs Fixed ($0.005/sh, $1.00 min) + 2.5 bps slippage.
      - Fractional shares (`0.0001` precision) vs Whole shares (`1` share integer floor + split cash-in-lieu).
      - Raw IBKR USD cash (`0.00%` on first $10,000!) vs `SHV`/`SGOV` Treasury ETF sweep (`>= $500` transfer,
        `max(0, DTB3 - 0.09%)` net yield, paying IBKR ticket commission + `1 bp` ETF spread on sweep trades).
      - Minimum ticket guard: suppresses partial/new orders `< max(1.5% NAV, $250)` while allowing full exits.
    """
    dates = target_weights_eod.index
    cols = target_weights_eod.columns.tolist()
    tw = target_weights_eod.to_numpy(dtype=np.float64)
    ro = raw_open_df.reindex(dates)[cols].to_numpy(dtype=np.float64)
    rc = raw_close_df.reindex(dates)[cols].to_numpy(dtype=np.float64)
    rd = raw_div_df.reindex(dates)[cols].to_numpy(dtype=np.float64)
    spinoff = is_spinoff_div_df.reindex(dates)[cols].to_numpy(dtype=bool)
    sp = stock_splits_df.reindex(dates)[cols].to_numpy(dtype=np.float64)
    dtb3 = dtb3_pct_series.reindex(dates).fillna(0.0).to_numpy(dtype=np.float64)
    trade_ord = (
        has_trade_order_df.reindex(dates)[cols].to_numpy(dtype=np.int8)
        if has_trade_order_df is not None
        else None
    )
    years_arr = dates.year.to_numpy()

    t_len, n_sym = tw.shape
    shares = np.zeros(n_sym, dtype=np.float64)
    cost_basis = np.zeros(n_sym, dtype=np.float64)
    entry_idx = np.full(n_sym, -1, dtype=np.int64)

    raw_cash = float(initial_nav_usd)
    shv_value = 0.0
    etf_approx_px = 110.0

    nav_daily = np.zeros(t_len, dtype=np.float64)

    # Yearly ledger accumulators
    yearly_rows: list[dict[str, Any]] = []
    yr_start_nav = float(initial_nav_usd)
    yr_peak_nav = float(initial_nav_usd)
    yr_min_dd_usd = 0.0
    yr_min_dd_pct = 0.0
    yr_div_usd = 0.0
    yr_taxable_div_usd = 0.0
    yr_comm_usd = 0.0
    yr_slip_usd = 0.0
    yr_interest_usd = 0.0
    yr_realized_st_gain = 0.0
    yr_realized_lt_gain = 0.0
    yr_orders = 0
    loss_cf = 0.0
    cum_tax_paid = 0.0

    def _round_sh(val: float) -> float:
        if fractional_shares:
            return float(np.floor(val * 10000.0 + 1e-9) / 10000.0)
        return float(np.floor(val + 1e-9))

    for t in range(t_len):
        cur_yr = int(years_arr[t])
        if t > 0:
            # 1. Apply morning stock splits & overnight-only ex-dividends
            for j in range(n_sym):
                if shares[j] > 1e-9 and sp[t, j] > 0.0 and abs(sp[t, j] - 1.0) > 1e-9:
                    exact_sh = shares[j] * sp[t, j]
                    if cost_basis[j] > 0:
                        cost_basis[j] /= sp[t, j]
                    if fractional_shares:
                        shares[j] = _round_sh(exact_sh)
                    else:
                        whole_sh = np.floor(exact_sh + 1e-9)
                        rem_sh = max(0.0, exact_sh - whole_sh)
                        raw_cash += rem_sh * ro[t, j]  # Cash-in-lieu for fractional reverse-split remainder
                        shares[j] = whole_sh

                if shares[j] > 1e-9 and rd[t, j] > 0.0:
                    d_usd = shares[j] * rd[t, j]
                    raw_cash += d_usd
                    yr_div_usd += d_usd
                    if not spinoff[t, j]:
                        yr_taxable_div_usd += d_usd

            # 2. Evaluate order deltas at day t Open using min_order_usd ticket guard
            eq_open = float(np.sum(shares * ro[t]))
            nav_open = raw_cash + shv_value + eq_open
            min_ticket = max(min_order_usd, min_order_nav_frac * nav_open)

            desired_w = tw[t - 1]
            # First plan sells & buys
            sell_orders: list[tuple[int, float]] = []
            buy_orders: list[tuple[int, float]] = []

            for j in range(n_sym):
                if trade_ord is not None and trade_ord[t - 1, j] == 0:
                    continue
                px = max(ro[t, j], 1e-6)
                cur_val = shares[j] * px
                tgt_val = desired_w[j] * nav_open
                delta_val = tgt_val - cur_val

                if desired_w[j] <= 1e-8 and shares[j] > 1e-9:
                    # Full position exit is always permitted
                    sell_orders.append((j, shares[j]))
                elif delta_val <= -min_ticket:
                    tgt_sh = _round_sh(tgt_val / px)
                    sh_to_sell = max(0.0, shares[j] - tgt_sh)
                    if sh_to_sell * px >= min_ticket:
                        sell_orders.append((j, sh_to_sell))
                elif delta_val >= min_ticket and desired_w[j] > 0.0:
                    tgt_sh = _round_sh(tgt_val / px)
                    sh_to_buy = max(0.0, tgt_sh - shares[j])
                    if sh_to_buy * px >= min_ticket:
                        buy_orders.append((j, sh_to_buy))

            # Execute sells first
            for j, sh_sell in sell_orders:
                px = ro[t, j]
                gross_val = sh_sell * px
                comm, slip = _ibkr_commission_and_slippage(sh_sell, gross_val, plan=plan)
                raw_cash += gross_val - comm - slip
                yr_comm_usd += comm
                yr_slip_usd += slip
                yr_orders += 1

                hold_d = t - entry_idx[j] if entry_idx[j] >= 0 else 0
                realized = sh_sell * (px - cost_basis[j]) - comm - slip
                if hold_d > 252:
                    yr_realized_lt_gain += realized
                else:
                    yr_realized_st_gain += realized

                shares[j] = max(0.0, shares[j] - sh_sell)
                if shares[j] <= 1e-9:
                    shares[j] = 0.0
                    cost_basis[j] = 0.0
                    entry_idx[j] = -1

            # Liquidate SHV sweep if needed to fund stock buys
            total_buy_needed = sum(sh_b * ro[t, j] * 1.003 for j, sh_b in buy_orders)
            if cash_mode == "shv_sweep" and total_buy_needed > raw_cash and shv_value > 1.0:
                withdraw = min(shv_value, max(500.0, total_buy_needed - raw_cash + 50.0))
                etf_sh = withdraw / etf_approx_px
                comm_etf, _ = _ibkr_commission_and_slippage(etf_sh, withdraw, plan=plan, slippage_bps=1.0)
                slip_etf = withdraw * 0.0001
                shv_value -= withdraw
                raw_cash += withdraw - comm_etf - slip_etf
                yr_comm_usd += comm_etf
                yr_slip_usd += slip_etf
                yr_orders += 1

            # Execute buys up to available raw_cash
            for j, sh_buy in buy_orders:
                px = ro[t, j]
                gross_val = sh_buy * px
                comm, slip = _ibkr_commission_and_slippage(sh_buy, gross_val, plan=plan)
                if gross_val + comm + slip > raw_cash:
                    avail = max(0.0, raw_cash - 2.0)
                    sh_buy = _round_sh(avail / (px * 1.001))
                    gross_val = sh_buy * px
                    if gross_val < min_ticket:
                        continue
                    comm, slip = _ibkr_commission_and_slippage(sh_buy, gross_val, plan=plan)
                    if gross_val + comm + slip > raw_cash:
                        continue

                prev_sh = shares[j]
                new_tot_sh = prev_sh + sh_buy
                eff_buy_cost = (gross_val + comm + slip) / sh_buy
                cost_basis[j] = (prev_sh * cost_basis[j] + sh_buy * eff_buy_cost) / new_tot_sh
                if prev_sh <= 1e-9:
                    entry_idx[j] = t
                shares[j] = new_tot_sh
                raw_cash -= gross_val + comm + slip
                yr_comm_usd += comm
                yr_slip_usd += slip
                yr_orders += 1

        # 3. Sweep excess idle raw_cash >= $500 into SHV/SGOV if enabled
        if cash_mode == "shv_sweep" and raw_cash >= 500.0:
            sweep_in = raw_cash - 50.0  # keep $50 small fee buffer
            if sweep_in >= 500.0:
                etf_sh = sweep_in / etf_approx_px
                comm_etf, _ = _ibkr_commission_and_slippage(etf_sh, sweep_in, plan=plan, slippage_bps=1.0)
                slip_etf = sweep_in * 0.0001
                raw_cash -= sweep_in
                shv_value += sweep_in - comm_etf - slip_etf
                yr_comm_usd += comm_etf
                yr_slip_usd += slip_etf
                yr_orders += 1

        # 4. Daily idle-cash / SHV interest accrual
        eq_close = float(np.sum(shares * rc[t]))
        cur_nav_pre_int = raw_cash + shv_value + eq_close
        if cash_mode == "raw_ibkr_cash":
            # Exact IBKR rule: $0 interest on the first $10,000 of idle cash!
            excess_cash = max(0.0, raw_cash - 10000.0)
            scale = min(1.0, cur_nav_pre_int / 100000.0)
            ibkr_rate_daily = max(0.0, (dtb3[t] - 0.50) / 100.0) / 252.0 * scale
            int_today = excess_cash * ibkr_rate_daily
            raw_cash += int_today
        elif cash_mode == "shv_sweep":
            shv_rate_daily = max(0.0, (dtb3[t] - 0.09) / 100.0) / 252.0
            int_today = shv_value * shv_rate_daily
            shv_value += int_today
        else:
            raise ValueError(f"Unknown cash_mode: {cash_mode}")

        yr_interest_usd += int_today
        cur_nav = raw_cash + shv_value + eq_close
        nav_daily[t] = cur_nav

        if cur_nav > yr_peak_nav:
            yr_peak_nav = cur_nav
        dd_u = cur_nav - yr_peak_nav
        dd_p = (cur_nav / yr_peak_nav - 1.0) if yr_peak_nav > 0 else 0.0
        if dd_u < yr_min_dd_usd:
            yr_min_dd_usd = dd_u
        if dd_p < yr_min_dd_pct:
            yr_min_dd_pct = dd_p

        # 5. Record year-by-year ledger row at year-end or final session
        is_yr_end = (t == t_len - 1) or (years_arr[t + 1] != cur_yr)
        if is_yr_end:
            net_change = cur_nav - yr_start_nav
            gross_price_pnl = net_change - yr_div_usd - yr_interest_usd + yr_comm_usd + yr_slip_usd

            # Estimate year's retail tax bill (without deducting from pre-tax NAV curve; reported transparently)
            nst = yr_realized_st_gain
            nlt = yr_realized_lt_gain
            if loss_cf > 0:
                o1 = min(loss_cf, max(0.0, nst))
                nst -= o1
                loss_cf -= o1
                o2 = min(loss_cf, max(0.0, nlt))
                nlt -= o2
                loss_cf -= o2
            if nst + nlt < 0:
                loss_cf += -(nst + nlt)
                est_cg_tax = 0.0
            else:
                if nst < 0:
                    nlt = max(0.0, nlt + nst)
                    nst = 0.0
                elif nlt < 0:
                    nst = max(0.0, nst + nlt)
                    nlt = 0.0
                est_cg_tax = nst * 0.32 + nlt * 0.15
            est_tax = est_cg_tax + yr_taxable_div_usd * 0.18 + max(0.0, yr_interest_usd) * 0.24
            cum_tax_paid += est_tax

            yearly_rows.append(
                {
                    "year": cur_yr,
                    "starting_nav_usd": round(yr_start_nav, 2),
                    "ending_nav_usd": round(cur_nav, 2),
                    "annual_return_pct": round((cur_nav / yr_start_nav - 1.0) * 100.0, 2),
                    "gross_profit_usd": round(gross_price_pnl, 2),
                    "dividends_collected_usd": round(yr_div_usd, 2),
                    "ibkr_commissions_usd": round(yr_comm_usd, 2),
                    "slippage_usd": round(yr_slip_usd, 2),
                    "cash_etf_interest_usd": round(yr_interest_usd, 2),
                    "estimated_tax_usd": round(est_tax, 2),
                    "ending_after_tax_est_usd": round(max(0.0, cur_nav - cum_tax_paid), 2),
                    "worst_intrayear_dd_usd": round(yr_min_dd_usd, 2),
                    "worst_intrayear_dd_pct": round(yr_min_dd_pct * 100.0, 2),
                    "order_count": int(yr_orders),
                }
            )

            yr_start_nav = cur_nav
            yr_peak_nav = cur_nav
            yr_min_dd_usd = 0.0
            yr_min_dd_pct = 0.0
            yr_div_usd = 0.0
            yr_taxable_div_usd = 0.0
            yr_comm_usd = 0.0
            yr_slip_usd = 0.0
            yr_interest_usd = 0.0
            yr_realized_st_gain = 0.0
            yr_realized_lt_gain = 0.0
            yr_orders = 0

    nav_series = pd.Series(nav_daily, index=dates, name="ibkr_10k_nav")
    rets = nav_series.pct_change().fillna(0.0)
    rf_ref = (np.maximum(0.0, dtb3_pct_series.reindex(dates).fillna(0.0) / 100.0) / 252.0)
    exc = rets - rf_ref
    years_tot = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    cagr = float((nav_daily[-1] / initial_nav_usd) ** (1.0 / years_tot) - 1.0)
    sr = float(np.sqrt(252.0) * exc.mean() / (exc.std(ddof=1) + 1e-12))
    peak_all = np.maximum.accumulate(nav_daily)
    dd_pct_all = nav_daily / peak_all - 1.0
    dd_usd_all = nav_daily - peak_all

    yearly_df = pd.DataFrame(yearly_rows)
    return {
        "plan": plan,
        "fractional_shares": fractional_shares,
        "cash_mode": cash_mode,
        "initial_nav_usd": float(initial_nav_usd),
        "ending_nav_usd": round(float(nav_daily[-1]), 2),
        "ending_after_tax_est_usd": round(float(max(0.0, nav_daily[-1] - cum_tax_paid)), 2),
        "cagr": round(cagr, 6),
        "sharpe": round(sr, 6),
        "max_drawdown": round(float(dd_pct_all.min()), 6),
        "max_drawdown_usd": round(float(dd_usd_all.min()), 2),
        "total_commissions_usd": round(float(yearly_df["ibkr_commissions_usd"].sum()), 2) if not yearly_df.empty else 0.0,
        "total_slippage_usd": round(float(yearly_df["slippage_usd"].sum()), 2) if not yearly_df.empty else 0.0,
        "total_dividends_usd": round(float(yearly_df["dividends_collected_usd"].sum()), 2) if not yearly_df.empty else 0.0,
        "total_interest_usd": round(float(yearly_df["cash_etf_interest_usd"].sum()), 2) if not yearly_df.empty else 0.0,
        "total_orders": int(yearly_df["order_count"].sum()) if not yearly_df.empty else 0,
        "nav_series": nav_series,
        "yearly_df": yearly_df,
    }
