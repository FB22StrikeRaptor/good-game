from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class _TaxLot:
    shares: float
    cost_basis_per_share: float
    entry_idx: int


@dataclass
class _DivRecord:
    year: int
    amount_usd: float
    lot_entry_idx: int
    pay_idx: int
    episode_closed_hold_days: int | None = None


def simulate_taxable_retail_account(
    target_weights_eod: pd.DataFrame,
    open_df: pd.DataFrame,
    close_df: pd.DataFrame,
    dividends_df: pd.DataFrame,
    is_spinoff_div_df: pd.DataFrame,
    rf_daily: pd.Series,
    has_trade_order_df: pd.DataFrame | None = None,
    initial_nav_usd: float = 100000.0,
    one_way_cost_bps: float = 5.0,
    stcg_rate: float = 0.32,
    ltcg_rate: float = 0.15,
    qualified_div_rate: float = 0.15,
    ordinary_div_rate: float = 0.32,
    qualified_min_hold_days: int = 43,
    tbill_tax_rate: float = 0.24,
) -> dict[str, Any]:
    """
    Parallel Taxable US Retail Account Simulator (Arnott, Berkin & Ye 2000; Israel & Moskowitz 2012):
      - Strictly overnight-only ex-dividend entitlement (`t-1` Close -> `t` Open shares ONLY).
      - Spinoff-coded distributions (`Div_t / Close_{t-1} > 0.05`) exempted from dividend tax.
      - IRS 61-day qualified dividend rule (`>= 43` trading days held in lot episode -> 15%, else 32%).
      - FIFO share lots: `<= 252` trading days -> 32% STCG; `> 252` trading days -> 15% LTCG.
      - Annual capital-loss carryforward + 24% federal tax on DTB3 cash interest.
      - Fair post-liquidation mark on terminal unrealized gains at end of evaluation window.
    """
    dates = target_weights_eod.index
    cols = target_weights_eod.columns.tolist()
    tw = target_weights_eod.to_numpy(dtype=np.float64)
    op = open_df.reindex(dates)[cols].to_numpy(dtype=np.float64)
    cl = close_df.reindex(dates)[cols].to_numpy(dtype=np.float64)
    dv = dividends_df.reindex(dates)[cols].to_numpy(dtype=np.float64)
    spinoff = is_spinoff_div_df.reindex(dates)[cols].to_numpy(dtype=bool)
    rf = rf_daily.reindex(dates).to_numpy(dtype=np.float64)
    if has_trade_order_df is not None:
        trade_ord = has_trade_order_df.reindex(dates)[cols].to_numpy(dtype=np.int8)
    else:
        trade_ord = None
    years_arr = dates.year.to_numpy()

    t_len, n_sym = tw.shape
    c_1way = one_way_cost_bps / 10000.0

    lots: list[list[_TaxLot]] = [[] for _ in range(n_sym)]
    div_events_by_sym: list[list[_DivRecord]] = [[] for _ in range(n_sym)]

    cash = float(initial_nav_usd)
    nav_after_annual_tax = np.zeros(t_len, dtype=np.float64)

    loss_carryforward = 0.0
    yr_st_gain = 0.0
    yr_lt_gain = 0.0
    yr_interest = 0.0
    yr_divs: list[_DivRecord] = []

    total_cap_gains_tax = 0.0
    total_div_tax = 0.0
    total_interest_tax = 0.0
    total_regular_div_usd = 0.0
    total_spinoff_div_usd = 0.0

    for t in range(t_len):
        cur_yr = int(years_arr[t])
        if t > 0:
            # 1. Overnight ex-dividends ONLY on shares held from t-1 Close into t Open
            for j in range(n_sym):
                d_per_sh = dv[t, j]
                if d_per_sh > 0.0 and lots[j]:
                    sh_held = sum(lt.shares for lt in lots[j])
                    if sh_held > 1e-9:
                        div_cash = sh_held * d_per_sh
                        cash += div_cash
                        if spinoff[t, j]:
                            total_spinoff_div_usd += div_cash
                        else:
                            total_regular_div_usd += div_cash
                            oldest_entry = lots[j][0].entry_idx
                            rec = _DivRecord(
                                year=cur_yr,
                                amount_usd=div_cash,
                                lot_entry_idx=oldest_entry,
                                pay_idx=t,
                            )
                            div_events_by_sym[j].append(rec)
                            yr_divs.append(rec)

            # 2. Execute day t-1 target weights at day t Open
            nav_open = cash + sum(
                sum(lt.shares for lt in lots[j]) * op[t, j] for j in range(n_sym)
            )
            desired_w = tw[t - 1]
            prev_w = tw[t - 2] if t >= 2 else np.zeros(n_sym)

            # Sells first (FIFO realization)
            for j in range(n_sym):
                cur_sh = sum(lt.shares for lt in lots[j])
                do_trade = (
                    (trade_ord[t - 1, j] == 1)
                    if trade_ord is not None
                    else (abs(desired_w[j] - prev_w[j]) > 1e-8 or (desired_w[j] == 0.0 and cur_sh > 1e-9))
                )
                if do_trade:
                    tgt_sh = (desired_w[j] * nav_open) / max(op[t, j], 1e-6)
                    sell_sh = cur_sh - tgt_sh
                    if sell_sh > 1e-9:
                        net_sell_px = op[t, j] * (1.0 - c_1way)
                        cash += sell_sh * net_sell_px
                        rem = sell_sh
                        new_lots: list[_TaxLot] = []
                        for lt in lots[j]:
                            if rem <= 1e-9:
                                new_lots.append(lt)
                                continue
                            take = min(lt.shares, rem)
                            hold_d = t - lt.entry_idx
                            realized = take * (net_sell_px - lt.cost_basis_per_share)
                            if hold_d > 252:
                                yr_lt_gain += realized
                            else:
                                yr_st_gain += realized
                            rem -= take
                            if lt.shares - take > 1e-9:
                                new_lots.append(
                                    _TaxLot(
                                        shares=lt.shares - take,
                                        cost_basis_per_share=lt.cost_basis_per_share,
                                        entry_idx=lt.entry_idx,
                                    )
                                )
                        lots[j] = new_lots
                        if not lots[j]:
                            for drec in div_events_by_sym[j]:
                                if drec.episode_closed_hold_days is None:
                                    drec.episode_closed_hold_days = t - drec.lot_entry_idx
                            div_events_by_sym[j] = []

            # Buys second
            for j in range(n_sym):
                cur_sh = sum(lt.shares for lt in lots[j])
                do_trade = (
                    (trade_ord[t - 1, j] == 1 and desired_w[j] > 0.0)
                    if trade_ord is not None
                    else (abs(desired_w[j] - prev_w[j]) > 1e-8 and desired_w[j] > 0.0)
                )
                if do_trade:
                    tgt_sh = (desired_w[j] * nav_open) / max(op[t, j], 1e-6)
                    buy_sh = tgt_sh - cur_sh
                    if buy_sh > 1e-9 and cash > 1e-6:
                        eff_px = op[t, j] * (1.0 + c_1way)
                        actual_buy = min(buy_sh, cash / max(eff_px, 1e-6))
                        if actual_buy > 1e-9:
                            cash -= actual_buy * eff_px
                            lots[j].append(
                                _TaxLot(
                                    shares=actual_buy,
                                    cost_basis_per_share=eff_px,
                                    entry_idx=t,
                                )
                            )

        # 3. Daily DTB3 cash interest
        if cash > 0.0:
            interest_usd = cash * rf[t]
            cash += interest_usd
            yr_interest += interest_usd

        # 4. Year-end tax settlement on last trading day of calendar year (or final day)
        is_year_end = (t == t_len - 1) or (years_arr[t + 1] != cur_yr)
        if is_year_end:
            # Net ST & LT capital gains with carryforward
            net_st = yr_st_gain
            net_lt = yr_lt_gain
            if loss_carryforward > 0.0:
                offset_st = min(loss_carryforward, max(0.0, net_st))
                net_st -= offset_st
                loss_carryforward -= offset_st
                offset_lt = min(loss_carryforward, max(0.0, net_lt))
                net_lt -= offset_lt
                loss_carryforward -= offset_lt

            if net_st < 0.0 and net_lt > 0.0:
                net_lt += net_st
                net_st = 0.0
                if net_lt < 0.0:
                    loss_carryforward += -net_lt
                    net_lt = 0.0
            elif net_lt < 0.0 and net_st > 0.0:
                net_st += net_lt
                net_lt = 0.0
                if net_st < 0.0:
                    loss_carryforward += -net_st
                    net_st = 0.0
            elif net_st < 0.0 or net_lt < 0.0:
                loss_carryforward += -(min(0.0, net_st) + min(0.0, net_lt))
                net_st = max(0.0, net_st)
                net_lt = max(0.0, net_lt)

            cg_tax = max(0.0, net_st) * stcg_rate + max(0.0, net_lt) * ltcg_rate

            div_tax = 0.0
            for drec in yr_divs:
                hold_so_far = (
                    drec.episode_closed_hold_days
                    if drec.episode_closed_hold_days is not None
                    else (t - drec.lot_entry_idx + 1)
                )
                rate = qualified_div_rate if hold_so_far >= qualified_min_hold_days else ordinary_div_rate
                div_tax += drec.amount_usd * rate

            int_tax = max(0.0, yr_interest) * tbill_tax_rate
            yr_total_tax = cg_tax + div_tax + int_tax

            total_cap_gains_tax += cg_tax
            total_div_tax += div_tax
            total_interest_tax += int_tax

            if cash >= yr_total_tax:
                cash -= yr_total_tax
            else:
                shortfall = yr_total_tax - max(0.0, cash)
                cash = 0.0
                eq_val = sum(sum(lt.shares for lt in lots[j]) * cl[t, j] for j in range(n_sym))
                if eq_val > shortfall and eq_val > 1e-6:
                    scale_keep = max(0.0, (eq_val - shortfall) / eq_val)
                    for j in range(n_sym):
                        for lt in lots[j]:
                            lt.shares *= scale_keep

            yr_st_gain = 0.0
            yr_lt_gain = 0.0
            yr_interest = 0.0
            yr_divs = []

        eq_close = sum(sum(lt.shares for lt in lots[j]) * cl[t, j] for j in range(n_sym))
        nav_after_annual_tax[t] = cash + eq_close

    # 5. Terminal unrealized liquidation tax mark at t = T-1 for fair comparison vs Buy-and-Hold
    term_st_unreal = 0.0
    term_lt_unreal = 0.0
    for j in range(n_sym):
        exit_px = cl[-1, j] * (1.0 - c_1way)
        for lt in lots[j]:
            gain = lt.shares * (exit_px - lt.cost_basis_per_share)
            if (t_len - 1 - lt.entry_idx) > 252:
                term_lt_unreal += gain
            else:
                term_st_unreal += gain

    rem_cf = loss_carryforward
    if term_st_unreal + term_lt_unreal > 0.0:
        if term_st_unreal < 0:
            term_lt_unreal = max(0.0, term_lt_unreal + term_st_unreal)
            term_st_unreal = 0.0
        elif term_lt_unreal < 0:
            term_st_unreal = max(0.0, term_st_unreal + term_lt_unreal)
            term_lt_unreal = 0.0
        off_st = min(rem_cf, term_st_unreal)
        term_st_unreal -= off_st
        rem_cf -= off_st
        off_lt = min(rem_cf, term_lt_unreal)
        term_lt_unreal -= off_lt
        liquidation_tax = term_st_unreal * stcg_rate + term_lt_unreal * ltcg_rate
    else:
        liquidation_tax = 0.0

    post_liq_terminal_nav = max(1e-6, float(nav_after_annual_tax[-1] - liquidation_tax))
    nav_s = pd.Series(nav_after_annual_tax, index=dates, name="after_tax_nav")
    rets_ongoing = nav_s.pct_change().fillna(0.0)

    # Adjust final day return for terminal liquidation mark to compute true post-liquidation Sharpe/CAGR
    nav_post_liq = nav_s.copy()
    nav_post_liq.iloc[-1] = post_liq_terminal_nav
    rets_post_liq = nav_post_liq.pct_change().fillna(0.0)
    after_tax_rf = rf_daily.reindex(dates).fillna(0.0) * (1.0 - tbill_tax_rate)
    exc = rets_post_liq - after_tax_rf

    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25)
    cagr_ongoing = float((nav_s.iloc[-1] / initial_nav_usd) ** (1.0 / years) - 1.0)
    cagr_post_liq = float((post_liq_terminal_nav / initial_nav_usd) ** (1.0 / years) - 1.0)
    sr_after_tax = float(np.sqrt(252.0) * exc.mean() / (exc.std(ddof=1) + 1e-12))
    max_dd_after_tax = float((nav_s / nav_s.cummax() - 1.0).min())

    return {
        "after_tax_nav_series": nav_s,
        "after_tax_returns": rets_post_liq,
        "ending_nav_pre_liquidation_usd": round(float(nav_s.iloc[-1]), 2),
        "ending_nav_post_liquidation_usd": round(post_liq_terminal_nav, 2),
        "after_tax_cagr_ongoing": round(cagr_ongoing, 6),
        "after_tax_cagr_post_liquidation": round(cagr_post_liq, 6),
        "after_tax_sharpe": round(sr_after_tax, 6),
        "after_tax_max_drawdown": round(max_dd_after_tax, 6),
        "total_cap_gains_tax_usd": round(float(total_cap_gains_tax), 2),
        "total_dividend_tax_usd": round(float(total_div_tax), 2),
        "total_interest_tax_usd": round(float(total_interest_tax), 2),
        "terminal_liquidation_tax_usd": round(float(liquidation_tax), 2),
        "regular_dividends_received_usd": round(float(total_regular_div_usd), 2),
        "spinoff_exempt_distributions_usd": round(float(total_spinoff_div_usd), 2),
    }
