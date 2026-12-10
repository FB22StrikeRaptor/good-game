from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from good_game.backtest.accounting import reconcile_dual_ledger_ticker
from good_game.backtest.engine import BacktestEngine
from good_game.backtest.tax_model import simulate_taxable_retail_account
from good_game.config import CLEAN_DATA_DIR, FEATURES_DATA_DIR, FRED_SERIES, PREDECESSOR_SEC_CIKS, load_universe_df
from good_game.features.pipeline import build_feature_panel
from good_game.strategies.tier0_benchmarks import B0_BuyHold_SingleETF, B0_SixStock_BuyHold, B1_EW_Rebalanced, B2_VT_EW, make_single_etf_panel
from good_game.strategies.tier1_classic import (
    T1A_MR_TrendFilter,
    T1B_PeerCluster_RV,
    T1C_DualMom_VolTarget,
    T1D_ResidMom_LowVol,
)
from good_game.strategies.tier2_gbdt import T2A_GBDT_CSRank
from good_game.strategies.tier3_pytorch import T3A_Compact_TCN_GRU, T3B_CrossStock_PeerAttn
from good_game.strategies.tier5_ensemble import T5_Orthogonal_Ensemble
from good_game.validation.purged_cv import PurgedEmbargoedKFold, generate_annual_wfo_splits


@pytest.fixture(scope="module")
def clean_datasets() -> dict[str, pd.DataFrame]:
    prices = pd.read_parquet(CLEAN_DATA_DIR / "prices_daily.parquet")
    benchmarks = pd.read_parquet(CLEAN_DATA_DIR / "benchmarks_daily.parquet")
    macro = pd.read_parquet(CLEAN_DATA_DIR / "macro_fred_daily.parquet")
    edgar = pd.read_parquet(CLEAN_DATA_DIR / "edgar_pit_events.parquet")
    panel_56 = pd.read_parquet(FEATURES_DATA_DIR / "panel_core_features_v1.parquet")
    return {
        "prices": prices,
        "benchmarks": benchmarks,
        "macro": macro,
        "edgar": edgar,
        "panel_56": panel_56,
    }


def test_future_perturbation_invariance(clean_datasets: dict[str, pd.DataFrame]) -> None:
    """
    Test 1: Pick 5 dates t*, multiply all prices and volumes on dates > t* by 5.0,
    rebuild features end-to-end, and assert BOTH `precompute_signals` at row t* AND
    `target_weights(asof_date=t*)` are bit-for-bit identical across strategies.
    """
    prices = clean_datasets["prices"]
    benchmarks = clean_datasets["benchmarks"]
    macro = clean_datasets["macro"]
    edgar = clean_datasets["edgar"]

    # Use a fast 3-year slice (1998-01-02 -> 2002-12-31) with 2y warmup -> 2000-2002 eval
    sub_dates_mask = (prices.index.get_level_values("date") >= pd.Timestamp("1998-01-02")) & (
        prices.index.get_level_values("date") <= pd.Timestamp("2002-12-31")
    )
    prim_16 = load_universe_df(include_stress=False)["ticker"].tolist()[:16]
    px_base = prices.loc[sub_dates_mask & prices.index.get_level_values("ticker").isin(prim_16)].copy()
    bm_base = benchmarks.loc["1998-01-02":"2002-12-31"].copy()
    mc_base = macro.loc["1998-01-02":"2002-12-31"].copy()

    base_panel = build_feature_panel(
        prices_daily=px_base,
        benchmarks_daily=bm_base,
        macro_fred_daily=mc_base,
        edgar_pit_events=edgar,
        tickers=prim_16,
        panel_start_date="2000-01-03",
        include_labels=True,
    )
    eval_dates = base_panel.index.get_level_values("date").unique().sort_values()
    rng = np.random.default_rng(42)
    # Train ML/DL models strictly on first 260 dates (< chosen test_dates >= 310)
    train_slice = base_panel.loc[base_panel.index.get_level_values("date").isin(eval_dates[:260])]
    chosen_indices = sorted(rng.choice(np.arange(310, len(eval_dates) - 20), size=5, replace=False))
    test_dates = [eval_dates[i] for i in chosen_indices]

    t2a_test = T2A_GBDT_CSRank(backend="xgb", n_estimators=16, min_child_samples=20, k_top=6, k_hold=10)
    t2a_test.fit(train_slice, mc_base)

    t3a_test = T3A_Compact_TCN_GRU(hidden_dim=16, epochs=2, seeds=(42,), k_top=6, k_hold=10)
    t3a_test.fit(train_slice, mc_base)

    t3b_test = T3B_CrossStock_PeerAttn(d_model=16, n_heads=4, epochs=2, seeds=(42,))
    t3b_test.fit(train_slice, mc_base)

    t5_test = T5_Orthogonal_Ensemble(
        sleeves={"A": T1D_ResidMom_LowVol(k_top=6, k_hold=10), "B": T1B_PeerCluster_RV(), "C": t3b_test},
        sleeve_weights={"A": 0.45, "B": 0.30, "C": 0.25},
    )

    strategies = [
        B1_EW_Rebalanced(),
        B2_VT_EW(),
        T1A_MR_TrendFilter(),
        T1B_PeerCluster_RV(),
        T1C_DualMom_VolTarget(),
        T1D_ResidMom_LowVol(),
        t2a_test,
        t3a_test,
        t3b_test,
        t5_test,
    ]

    price_like_cols = [
        "open",
        "high",
        "low",
        "close",
        "adj_open",
        "adj_high",
        "adj_low",
        "adj_close",
        "raw_open",
        "raw_close",
        "volume",
    ]

    base_precomp = {s.name: s.precompute_signals(base_panel, mc_base.reindex(eval_dates)) for s in strategies}

    for t_star in test_dates:
        px_pert = px_base.copy()
        fut_mask = px_pert.index.get_level_values("date") > t_star
        for c in price_like_cols:
            px_pert.loc[fut_mask, c] = px_pert.loc[fut_mask, c] * 5.0

        bm_pert = bm_base.copy()
        bm_fut = bm_pert.index > t_star
        bm_pert.loc[bm_fut] = bm_pert.loc[bm_fut] * 5.0

        pert_panel = build_feature_panel(
            prices_daily=px_pert,
            benchmarks_daily=bm_pert,
            macro_fred_daily=mc_base,
            edgar_pit_events=edgar,
            tickers=prim_16,
            panel_start_date="2000-01-03",
            include_labels=False,
        )

        hist_base = base_panel.loc[base_panel.index.get_level_values("date") <= t_star]
        hist_pert = pert_panel.loc[pert_panel.index.get_level_values("date") <= t_star]
        cur_w = {prim_16[0]: 0.05, prim_16[1]: 0.05}
        d_held = {prim_16[0]: 3, prim_16[1]: 8}

        for strat in strategies:
            pert_sig = strat.precompute_signals(pert_panel, mc_base.reindex(eval_dates))
            row_base = base_precomp[strat.name].loc[t_star].to_numpy()
            row_pert = pert_sig.loc[t_star].to_numpy()
            assert np.array_equal(row_base, row_pert), (
                f"Future leak in precompute_signals for {strat.name} at {t_star}"
            )

            tw_base = strat.target_weights(t_star, hist_base, mc_base.loc[t_star], cur_w, d_held)
            tw_pert = strat.target_weights(t_star, hist_pert, mc_base.loc[t_star], cur_w, d_held)
            assert tw_base == tw_pert, f"Future leak in target_weights for {strat.name} at {t_star}"


def test_fred_publication_lag(clean_datasets: dict[str, pd.DataFrame]) -> None:
    """
    Test 2: Assert every aligned FRED column at NYSE row t matches
    `source_date <= previous_nyse_trading_day(t)` with zero NaNs.
    """
    macro = clean_datasets["macro"]
    nyse_dates = macro.index
    prev_nyse = pd.Series(nyse_dates, index=nyse_dates).shift(1)

    for sid in FRED_SERIES:
        assert not macro[sid].isna().any(), f"NaN found in {sid}"
        src = macro[f"{sid}__source_date"]
        assert (src.iloc[1:] <= prev_nyse.iloc[1:]).all(), f"Publication lag violated in {sid}"
        assert src.iloc[0] < nyse_dates[0], f"Initial row lag violated in {sid}"


def test_edgar_filing_date_pit(clean_datasets: dict[str, pd.DataFrame]) -> None:
    """
    Test 3: Assert stitched predecessor CIK history (`XOM`, `MDT`, `DUK`, `XRX`) + paginated
    `filings.files` covers `< 1999-06-01`, and zero SEC EDGAR records appear prior to
    `filingDate + 1 NYSE trading day`.
    """
    edgar = clean_datasets["edgar"]
    macro = clean_datasets["macro"]
    nyse_dates = macro.index

    assert len(edgar) > 150000, f"Expected >150k paginated EDGAR filings, got {len(edgar)}"

    date_pos = pd.Series(np.arange(len(nyse_dates)), index=nyse_dates)
    pit_idx = date_pos.reindex(edgar["pit_date"]).to_numpy()
    assert np.all(pit_idx >= 1), "Found EDGAR event without +1 NYSE trading day lag"
    prev_nyse_dt = nyse_dates.to_numpy()[pit_idx - 1]
    assert np.all(edgar["filing_date"].to_numpy() <= prev_nyse_dt), (
        "SEC EDGAR record appeared prior to filingDate + 1 NYSE trading day"
    )

    for sym in PREDECESSOR_SEC_CIKS:
        earliest = edgar.loc[edgar["ticker"] == sym, "filing_date"].min()
        assert pd.notna(earliest) and earliest < pd.Timestamp("1999-06-01"), (
            f"Predecessor CIK stitching failed for {sym}: earliest={earliest}"
        )


def test_dual_ledger_reconciliation(clean_datasets: dict[str, pd.DataFrame]) -> None:
    """
    Test 4: Assert split-adjusted Close + Dividends reinvestment matches Adj Close CAGR within
    < 5 bps/yr across KO, PEP, JNJ, MMM, GE (without double-counting Stock Splits), verify
    spinoff-coded distributions (CAH 2009-09-01, XRX 2017-01-03, ABT 2004-05-03) are excluded
    from div_yield_ttm and dividend tax, and verify overnight-only ex-dividend entitlement.
    """
    prices = clean_datasets["prices"]
    panel_56 = clean_datasets["panel_56"]

    for sym in ["KO", "PEP", "JNJ", "MMM", "GE"]:
        df_sym = prices.xs(sym, level="ticker")
        rec = reconcile_dual_ledger_ticker(df_sym, start_date="2000-01-03")
        assert abs(rec["diff_bps_per_yr"]) < 5.0, (
            f"Dual ledger CAGR mismatch for {sym}: {rec['diff_bps_per_yr']} bps/yr"
        )

    # Verify known spinoff-coded distributions (>5% of prior close) are flagged & excluded
    spinoff_cases = [
        ("CAH", "2009-09-01"),
        ("XRX", "2017-01-03"),
        ("ABT", "2004-05-03"),
    ]
    for sym, dt_str in spinoff_cases:
        row = prices.loc[(pd.Timestamp(dt_str), sym)]
        assert bool(row["is_spinoff_div"]) is True, f"Expected spinoff flag True on {sym} {dt_str}"
        assert float(row["regular_div"]) == 0.0, f"Expected regular_div == 0.0 on {sym} {dt_str}"

    # Verify CAH div_yield_ttm on 2009-09-01 is not inflated by the 28% CareFusion spinoff
    cah_yield = float(panel_56.loc[(pd.Timestamp("2009-09-01"), "CAH"), "div_yield_ttm"])
    assert cah_yield < 0.08, f"Spinoff leaked into CAH div_yield_ttm: {cah_yield}"

    # Verify overnight-only ex-dividend credit & spinoff tax exemption in `tax_model.py`
    dates_syn = pd.date_range("2020-03-02", periods=6, freq="B")
    op = pd.DataFrame({"KO": [50.0] * 6, "CAH": [50.0] * 6}, index=dates_syn)
    cl = pd.DataFrame({"KO": [50.0] * 6, "CAH": [50.0] * 6}, index=dates_syn)
    # Ex-div happens on dates_syn[1]: buying AT dates_syn[1] Open (emitted on dates_syn[0]) was NOT held overnight!
    # Wait: signal at dates_syn[0] fills at dates_syn[1] Open -> NOT held overnight from dates_syn[0] Close to dates_syn[1] Open!
    # Whereas ex-div on dates_syn[3] IS held overnight from dates_syn[2] Close to dates_syn[3] Open!
    dv_day1_only = pd.DataFrame({"KO": [0.0, 1.0, 0.0, 0.0, 0.0, 0.0], "CAH": [0.0] * 6}, index=dates_syn)
    sp_false = pd.DataFrame({"KO": [False] * 6, "CAH": [False] * 6}, index=dates_syn)
    tw_buy_day1 = pd.DataFrame({"KO": [1.0] * 6, "CAH": [0.0] * 6}, index=dates_syn)
    ord_buy_day1 = pd.DataFrame({"KO": [1, 0, 0, 0, 0, 0], "CAH": [0] * 6}, index=dates_syn, dtype=np.int8)
    rf_zero = pd.Series(0.0, index=dates_syn)

    res_new_open_buyer = simulate_taxable_retail_account(
        target_weights_eod=tw_buy_day1,
        open_df=op,
        close_df=cl,
        dividends_df=dv_day1_only,
        is_spinoff_div_df=sp_false,
        rf_daily=rf_zero,
        has_trade_order_df=ord_buy_day1,
        one_way_cost_bps=0.0,
    )
    assert res_new_open_buyer["regular_dividends_received_usd"] == 0.0, (
        "Ex-date Open buyer falsely received overnight dividend!"
    )

    # Overnight holder + spinoff exemption check on dates_syn[3]
    dv_day3 = pd.DataFrame({"KO": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0], "CAH": [0.0, 0.0, 0.0, 10.0, 0.0, 0.0]}, index=dates_syn)
    sp_day3 = pd.DataFrame({"KO": [False] * 6, "CAH": [False, False, False, True, False, False]}, index=dates_syn)
    tw_both = pd.DataFrame({"KO": [0.5] * 6, "CAH": [0.5] * 6}, index=dates_syn)
    ord_both = pd.DataFrame({"KO": [1, 0, 0, 0, 0, 0], "CAH": [1, 0, 0, 0, 0, 0]}, index=dates_syn, dtype=np.int8)
    res_overnight = simulate_taxable_retail_account(
        target_weights_eod=tw_both,
        open_df=op,
        close_df=cl,
        dividends_df=dv_day3,
        is_spinoff_div_df=sp_day3,
        rf_daily=rf_zero,
        has_trade_order_df=ord_both,
        one_way_cost_bps=0.0,
    )
    assert res_overnight["regular_dividends_received_usd"] == pytest.approx(1000.0, abs=1e-2)
    assert res_overnight["spinoff_exempt_distributions_usd"] == pytest.approx(10000.0, abs=1e-2)
    # Tax should ONLY apply to the $1,000 regular dividend (32% ordinary = $320 since held < 43d), $0 on $10k spinoff!
    assert res_overnight["total_dividend_tax_usd"] == pytest.approx(320.0, abs=1e-2)


def test_long_only_and_caps(clean_datasets: dict[str, pd.DataFrame]) -> None:
    """
    Test 5: Exempt Tier 0 benchmarks; for Tier 1-5 active strategies, assert w_i >= 0,
    sum(w_i) <= 1.0 + 1e-9, emitted rebalance target caps (<= 8% stock, <= 20% cluster,
    <= 30% sector), post-drift EOD bounds (<= 9.5% / 23% / 34%), and Final-OOS vault guard.
    """
    panel_56 = clean_datasets["panel_56"]
    benchmarks = clean_datasets["benchmarks"]
    macro = clean_datasets["macro"]
    engine = BacktestEngine(macro_fred_daily=macro, benchmarks_daily=benchmarks)

    # Vaulted Final-OOS guard check
    with pytest.raises(PermissionError):
        engine.run(
            strategy=B1_EW_Rebalanced(),
            eval_panel=panel_56.loc[panel_56.index.get_level_values("date") >= pd.Timestamp("2021-06-01")],
            split_name="illegal_peek",
            allow_final_oos=False,
            persist=False,
        )

    # Tier 0 exemption check (B0_SPY_TR holds ~100% in a single ticker)
    spy_panel = make_single_etf_panel(benchmarks, "SPY")
    spy_val = spy_panel.loc[
        (spy_panel.index.get_level_values("date") >= pd.Timestamp("2018-01-02"))
        & (spy_panel.index.get_level_values("date") <= pd.Timestamp("2021-12-31"))
    ]
    res_spy = engine.run(B0_BuyHold_SingleETF("SPY"), spy_val, "val_test", persist=False)
    assert res_spy.weights_eod.iloc[1:].min().min() > 0.99
    assert res_spy.weights_eod.max().max() <= 1.0 + 1e-9

    # Active strategies cap & drift verification over 2015-2021 (includes 2020 COVID shock & rebound!)
    sub_active = panel_56.loc[
        (panel_56.index.get_level_values("date") >= pd.Timestamp("2015-01-02"))
        & (panel_56.index.get_level_values("date") <= pd.Timestamp("2021-12-31"))
    ]
    meta = sub_active.groupby(level="ticker")[["peer_cluster", "gics_sector"]].first()

    for strat in [T1A_MR_TrendFilter(), T1B_PeerCluster_RV(), T1C_DualMom_VolTarget(), T1D_ResidMom_LowVol()]:
        res = engine.run(strat, sub_active, "cap_check", persist=False)
        emit = res.emitted_target_weights
        eod = res.weights_eod

        # Long-only & cash conservation
        assert emit.min().min() >= -1e-12
        assert eod.min().min() >= -1e-12
        assert emit.sum(axis=1).max() <= 1.0 + 1e-9
        assert eod.sum(axis=1).max() <= 1.0 + 1e-9

        # Emitted target caps: <= 8% stock, <= 20% cluster, <= 30% sector
        assert emit.max().max() <= 0.08 + 1e-9, f"{strat.name} emitted stock target > 8%"
        c_emit = emit.T.groupby(meta["peer_cluster"]).sum().T
        s_emit = emit.T.groupby(meta["gics_sector"]).sum().T
        assert c_emit.max().max() <= 0.20 + 1e-9, f"{strat.name} emitted cluster target > 20%"
        assert s_emit.max().max() <= 0.30 + 1e-9, f"{strat.name} emitted sector target > 30%"

        # Post-drift EOD ceilings: <= 9.5% stock, <= 23% cluster, <= 34% sector
        assert eod.max().max() <= 0.095 + 1e-9, f"{strat.name} EOD drifted stock > 9.5%: {eod.max().max()}"
        c_eod = eod.T.groupby(meta["peer_cluster"]).sum().T
        s_eod = eod.T.groupby(meta["gics_sector"]).sum().T
        assert c_eod.max().max() <= 0.23 + 1e-9, f"{strat.name} EOD drifted cluster > 23%: {c_eod.max().max()}"
        assert s_eod.max().max() <= 0.34 + 1e-9, f"{strat.name} EOD drifted sector > 34%: {s_eod.max().max()}"


def test_anti_scalping_hold_lock(clean_datasets: dict[str, pd.DataFrame]) -> None:
    """
    Test 6: Assert no non-emergency-EOD-stop exit occurs prior to day 5 (with -8% stop
    evaluated strictly at day t Close -> t+1 Open fill) and weight deltas < 1.5% are suppressed.
    """
    panel_56 = clean_datasets["panel_56"]
    benchmarks = clean_datasets["benchmarks"]
    macro = clean_datasets["macro"]
    engine = BacktestEngine(macro_fred_daily=macro, benchmarks_daily=benchmarks)

    sub = panel_56.loc[
        (panel_56.index.get_level_values("date") >= pd.Timestamp("2018-01-02"))
        & (panel_56.index.get_level_values("date") <= pd.Timestamp("2019-12-31"))
    ].copy()
    dates = sub.index.get_level_values("date").unique().sort_values()
    tickers = sub.index.get_level_values("ticker").unique().sort_values().tolist()

    # Construct adversarial noisy raw signal that tries to flip in/out every 2 days AND make 0.6% micro-trades!
    raw_adv = pd.DataFrame(0.0, index=dates, columns=tickers)
    top10 = tickers[:10]
    for t in range(len(dates)):
        if (t // 2) % 2 == 0:
            raw_adv.iloc[t, :10] = 0.06
        else:
            # Try to exit after only 2 days! Overlay MUST block this until day 5!
            raw_adv.iloc[t, :10] = 0.0
        if t % 3 == 1:
            # Try a 0.6% micro-tweak (< 1.5% band)! Overlay MUST suppress!
            raw_adv.iloc[t, :10] = 0.066

    dummy_strat = T1A_MR_TrendFilter()
    res = engine.run(dummy_strat, sub, "hold_lock_test", precomputed_raw_signals=raw_adv, persist=False)

    # 1. Verify every non-stop closed episode lasted >= 5 trading days
    closed = res.trades_episodes[res.trades_episodes["closed"] == True]
    assert len(closed) > 0
    ao = sub["adj_open"].unstack("ticker").reindex(index=dates, columns=tickers)
    ac = sub["adj_close"].unstack("ticker").reindex(index=dates, columns=tickers)

    for _, ep in closed.iterrows():
        h_days = int(ep["holding_days"])
        if h_days < 5:
            # Must ONLY happen if EOD return on day before exit_fill_date was <= -0.08!
            tkr = ep["ticker"]
            entry_dt = pd.Timestamp(ep["entry_fill_date"])
            exit_dt = pd.Timestamp(ep["exit_fill_date"])
            exit_pos = dates.get_loc(exit_dt)
            sig_dt = dates[exit_pos - 1]
            eod_ret = float(ac.loc[sig_dt, tkr] / ao.loc[entry_dt, tkr] - 1.0)
            assert eod_ret <= -0.08 + 1e-9, (
                f"Illegal early exit (<5d) without -8% EOD stop on {tkr}: hold={h_days}, eod_ret={eod_ret:.4f}"
            )

    # 2. Verify all non-stop trade orders obey |scheduled_w[t] - weights_eod[t]| >= 1.5%
    ord_mat = res.has_trade_order.to_numpy(dtype=np.int8)
    sched_mat = res.scheduled_exec_weights.to_numpy(dtype=np.float64)
    eod_mat = res.weights_eod.to_numpy(dtype=np.float64)
    for t in range(len(dates)):
        for j in range(len(tickers)):
            if ord_mat[t, j] == 1 and sched_mat[t, j] > 0.0:
                delta = abs(sched_mat[t, j] - eod_mat[t, j])
                assert delta >= 0.015 - 1e-9, f"Micro-trade < 1.5% NAV slipped through: delta={delta:.5f}"

    # 3. Explicitly inject a synthetic -12% crash on Day 2 Close -> verify fill happens at Day 3 Open (NOT exact -8.0%!)
    sub_crash = sub.iloc[: 20 * len(tickers)].copy()
    d_short = sub_crash.index.get_level_values("date").unique().sort_values()
    t0_sym = tickers[0]
    # Crash close on d_short[2] by -12% and open on d_short[3] by -14%
    entry_open_val = float(sub_crash.loc[(d_short[1], t0_sym), "adj_open"])
    sub_crash.loc[(d_short[2], t0_sym), "adj_close"] = entry_open_val * 0.88
    sub_crash.loc[(d_short[2], t0_sym), "adj_low"] = entry_open_val * 0.87
    sub_crash.loc[(d_short[3], t0_sym), "adj_open"] = entry_open_val * 0.86

    raw_hold = pd.DataFrame(0.0, index=d_short, columns=tickers)
    raw_hold.iloc[:, :8] = 0.06
    res_crash = engine.run(dummy_strat, sub_crash, "stop_fill_test", precomputed_raw_signals=raw_hold, persist=False)
    ep_t0 = res_crash.trades_episodes[
        (res_crash.trades_episodes["ticker"] == t0_sym) & (res_crash.trades_episodes["closed"] == True)
    ]
    assert len(ep_t0) >= 1
    first_ep = ep_t0.iloc[0]
    assert int(first_ep["holding_days"]) == 2
    assert float(first_ep["gross_return"]) == pytest.approx(-0.14, abs=1e-4)


def test_purged_cv_zero_overlap(clean_datasets: dict[str, pd.DataFrame]) -> None:
    """
    Test 7: Assert zero overlapping `[t_i, t_i + H + 1]` label spans across both K-Fold CV
    splits and annual WFO `Dec 31 -> Jan 2` refit boundaries, plus 5-day post-test embargo.
    """
    macro = clean_datasets["macro"]
    all_dates = macro.loc["2000-01-03":"2026-12-08"].index
    dev_dates = macro.loc["2000-01-03":"2017-12-29"].index
    date_to_idx = {d: i for i, d in enumerate(all_dates)}

    for h in (20, 60):
        # A. Purged & Embargoed 5-Fold CV on Dev (2000-2017)
        pkf = PurgedEmbargoedKFold(n_splits=5, horizon_days=h, embargo_days=5)
        folds = pkf.split_dates(dev_dates)
        dev_max_idx = date_to_idx[dev_dates[-1]]

        for fold in folds:
            test_idx = np.array([date_to_idx[d] for d in fold.test_dates])
            t_start, t_end = int(test_idx.min()), int(test_idx.max())
            for d_tr in fold.train_dates:
                i_tr = date_to_idx[d_tr]
                span_end = i_tr + h + 1
                # 1. Zero label overlap with test fold
                assert not (i_tr <= t_end and span_end >= t_start), (
                    f"CV label span [{i_tr}, {span_end}] overlapped test [{t_start}, {t_end}]"
                )
                # 2. 5-day post-test embargo enforced
                assert not (t_end < i_tr <= t_end + 5), f"Post-test embargo violated at {i_tr}"
                # 3. Never leaks past Dev boundary into 2018 Val!
                assert span_end <= dev_max_idx, f"Dev CV label leaked past 2017-12-29: {span_end} > {dev_max_idx}"

        # B. Annual Expanding WFO splits (2008..2021)
        with pytest.raises(PermissionError):
            generate_annual_wfo_splits(all_dates, start_oos_year=2008, end_oos_year=2022, horizon_days=h, allow_final_oos=False)

        wfo_splits = generate_annual_wfo_splits(
            all_dates, start_oos_year=2008, end_oos_year=2021, horizon_days=h, allow_final_oos=False
        )
        assert len(wfo_splits) == 14  # 2008..2021 inclusive
        for wf in wfo_splits:
            first_test_i = date_to_idx[wf.test_dates[0]]
            last_train_i = date_to_idx[wf.train_dates[-1]]
            assert last_train_i + h + 1 < first_test_i, (
                f"WFO boundary leak for H={h}: last_train={last_train_i}, first_test={first_test_i}"
            )
