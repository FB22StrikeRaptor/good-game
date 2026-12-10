from __future__ import annotations

import numpy as np
import pandas as pd

from good_game.config import SIX_STOCK_ANCHOR
from good_game.strategies.base import BaseStrategy


HOLD_SENTINEL = -1.0


def make_single_etf_panel(benchmarks_daily: pd.DataFrame, etf_ticker: str = "SPY") -> pd.DataFrame:
    """Wrap a benchmark ETF from `benchmarks_daily.parquet` into the unified (date, ticker) panel schema."""
    tag = etf_ticker.replace("^", "IDX_")
    sub = benchmarks_daily[benchmarks_daily[f"{tag}_adj_close"].notna()].copy()
    dates = sub.index
    mi = pd.MultiIndex.from_product([dates, [etf_ticker]], names=["date", "ticker"])

    o = sub[f"{tag}_open"].to_numpy(dtype=np.float64)
    c = sub[f"{tag}_close"].to_numpy(dtype=np.float64)
    ao = sub[f"{tag}_adj_open"].to_numpy(dtype=np.float64)
    ac = sub[f"{tag}_adj_close"].to_numpy(dtype=np.float64)
    dv = sub[f"{tag}_div"].to_numpy(dtype=np.float64)
    vol = sub[f"{tag}_volume"].to_numpy(dtype=np.float64)
    ret_1d = pd.Series(np.log(ac), index=dates).diff().fillna(0.0)
    rv20 = (np.sqrt(252.0) * ret_1d.rolling(20, min_periods=5).std().fillna(0.15)).to_numpy(dtype=np.float64)

    return pd.DataFrame(
        {
            "open": o,
            "close": c,
            "adj_open": ao,
            "adj_high": np.maximum(ao, ac),
            "adj_low": np.minimum(ao, ac),
            "adj_close": ac,
            "volume": vol,
            "dividends": dv,
            "regular_div": dv,
            "is_spinoff_div": np.zeros(len(dates), dtype=np.float64),
            "raw_open": o,
            "raw_close": c,
            "raw_div": dv,
            "raw_regular_div": dv,
            "stock_splits": np.zeros(len(dates), dtype=np.float64),
            "gk_vol_20d": rv20,
            "ret_126d": pd.Series(np.log(ac), index=dates).diff(126).fillna(0.0).to_numpy(dtype=np.float64),
            "peer_cluster": "BENCHMARK",
            "gics_sector": "BENCHMARK",
            "universe_group": "benchmark",
        },
        index=mi,
    )


class B0_BuyHold_SingleETF(BaseStrategy):
    """100% passive Buy-and-Hold in a single benchmark ETF (`SPY` or `NOBL`)."""

    tier = "Tier0"
    family = "benchmark"
    apply_overlay = False

    def __init__(self, etf_ticker: str = "SPY", name: str | None = None) -> None:
        super().__init__(etf_ticker=etf_ticker)
        self.etf_ticker = etf_ticker
        self.name = name or f"B0_{etf_ticker}_TR"

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().tolist()
        mat = np.full((len(dates), len(tickers)), HOLD_SENTINEL, dtype=np.float64)
        for j, tkr in enumerate(tickers):
            mat[0, j] = 1.0 if tkr == self.etf_ticker else 0.0
            if tkr != self.etf_ticker:
                mat[:, j] = 0.0
        return pd.DataFrame(mat, index=dates, columns=tickers)


class B0_SixStock_BuyHold(BaseStrategy):
    """Passive equal-initial-dollar Buy-and-Hold across classic 6 blue-chips (`KO, PEP, PG, JNJ, WMT, MCD`)."""

    name = "B0_Anchor6_BH"
    tier = "Tier0"
    family = "benchmark"
    apply_overlay = False

    def __init__(self, basket: list[str] | None = None) -> None:
        selected = basket or list(SIX_STOCK_ANCHOR)
        super().__init__(basket=selected)
        self.basket = selected

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        present = [t for t in self.basket if t in tickers]
        w_init = 1.0 / max(1, len(present))

        mat = np.zeros((len(dates), len(tickers)), dtype=np.float64)
        for j, tkr in enumerate(tickers):
            if tkr in present:
                mat[0, j] = w_init
                if len(dates) > 1:
                    mat[1:, j] = HOLD_SENTINEL
        return pd.DataFrame(mat, index=dates, columns=tickers)


class B1_EW_Rebalanced(BaseStrategy):
    """
    Equal-Weight Universe Total Return (`B1_EW56_TR`, or `EW_71` on stress universe),
    rebalanced strictly on the first NYSE session of each calendar month (`date[t].month != date[t-1].month`).
    """

    tier = "Tier0"
    family = "benchmark"
    apply_overlay = False

    def __init__(self, name: str = "B1_EW56_TR") -> None:
        super().__init__()
        self.name = name

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        n_sym = len(tickers)
        w_eq = 1.0 / max(1, n_sym)

        months = dates.month.to_numpy()
        mat = np.full((len(dates), n_sym), HOLD_SENTINEL, dtype=np.float64)
        for t in range(len(dates)):
            if t == 0 or months[t] != months[t - 1]:
                mat[t, :] = w_eq
        return pd.DataFrame(mat, index=dates, columns=tickers)


class B2_VT_EW(BaseStrategy):
    """
    Volatility-Managed Universe Benchmark (`B2_VT_EW56`; Moreira & Muir 2017):
      w_{eq,t} = min(1.0, sigma_target / sigma^{(20)}_{EW,t}), with a 2.5% gross-weight no-trade band.
      Remainder earns daily FRED DTB3.
    """

    name = "B2_VT_EW56"
    tier = "Tier0"
    family = "benchmark"
    apply_overlay = False

    def __init__(self, target_vol: float = 0.10, gross_no_trade_band: float = 0.025) -> None:
        super().__init__(target_vol=target_vol, gross_no_trade_band=gross_no_trade_band)
        self.target_vol = float(target_vol)
        self.gross_no_trade_band = float(gross_no_trade_band)

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        n_sym = len(tickers)

        ac = eval_panel["adj_close"].unstack("ticker").reindex(index=dates, columns=tickers)
        ew_ret = np.log(ac).diff().fillna(0.0).mean(axis=1)
        # Fallback on initial 19 rows of an eval slice using cross-sectional gk_vol_20d
        gk_mean = eval_panel["gk_vol_20d"].unstack("ticker").reindex(index=dates, columns=tickers).mean(axis=1) * 0.72
        rv20 = np.sqrt(252.0) * ew_ret.rolling(20, min_periods=20).std()
        rv20 = rv20.fillna(gk_mean).clip(lower=0.04).to_numpy(dtype=np.float64)

        months = dates.month.to_numpy()
        mat = np.full((len(dates), n_sym), HOLD_SENTINEL, dtype=np.float64)
        cur_gross = 0.0

        for t in range(len(dates)):
            desired_gross = min(1.0, self.target_vol / rv20[t])
            is_month_start = (t == 0) or (months[t] != months[t - 1])
            if t == 0 or abs(desired_gross - cur_gross) >= self.gross_no_trade_band or is_month_start:
                cur_gross = desired_gross
                mat[t, :] = cur_gross / max(1, n_sym)
        return pd.DataFrame(mat, index=dates, columns=tickers)
