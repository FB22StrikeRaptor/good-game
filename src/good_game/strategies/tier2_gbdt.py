from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from good_game.features.pipeline import CROSS_SECTIONAL_FEATURE_COLS, MACRO_FEATURE_COLS
from good_game.strategies.base import BaseStrategy
from good_game.strategies.tier1_classic import (
    T1A_MR_TrendFilter,
    T1B_PeerCluster_RV,
    _scale_weights_to_vol_target,
)


CSZ_COLS = [f"{c}_csz" for c in CROSS_SECTIONAL_FEATURE_COLS]
ALL_ML_COLS = CSZ_COLS + MACRO_FEATURE_COLS

_CATBOOST_GPU_OK: bool | None = None


def _probe_catboost_gpu() -> bool:
    global _CATBOOST_GPU_OK
    if _CATBOOST_GPU_OK is not None:
        return _CATBOOST_GPU_OK
    try:
        from catboost import CatBoostRegressor

        x_tmp = np.random.randn(64, 6).astype("float32")
        y_tmp = np.random.randn(64).astype("float32")
        cb = CatBoostRegressor(iterations=4, depth=3, task_type="GPU", verbose=False, random_seed=42)
        cb.fit(x_tmp, y_tmp)
        _CATBOOST_GPU_OK = True
    except Exception:
        _CATBOOST_GPU_OK = False
    return _CATBOOST_GPU_OK


def _extract_feature_matrix(panel: pd.DataFrame, scaler: StandardScaler | None, fit_scaler: bool = False) -> tuple[np.ndarray, StandardScaler]:
    cs_arr = panel[CSZ_COLS].to_numpy(dtype=np.float32)
    mac_arr = panel[MACRO_FEATURE_COLS].to_numpy(dtype=np.float32)
    mac_arr = np.nan_to_num(mac_arr, nan=0.0, posinf=0.0, neginf=0.0)
    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        # Fit macro scaler on unique dates so every date carries equal weight regardless of N_t
        dates_u = ~panel.index.get_level_values("date").duplicated(keep="first")
        scaler.fit(mac_arr[dates_u])
    mac_scaled = np.clip(scaler.transform(mac_arr), -4.0, 4.0).astype(np.float32)
    x_full = np.hstack([np.nan_to_num(cs_arr, nan=0.0), mac_scaled])
    return x_full, scaler


class T2A_GBDT_CSRank(BaseStrategy):
    """
    Tier 2A: Cross-Sectional Gradient Boosted Trees (XGBoost CUDA + LightGBM 24T + CatBoost GPU/CPU):
      - 39 leak-free cross-sectionally standardized + fold-scaled macro features (zero stock-IDs!).
      - Combines Huber regression on 20d/60d vol-normalized excess returns + LambdaRank cross-sectional ranking.
      - Bi-weekly hysteresis portfolio translation (`k_top`, `k_hold`) with macro/trend risk conditioning.
    """

    name = "T2A_GBDT_CSRank"
    tier = "Tier2"
    family = "ml_gbdt"
    apply_overlay = True

    def __init__(
        self,
        backend: str = "ensemble",
        max_depth: int = 4,
        n_estimators: int = 180,
        learning_rate: float = 0.035,
        reg_lambda: float = 20.0,
        min_child_samples: int = 250,
        colsample_bytree: float = 0.60,
        subsample: float = 0.75,
        w_horizon_20: float = 0.45,
        k_top: int = 16,
        k_hold: int = 26,
        target_vol: float = 0.115,
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        super().__init__(
            backend=backend,
            max_depth=max_depth,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            reg_lambda=reg_lambda,
            min_child_samples=min_child_samples,
            colsample_bytree=colsample_bytree,
            subsample=subsample,
            w_horizon_20=w_horizon_20,
            k_top=k_top,
            k_hold=k_hold,
            target_vol=target_vol,
            seed=seed,
        )
        if name:
            self.name = name
        self._scaler: StandardScaler | None = None
        self._models_20: list[Any] = []
        self._models_60: list[Any] = []

    def _fit_target_models(self, x_tr: np.ndarray, y_tr: np.ndarray, group_sizes: np.ndarray, rank_y: np.ndarray) -> list[tuple[str, Any]]:
        p = self.params
        backend = p["backend"]
        seed = int(p["seed"])
        depth = int(p["max_depth"])
        n_est = int(p["n_estimators"])
        lr = float(p["learning_rate"])
        reg_l2 = float(p["reg_lambda"])
        min_ch = int(p["min_child_samples"])
        col_sub = float(p["colsample_bytree"])
        sub = float(p["subsample"])

        fitted: list[tuple[str, Any]] = []

        if backend in ("xgb", "ensemble"):
            m_xgb = xgb.XGBRegressor(
                n_estimators=n_est,
                max_depth=depth,
                learning_rate=lr,
                reg_lambda=reg_l2,
                min_child_weight=float(min_ch),
                colsample_bytree=col_sub,
                subsample=sub,
                objective="reg:pseudohubererror",
                tree_method="hist",
                device="cuda",
                random_state=seed,
            )
            m_xgb.fit(x_tr, y_tr)
            fitted.append(("xgb_huber", m_xgb))

            # Cross-sectional LambdaRank / NDCG ranker on integer relevance buckets 0..4
            rel_int = np.clip(np.floor(rank_y * 5.0), 0, 4).astype(np.int32)
            m_rank = xgb.XGBRanker(
                n_estimators=max(80, n_est // 2),
                max_depth=min(4, depth),
                learning_rate=lr,
                reg_lambda=reg_l2,
                min_child_weight=float(min_ch),
                colsample_bytree=col_sub,
                subsample=sub,
                objective="rank:ndcg",
                tree_method="hist",
                device="cuda",
                random_state=seed + 1,
            )
            m_rank.fit(x_tr, rel_int, group=group_sizes)
            fitted.append(("xgb_rank", m_rank))

        if backend in ("lgb", "ensemble"):
            m_lgb = lgb.LGBMRegressor(
                n_estimators=n_est,
                max_depth=depth,
                num_leaves=(2**depth) - 1,
                learning_rate=lr,
                reg_lambda=reg_l2,
                min_child_samples=min_ch,
                colsample_bytree=col_sub,
                subsample=sub,
                subsample_freq=1,
                objective="huber",
                n_jobs=24,
                deterministic=True,
                random_state=seed,
                verbose=-1,
            )
            m_lgb.fit(x_tr, y_tr)
            fitted.append(("lgb_huber", m_lgb))

        if backend in ("cat", "ensemble"):
            from catboost import CatBoostRegressor

            use_gpu = _probe_catboost_gpu()
            cb_kwargs: dict[str, Any] = {
                "iterations": n_est,
                "depth": min(5, depth),
                "learning_rate": lr,
                "l2_leaf_reg": reg_l2,
                "loss_function": "Huber:delta=1.5",
                "random_seed": seed,
                "verbose": False,
            }
            if use_gpu:
                cb_kwargs["task_type"] = "GPU"
            else:
                cb_kwargs["task_type"] = "CPU"
                cb_kwargs["thread_count"] = 24
            m_cb = CatBoostRegressor(**cb_kwargs)
            m_cb.fit(x_tr, y_tr)
            fitted.append(("cat_huber", m_cb))

        return fitted

    def fit(self, train_panel: pd.DataFrame, macro_df: pd.DataFrame) -> None:
        sorted_panel = train_panel.sort_index()
        x_all, self._scaler = _extract_feature_matrix(sorted_panel, None, fit_scaler=True)

        # Fit 20d horizon models
        m20_mask = sorted_panel["y_vol_excess_20"].notna().to_numpy()
        sub20 = sorted_panel.iloc[np.where(m20_mask)[0]]
        x20 = x_all[m20_mask]
        y20 = np.clip(sub20["y_vol_excess_20"].to_numpy(dtype=np.float32), -3.0, 3.0)
        rk20 = sub20["y_cs_rank_20"].fillna(0.5).to_numpy(dtype=np.float32)
        grp20 = sub20.groupby(level="date").size().to_numpy(dtype=np.int32)
        self._models_20 = self._fit_target_models(x20, y20, grp20, rk20)

        # Fit 60d horizon models
        m60_mask = sorted_panel["y_vol_excess_60"].notna().to_numpy()
        if int(m60_mask.sum()) >= 500:
            sub60 = sorted_panel.iloc[np.where(m60_mask)[0]]
            x60 = x_all[m60_mask]
            y60 = np.clip(sub60["y_vol_excess_60"].to_numpy(dtype=np.float32), -3.0, 3.0)
            rk60 = sub60["y_cs_rank_60"].fillna(0.5).to_numpy(dtype=np.float32)
            grp60 = sub60.groupby(level="date").size().to_numpy(dtype=np.int32)
            self._models_60 = self._fit_target_models(x60, y60, grp60, rk60)
        else:
            self._models_60 = []

    def _predict_cs_rank_df(self, eval_panel: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        sorted_eval = eval_panel.sort_index()
        x_ev, _ = _extract_feature_matrix(sorted_eval, self._scaler, fit_scaler=False)

        def _avg_model_ranks(models: list[tuple[str, Any]]) -> pd.DataFrame:
            acc = np.zeros((len(dates), len(tickers)), dtype=np.float64)
            for _, mdl in models:
                if isinstance(mdl, (xgb.XGBRegressor, xgb.XGBRanker)):
                    # Predict cleanly via inplace_predict to avoid CPU->GPU DMatrix warning overhead
                    preds = mdl.get_booster().inplace_predict(x_ev)
                else:
                    preds = mdl.predict(x_ev)
                s_pred = pd.Series(preds, index=sorted_eval.index).unstack("ticker").reindex(index=dates, columns=tickers)
                acc += s_pred.rank(axis=1, pct=True).fillna(0.5).to_numpy(dtype=np.float64)
            acc /= max(1, len(models))
            return pd.DataFrame(acc, index=dates, columns=tickers)

        r20 = _avg_model_ranks(self._models_20)
        if self._models_60:
            r60 = _avg_model_ranks(self._models_60)
            w20 = float(self.params["w_horizon_20"])
            return w20 * r20 + (1.0 - w20) * r60
        return r20

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        t_len, n_sym = len(dates), len(tickers)

        score_df = self._predict_cs_rank_df(eval_panel)
        scores = score_df.to_numpy(dtype=np.float64)

        def _m(col: str) -> np.ndarray:
            return eval_panel[col].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        ac = _m("adj_close")
        ret_1d = np.zeros_like(ac)
        ret_1d[1:] = (ac[1:] / ac[:-1]) - 1.0

        dist200 = _m("dist_sma200")
        ret126 = _m("ret_126d")
        cum_rf126 = _m("cum_rf_126d")
        breadth = _m("ew56_breadth_200")[:, 0]
        vix = _m("vix_lvl_lag1")[:, 0]
        rv63 = np.maximum(0.06, _m("rv_63d"))
        gk20 = _m("gk_vol_20d")

        months = dates.month.to_numpy()
        dom = dates.day.to_numpy()
        k_top = int(self.params["k_top"])
        k_hold = int(self.params["k_hold"])
        tgt_vol = float(self.params["target_vol"])

        out = np.zeros((t_len, n_sym), dtype=np.float64)
        in_port = np.zeros(n_sym, dtype=np.int8)
        unit_w = np.zeros(n_sym, dtype=np.float64)
        cur_w = np.zeros(n_sym, dtype=np.float64)

        for t in range(t_len):
            is_new_month = (t == 0) or (months[t] != months[t - 1])
            is_mid_month = (t > 0) and (dom[t] >= 16) and (dom[t - 1] < 16)
            if is_new_month or is_mid_month:
                if breadth[t] >= 0.40:
                    elig = dist200[t] > -0.06
                else:
                    elig = (dist200[t] > 0.0) & (ret126[t] > cum_rf126[t])

                order = np.argsort(-scores[t])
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
                    inv_v = np.where(in_port == 1, (0.5 + scores[t]) / rv63[t], 0.0)
                    slot_scale = min(1.0, float(n_sel) / 10.0)
                    if breadth[t] < 0.25 and vix[t] > 30.0:
                        slot_scale *= 0.65
                    unit_w = (inv_v / inv_v.sum()) * slot_scale
                else:
                    unit_w = np.zeros(n_sym, dtype=np.float64)

            if is_new_month or is_mid_month or dates[t].day_of_week == 0:
                if float(unit_w.sum()) > 0.0:
                    r_win = ret_1d[max(1, t - 19) : t + 1] if t >= 15 else None
                    cur_w = _scale_weights_to_vol_target(unit_w, gk20[t], target_vol=tgt_vol, ret_window_20d=r_win)
                else:
                    cur_w = np.zeros(n_sym, dtype=np.float64)

            out[t] = cur_w

        return pd.DataFrame(out, index=dates, columns=tickers)


class T2B_MetaLabel_Filter(BaseStrategy):
    """
    Tier 2B: Triple-Barrier Meta-Labeling Filter on Tier 1 (`T1A` + `T1B`) Signals (López de Prado 2018):
      - Primary side proposed by union of `T1A_MR_TrendFilter` and `T1B_PeerCluster_RV`.
      - Secondary GPU XGBoost + 24T LightGBM classifier predicts P(triple-barrier net excess > +25 bps)
        with fold-internal Platt probability calibration.
      - Bet sizing scales candidate weight by `clip((p_hat - 0.50) / 0.25, 0, 1)` for `p_hat > prob_thresh`.
    """

    name = "T2B_MetaLabel_Filter"
    tier = "Tier2"
    family = "mean_reversion"
    apply_overlay = True

    def __init__(
        self,
        prob_thresh: float = 0.53,
        max_depth: int = 3,
        n_estimators: int = 140,
        learning_rate: float = 0.03,
        reg_lambda: float = 25.0,
        min_child_samples: int = 120,
        target_vol: float = 0.105,
        seed: int = 42,
        name: str | None = None,
    ) -> None:
        super().__init__(
            prob_thresh=prob_thresh,
            max_depth=max_depth,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            reg_lambda=reg_lambda,
            min_child_samples=min_child_samples,
            target_vol=target_vol,
            seed=seed,
        )
        if name:
            self.name = name
        self._t1a = T1A_MR_TrendFilter()
        self._t1b = T1B_PeerCluster_RV()
        self._scaler: StandardScaler | None = None
        self._xgb_clf: xgb.XGBClassifier | None = None
        self._lgb_clf: lgb.LGBMClassifier | None = None
        self._calibrator: LogisticRegression | None = None

    def _build_primary_and_meta_x(
        self,
        panel: pd.DataFrame,
        macro_df: pd.DataFrame,
        fit_scaler: bool = False,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
        sorted_p = panel.sort_index()
        dates = sorted_p.index.get_level_values("date").unique().sort_values()
        tickers = sorted_p.index.get_level_values("ticker").unique().sort_values().tolist()

        w_a = self._t1a.precompute_signals(sorted_p, macro_df).reindex(index=dates, columns=tickers)
        w_b = self._t1b.precompute_signals(sorted_p, macro_df).reindex(index=dates, columns=tickers)
        w_prim = (0.55 * w_a + 0.65 * w_b).clip(lower=0.0, upper=0.08)

        x_base, self._scaler = _extract_feature_matrix(sorted_p, self._scaler, fit_scaler=fit_scaler)
        s_a = w_a.stack().reindex(sorted_p.index).fillna(0.0).to_numpy(dtype=np.float32)
        s_b = w_b.stack().reindex(sorted_p.index).fillna(0.0).to_numpy(dtype=np.float32)
        s_p = w_prim.stack().reindex(sorted_p.index).fillna(0.0).to_numpy(dtype=np.float32)
        extra = np.column_stack([(s_a > 0).astype(np.float32), (s_b > 0).astype(np.float32), s_p * 12.5])
        x_meta = np.hstack([x_base, extra])
        return w_prim, w_a, w_b, x_meta

    def fit(self, train_panel: pd.DataFrame, macro_df: pd.DataFrame) -> None:
        sorted_tr = train_panel.sort_index()
        w_prim, _, _, x_meta = self._build_primary_and_meta_x(sorted_tr, macro_df, fit_scaler=True)
        prim_flat = w_prim.stack().reindex(sorted_tr.index).fillna(0.0).to_numpy()
        y_meta = sorted_tr["y_meta_20"].to_numpy(dtype=np.float64)

        cand_mask = (prim_flat > 1e-6) & np.isfinite(y_meta)
        x_c = x_meta[cand_mask]
        y_c = y_meta[cand_mask].astype(np.int32)

        p = self.params
        seed = int(p["seed"])
        # Chronological 82% / 18% split inside purged training fold for Platt probability calibration
        n_c = len(y_c)
        split_ix = int(n_c * 0.82)
        x_fit, y_fit = x_c[:split_ix], y_c[:split_ix]
        x_cal, y_cal = x_c[split_ix:], y_c[split_ix:]

        pos_rate = float(np.clip(y_fit.mean(), 0.1, 0.9))
        spw = (1.0 - pos_rate) / pos_rate

        self._xgb_clf = xgb.XGBClassifier(
            n_estimators=int(p["n_estimators"]),
            max_depth=int(p["max_depth"]),
            learning_rate=float(p["learning_rate"]),
            reg_lambda=float(p["reg_lambda"]),
            min_child_weight=float(p["min_child_samples"]),
            colsample_bytree=0.65,
            subsample=0.75,
            scale_pos_weight=spw,
            tree_method="hist",
            device="cuda",
            random_state=seed,
            eval_metric="logloss",
        )
        self._xgb_clf.fit(x_fit, y_fit)

        self._lgb_clf = lgb.LGBMClassifier(
            n_estimators=int(p["n_estimators"]),
            max_depth=int(p["max_depth"]),
            num_leaves=(2 ** int(p["max_depth"])) - 1,
            learning_rate=float(p["learning_rate"]),
            reg_lambda=float(p["reg_lambda"]),
            min_child_samples=int(p["min_child_samples"]),
            colsample_bytree=0.65,
            subsample=0.75,
            subsample_freq=1,
            class_weight="balanced",
            n_jobs=24,
            deterministic=True,
            random_state=seed,
            verbose=-1,
        )
        self._lgb_clf.fit(x_fit, y_fit)

        if len(y_cal) >= 50 and len(np.unique(y_cal)) == 2:
            raw_p_cal = 0.5 * (
                self._xgb_clf.predict_proba(x_cal)[:, 1] + self._lgb_clf.predict_proba(x_cal)[:, 1]
            )
            logits_cal = np.log(np.clip(raw_p_cal, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(raw_p_cal, 1e-5, 1.0 - 1e-5)))
            cal = LogisticRegression(C=1.0)
            cal.fit(logits_cal.reshape(-1, 1), y_cal)
            if float(cal.coef_[0, 0]) > 0.0:
                self._calibrator = cal
            else:
                self._calibrator = None
        else:
            self._calibrator = None

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        sorted_ev = eval_panel.sort_index()
        dates = sorted_ev.index.get_level_values("date").unique().sort_values()
        tickers = sorted_ev.index.get_level_values("ticker").unique().sort_values().tolist()
        t_len, n_sym = len(dates), len(tickers)

        w_prim_df, _, _, x_meta = self._build_primary_and_meta_x(sorted_ev, macro_df, fit_scaler=False)
        assert self._xgb_clf is not None and self._lgb_clf is not None

        p_xgb = self._xgb_clf.predict_proba(x_meta)[:, 1]
        p_lgb = self._lgb_clf.predict_proba(x_meta)[:, 1]
        raw_p = 0.5 * (p_xgb + p_lgb)
        if self._calibrator is not None:
            logits = np.log(np.clip(raw_p, 1e-5, 1.0 - 1e-5) / (1.0 - np.clip(raw_p, 1e-5, 1.0 - 1e-5)))
            cal_p = self._calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]
        else:
            cal_p = raw_p

        prob_mat = (
            pd.Series(cal_p, index=sorted_ev.index)
            .unstack("ticker")
            .reindex(index=dates, columns=tickers)
            .fillna(0.5)
            .to_numpy(dtype=np.float64)
        )
        w_prim = w_prim_df.to_numpy(dtype=np.float64)
        ac = eval_panel["adj_close"].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)
        ret_1d = np.zeros_like(ac)
        ret_1d[1:] = (ac[1:] / ac[:-1]) - 1.0
        gk20 = eval_panel["gk_vol_20d"].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        p_thresh = float(self.params["prob_thresh"])
        tgt_vol = float(self.params["target_vol"])

        out = np.zeros((t_len, n_sym), dtype=np.float64)
        active_scale = np.zeros(n_sym, dtype=np.float64)

        for t in range(t_len):
            for j in range(n_sym):
                if w_prim[t, j] <= 1e-8:
                    active_scale[j] = 0.0
                else:
                    if active_scale[j] == 0.0:
                        if prob_mat[t, j] > p_thresh:
                            active_scale[j] = float(np.clip((prob_mat[t, j] - 0.45) / 0.25, 0.35, 1.0))
            sized_w = w_prim[t] * active_scale
            r_win = ret_1d[max(1, t - 19) : t + 1] if t >= 15 else None
            out[t] = _scale_weights_to_vol_target(sized_w, gk20[t], target_vol=tgt_vol, ret_window_20d=r_win)

        return pd.DataFrame(out, index=dates, columns=tickers)


class WalkForwardStrategyContainer(BaseStrategy):
    """
    Wraps annually refitted ML/DL models (`{year: fitted_strategy}`) into a single stock-count-agnostic
    `BaseStrategy` that routes each trading session `t` strictly to the frozen model trained prior to `Jan 1`
    of `t.year` (with `H+1` purge buffer!). Supports zero-retraining inference on 56, 71, and 55-stock panels!
    """

    apply_overlay = True

    def __init__(
        self,
        name: str,
        tier: str,
        family: str,
        models_by_year: dict[int, BaseStrategy],
        params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(**(params or {}))
        self.name = name
        self.tier = tier
        self.family = family
        self.models_by_year = dict(sorted(models_by_year.items()))

    def _get_model_for_year(self, yr: int) -> BaseStrategy:
        if yr in self.models_by_year:
            return self.models_by_year[yr]
        # Fallback to latest prior available year strictly <= yr
        prior = [y for y in self.models_by_year if y <= yr]
        if not prior:
            raise KeyError(f"No pre-fitted WFO model available for year {yr}")
        return self.models_by_year[max(prior)]

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        min_oos_yr = min(self.models_by_year.keys())
        years = sorted(dates.year.unique())
        parts: list[pd.DataFrame] = []
        # Note: To preserve hysteresis across year boundaries cleanly, pass up to 30 trailing days of context
        for yr in years:
            yr_dates = dates[dates.year == yr]
            if int(yr) < min_oos_yr:
                parts.append(pd.DataFrame(0.0, index=yr_dates, columns=tickers))
                continue
            mdl = self._get_model_for_year(int(yr))
            first_dt = yr_dates[0]
            ctx_dates = dates[(dates < first_dt)][-30:]
            use_dates = ctx_dates.append(yr_dates) if len(ctx_dates) > 0 else yr_dates
            sub_p = eval_panel.loc[eval_panel.index.get_level_values("date").isin(use_dates)]
            sig_yr = mdl.precompute_signals(sub_p, macro_df.reindex(use_dates)).loc[yr_dates]
            parts.append(sig_yr)
        return pd.concat(parts, axis=0).reindex(dates)
