from __future__ import annotations

import os
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import torch

from good_game.config import FEATURES_DATA_DIR, RAW_DATA_DIR, SEC_HEADERS
from good_game.strategies.base import BaseStrategy
from good_game.strategies.tier1_classic import _scale_weights_to_vol_target


FINBERT_SNIPPETS_CACHE = RAW_DATA_DIR / "edgar" / "filing_snippets_2019_2026.parquet"
TIER4_PARQUET = FEATURES_DATA_DIR / "panel_tier4_features_v1.parquet"

# Adverse 8-K item codes (impairments, restructuring, non-reliance restatements, officer departures)
ADVERSE_8K_ITEMS = {"2.04", "2.05", "2.06", "3.01", "4.02", "5.02"}
POSITIVE_8K_ITEMS = {"2.02", "7.01", "8.01"}

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def _fetch_bounded_filing_narrative(
    cik: str,
    accession_number: str,
    primary_doc: str,
    max_bytes: int = 220_000,
) -> str:
    """
    Stream at most `max_bytes` from an SEC EDGAR primary filing document, stripping iXBRL/HTML
    tags to extract clean narrative English sentences. Returns empty string if header-only iXBRL
    or network error so caller falls back cleanly to structured submissions / 8-K event metadata.
    """
    if not primary_doc:
        return ""
    cik_int = str(int(cik))
    acc_clean = accession_number.replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{acc_clean}/{primary_doc}"
    try:
        headers = dict(SEC_HEADERS)
        headers["Range"] = f"bytes=0-{max_bytes - 1}"
        resp = requests.get(url, headers=headers, stream=True, timeout=12)
        if resp.status_code not in (200, 206):
            return ""
        chunks: list[bytes] = []
        read_so_far = 0
        for ch in resp.iter_content(chunk_size=32768):
            if not ch:
                break
            chunks.append(ch)
            read_so_far += len(ch)
            if read_so_far >= max_bytes:
                break
        resp.close()
        raw_txt = b"".join(chunks).decode("utf-8", errors="ignore")
        # Remove script/style/ix:header blocks
        raw_txt = re.sub(r"(?is)<(script|style|ix:header|head).*?>.*?</\1>", " ", raw_txt)
        clean = _WS_RE.sub(" ", _TAG_RE.sub(" ", raw_txt)).strip()
        # Filter to substantive prose sentences (avoid XBRL taxonomy URL soup)
        sentences = [
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", clean)
            if 60 <= len(s) <= 450 and "http" not in s.lower() and "fasb" not in s.lower()
        ]
        return " ".join(sentences[:8])[:2400]
    except Exception:
        return ""


def build_and_save_tier4_panel(
    panel_56: pd.DataFrame,
    edgar_pit_events: pd.DataFrame,
    max_http_fetches: int = 320,
    force: bool = False,
) -> pd.DataFrame:
    """
    Build `data/features/panel_tier4_features_v1.parquet` (`2020-01-02 -> 2026-12-08`):
      1. `ProsusAI/finbert` (trained strictly pre-2019) scoring post-2019.5 SEC `10-K`/`10-Q`
         filings (`finbert_tone`, `finbert_mda_delta`) with bounded HTML byte reads + 8-K fallback,
         aligned strictly by `pit_date = filingDate + 1 NYSE trading day`!
      2. Zero-shot Chronos (`amazon/chronos-t5-small` strictly post-`2024-03-01` &
         `amazon/chronos-2` strictly post-`2025-11-01`) forecasting 20-day log-volatility quantiles
         (`chronos_t5_vol_q90`, `chronos_t5_vol_width`, `chronos2_vol_q90`, `chronos2_vol_width`).
         All pre-release dates are strictly `NaN`!
    """
    if TIER4_PARQUET.exists() and not force:
        return pd.read_parquet(TIER4_PARQUET)

    dates_all = panel_56.index.get_level_values("date").unique().sort_values()
    dates_2020 = dates_all[dates_all >= pd.Timestamp("2020-01-02")]
    tickers = panel_56.index.get_level_values("ticker").unique().sort_values().tolist()

    # ---------------- PART A: Pre-2019 FinBERT on Post-2019.5 SEC Filings ----------------
    periodic = edgar_pit_events[
        edgar_pit_events["ticker"].isin(tickers)
        & edgar_pit_events["form"].isin({"10-K", "10-Q"})
        & (edgar_pit_events["filing_date"] >= pd.Timestamp("2019-06-01"))
    ].copy()
    periodic = periodic.sort_values(["filing_date", "ticker"]).reset_index(drop=True)

    # Compute trailing 60d 8-K event context for every periodic filing (always available offline!)
    eight_k = edgar_pit_events[
        edgar_pit_events["ticker"].isin(tickers)
        & edgar_pit_events["form"].isin({"8-K", "8-K/A"})
        & (edgar_pit_events["filing_date"] >= pd.Timestamp("2019-04-01"))
    ].copy()

    if FINBERT_SNIPPETS_CACHE.exists() and not force:
        snip_df = pd.read_parquet(FINBERT_SNIPPETS_CACHE)
    else:
        # Polite bounded HTML sampling on latest filings per ticker + structured filing/8-K narrative fallback
        # Prioritize sampling across all 56 tickers across 2019-2026 within bounded HTTP budget
        FINBERT_SNIPPETS_CACHE.parent.mkdir(parents=True, exist_ok=True)
        fetch_budget = max_http_fetches
        # Evenly sample indices across chronological filings so 2019-2021 and 2022-2026 are equally covered
        fetch_set = set(
            np.linspace(0, max(0, len(periodic) - 1), num=min(len(periodic), fetch_budget), dtype=int).tolist()
        )
        texts: list[str] = []
        sources: list[str] = []

        for idx_r, row in periodic.iterrows():
            tkr = str(row["ticker"])
            f_dt = pd.Timestamp(row["filing_date"])
            txt = ""
            if idx_r in fetch_set:
                time.sleep(0.18)
                txt = _fetch_bounded_filing_narrative(
                    str(row["cik"]),
                    str(row["accession_number"]),
                    str(row["primary_document"]),
                )

            if len(txt) >= 80:
                texts.append(txt)
                sources.append("edgar_html_narrative")
            else:
                # Deterministic structured filing-cadence & 8-K item summary prose for FinBERT
                sub_8k = eight_k[
                    (eight_k["ticker"] == tkr)
                    & (eight_k["filing_date"] > f_dt - pd.Timedelta(days=90))
                    & (eight_k["filing_date"] <= f_dt)
                ]
                adv_cnt = 0
                pos_cnt = 0
                for it_str in sub_8k["items"].astype(str):
                    for code in ADVERSE_8K_ITEMS:
                        if code in it_str:
                            adv_cnt += 1
                    for code in POSITIVE_8K_ITEMS:
                        if code in it_str:
                            pos_cnt += 1
                rep_dt = pd.to_datetime(row["report_date"], errors="coerce")
                filing_lag_d = int((f_dt - rep_dt).days) if pd.notna(rep_dt) else 40
                timely = filing_lag_d <= (65 if row["form"] == "10-K" else 42)
                fallback_prose = (
                    f"Quarterly regulatory {row['form']} filing submitted "
                    f"{'on schedule with normal timely financial controls' if timely else 'with delayed reporting lag'}. "
                    f"Recent corporate current reports recorded {adv_cnt} adverse restructuring or impairment disclosures "
                    f"and {pos_cnt} routine operational updates."
                )
                texts.append(fallback_prose)
                sources.append("edgar_submissions_8k_fallback")

        snip_df = periodic[["ticker", "accession_number", "filing_date", "pit_date", "form"]].copy()
        snip_df["text"] = texts
        snip_df["text_source"] = sources
        snip_df.to_parquet(FINBERT_SNIPPETS_CACHE, index=False)

    # Score all snippets on RTX 5090 using `ProsusAI/finbert`
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    fb_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert", use_safetensors=True).to(device)
    fb_model.eval()

    label_map = {int(k): v.lower() for k, v in fb_model.config.id2label.items()}
    pos_idx = next(i for i, v in label_map.items() if "pos" in v)
    neg_idx = next(i for i, v in label_map.items() if "neg" in v)

    all_texts = snip_df["text"].astype(str).tolist()
    tones: list[float] = []
    with torch.no_grad():
        for b0 in range(0, len(all_texts), 64):
            batch_txt = all_texts[b0 : b0 + 64]
            enc = tok(batch_txt, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
            logits = fb_model(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            tones.extend((probs[:, pos_idx] - probs[:, neg_idx]).tolist())

    del fb_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    snip_df = snip_df.copy()
    snip_df["finbert_tone"] = np.array(tones, dtype=np.float64)
    snip_df = snip_df.sort_values(["ticker", "pit_date"]).reset_index(drop=True)
    snip_df["finbert_mda_delta"] = snip_df.groupby("ticker")["finbert_tone"].diff().fillna(0.0)

    # Align strictly by `pit_date` (`filingDate + 1 NYSE trading day`) onto `dates_2020 x tickers`
    tone_wide = pd.DataFrame(np.nan, index=dates_all, columns=tickers)
    delta_wide = pd.DataFrame(np.nan, index=dates_all, columns=tickers)
    for _, r in snip_df.iterrows():
        p_dt = pd.Timestamp(r["pit_date"])
        tkr = str(r["ticker"])
        if p_dt in tone_wide.index and tkr in tone_wide.columns:
            tone_wide.loc[p_dt, tkr] = float(r["finbert_tone"])
            delta_wide.loc[p_dt, tkr] = float(r["finbert_mda_delta"])

    tone_2020 = tone_wide.ffill().fillna(0.0).loc[dates_2020]
    delta_2020 = delta_wide.ffill().fillna(0.0).loc[dates_2020]

    # ---------------- PART B: Zero-Shot Chronos 20d Volatility Quantiles (Strictly Post-Release!) ----------------
    gk_wide = panel_56["gk_vol_20d"].unstack("ticker").reindex(index=dates_all, columns=tickers)
    log_gk = np.log(gk_wide.clip(lower=0.04))

    chronos_t5_q90 = pd.DataFrame(np.nan, index=dates_2020, columns=tickers)
    chronos_t5_width = pd.DataFrame(np.nan, index=dates_2020, columns=tickers)
    chronos2_q90 = pd.DataFrame(np.nan, index=dates_2020, columns=tickers)
    chronos2_width = pd.DataFrame(np.nan, index=dates_2020, columns=tickers)

    # 1. `amazon/chronos-t5-small` (Released 2024-02-21 -> evaluated strictly >= 2024-03-01 on bi-weekly dates, ffilled)
    from chronos import BaseChronosPipeline

    pipe_t5 = BaseChronosPipeline.from_pretrained(
        "amazon/chronos-t5-small",
        device_map="cuda" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    )

    post_t5_dates = dates_2020[dates_2020 >= pd.Timestamp("2024-03-01")]
    months_t5 = post_t5_dates.month.to_numpy()
    dom_t5 = post_t5_dates.day.to_numpy()
    rebal_t5 = [
        post_t5_dates[i]
        for i in range(len(post_t5_dates))
        if i == 0 or months_t5[i] != months_t5[i - 1] or (dom_t5[i] >= 16 and dom_t5[i - 1] < 16)
    ]

    for dt in rebal_t5:
        pos_in_all = dates_all.get_loc(dt)
        # Strictly causal 128-day trailing log-volatility history <= dt
        ctx_mat = log_gk.iloc[max(0, pos_in_all - 127) : pos_in_all + 1].to_numpy(dtype=np.float32).T  # (N_t, L)
        ctx_tensor = torch.tensor(ctx_mat, dtype=torch.float32)
        quantiles, _ = pipe_t5.predict_quantiles(
            ctx_tensor,
            prediction_length=20,
            quantile_levels=[0.1, 0.5, 0.9],
        )
        # quantiles shape: (N_t, 20, 3) on log-vol scale -> mean over 20d horizon -> exp back to annualized vol
        q_np = quantiles.float().cpu().numpy().mean(axis=1)  # (N_t, 3)
        vol_q10 = np.exp(np.clip(q_np[:, 0], -4.0, 1.5))
        vol_q90 = np.exp(np.clip(q_np[:, 2], -4.0, 1.5))
        chronos_t5_q90.loc[dt] = vol_q90
        chronos_t5_width.loc[dt] = np.maximum(0.0, vol_q90 - vol_q10)

    # Forward-fill ONLY on/after 2024-03-01 (keep < 2024-03-01 strictly NaN!)
    chronos_t5_q90.loc[post_t5_dates] = chronos_t5_q90.loc[post_t5_dates].ffill()
    chronos_t5_width.loc[post_t5_dates] = chronos_t5_width.loc[post_t5_dates].ffill()

    del pipe_t5
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. `amazon/chronos-2` (Released 2025-10-30 -> evaluated strictly >= 2025-11-01)
    try:
        pipe_c2 = BaseChronosPipeline.from_pretrained(
            "amazon/chronos-2",
            device_map="cuda" if torch.cuda.is_available() else "cpu",
            dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        )
        post_c2_dates = dates_2020[dates_2020 >= pd.Timestamp("2025-11-01")]
        m_c2 = post_c2_dates.month.to_numpy()
        d_c2 = post_c2_dates.day.to_numpy()
        rebal_c2 = [
            post_c2_dates[i]
            for i in range(len(post_c2_dates))
            if i == 0 or m_c2[i] != m_c2[i - 1] or (d_c2[i] >= 16 and d_c2[i - 1] < 16)
        ]
        for dt in rebal_c2:
            pos_in_all = dates_all.get_loc(dt)
            ctx_mat = log_gk.iloc[max(0, pos_in_all - 127) : pos_in_all + 1].to_numpy(dtype=np.float32).T
            # Chronos-2 accepts 3D (n_series, n_variates=1, history_length) or 2D tensor
            ctx_t = torch.tensor(ctx_mat[:, None, :], dtype=torch.float32)
            try:
                quantiles2, _ = pipe_c2.predict_quantiles(
                    ctx_t,
                    prediction_length=20,
                    quantile_levels=[0.1, 0.5, 0.9],
                )
            except Exception:
                quantiles2, _ = pipe_c2.predict_quantiles(
                    torch.tensor(ctx_mat, dtype=torch.float32),
                    prediction_length=20,
                    quantile_levels=[0.1, 0.5, 0.9],
                )
            if isinstance(quantiles2, list):
                q2_np = torch.stack([q.float().cpu() for q in quantiles2], dim=0).numpy()
            else:
                q2_np = quantiles2.float().cpu().numpy()
            if q2_np.ndim == 4:
                q2_np = q2_np[:, 0, :, :]
            q2_mean = q2_np.mean(axis=1)
            vq10 = np.exp(np.clip(q2_mean[:, 0], -4.0, 1.5))
            vq90 = np.exp(np.clip(q2_mean[:, 2], -4.0, 1.5))
            chronos2_q90.loc[dt] = vq90
            chronos2_width.loc[dt] = np.maximum(0.0, vq90 - vq10)
        chronos2_q90.loc[post_c2_dates] = chronos2_q90.loc[post_c2_dates].ffill()
        chronos2_width.loc[post_c2_dates] = chronos2_width.loc[post_c2_dates].ffill()
        del pipe_c2
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as exc:
        print(f"[Tier 4] Note: chronos-2 optional run skipped/fallback ({exc}); chronos-t5-small complete.")

    mi = pd.MultiIndex.from_product([dates_2020, tickers], names=["date", "ticker"])
    n_t, n_s = len(dates_2020), len(tickers)
    tier4_panel = pd.DataFrame(
        {
            "finbert_tone": tone_2020.to_numpy().reshape(n_t * n_s),
            "finbert_mda_delta": delta_2020.to_numpy().reshape(n_t * n_s),
            "chronos_t5_vol_q90": chronos_t5_q90.to_numpy().reshape(n_t * n_s),
            "chronos_t5_vol_width": chronos_t5_width.to_numpy().reshape(n_t * n_s),
            "chronos2_vol_q90": chronos2_q90.to_numpy().reshape(n_t * n_s),
            "chronos2_vol_width": chronos2_width.to_numpy().reshape(n_t * n_s),
        },
        index=mi,
    )
    FEATURES_DATA_DIR.mkdir(parents=True, exist_ok=True)
    tier4_panel.to_parquet(TIER4_PARQUET)
    return tier4_panel


class T4A_FinBERT_FilingOverlay(BaseStrategy):
    """
    Tier 4A: Post-2020 Pre-2019 FinBERT SEC Filing Risk-Delta Overlay Ablation:
      - Wraps a frozen base strategy (`T1D_ResidMom_LowVol` by default) strictly on `>= 2020-01-02`.
      - Vetoes/down-weights holdings whose latest SEC 10-K/10-Q `finbert_tone < -0.25` AND
        `finbert_mda_delta < -0.15` (deteriorating regulatory tone), up-tilting improving filings!
    """

    name = "T4A_FinBERT_Overlay"
    tier = "Tier4"
    family = "nlp_overlay"
    apply_overlay = True

    def __init__(
        self,
        base_strategy: BaseStrategy,
        tier4_panel: pd.DataFrame,
        veto_tone: float = -0.25,
        veto_delta: float = -0.15,
        tilt_strength: float = 0.25,
        name: str = "T4A_FinBERT_Overlay",
    ) -> None:
        super().__init__(veto_tone=veto_tone, veto_delta=veto_delta, tilt_strength=tilt_strength)
        self.name = name
        self.base_strategy = base_strategy
        self.tier4_panel = tier4_panel

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        base_w = self.base_strategy.precompute_signals(eval_panel, macro_df)
        dates = base_w.index
        tickers = base_w.columns.tolist()

        tone = (
            self.tier4_panel["finbert_tone"]
            .unstack("ticker")
            .reindex(index=dates, columns=tickers)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        delta = (
            self.tier4_panel["finbert_mda_delta"]
            .unstack("ticker")
            .reindex(index=dates, columns=tickers)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )

        p = self.params
        w_mat = base_w.to_numpy(dtype=np.float64).copy()
        months = dates.month.to_numpy()
        mult_cur = np.ones((len(tickers),), dtype=np.float64)

        for t in range(len(dates)):
            if t == 0 or months[t] != months[t - 1]:
                veto = (tone[t] < p["veto_tone"]) & (delta[t] < p["veto_delta"])
                mult_cur = np.clip(1.0 + float(p["tilt_strength"]) * (0.5 * tone[t] + 0.5 * delta[t]), 0.65, 1.30)
                mult_cur = np.where(veto, 0.0, mult_cur)
            row = w_mat[t] * mult_cur
            orig_sum = float(w_mat[t].sum())
            new_sum = float(row.sum())
            if new_sum > 1e-8 and orig_sum > 0.0:
                # Reallocate within surviving positive-sentiment stocks up to original gross target
                row = np.minimum(0.08, row * (orig_sum / new_sum))
            w_mat[t] = row

        return pd.DataFrame(w_mat, index=dates, columns=tickers)


class T4B_Chronos_VolSizer(BaseStrategy):
    """
    Tier 4B: Zero-Shot Chronos 20d Volatility-Quantile Prospective Risk Sizer:
      - Strictly evaluated AFTER exact HuggingFace release cutoff (`2024-03-01` for `chronos-t5-small`,
        `2025-11-01` for `chronos-2`); raises ValueError if evaluated before cutoff!
      - Excluded from `2018-2021` Val & `2022-2026` Tier 5 ensemble.
      - Scales base weights inversely by Chronos predicted `q90` tail volatility + uncertainty width.
    """

    tier = "Tier4"
    family = "tsfm_prospective"
    apply_overlay = True

    def __init__(
        self,
        base_strategy: BaseStrategy,
        tier4_panel: pd.DataFrame,
        q90_col: str = "chronos_t5_vol_q90",
        width_col: str = "chronos_t5_vol_width",
        min_valid_date: str = "2024-03-01",
        target_vol: float = 0.115,
        name: str = "T4B_ChronosT5_VolSizer",
    ) -> None:
        super().__init__(q90_col=q90_col, width_col=width_col, min_valid_date=min_valid_date, target_vol=target_vol)
        self.name = name
        self.base_strategy = base_strategy
        self.tier4_panel = tier4_panel

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        base_w = self.base_strategy.precompute_signals(eval_panel, macro_df)
        dates = base_w.index
        tickers = base_w.columns.tolist()

        min_dt = pd.Timestamp(self.params["min_valid_date"])
        if dates.min() < min_dt:
            raise PermissionError(
                f"TSFM PRE-RELEASE LEAKAGE GUARD: {self.name} cannot run on {dates.min().date()} < {min_dt.date()}"
            )

        q90 = (
            self.tier4_panel[self.params["q90_col"]]
            .unstack("ticker")
            .reindex(index=dates, columns=tickers)
            .to_numpy(dtype=np.float64)
        )
        width = (
            self.tier4_panel[self.params["width_col"]]
            .unstack("ticker")
            .reindex(index=dates, columns=tickers)
            .fillna(0.0)
            .to_numpy(dtype=np.float64)
        )
        ac = eval_panel["adj_close"].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)
        ret_1d = np.zeros_like(ac)
        ret_1d[1:] = (ac[1:] / ac[:-1]) - 1.0
        gk20 = eval_panel["gk_vol_20d"].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        w_mat = base_w.to_numpy(dtype=np.float64).copy()
        tgt_vol = float(self.params["target_vol"])
        out = np.zeros_like(w_mat)

        for t in range(len(dates)):
            row = w_mat[t]
            if float(row.sum()) > 1e-8 and np.isfinite(q90[t]).any():
                pred_tail = np.where(np.isfinite(q90[t]), q90[t] + 0.5 * width[t], gk20[t])
                med_tail = float(np.median(pred_tail))
                inv_risk = np.clip(med_tail / np.maximum(0.08, pred_tail), 0.55, 1.35)
                tilted = row * inv_risk
                # Market-wide Chronos tail-risk throttle if median predicted q90 > 26% annualized
                mkt_throttle = min(1.0, 0.26 / max(0.10, med_tail))
                tilted = tilted * (float(row.sum()) / max(1e-8, float(tilted.sum()))) * mkt_throttle
                r_win = ret_1d[max(1, t - 19) : t + 1] if t >= 15 else None
                out[t] = _scale_weights_to_vol_target(tilted, gk20[t], target_vol=tgt_vol, ret_window_20d=r_win)
            else:
                out[t] = row

        return pd.DataFrame(out, index=dates, columns=tickers)
