from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from good_game.features.pipeline import CROSS_SECTIONAL_FEATURE_COLS, MACRO_FEATURE_COLS
from good_game.strategies.base import BaseStrategy
from good_game.strategies.tier1_classic import _scale_weights_to_vol_target


CSZ_COLS = [f"{c}_csz" for c in CROSS_SECTIONAL_FEATURE_COLS]
ENSEMBLE_SEEDS = (42, 137, 256, 512, 1024)


def _set_torch_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


def _panel_to_3d_tensors(
    panel: pd.DataFrame,
    scaler: StandardScaler | None,
    fit_scaler: bool = False,
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex, list[str], np.ndarray, np.ndarray, StandardScaler]:
    """
    Convert `(date, ticker)` panel into contiguous 3D tensors:
      - `x_stock`: (T, N_t, 33) float32
      - `x_macro`: (T, 6) float32
      - `same_cluster`: (N_t, N_t) float32
      - `same_sector`: (N_t, N_t) float32
    """
    sorted_p = panel.sort_index()
    dates = sorted_p.index.get_level_values("date").unique().sort_values()
    tickers = sorted_p.index.get_level_values("ticker").unique().sort_values().tolist()
    t_len, n_sym = len(dates), len(tickers)

    full_mi = pd.MultiIndex.from_product([dates, tickers], names=["date", "ticker"])
    aligned = sorted_p.reindex(full_mi)

    cs_flat = np.nan_to_num(aligned[CSZ_COLS].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    x_stock = cs_flat.reshape(t_len, n_sym, len(CSZ_COLS))

    mac_raw = np.nan_to_num(
        aligned[MACRO_FEATURE_COLS].to_numpy(dtype=np.float32).reshape(t_len, n_sym, len(MACRO_FEATURE_COLS))[:, 0, :],
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        scaler.fit(mac_raw)
    x_macro = np.clip(scaler.transform(mac_raw), -4.0, 4.0).astype(np.float32)

    meta = sorted_p.groupby(level="ticker")[["peer_cluster", "gics_sector"]].first().reindex(tickers)
    c_arr = meta["peer_cluster"].astype(str).to_numpy()
    s_arr = meta["gics_sector"].astype(str).to_numpy()
    same_cluster = (c_arr[:, None] == c_arr[None, :]).astype(np.float32)
    same_sector = (s_arr[:, None] == s_arr[None, :]).astype(np.float32)

    return x_stock, x_macro, dates, tickers, same_cluster, same_sector, scaler


def _make_causal_windows(x_3d: torch.Tensor, seq_len: int = 60) -> torch.Tensor:
    """
    Given `x_3d` of shape `(T, N_t, F)` on GPU, build causal rolling windows `(T, N_t, seq_len, F)`
    where index `t` uses strictly `[max(0, t - seq_len + 1) .. t]` via left-padding row 0.
    """
    pad = x_3d[:1].expand(seq_len - 1, -1, -1)
    padded = torch.cat([pad, x_3d], dim=0)  # (T + seq_len - 1, N_t, F)
    # unfold along dim 0 produces (T, N_t, F, seq_len) -> permute to (T, N_t, seq_len, F)
    return padded.unfold(dimension=0, size=seq_len, step=1).permute(0, 1, 3, 2).contiguous()


class _CausalConv1dBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.35) -> None:
        super().__init__()
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B_flat, L, C)
        residual = x
        xt = x.transpose(1, 2)
        xt = F.pad(xt, (self.left_pad, 0))
        out = self.conv(xt).transpose(1, 2)
        out = self.drop(F.gelu(out))
        return self.norm(residual + out)


class _CompactTCNGRUNet(nn.Module):
    """Shared-weight 2-layer Causal Dilated TCN + 1-layer GRU (`< 45K` parameters, zero stock-IDs)."""

    def __init__(self, in_dim: int = 39, hidden_dim: int = 48, dropout: float = 0.35) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.tcn1 = _CausalConv1dBlock(hidden_dim, kernel_size=3, dilation=1, dropout=dropout)
        self.tcn2 = _CausalConv1dBlock(hidden_dim, kernel_size=3, dilation=2, dropout=dropout)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_win: torch.Tensor) -> torch.Tensor:
        # x_win: (B, N_t, L, F)
        b_sz, n_t, seq_l, f_dim = x_win.shape
        flat = x_win.reshape(b_sz * n_t, seq_l, f_dim)
        h = self.in_proj(flat)
        h = self.tcn1(h)
        h = self.tcn2(h)
        _, h_n = self.gru(h)  # (1, B*N_t, hidden_dim)
        scores = self.head(h_n.squeeze(0)).reshape(b_sz, n_t)
        return scores


class _PeerAttnPortfolioNet(nn.Module):
    """
    Market-Guided Peer-Graph Portfolio Transformer (`T3B_CrossStock_PeerAttn`, `< 60K` parameters):
      - Strictly free of stock-ID embeddings (permutation-equivariant across N_t = 55, 56, 71!).
      - Peer-cluster & GICS-sector biased multi-head cross-stock attention.
      - Macro-state gating + shared per-stock logit head + 1 scale-invariant `CASH_DTB3` logit -> (N_t + 1) Softmax!
    """

    def __init__(
        self,
        stock_dim: int = 33,
        macro_dim: int = 6,
        d_model: int = 48,
        n_heads: int = 4,
        dropout: float = 0.35,
        softmax_temp: float = 1.0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.softmax_temp = softmax_temp

        # 1. Shared per-stock 60-day temporal encoder
        self.in_proj = nn.Sequential(
            nn.Linear(stock_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.tcn = _CausalConv1dBlock(d_model, kernel_size=3, dilation=2, dropout=dropout)
        self.gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)

        # 2. Peer-cluster & sector-biased cross-sectional multi-head attention
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.bias_same_cluster = nn.Parameter(torch.full((n_heads,), 0.35))
        self.bias_same_sector = nn.Parameter(torch.full((n_heads,), 0.15))
        self.attn_drop = nn.Dropout(dropout)
        self.attn_norm = nn.LayerNorm(d_model)

        # 3. Macro-state gate + shared per-stock scalar head + 1 CASH_DTB3 scalar head
        self.macro_gate = nn.Sequential(
            nn.Linear(macro_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.Sigmoid(),
        )
        self.stock_logit_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )
        self.cash_logit_head = nn.Sequential(
            nn.Linear(macro_dim, 16),
            nn.SiLU(),
            nn.Linear(16, 1),
        )

    def forward(
        self,
        x_stock_win: torch.Tensor,
        x_macro: torch.Tensor,
        same_cluster_mask: torch.Tensor,
        same_sector_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x_stock_win: (B, N_t, L, 33), x_macro: (B, 6)
        b_sz, n_t, seq_l, f_s = x_stock_win.shape
        flat = x_stock_win.reshape(b_sz * n_t, seq_l, f_s)
        h = self.in_proj(flat)
        h = self.tcn(h)
        _, h_last = self.gru(h)
        tok = h_last.squeeze(0).reshape(b_sz, n_t, self.d_model)

        q = self.q_proj(tok).reshape(b_sz, n_t, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(tok).reshape(b_sz, n_t, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(tok).reshape(b_sz, n_t, self.n_heads, self.d_head).transpose(1, 2)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.d_head))
        peer_bias = (
            self.bias_same_cluster[None, :, None, None] * same_cluster_mask[None, None, :, :]
            + self.bias_same_sector[None, :, None, None] * same_sector_mask[None, None, :, :]
        )
        attn_probs = F.softmax(attn_logits + peer_bias, dim=-1)
        attn_probs = self.attn_drop(attn_probs)
        ctx = torch.matmul(attn_probs, v).transpose(1, 2).reshape(b_sz, n_t, self.d_model)
        tok = self.attn_norm(tok + self.out_proj(ctx))

        gate = self.macro_gate(x_macro).unsqueeze(1)  # (B, 1, d_model)
        gated_tok = tok * gate
        stock_logits = self.stock_logit_head(gated_tok).squeeze(-1)  # (B, N_t)

        # Scale-invariant cash logit across variable universe sizes N_t (55, 56, 71)
        cash_logit = self.cash_logit_head(x_macro) + math.log(max(1.0, float(n_t)) / 56.0)  # (B, 1)
        all_logits = torch.cat([stock_logits, cash_logit], dim=-1) / max(0.1, self.softmax_temp)
        probs = F.softmax(all_logits, dim=-1)

        # Smooth C^inf single-stock cap <= 8%: 0.08 * tanh(w / 0.08)
        w_eq = 0.08 * torch.tanh(probs[:, :n_t] / 0.08)
        w_cash = 1.0 - w_eq.sum(dim=-1)
        return w_eq, w_cash


class T3A_Compact_TCN_GRU(BaseStrategy):
    """
    Tier 3A: 5-Seed GPU Causal Dilated TCN + GRU Sequence Ranker (`< 45K` params/seed):
      - Trained with Cross-Sectional Pearson IC + Smooth L1 loss on 20d excess returns.
      - Strong AdamW weight decay (`>= 1e-2`), dropout (`>= 0.30`), cosine annealing, grad clip.
    """

    name = "T3A_Compact_TCN_GRU"
    tier = "Tier3"
    family = "dl_pytorch"
    apply_overlay = True

    def __init__(
        self,
        seq_len: int = 60,
        hidden_dim: int = 48,
        dropout: float = 0.35,
        lr: float = 1.5e-3,
        weight_decay: float = 2.5e-2,
        epochs: int = 18,
        batch_dates: int = 64,
        k_top: int = 16,
        k_hold: int = 26,
        target_vol: float = 0.115,
        seeds: tuple[int, ...] = ENSEMBLE_SEEDS,
        name: str | None = None,
    ) -> None:
        super().__init__(
            seq_len=seq_len,
            hidden_dim=hidden_dim,
            dropout=dropout,
            lr=lr,
            weight_decay=weight_decay,
            epochs=epochs,
            batch_dates=batch_dates,
            k_top=k_top,
            k_hold=k_hold,
            target_vol=target_vol,
            seeds=list(seeds),
        )
        if name:
            self.name = name
        self._scaler: StandardScaler | None = None
        self._state_dicts: list[dict[str, torch.Tensor]] = []
        self._param_count: int = 0

    def fit(self, train_panel: pd.DataFrame, macro_df: pd.DataFrame) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_s, x_m, dates, tickers, _, _, self._scaler = _panel_to_3d_tensors(train_panel, None, fit_scaler=True)

        y_df = train_panel["y_vol_excess_20"].unstack("ticker").reindex(index=dates, columns=tickers)
        valid_date_mask = y_df.notna().all(axis=1).to_numpy()
        y_mat = np.clip(np.nan_to_num(y_df.to_numpy(dtype=np.float32), nan=0.0), -3.0, 3.0)

        p = self.params
        seq_len = int(p["seq_len"])
        in_dim = x_s.shape[2] + x_m.shape[1]
        x_comb = np.concatenate([x_s, np.repeat(x_m[:, None, :], x_s.shape[1], axis=1)], axis=2)

        x_gpu = torch.tensor(x_comb, dtype=torch.float32, device=device)
        y_gpu = torch.tensor(y_mat, dtype=torch.float32, device=device)
        x_wins = _make_causal_windows(x_gpu, seq_len=seq_len)

        valid_indices = np.where(valid_date_mask & (np.arange(len(dates)) >= seq_len - 1))[0]
        self._state_dicts = []

        for seed in p["seeds"]:
            _set_torch_seed(int(seed))
            net = _CompactTCNGRUNet(
                in_dim=in_dim,
                hidden_dim=int(p["hidden_dim"]),
                dropout=float(p["dropout"]),
            ).to(device)
            self._param_count = count_parameters(net)
            assert self._param_count < 250_000, f"T3A exceeded 250K parameter cap: {self._param_count}"

            opt = torch.optim.AdamW(net.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(p["epochs"]))
            b_sz = int(p["batch_dates"])
            rng = np.random.default_rng(int(seed))

            net.train()
            for _ep in range(int(p["epochs"])):
                perm = rng.permutation(valid_indices)
                for start_i in range(0, len(perm), b_sz):
                    b_idx = perm[start_i : start_i + b_sz]
                    if len(b_idx) < 4:
                        continue
                    bx = x_wins[b_idx]
                    by = y_gpu[b_idx]
                    pred = net(bx)

                    # Cross-sectional Pearson IC loss per date + Huber stabilization
                    p_c = pred - pred.mean(dim=1, keepdim=True)
                    y_c = by - by.mean(dim=1, keepdim=True)
                    ic = (p_c * y_c).sum(dim=1) / (
                        torch.sqrt((p_c**2).sum(dim=1) * (y_c**2).sum(dim=1) + 1e-8)
                    )
                    loss = (1.0 - ic.mean()) + 0.30 * F.smooth_l1_loss(pred, by)

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sched.step()

            net.eval()
            self._state_dicts.append({k: v.detach().cpu() for k, v in net.state_dict().items()})

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_s, x_m, dates, tickers, _, _, _ = _panel_to_3d_tensors(eval_panel, self._scaler, fit_scaler=False)
        t_len, n_sym = len(dates), len(tickers)

        p = self.params
        seq_len = int(p["seq_len"])
        in_dim = x_s.shape[2] + x_m.shape[1]
        x_comb = np.concatenate([x_s, np.repeat(x_m[:, None, :], n_sym, axis=1)], axis=2)

        with torch.no_grad():
            x_gpu = torch.tensor(x_comb, dtype=torch.float32, device=device)
            x_wins = _make_causal_windows(x_gpu, seq_len=seq_len)
            rank_acc = np.zeros((t_len, n_sym), dtype=np.float64)

            net = _CompactTCNGRUNet(
                in_dim=in_dim,
                hidden_dim=int(p["hidden_dim"]),
                dropout=float(p["dropout"]),
            ).to(device)
            net.eval()

            for sd in self._state_dicts:
                net.load_state_dict(sd)
                preds_list: list[np.ndarray] = []
                for s_i in range(0, t_len, 256):
                    preds_list.append(net(x_wins[s_i : s_i + 256]).cpu().numpy())
                pred_mat = np.vstack(preds_list)
                rk = pd.DataFrame(pred_mat, index=dates, columns=tickers).rank(axis=1, pct=True).to_numpy(dtype=np.float64)
                rank_acc += rk
            scores = rank_acc / max(1, len(self._state_dicts))

        def _m(col: str) -> np.ndarray:
            return eval_panel[col].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        ac = _m("adj_close")
        ret_1d = np.zeros_like(ac)
        ret_1d[1:] = (ac[1:] / ac[:-1]) - 1.0
        dist200 = _m("dist_sma200")
        ret126 = _m("ret_126d")
        cum_rf126 = _m("cum_rf_126d")
        breadth = _m("ew56_breadth_200")[:, 0]
        rv63 = np.maximum(0.06, _m("rv_63d"))
        gk20 = _m("gk_vol_20d")

        months = dates.month.to_numpy()
        dom = dates.day.to_numpy()
        k_top = int(p["k_top"])
        k_hold = int(p["k_hold"])
        tgt_vol = float(p["target_vol"])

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
                    unit_w = (inv_v / inv_v.sum()) * slot_scale
                else:
                    unit_w = np.zeros(n_sym, dtype=np.float64)

            if is_new_month or is_mid_month:
                if float(unit_w.sum()) > 0.0:
                    r_win = ret_1d[max(1, t - 19) : t + 1] if t >= 15 else None
                    cur_w = _scale_weights_to_vol_target(unit_w, gk20[t], target_vol=tgt_vol, ret_window_20d=r_win)
                else:
                    cur_w = np.zeros(n_sym, dtype=np.float64)

            out[t] = cur_w

        return pd.DataFrame(out, index=dates, columns=tickers)


class T3B_CrossStock_PeerAttn(BaseStrategy):
    """
    Tier 3B: 5-Seed Market-Guided Peer-Graph Portfolio Transformer (`< 60K` params/seed):
      - Zero stock-ID embeddings; permutation-equivariant `(N_t + 1)` Softmax (generalizes zero-shot to 55, 56, 71 stocks!).
      - Directly optimizes Differentiable Sortino Ratio minus L1 Turnover & Herfindahl Concentration penalties!
    """

    name = "T3B_CrossStock_PeerAttn"
    tier = "Tier3"
    family = "dl_pytorch"
    apply_overlay = True

    def __init__(
        self,
        seq_len: int = 60,
        d_model: int = 48,
        n_heads: int = 4,
        dropout: float = 0.35,
        softmax_temp: float = 0.85,
        lr: float = 1.5e-3,
        weight_decay: float = 2.5e-2,
        lambda_turn: float = 0.25,
        lambda_conc: float = 0.50,
        epochs: int = 24,
        segment_len: int = 128,
        seeds: tuple[int, ...] = ENSEMBLE_SEEDS,
        name: str | None = None,
    ) -> None:
        super().__init__(
            seq_len=seq_len,
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            softmax_temp=softmax_temp,
            lr=lr,
            weight_decay=weight_decay,
            lambda_turn=lambda_turn,
            lambda_conc=lambda_conc,
            epochs=epochs,
            segment_len=segment_len,
            seeds=list(seeds),
        )
        if name:
            self.name = name
        self._scaler: StandardScaler | None = None
        self._state_dicts: list[dict[str, torch.Tensor]] = []
        self._param_count: int = 0

    def fit(self, train_panel: pd.DataFrame, macro_df: pd.DataFrame) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_s, x_m, dates, tickers, same_c, same_s, self._scaler = _panel_to_3d_tensors(
            train_panel, None, fit_scaler=True
        )
        t_len, n_sym = len(dates), len(tickers)

        # Open-to-open realized 1-day execution return for day t signal (`adj_open[t+2] / adj_open[t+1] - 1`)
        # Strictly drop final 2 rows of `train_panel` so training never looks past `train_panel` end!
        ao = train_panel["adj_open"].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float32)
        rf = macro_df["rf_daily"].reindex(dates).fillna(0.0).to_numpy(dtype=np.float32)

        r_oo = np.zeros((t_len, n_sym), dtype=np.float32)
        rf_next = np.zeros(t_len, dtype=np.float32)
        if t_len > 2:
            r_oo[:-2] = np.clip((ao[2:] / np.maximum(1e-6, ao[1:-1])) - 1.0, -0.35, 0.35)
            rf_next[:-2] = rf[2:]

        p = self.params
        seq_len = int(p["seq_len"])
        seg_len = int(p["segment_len"])
        usable_end = t_len - 2

        xs_gpu = torch.tensor(x_s, dtype=torch.float32, device=device)
        xm_gpu = torch.tensor(x_m, dtype=torch.float32, device=device)
        roo_gpu = torch.tensor(r_oo, dtype=torch.float32, device=device)
        rf_gpu = torch.tensor(rf_next, dtype=torch.float32, device=device)
        sc_gpu = torch.tensor(same_c, dtype=torch.float32, device=device)
        ss_gpu = torch.tensor(same_s, dtype=torch.float32, device=device)

        x_wins = _make_causal_windows(xs_gpu, seq_len=seq_len)

        # Contiguous chronological trajectory segments for exact sequential L1 turnover & Sortino gradient
        seg_starts = list(range(seq_len - 1, max(seq_len, usable_end - seg_len + 1), seg_len // 2))
        if not seg_starts:
            seg_starts = [max(0, seq_len - 1)]

        self._state_dicts = []
        lam_turn = float(p["lambda_turn"])
        lam_conc = float(p["lambda_conc"])

        for seed in p["seeds"]:
            _set_torch_seed(int(seed))
            net = _PeerAttnPortfolioNet(
                stock_dim=x_s.shape[2],
                macro_dim=x_m.shape[1],
                d_model=int(p["d_model"]),
                n_heads=int(p["n_heads"]),
                dropout=float(p["dropout"]),
                softmax_temp=float(p["softmax_temp"]),
            ).to(device)
            self._param_count = count_parameters(net)
            assert self._param_count < 250_000, f"T3B exceeded 250K parameter cap: {self._param_count}"

            opt = torch.optim.AdamW(net.parameters(), lr=float(p["lr"]), weight_decay=float(p["weight_decay"]))
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(p["epochs"]))
            rng = np.random.default_rng(int(seed))

            net.train()
            for _ep in range(int(p["epochs"])):
                order_s = rng.permutation(seg_starts)
                for s0 in order_s:
                    s1 = min(usable_end, int(s0) + seg_len)
                    if s1 - s0 < 20:
                        continue
                    w_eq, w_cash = net(x_wins[s0:s1], xm_gpu[s0:s1], sc_gpu, ss_gpu)

                    # L1 turnover across consecutive days in trajectory
                    dw_l1 = torch.abs(w_eq[1:] - w_eq[:-1]).sum(dim=1)
                    pad_dw = torch.cat([dw_l1[:1] * 0.0, dw_l1], dim=0)

                    port_gross = (w_eq * roo_gpu[s0:s1]).sum(dim=1) + w_cash * rf_gpu[s0:s1]
                    port_net = port_gross - 0.0005 * pad_dw
                    exc = port_net - rf_gpu[s0:s1]

                    downside = torch.sqrt(torch.mean(F.relu(-exc) ** 2) + 1e-7)
                    diff_sortino = (math.sqrt(252.0) * exc.mean()) / downside
                    conc_hhi = (w_eq**2).sum(dim=1).mean()

                    loss = -diff_sortino + lam_turn * dw_l1.mean() * 10.0 + lam_conc * conc_hhi

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                sched.step()

            net.eval()
            self._state_dicts.append({k: v.detach().cpu() for k, v in net.state_dict().items()})

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x_s, x_m, dates, tickers, same_c, same_s, _ = _panel_to_3d_tensors(
            eval_panel, self._scaler, fit_scaler=False
        )
        t_len, n_sym = len(dates), len(tickers)
        p = self.params
        seq_len = int(p["seq_len"])

        with torch.no_grad():
            xs_gpu = torch.tensor(x_s, dtype=torch.float32, device=device)
            xm_gpu = torch.tensor(x_m, dtype=torch.float32, device=device)
            sc_gpu = torch.tensor(same_c, dtype=torch.float32, device=device)
            ss_gpu = torch.tensor(same_s, dtype=torch.float32, device=device)
            x_wins = _make_causal_windows(xs_gpu, seq_len=seq_len)

            w_acc = np.zeros((t_len, n_sym), dtype=np.float64)
            net = _PeerAttnPortfolioNet(
                stock_dim=x_s.shape[2],
                macro_dim=x_m.shape[1],
                d_model=int(p["d_model"]),
                n_heads=int(p["n_heads"]),
                dropout=float(p["dropout"]),
                softmax_temp=float(p["softmax_temp"]),
            ).to(device)
            net.eval()

            for sd in self._state_dicts:
                net.load_state_dict(sd)
                parts: list[np.ndarray] = []
                for s_i in range(0, t_len, 256):
                    we, _ = net(x_wins[s_i : s_i + 256], xm_gpu[s_i : s_i + 256], sc_gpu, ss_gpu)
                    parts.append(we.cpu().numpy())
                w_acc += np.vstack(parts)
            w_mean = w_acc / max(1, len(self._state_dicts))

        # Sparsify to top-18 highest-conviction allocations on bi-weekly rebalance schedule to prevent diffuse micro-churn
        months = dates.month.to_numpy()
        dom = dates.day.to_numpy()
        ac = eval_panel["adj_close"].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)
        ret_1d = np.zeros_like(ac)
        ret_1d[1:] = (ac[1:] / ac[:-1]) - 1.0
        gk20 = eval_panel["gk_vol_20d"].unstack("ticker").reindex(index=dates, columns=tickers).to_numpy(dtype=np.float64)

        out = np.zeros((t_len, n_sym), dtype=np.float64)
        cur_w = np.zeros(n_sym, dtype=np.float64)

        for t in range(t_len):
            is_new_month = (t == 0) or (months[t] != months[t - 1])
            is_mid_month = (t > 0) and (dom[t] >= 16) and (dom[t - 1] < 16)
            if is_new_month or is_mid_month:
                row = w_mean[t].copy()
                nn_gross = float(row.sum())
                order = np.argsort(-row)
                keep = np.zeros(n_sym, dtype=np.float64)
                top_idx = order[:18]
                if row[top_idx].sum() > 1e-8:
                    # Preserve neural network's learned total equity vs CASH_DTB3 allocation!
                    keep[top_idx] = row[top_idx] * (nn_gross / row[top_idx].sum())
                r_win = ret_1d[max(1, t - 19) : t + 1] if t >= 15 else None
                cur_w = _scale_weights_to_vol_target(keep, gk20[t], target_vol=0.115, ret_window_20d=r_win)
            out[t] = cur_w

        return pd.DataFrame(out, index=dates, columns=tickers)


class SequenceWalkForwardContainer(BaseStrategy):
    """
    Walk-forward container passing 65 trailing sessions of causal history across annual Jan 1
    boundaries so 60-day sequence models (`T3A`, `T3B`) have 100% populated temporal windows
    on every OOS day across arbitrary universe sizes (`56`, `71`, `55`).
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
        prior = [y for y in self.models_by_year if y <= yr]
        if not prior:
            raise KeyError(f"No pre-fitted sequence WFO model for year {yr}")
        return self.models_by_year[max(prior)]

    def precompute_signals(self, eval_panel: pd.DataFrame, macro_df: pd.DataFrame) -> pd.DataFrame:
        dates = eval_panel.index.get_level_values("date").unique().sort_values()
        tickers = eval_panel.index.get_level_values("ticker").unique().sort_values().tolist()
        min_oos_yr = min(self.models_by_year.keys())
        years = sorted(dates.year.unique())
        parts: list[pd.DataFrame] = []
        for yr in years:
            yr_dates = dates[dates.year == yr]
            if int(yr) < min_oos_yr:
                # Warm-up context rows passed solely to populate 60-day rolling windows for `min_oos_yr`
                parts.append(pd.DataFrame(0.0, index=yr_dates, columns=tickers))
                continue
            mdl = self._get_model_for_year(int(yr))
            first_dt = yr_dates[0]
            ctx_dates = dates[dates < first_dt][-65:]
            use_dates = ctx_dates.append(yr_dates) if len(ctx_dates) > 0 else yr_dates
            sub_p = eval_panel.loc[eval_panel.index.get_level_values("date").isin(use_dates)]
            sig_yr = mdl.precompute_signals(sub_p, macro_df.reindex(use_dates)).loc[yr_dates]
            parts.append(sig_yr)
        return pd.concat(parts, axis=0).reindex(dates)
