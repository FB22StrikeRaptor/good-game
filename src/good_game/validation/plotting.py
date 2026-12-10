"""Publication-grade visual diagnostic charts saved under `reports/figures/`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 150,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
    }
)


def plot_10k_ibkr_account_growth(
    wfo_curves: dict[str, pd.Series],
    oos_curves: dict[str, pd.Series],
    ibkr_modes_oos: dict[str, float],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))

    # Panel A: Full WFO 2008-2026 ($10,000 start)
    ax = axes[0]
    for label, s in wfo_curves.items():
        lw = 2.4 if "Tier 5" in label or "Champion" in label else 1.5
        ax.plot(s.index, s.to_numpy(), label=f"{label} (${s.iloc[-1]:,.0f})", linewidth=lw)
    ax.axvline(pd.Timestamp("2022-01-03"), color="crimson", linestyle="--", alpha=0.7, label="Final-OOS Unlock (2022)")
    ax.set_title("A. $10,000 IBKR Pro Growth (Full WFO 2008–2026)")
    ax.set_ylabel("Account Value ($ USD)")
    ax.legend(loc="upper left", fontsize=8.2)

    # Panel B: Fresh $10,000 on Vaulted Final-OOS (2022-2026)
    ax = axes[1]
    for label, s in oos_curves.items():
        lw = 2.4 if "Tier 5" in label or "Champion" in label else 1.5
        ax.plot(s.index, s.to_numpy(), label=f"{label} (${s.iloc[-1]:,.0f})", linewidth=lw)
    ax.set_title("B. Fresh $10,000 IBKR Pro on Final-OOS (2022–2026)")
    ax.set_ylabel("Account Value ($ USD)")
    ax.legend(loc="upper left", fontsize=8.2)

    # Panel C: IBKR Execution & Cash Plan Impact on Fresh $10k (2022-2026)
    ax = axes[2]
    names = list(ibkr_modes_oos.keys())
    vals = [ibkr_modes_oos[k] for k in names]
    colors = ["#1b7837", "#5aae61", "#d95f02", "#7570b3"][: len(names)]
    bars = ax.barh(names, vals, color=colors, edgecolor="black", alpha=0.88)
    ax.axvline(10000.0, color="gray", linestyle=":", linewidth=1.2)
    for bar, v in zip(bars, vals):
        ax.text(v + 80, bar.get_y() + bar.get_height() / 2, f"${v:,.0f}", va="center", fontsize=8.8, fontweight="bold")
    ax.set_xlim(0, max(vals) * 1.18)
    ax.set_title("C. IBKR Fee & Cash-Sweep Plan Comparison (2022–2026)")
    ax.set_xlabel("Ending $10k Account Value ($ USD)")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_equity_curves_vs_buy_and_hold(
    pretax_wfo: dict[str, pd.Series],
    aftertax_wfo: dict[str, pd.Series],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))

    for ax, data_map, title in [
        (axes[0], pretax_wfo, "A. Pre-Tax / IRA $100k Total-Return Growth (2008–2026, Log Scale)"),
        (axes[1], aftertax_wfo, "B. Taxable Retail $100k Growth After STCG/LTCG/Div Taxes (2008–2026)"),
    ]:
        for lbl, s in data_map.items():
            lw = 2.4 if "Tier 5" in lbl or "Champion" in lbl else 1.5
            ax.plot(s.index, s.to_numpy(), label=f"{lbl} (${s.iloc[-1]:,.0f})", linewidth=lw)
        ax.axvspan(pd.Timestamp("2022-01-03"), s.index[-1], color="gold", alpha=0.12, label="Vaulted Final-OOS")
        ax.set_yscale("log")
        ax.set_title(title)
        ax.set_ylabel("Portfolio Value ($ USD, log scale)")
        ax.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_underwater_drawdowns(
    ibkr_10k_series_map: dict[str, pd.Series],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(14.5, 6.8), sharex=True)

    for lbl, nav_s in ibkr_10k_series_map.items():
        peak = nav_s.cummax()
        dd_pct = (nav_s / peak - 1.0) * 100.0
        dd_usd = nav_s - peak
        lw = 2.1 if "Tier 5" in lbl or "Champion" in lbl else 1.3
        axes[0].plot(nav_s.index, dd_pct.to_numpy(), label=f"{lbl} (Worst: {dd_pct.min():.1f}%)", linewidth=lw)
        axes[1].plot(nav_s.index, dd_usd.to_numpy(), label=f"{lbl} (Worst: -${abs(dd_usd.min()):,.0f})", linewidth=lw)

    axes[0].axvline(pd.Timestamp("2022-01-03"), color="crimson", linestyle="--", alpha=0.7)
    axes[1].axvline(pd.Timestamp("2022-01-03"), color="crimson", linestyle="--", alpha=0.7)
    axes[0].set_title("A. Underwater Percentage Drawdown (%) — 2008 to 2026")
    axes[0].set_ylabel("Drawdown (%)")
    axes[0].legend(loc="lower left", fontsize=8.5)

    axes[1].set_title("B. Underwater Dollar Drawdown ($ USD on Initial $10,000 IBKR Account)")
    axes[1].set_ylabel("Dollar Drop from Peak ($ USD)")
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_sleeve_correlation_matrix(returns_df: pd.DataFrame, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    corr = returns_df.corr()
    fig, ax = plt.subplots(figsize=(8.5, 6.8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-0.2,
        vmax=1.0,
        square=True,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Pairwise Daily Excess-Return Correlation Across Strategy Sleeves (2008–2021)")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_parameter_stability_heatmaps(plateau_grids: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(plateau_grids.keys())[:4]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5))
    flat_axes = axes.flatten()

    for idx_k, k in enumerate(keys):
        g = plateau_grids[k]
        mat = np.array(g["sharpe_matrix"], dtype=np.float64)
        ax = flat_axes[idx_k]
        sns.heatmap(
            mat,
            annot=True,
            fmt=".3f",
            xticklabels=[str(v) for v in g["col_values"]],
            yticklabels=[str(v) for v in g["row_values"]],
            cmap="YlGnBu",
            vmin=max(0.0, float(mat.min()) - 0.10),
            vmax=float(mat.max()) + 0.05,
            ax=ax,
        )
        ret_p = g["min_retention_vs_center"] * 100.0
        ax.set_title(f"{k}\n(Min Neighbor Retention: {ret_p:.1f}%)")
        ax.set_xlabel(g["col_param"])
        ax.set_ylabel(g["row_param"])

    fig.suptitle("+-20% Parameter-Plateau Sensitivity Heatmaps (Validation Sharpe)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_cost_and_delay_sensitivity(
    cost_sweep_wfo: dict[str, Any],
    cost_sweep_oos: dict[str, Any],
    delay_summary: dict[str, float],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.0))

    # Panel A: Cost sweep 0-25 bps
    ax = axes[0]
    bps_w = [r["rt_cost_bps"] for r in cost_sweep_wfo["grid"]]
    sr_w = [r["sharpe"] for r in cost_sweep_wfo["grid"]]
    bps_o = [r["rt_cost_bps"] for r in cost_sweep_oos["grid"]]
    sr_o = [r["sharpe"] for r in cost_sweep_oos["grid"]]

    ax.plot(bps_w, sr_w, marker="o", linewidth=2.2, label="Champion Full WFO (2008–2026)")
    ax.plot(bps_o, sr_o, marker="s", linewidth=2.2, label="Champion Final-OOS (2022–2026)")
    ax.axhline(cost_sweep_wfo["ew56_sharpe_ref"], color="tab:blue", linestyle="--", alpha=0.6, label="EW_56 Full WFO Hurdle")
    ax.axhline(cost_sweep_oos["ew56_sharpe_ref"], color="tab:orange", linestyle="--", alpha=0.6, label="EW_56 Final-OOS Hurdle")
    ax.set_title("A. Net Sharpe Across 0–25 bps Round-Trip Transaction Cost")
    ax.set_xlabel("Round-Trip Friction (bps)")
    ax.set_ylabel("Annualized Net Sharpe Ratio")
    ax.legend(loc="best", fontsize=8.5)

    # Panel B: t+1 Open vs t+2 Open Full-Day Latency Delay
    ax = axes[1]
    labels = ["Full WFO\n(t+1 Open)", "Full WFO\n(t+2 Delay)", "Final-OOS\n(t+1 Open)", "Final-OOS\n(t+2 Delay)"]
    vals = [
        delay_summary["wfo_t1_sharpe"],
        delay_summary["wfo_t2_sharpe"],
        delay_summary["oos_t1_sharpe"],
        delay_summary["oos_t2_sharpe"],
    ]
    cols = ["#1f78b4", "#a6cee3", "#33a02c", "#b2df8a"]
    bars = ax.bar(labels, vals, color=cols, edgecolor="black", width=0.55)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_title("B. Zero-Ping Latency Check: Next-Open (t+1) vs. 1-Day Delayed (t+2)")
    ax.set_ylabel("Annualized Net Sharpe Ratio")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
