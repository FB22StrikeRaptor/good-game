"""Append-only experiment registry, auto-updated leaderboard CSV, and plain-English catalog."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from good_game.config import EXPERIMENTS_DIR, RUNS_DIR


REGISTRY_JSONL = EXPERIMENTS_DIR / "registry.jsonl"
LEADERBOARD_CSV = EXPERIMENTS_DIR / "all_experiments_leaderboard.csv"
CATALOG_MD = EXPERIMENTS_DIR / "all_experiments_catalog.md"


def make_run_id(tier: str, strategy_name: str, split_name: str, config_dict: dict[str, Any]) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    cfg_bytes = json.dumps(config_dict, sort_keys=True, default=str).encode("utf-8")
    short_hash = hashlib.sha256(cfg_bytes).hexdigest()[:8]
    safe_strat = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in strategy_name)
    safe_split = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in split_name)
    safe_tier = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in tier)
    return f"{ts}_{safe_tier}_{safe_strat}_{safe_split}_{short_hash}"


def build_default_plain_english_conclusion(
    strategy_name: str,
    tier: str,
    split_name: str,
    role: str,
    metrics: dict[str, Any],
    tax_summary: dict[str, Any] | None,
    ibkr_summary: dict[str, Any] | None,
    notes: str = "",
) -> str:
    sr = metrics.get("sharpe", 0.0)
    sortino = metrics.get("sortino", 0.0)
    cagr = metrics.get("cagr", 0.0) * 100.0
    mdd = metrics.get("max_drawdown", 0.0) * 100.0
    uw_m = metrics.get("max_underwater_months", 0.0)
    upi = metrics.get("upi", 0.0)
    turn = metrics.get("annual_one_way_turnover", 0.0) * 100.0
    med_h = metrics.get("median_hold_days", 0.0)
    mean_h = metrics.get("mean_hold_days", 0.0)
    cash_pct = metrics.get("avg_cash_weight", 0.0) * 100.0

    ibkr_end = ibkr_summary.get("ending_nav_usd", 0.0) if ibkr_summary else 0.0
    ibkr_comm = ibkr_summary.get("total_commissions_usd", 0.0) if ibkr_summary else 0.0
    ibkr_div = ibkr_summary.get("total_dividends_usd", 0.0) if ibkr_summary else 0.0
    after_tax_sr = tax_summary.get("after_tax_sharpe", 0.0) if tax_summary else 0.0
    after_tax_cagr = (tax_summary.get("after_tax_cagr_post_liquidation", 0.0) * 100.0) if tax_summary else 0.0

    lines = [
        f"# Plain-English Experiment Conclusion — `{strategy_name}` (`{split_name}`)",
        "",
        f"- **Tier & Role:** `{tier}` | Role: `{role}`",
        f"- **Window Tested:** `{metrics.get('start_date', '')}` to `{metrics.get('end_date', '')}` ({metrics.get('years', 0):.2f} years, {metrics.get('trading_days', 0)} trading days)",
        "",
        "## 1. Plain-Language Bottom Line",
        f"- **Compound Annual Growth (CAGR):** **{cagr:.2f}%/yr** pre-tax (**{after_tax_cagr:.2f}%/yr** after US retail capital-gains & dividend taxes).",
        f"- **Sharpe Ratio (return earned above T-bills per unit of total bounce/volatility):** **{sr:.3f}** pre-tax (**{after_tax_sr:.3f}** after tax).",
        f"- **Sortino Ratio (return earned per unit of bad downside drops only):** **{sortino:.3f}**.",
        f"- **Ulcer Performance Index / UPI (excess return divided by depth-and-duration of underwater pain):** **{upi:.3f}**.",
        f"- **Worst Peak-to-Trough Drop (Max Drawdown):** **{mdd:.2f}%**, taking at most **{uw_m:.1f} months** ({metrics.get('max_underwater_days', 0)} trading days) to recover a prior peak.",
        f"- **Trading Pace & Anti-Scalping Check:** Median hold **{med_h:.1f} trading days**, mean hold **{mean_h:.1f} trading days**, one-way annual turnover **{turn:.1f}%/yr**, sitting **{cash_pct:.1f}%** on average in safe T-bill cash.",
        "",
        "## 2. Real $10,000.00 USD Interactive Brokers (`IBKR Pro Tiered + SHV Sweep`) Result",
        f"- Starting with **$10,000.00**, the account finished at **${ibkr_end:,.2f}** after collecting **${ibkr_div:,.2f}** in cash dividends and paying **${ibkr_comm:,.2f}** in exact Interactive Brokers commissions across **{ibkr_summary.get('total_orders', 0) if ibkr_summary else 0}** orders.",
    ]
    if notes:
        lines.extend(["", "## 3. Economic & Behavioral Takeaway", notes])
    lines.append("")
    return "\n".join(lines)


def persist_experiment_run(
    run_id: str,
    tier: str,
    strategy_name: str,
    split_name: str,
    role: str,
    config_dict: dict[str, Any],
    metrics_dict: dict[str, Any],
    equity_daily_df: pd.DataFrame,
    weights_daily_df: pd.DataFrame,
    trades_episodes_df: pd.DataFrame,
    yearly_10k_ibkr_df: pd.DataFrame,
    conclusion_md: str,
) -> Path:
    """
    Immediately flush a complete permanent experiment archive to disk and rebuild
    `registry.jsonl`, `all_experiments_leaderboard.csv`, and `all_experiments_catalog.md`.
    """
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "config.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(config_dict, fh, sort_keys=False)

    (run_dir / "metrics.json").write_text(json.dumps(metrics_dict, indent=2, default=str), encoding="utf-8")
    equity_daily_df.to_parquet(run_dir / "equity_daily.parquet")
    weights_daily_df.to_parquet(run_dir / "weights_daily.parquet")
    trades_episodes_df.to_csv(run_dir / "trades_episodes.csv", index=False)
    yearly_10k_ibkr_df.to_csv(run_dir / "yearly_10k_ibkr.csv", index=False)
    (run_dir / "conclusion.md").write_text(conclusion_md, encoding="utf-8")

    reg_entry = {
        "run_id": run_id,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "tier": tier,
        "strategy": strategy_name,
        "split": split_name,
        "role": role,
        "start_date": metrics_dict.get("start_date"),
        "end_date": metrics_dict.get("end_date"),
        "cagr": metrics_dict.get("cagr"),
        "sharpe": metrics_dict.get("sharpe"),
        "sortino": metrics_dict.get("sortino"),
        "calmar": metrics_dict.get("calmar"),
        "upi": metrics_dict.get("upi"),
        "max_drawdown": metrics_dict.get("max_drawdown"),
        "annual_turnover": metrics_dict.get("annual_one_way_turnover"),
        "median_hold_days": metrics_dict.get("median_hold_days"),
        "mean_hold_days": metrics_dict.get("mean_hold_days"),
        "closed_episodes": metrics_dict.get("closed_episodes"),
        "after_tax_cagr": metrics_dict.get("after_tax", {}).get("after_tax_cagr_post_liquidation"),
        "after_tax_sharpe": metrics_dict.get("after_tax", {}).get("after_tax_sharpe"),
        "ibkr_10k_ending_usd": metrics_dict.get("ibkr_10k", {}).get("ending_nav_usd"),
        "ibkr_10k_commissions_usd": metrics_dict.get("ibkr_10k", {}).get("total_commissions_usd"),
        "run_dir": f"experiments/runs/{run_id}",
    }

    with REGISTRY_JSONL.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(reg_entry, default=str) + "\n")

    refresh_leaderboard_and_catalog()
    return run_dir


def load_registry_df() -> pd.DataFrame:
    if not REGISTRY_JSONL.exists():
        return pd.DataFrame()
    rows = [
        json.loads(line)
        for line in REGISTRY_JSONL.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return pd.DataFrame(rows)


def refresh_leaderboard_and_catalog() -> None:
    df = load_registry_df()
    if df.empty:
        return
    df_sorted = df.sort_values(["split", "sharpe"], ascending=[True, False]).reset_index(drop=True)
    df_sorted.to_csv(LEADERBOARD_CSV, index=False)

    md_lines = [
        "# Permanent Experiment Catalog (`good-game` — Phase 2)",
        "",
        f"Total permanently archived runs: **{len(df)}** "
        f"(Benchmarks: **{int((df['role'] == 'benchmark').sum())}** | "
        f"Candidates: **{int((df['role'] == 'candidate').sum())}** | "
        f"Plateau Diagnostics: **{int((df['role'] == 'plateau_diagnostic').sum())}** | "
        f"Stress Tests: **{int((df['role'] == 'stress_test').sum())}**).",
        "",
        "| Run ID | Tier | Strategy | Split | Role | CAGR | Sharpe | Sortino | MaxDD | Turnover | Med Hold | $10k IBKR End | Folder |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in df.iterrows():
        cagr_s = f"{float(r['cagr']) * 100:.2f}%" if pd.notna(r.get("cagr")) else "N/A"
        sr_s = f"{float(r['sharpe']):.3f}" if pd.notna(r.get("sharpe")) else "N/A"
        so_s = f"{float(r['sortino']):.3f}" if pd.notna(r.get("sortino")) else "N/A"
        dd_s = f"{float(r['max_drawdown']) * 100:.2f}%" if pd.notna(r.get("max_drawdown")) else "N/A"
        tu_s = f"{float(r['annual_turnover']) * 100:.0f}%" if pd.notna(r.get("annual_turnover")) else "N/A"
        mh_s = f"{float(r['median_hold_days']):.1f}d" if pd.notna(r.get("median_hold_days")) else "N/A"
        ib_s = f"${float(r['ibkr_10k_ending_usd']):,.0f}" if pd.notna(r.get("ibkr_10k_ending_usd")) else "N/A"
        rdir = r["run_dir"]
        rid = r["run_id"]
        md_lines.append(
            f"| `{rid}` | `{r['tier']}` | `{r['strategy']}` | `{r['split']}` | `{r['role']}` | "
            f"{cagr_s} | {sr_s} | {so_s} | {dd_s} | {tu_s} | {mh_s} | {ib_s} | "
            f"[conclusion](runs/{rid}/conclusion.md) |"
        )
    md_lines.append("")
    CATALOG_MD.write_text("\n".join(md_lines), encoding="utf-8")
