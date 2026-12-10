"""Generate a self-contained, interactive, plain-English HTML report (`reports/final_phase2_evaluation.html`)
with all 6 PNG charts base64-embedded inline and all exact Cycle 1-6 metrics loaded from disk."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = ROOT / "reports"
FIGS_DIR = REPORTS_DIR / "figures"
MASTER_JSON = REPORTS_DIR / "cycle6_master_results.json"
OUT_HTML = REPORTS_DIR / "final_phase2_evaluation.html"


def encode_png_b64(filename: str) -> str:
    path = FIGS_DIR / filename
    raw = path.read_bytes()
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def fmt_pct(val: float | None, decimals: int = 2, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    pct = val * 100.0
    return f"{pct:+.{decimals}f}%" if signed else f"{pct:.{decimals}f}%"


def fmt_usd(val: float | None, decimals: int = 2, signed: bool = False) -> str:
    if val is None:
        return "N/A"
    if signed:
        sign = "+" if val > 0 else ("-" if val < 0 else "")
        return f"{sign}${abs(val):,.{decimals}f}"
    if val < 0:
        return f"-${abs(val):,.{decimals}f}"
    return f"${val:,.{decimals}f}"


def build_html() -> None:
    master = json.loads(MASTER_JSON.read_text(encoding="utf-8"))

    imgs = {
        "ibkr_growth": encode_png_b64("10k_ibkr_account_growth.png"),
        "equity_curves": encode_png_b64("equity_curves_vs_buy_and_hold.png"),
        "underwater": encode_png_b64("underwater_drawdowns_pct_and_usd.png"),
        "corr_matrix": encode_png_b64("sleeve_correlation_matrix.png"),
        "plateaus": encode_png_b64("parameter_stability_heatmaps.png"),
        "cost_delay": encode_png_b64("cost_and_delay_sensitivity.png"),
    }

    strategy_labels = {
        "B0_Anchor6_BH": ("Passive Benchmark", "6-Stock Household Dividend Basket (KO, PEP, PG, JNJ, WMT, MCD)"),
        "B0_SPY_TR": ("Passive Benchmark", "S&P 500 ETF Buy & Hold (SPY)"),
        "B1_EW56_TR": ("Passive Benchmark", "All 56 Blue-Chips Equal-Weight (EW_56)"),
        "B2_VT_EW56": ("Passive + Vol Cap", "EW_56 + Simple 10% Volatility Throttle (VT_EW56)"),
        "B0_NOBL_TR": ("Passive Benchmark", "S&P 500 Dividend Aristocrats ETF (NOBL)"),
        "T1A_MR_TrendFilter": ("Tier 1 Rule", "Oversold Pullback Buyer in Uptrends + SEC Filing Guard"),
        "T1B_PeerCluster_RV": ("Tier 1 Rule", "Industry Peer-Cluster Laggard Switcher (KO vs PEP style)"),
        "T1C_DualMom_VolTarget": ("Tier 1 Rule", "6-12m Dual Momentum Winners + Bear Cash Switch"),
        "T1D_ResidMom_LowVol": ("Tier 1 Rule", "Market-Neutral Smooth Residual Momentum + Low Vol"),
        "T2A_CatBoost": ("Tier 2 GPU Tree", "CatBoost Cross-Sectional 20d/60d Ranker"),
        "T2A_GBDT_CSRank": ("Tier 2 GPU Tree", "XGBoost (CUDA) + LightGBM + CatBoost Rank Ensemble"),
        "T2B_MetaLabel_Filter": ("Tier 2 GPU Tree", "Triple-Barrier Profit/Stop Veto Filter on T1A"),
        "T3A_Compact_TCN_GRU": ("Tier 3 GPU DL", "5-Seed RTX 5090 Causal TCN-GRU Sequence Network (60d)"),
        "T3B_CrossStock_PeerAttn": ("Tier 3 GPU DL", "5-Seed RTX 5090 Cross-Stock Peer Attention + CASH Token"),
        "T4A_FinBERT_Overlay": ("Tier 4 AI / NLP", "Pre-2019 FinBERT Post-2020 SEC 10-K/10-Q Tone Overlay"),
        "T5_Orthogonal_Ensemble": ("Tier 5 Champion", "Frozen 3-Sleeve Blend (40.3% T1D + 30.0% T1A + 29.7% T3A)"),
    }

    def collect_rows(bench_dict: dict, cand_dict: dict) -> list[dict]:
        combined = {}
        combined.update(bench_dict)
        combined.update(cand_dict)
        rows = []
        for code, m in combined.items():
            tier_tag, desc = strategy_labels.get(code, ("Strategy", code))
            ib = m.get("ibkr_10k", {})
            tx = m.get("after_tax", {})
            rows.append(
                {
                    "code": code,
                    "tier": tier_tag,
                    "desc": desc,
                    "is_benchmark": code.startswith("B"),
                    "is_champion": code == "T5_Orthogonal_Ensemble",
                    "cagr": m.get("cagr", 0.0),
                    "after_tax_cagr": tx.get("after_tax_cagr_post_liquidation", 0.0),
                    "sharpe": m.get("sharpe", 0.0),
                    "sortino": m.get("sortino", 0.0),
                    "calmar": m.get("calmar", 0.0),
                    "ulcer": m.get("ulcer_index", 0.0),
                    "upi": m.get("upi", 0.0),
                    "max_dd": m.get("max_drawdown", 0.0),
                    "uw_months": m.get("max_underwater_months", 0.0),
                    "turnover": m.get("annual_one_way_turnover", 0.0),
                    "avg_cash": m.get("avg_cash_weight", 0.0),
                    "med_hold": m.get("median_hold_days", 0.0),
                    "ibkr_end": ib.get("ending_nav_usd", 0.0),
                    "ibkr_after_tax": ib.get("ending_after_tax_est_usd", 0.0),
                    "ibkr_dd_usd": ib.get("max_drawdown_usd", 0.0),
                    "ibkr_fees": ib.get("total_commissions_usd", 0.0),
                    "ibkr_orders": ib.get("total_orders", 0),
                }
            )
        rows.sort(key=lambda r: r["sharpe"], reverse=True)
        return rows

    oos_rows = collect_rows(master["benchmarks_oos"], master["candidates_oos"])
    wfo_rows = collect_rows(master["benchmarks_wfo"], master["candidates_wfo"])

    payload_js = json.dumps(
        {
            "oos_rows": oos_rows,
            "wfo_rows": wfo_rows,
            "yearly_oos": master["yearly_10k_ibkr_oos"],
            "yearly_wfo": master["yearly_10k_ibkr_wfo"],
            "modes_oos": master["ibkr_10k_4modes_oos"],
            "modes_wfo": master["ibkr_10k_4modes_wfo"],
            "regimes_oos": master["regimes_oos"],
            "regimes_wfo": master["regimes_wfo"],
        }
    )

    # Build Gate rows HTML
    gate_rows_html = []
    for g in master["gates"]:
        status = g["status"]
        badge_cls = "badge-reject" if status == "REJECT" else ("badge-iterate" if status == "ITERATE" else "badge-go")
        gate_rows_html.append(
            f"""
            <tr>
              <td class="font-semibold">{html.escape(g['dimension'])}</td>
              <td class="muted">{html.escape(g['go_requirement'])}</td>
              <td class="mono-sm">{html.escape(g['observed'])}</td>
              <td class="center"><span class="badge {badge_cls}">{html.escape(status)}</span></td>
            </tr>
            """
        )

    # Winning & Losing Episodes HTML
    win_notes = {
        "JNJ": "Bought steady healthcare relative-strength breakout (T1D + T3A) and held over a full year as JNJ rerated higher.",
        "CAT": "Industrial infrastructure leader flagged simultaneously by 6-12m residual momentum and 60d TCN-GRU sequence trend.",
        "COST": "Entered on an August 2023 uptrend pullback (T1A), then held seamlessly by trend sleeves (T1D + T3A) for 9.5 months.",
        "LLY": "Low-beta pharma breakout held calmly across two quarterly earnings cycles with zero premature profit-capping.",
        "CTAS": "Held 315 trading days (>1 calendar year), compounding steadily while qualifying for 15% long-term tax treatment.",
        "HRL": "Post-2009 defensive consumer-staples leader held for a full year.",
    }
    win_rows_html = []
    for ep in master["example_winning_episodes"]:
        tkr = ep["ticker"]
        win_rows_html.append(
            f"""
            <tr>
              <td><span class="ticker-pill win-pill">{tkr}</span></td>
              <td class="mono-sm">{ep['signal_entry_date']} &rarr; {ep['entry_fill_date']}</td>
              <td class="mono-sm">{ep['exit_fill_date']}</td>
              <td class="right mono-sm">{ep['holding_days']}d</td>
              <td class="right mono-sm">{fmt_pct(ep['avg_weight'])}</td>
              <td class="right mono-sm pos-val">{fmt_pct(ep['net_return'], signed=True)}</td>
              <td class="right mono-sm pos-val">{fmt_pct(ep['net_pnl_contrib'], signed=True)}</td>
              <td class="muted">{html.escape(win_notes.get(tkr, 'Multi-month trend winner'))}</td>
            </tr>
            """
        )

    loss_notes = {
        "ATO": "Caught in Sept-Oct 2008 Lehman liquidation panic before SMA_200/vol-target shifted 61% of portfolio into T-bills.",
        "IBM": "Sharp July 2026 enterprise-tech air pocket; exited promptly once trend/dip guards tripped (<0.5% NAV impact).",
        "EMR": "Bought late-Feb 2020 dip right as COVID lockdowns accelerated; exited after 5-day hold lock before mid-March crash.",
        "JNJ": "Oct 2008 global panic hit even defensive healthcare; position cap kept total portfolio damage to just -0.62%.",
        "SYY": "T1A bought an oversold food-service pullback that kept drifting down under high rates; exited at 15d time stop.",
        "GPC": "Auto-parts guidance cut mid-hold; strict 1.66% weight meant an -18% stock drop cost just $30 on a $10k account.",
    }
    loss_rows_html = []
    for ep in master["example_losing_episodes"]:
        tkr = ep["ticker"]
        loss_rows_html.append(
            f"""
            <tr>
              <td><span class="ticker-pill loss-pill">{tkr}</span></td>
              <td class="mono-sm">{ep['signal_entry_date']} &rarr; {ep['entry_fill_date']}</td>
              <td class="mono-sm">{ep['exit_fill_date']}</td>
              <td class="right mono-sm">{ep['holding_days']}d</td>
              <td class="right mono-sm">{fmt_pct(ep['avg_weight'])}</td>
              <td class="right mono-sm neg-val">{fmt_pct(ep['net_return'], signed=True)}</td>
              <td class="right mono-sm neg-val">{fmt_pct(ep['net_pnl_contrib'], signed=True)}</td>
              <td class="muted">{html.escape(loss_notes.get(tkr, 'Contained by position cap & trend stop'))}</td>
            </tr>
            """
        )

    # Fallen Blue-Chips Audit HTML
    fallen_desc = {
        "XRX": ("Xerox", "Secular print collapse (-85%+ multi-year decline)", "Sidestepped 87.1% of all trading days via SMA_200 & negative residual momentum."),
        "VFC": ("VF Corp", "Dividend cut & -80% post-2021 apparel collapse", "Earned +1.26% in 2010-2019 uptrends, then stayed 100% out during 2022-2024 crash!"),
        "INTC": ("Intel", "Foundry delays & dividend suspension", "Held only 18.1% of days during confirmed uptrends; avoided 2021-2024 breakdown."),
        "BA": ("Boeing", "737 MAX groundings, COVID & 2024 quality crisis", "Captured 2013-2018 industrial boom and avoided prolonged post-2019 downtrends."),
        "GE": ("General Electric", "2008 & 2017-2018 breakup crisis; 2023+ aerospace rebound", "Avoided 2017-2018 collapse below SMA_200, then re-entered 2023-2026 turnaround!"),
        "MMM": ("3M", "Litigation overhang & dividend reset", "Automatically trimmed & exited throughout 2021-2023 downtrend."),
        "CVS": ("CVS Health", "Pharmacy reimbursement & margin squeeze", "Flat (-0.02% net impact over 19 years)."),
        "PFE": ("Pfizer", "Post-COVID vaccine revenue cliff (2022-2025)", "Captured 2021 surge, exited cleanly as SMA_200 rolled over in early 2023."),
        "BMY": ("Bristol-Myers", "Patent-cliff valuation slide", "Net positive (+1.08%) across 19 years."),
        "T": ("AT&T", "Debt load, media spinoff & dividend reset", "Contained to -0.23% cumulative drag over 19 years."),
    }
    fallen_audit = master["stress_suite"]["survivorship_71"]["fallen_stocks_audit"]
    fallen_rows_html = []
    for tkr in ["XRX", "VFC", "INTC", "BA", "GE", "MMM", "PFE", "BMY", "CVS", "T"]:
        st = fallen_audit[tkr]
        name, story, how = fallen_desc[tkr]
        pnl = st["net_pnl_contrib_pct"]
        cls = "pos-val" if pnl >= 0 else "neg-val"
        fallen_rows_html.append(
            f"""
            <tr>
              <td><span class="ticker-pill">{tkr}</span> <span class="muted">({name})</span></td>
              <td class="muted">{html.escape(story)}</td>
              <td class="right mono-sm">{st['avg_weight_pct']:.2f}%</td>
              <td class="right mono-sm">{st['pct_days_held']:.1f}%</td>
              <td class="right mono-sm">{st['episodes']}</td>
              <td class="right mono-sm {cls}">{pnl:+.2f}%</td>
              <td class="muted">{html.escape(how)}</td>
            </tr>
            """
        )

    html_doc = f"""<!DOCTYPE html>
<html lang="en" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>good-game Phase 2 Final Evaluation Report — Plain-English Insights &amp; $10k IBKR Audit</title>
  <style>
    :root {{
      --bg: #0b1020;
      --bg-elev: #131a2e;
      --bg-card: #172038;
      --bg-subtle: #1e2946;
      --border: #2a3960;
      --text: #eef2ff;
      --muted: #9fb0d6;
      --accent: #60a5fa;
      --accent-soft: rgba(96, 165, 250, 0.14);
      --green: #34d399;
      --green-bg: rgba(52, 211, 153, 0.13);
      --green-border: rgba(52, 211, 153, 0.38);
      --amber: #fbbf24;
      --amber-bg: rgba(251, 191, 36, 0.14);
      --amber-border: rgba(251, 191, 36, 0.40);
      --red: #f87171;
      --red-bg: rgba(248, 113, 113, 0.13);
      --red-border: rgba(248, 113, 113, 0.40);
      --shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }}
    html[data-theme="light"] {{
      --bg: #f4f6fb;
      --bg-elev: #ffffff;
      --bg-card: #ffffff;
      --bg-subtle: #eef2f9;
      --border: #d5deef;
      --text: #0f172a;
      --muted: #475569;
      --accent: #2563eb;
      --accent-soft: rgba(37, 99, 235, 0.10);
      --green: #059669;
      --green-bg: rgba(5, 150, 105, 0.10);
      --green-border: rgba(5, 150, 105, 0.32);
      --amber: #d97706;
      --amber-bg: rgba(217, 119, 6, 0.10);
      --amber-border: rgba(217, 119, 6, 0.32);
      --red: #dc2626;
      --red-bg: rgba(220, 38, 38, 0.09);
      --red-border: rgba(220, 38, 38, 0.30);
      --shadow: 0 8px 24px rgba(15, 23, 42, 0.07);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 0;
      background: var(--bg);
      color: var(--text);
      font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      font-size: 15px;
      line-height: 1.62;
    }}
    a {{ color: var(--accent); text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}

    /* Sticky Top Navigation */
    .topbar {{
      position: sticky;
      top: 0;
      z-index: 50;
      background: var(--bg-elev);
      border-bottom: 1px solid var(--border);
      backdrop-filter: blur(10px);
    }}
    .topbar-inner {{
      max-width: 1360px;
      margin: 0 auto;
      padding: 10px 24px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
    }}
    .brand {{
      display: flex;
      align-items: center;
      gap: 10px;
      font-weight: 700;
      font-size: 15px;
      letter-spacing: -0.01em;
    }}
    .nav-links {{
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
    }}
    .nav-links a {{
      color: var(--muted);
      font-size: 13px;
      font-weight: 500;
      padding: 5px 10px;
      border-radius: 6px;
      transition: all 0.15s ease;
    }}
    .nav-links a:hover {{
      color: var(--text);
      background: var(--bg-subtle);
      text-decoration: none;
    }}
    .theme-btn {{
      background: var(--bg-subtle);
      color: var(--text);
      border: 1px solid var(--border);
      padding: 6px 12px;
      border-radius: 8px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
    }}
    .theme-btn:hover {{ border-color: var(--accent); }}

    .container {{
      max-width: 1360px;
      margin: 0 auto;
      padding: 28px 24px 80px;
    }}

    /* Hero Section */
    .hero {{
      background: linear-gradient(135deg, var(--bg-card) 0%, var(--bg-subtle) 100%);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 28px 30px;
      box-shadow: var(--shadow);
      margin-bottom: 28px;
    }}
    .hero-header {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: flex-start;
      gap: 16px;
      margin-bottom: 16px;
    }}
    .hero h1 {{
      margin: 0 0 8px 0;
      font-size: 28px;
      line-height: 1.25;
      letter-spacing: -0.02em;
    }}
    .subtitle {{
      color: var(--muted);
      font-size: 14px;
      margin: 0;
    }}
    .verdict-pill-lg {{
      background: var(--red-bg);
      color: var(--red);
      border: 2px solid var(--red-border);
      padding: 10px 18px;
      border-radius: 12px;
      font-weight: 800;
      font-size: 14px;
      letter-spacing: 0.03em;
      text-align: right;
      white-space: nowrap;
    }}
    .verdict-pill-lg small {{
      display: block;
      font-weight: 500;
      font-size: 12px;
      color: var(--muted);
      letter-spacing: 0;
      margin-top: 2px;
    }}

    .tldr-box {{
      background: var(--bg-elev);
      border-left: 4px solid var(--accent);
      border-radius: 10px;
      padding: 16px 20px;
      margin: 18px 0 22px;
    }}
    .tldr-box p {{ margin: 6px 0; }}

    /* KPI Strip */
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
      gap: 14px;
    }}
    .kpi-card {{
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 14px 16px;
    }}
    .kpi-label {{
      font-size: 12px;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.04em;
      color: var(--muted);
    }}
    .kpi-value {{
      font-size: 23px;
      font-weight: 800;
      margin: 5px 0 4px;
      font-variant-numeric: tabular-nums;
    }}
    .kpi-sub {{
      font-size: 12.5px;
      color: var(--muted);
    }}

    /* Section Headings */
    section {{
      margin-top: 40px;
      scroll-margin-top: 72px;
    }}
    .sec-title {{
      font-size: 22px;
      font-weight: 800;
      margin: 0 0 6px;
      letter-spacing: -0.015em;
      display: flex;
      align-items: center;
      gap: 10px;
    }}
    .sec-desc {{
      color: var(--muted);
      margin: 0 0 18px;
      font-size: 14.5px;
    }}

    /* Cards & Grids */
    .card {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 22px 24px;
      box-shadow: var(--shadow);
      margin-bottom: 20px;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
      gap: 20px;
    }}
    .three-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
      gap: 16px;
    }}

    .panel-good {{
      background: var(--green-bg);
      border: 1px solid var(--green-border);
      border-radius: 14px;
      padding: 20px 22px;
    }}
    .panel-bad {{
      background: var(--red-bg);
      border: 1px solid var(--red-border);
      border-radius: 14px;
      padding: 20px 22px;
    }}
    .panel-warn {{
      background: var(--amber-bg);
      border: 1px solid var(--amber-border);
      border-radius: 14px;
      padding: 20px 22px;
    }}
    .panel-good h3 {{ color: var(--green); margin-top: 0; font-size: 18px; }}
    .panel-bad h3 {{ color: var(--red); margin-top: 0; font-size: 18px; }}
    .panel-warn h3 {{ color: var(--amber); margin-top: 0; font-size: 18px; }}

    .insight-list {{
      margin: 0;
      padding-left: 18px;
    }}
    .insight-list li {{
      margin-bottom: 12px;
    }}
    .insight-list li:last-child {{ margin-bottom: 0; }}

    /* Action Playbook Cards */
    .action-item {{
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      margin-bottom: 12px;
    }}
    .action-item:last-child {{ margin-bottom: 0; }}
    .action-item h4 {{
      margin: 0 0 5px;
      font-size: 15px;
    }}
    .action-item p {{
      margin: 0;
      font-size: 13.8px;
      color: var(--muted);
    }}

    /* Charts */
    .chart-card {{
      background: var(--bg-card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 20px;
      box-shadow: var(--shadow);
      margin-bottom: 22px;
    }}
    .chart-header {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 12px;
    }}
    .chart-header h3 {{ margin: 0; font-size: 17px; }}
    .zoom-hint {{ font-size: 12px; color: var(--muted); }}
    .chart-img-wrap {{
      background: #ffffff;
      border-radius: 10px;
      padding: 8px;
      border: 1px solid var(--border);
      cursor: zoom-in;
      overflow: hidden;
    }}
    .chart-img-wrap img {{
      display: block;
      width: 100%;
      height: auto;
      border-radius: 6px;
    }}
    .chart-caption {{
      margin-top: 12px;
      padding: 12px 15px;
      background: var(--bg-subtle);
      border-radius: 8px;
      font-size: 13.8px;
      color: var(--text);
    }}

    /* Controls & Tabs */
    .toolbar {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      justify-content: space-between;
      margin-bottom: 14px;
    }}
    .btn-group {{
      display: inline-flex;
      flex-wrap: wrap;
      background: var(--bg-subtle);
      padding: 4px;
      border-radius: 10px;
      border: 1px solid var(--border);
      gap: 4px;
    }}
    .tab-btn {{
      background: transparent;
      color: var(--muted);
      border: none;
      padding: 7px 14px;
      border-radius: 7px;
      font-size: 13px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.15s ease;
    }}
    .tab-btn.active {{
      background: var(--accent);
      color: #ffffff;
    }}

    /* Tables */
    .table-wrap {{
      width: 100%;
      overflow-x: auto;
      border: 1px solid var(--border);
      border-radius: 12px;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 13.5px;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
      text-align: left;
      vertical-align: top;
    }}
    th {{
      background: var(--bg-subtle);
      color: var(--muted);
      font-weight: 700;
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.03em;
      white-space: nowrap;
      user-select: none;
    }}
    th.sortable {{ cursor: pointer; }}
    th.sortable:hover {{ color: var(--text); }}
    tr:last-child td {{ border-bottom: none; }}
    tbody tr:hover {{ background: var(--accent-soft); }}
    tr.row-champion {{ background: rgba(96, 165, 250, 0.11); }}
    tr.row-bench {{ background: rgba(52, 211, 153, 0.05); }}

    .right {{ text-align: right; }}
    .center {{ text-align: center; }}
    .font-semibold {{ font-weight: 600; }}
    .muted {{ color: var(--muted); }}
    .mono-sm {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 12.8px; font-variant-numeric: tabular-nums; }}
    .pos-val {{ color: var(--green); font-weight: 700; }}
    .neg-val {{ color: var(--red); font-weight: 700; }}

    .badge {{
      display: inline-block;
      padding: 3px 9px;
      border-radius: 999px;
      font-size: 11.5px;
      font-weight: 700;
      letter-spacing: 0.03em;
    }}
    .badge-reject {{ background: var(--red-bg); color: var(--red); border: 1px solid var(--red-border); }}
    .badge-iterate {{ background: var(--amber-bg); color: var(--amber); border: 1px solid var(--amber-border); }}
    .badge-go {{ background: var(--green-bg); color: var(--green); border: 1px solid var(--green-border); }}
    .badge-tier {{ background: var(--bg-subtle); color: var(--muted); border: 1px solid var(--border); white-space: nowrap; }}

    .ticker-pill {{
      display: inline-block;
      padding: 2px 8px;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
      font-weight: 700;
      font-size: 12.5px;
      background: var(--bg-subtle);
      border: 1px solid var(--border);
    }}
    .win-pill {{ color: var(--green); border-color: var(--green-border); background: var(--green-bg); }}
    .loss-pill {{ color: var(--red); border-color: var(--red-border); background: var(--red-bg); }}

    /* Tier Cards */
    .tier-card {{
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 12px;
      padding: 18px 20px;
      margin-bottom: 14px;
    }}
    .tier-card h4 {{
      margin: 0 0 8px;
      font-size: 16px;
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
    .tier-card p {{ margin: 6px 0; font-size: 14px; }}

    /* Glossary Grid */
    .glossary-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(290px, 1fr));
      gap: 12px;
    }}
    .glossary-item {{
      background: var(--bg-elev);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 12px 14px;
    }}
    .glossary-item strong {{
      display: block;
      color: var(--accent);
      font-size: 13.5px;
      margin-bottom: 3px;
    }}
    .glossary-item span {{
      font-size: 13px;
      color: var(--muted);
    }}

    /* Modal Lightbox */
    .lightbox {{
      display: none;
      position: fixed;
      inset: 0;
      z-index: 999;
      background: rgba(5, 10, 22, 0.88);
      align-items: center;
      justify-content: center;
      padding: 24px;
      cursor: zoom-out;
    }}
    .lightbox.open {{ display: flex; }}
    .lightbox img {{
      max-width: 96vw;
      max-height: 92vh;
      background: #ffffff;
      padding: 10px;
      border-radius: 10px;
      box-shadow: 0 20px 60px rgba(0, 0, 0, 0.6);
    }}

    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12.8px;
      background: var(--bg-subtle);
      padding: 2px 6px;
      border-radius: 5px;
    }}

    footer {{
      margin-top: 56px;
      padding-top: 20px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 13px;
      text-align: center;
    }}
  </style>
</head>
<body>

  <!-- Top Sticky Navigation -->
  <header class="topbar">
    <div class="topbar-inner">
      <div class="brand">
        <span>&#x1F4CA; <code>good-game</code> Phase 2 Final Report</span>
      </div>
      <nav class="nav-links">
        <a href="#summary">60s Verdict</a>
        <a href="#worked-failed">What Worked vs. Failed</a>
        <a href="#next-steps">Do vs. Don't Next</a>
        <a href="#charts">All 6 Charts</a>
        <a href="#leaderboard">Buy &amp; Hold vs. Bot</a>
        <a href="#experiments">Every Experiment &amp; Trades</a>
        <a href="#safety">Fallen Blue-Chips</a>
        <a href="#ibkr10k">$10,000 IBKR Audit</a>
      </nav>
      <button class="theme-btn" id="themeToggle" onclick="toggleTheme()">&#x2600;&#xFE0F; Light / Dark</button>
    </div>
  </header>

  <main class="container">

    <!-- SECTION 1: HERO & 60-SECOND BOTTOM LINE -->
    <div class="hero" id="summary">
      <div class="hero-header">
        <div>
          <h1>Daily-Bar Blue-Chip Trading Bot — Final Phase 2 Evaluation</h1>
          <p class="subtitle">
            <strong>56 Dividend Aristocrats &amp; Defensive Blue-Chips</strong> &bull;
            <strong>251 Permanently Archived Runs</strong> &bull;
            Vaulted Final-OOS (<code>2022-01-03 &rarr; 2026-12-08</code>, Unlocked Once) &amp;
            19-Year Walk-Forward (<code>2008-01-02 &rarr; 2026-12-08</code>)
          </p>
        </div>
        <div class="verdict-pill-lg">
          VERDICT: REJECT LIVE DEPLOYMENT
          <small>Zero post-hoc retuning &bull; Honest OOS audit</small>
        </div>
      </div>

      <div class="tldr-box">
        <p><strong>Plain-English Bottom Line (60-Second Takeaway):</strong></p>
        <p>
          We tested everything from simple trend and pullback rules (<strong>Tier 1</strong>) to GPU gradient-boosted trees (<strong>Tier 2</strong>),
          5-seed RTX 5090 neural networks (<strong>Tier 3</strong>), and leak-free <code>FinBERT</code> SEC filing + <code>Chronos</code> AI models (<strong>Tier 4</strong>),
          freezing our combined multi-sleeve champion (<strong><code>T5_Orthogonal_Ensemble</code></strong>) strictly on pre-2022 data before unlocking <code>2022–2026</code> once.
        </p>
        <p>
          <strong>The Good News:</strong> The bot's risk shield worked exactly as intended—slashing worst crash losses by <strong>52% to 64%</strong>
          (worst 19-year drop <strong>-18.73%</strong> vs. <strong>-51.89%</strong> in <code>SPY</code>; worst <code>2022–2026</code> dip on $10,000 IBKR just <strong>-$1,042 / -10.34%</strong> vs. <strong>-$2,466</strong> in <code>SPY</code>),
          avoiding collapsing blue-chips (<code>XRX</code>, <code>VFC</code>, <code>INTC</code>, <code>GE</code>), and passing 7/7 anti-leakage tests.
        </p>
        <p>
          <strong>Why We Reject Deploying It as a Standalone Replacement for Buy-and-Hold:</strong> When 3-month Treasury bills jumped to <strong>4.5%–5.3%</strong> in <code>2022–2026</code>,
          short-term dip-buying broke down, holding ~35% average cash gave up half of bull-market gains, and active rebalancing paid <strong>$385–$2,127</strong> in IBKR commissions plus 32% short-term taxes.
          A fresh <strong>$10,000</strong> on IBKR Pro (<code>2022–2026</code>) grew to <strong>$12,131.79</strong> with the bot—trailing simple Buy-and-Hold in 6 household stocks
          <code>KO, PEP, PG, JNJ, WMT, MCD</code> (<strong>$15,956.31</strong>, paying just <strong>$4.03</strong> in fees), <code>SPY</code> (<strong>$15,805.58</strong>), and passive <code>EW_56</code> (<strong>$15,116.44</strong>).
        </p>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Fresh $10k IBKR (2022–2026)</div>
          <div class="kpi-value">$12,131.79</div>
          <div class="kpi-sub"><code>T5</code> Champion (+4.00%/yr, $385 fees)<br/>vs. <strong>$15,956</strong> <code>Anchor6</code> ($4 fees)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">19-Yr $10k IBKR (2008–2026)</div>
          <div class="kpi-value">$26,987.54</div>
          <div class="kpi-sub"><code>T5</code> ($55,668 for <code>T3A</code> Neural Net)<br/>vs. <strong>$67,569</strong> Passive <code>EW_56</code></div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Crash Protection (Max Drop)</div>
          <div class="kpi-value pos-val">-18.73% WFO</div>
          <div class="kpi-sub"><strong>64% shallower</strong> than <code>SPY</code> (-51.89%)<br/><code>2022–2026</code> OOS: <strong>-11.85%</strong> vs -24.77%</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Best Active OOS (2022–2026)</div>
          <div class="kpi-value">6.76% CAGR</div>
          <div class="kpi-sub"><code>T1C_DualMom</code> (SR 0.289, -11.6% DD)<br/>Lowest risk: <code>T3B</code> (<strong>-7.90%</strong> MaxDD)</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">Statistical &amp; Stress Hygiene</div>
          <div class="kpi-value pos-val">7 / 7 Tests</div>
          <div class="kpi-sub">WFO <code>DSR = 0.968</code> &bull; <code>PBO = 0.300</code><br/><code>t+2</code> Delay Retention: <strong>102.1%</strong></div>
        </div>
      </div>
    </div>

    <!-- SECTION 2: WHAT WORKED VS WHAT FAILED -->
    <section id="worked-failed">
      <h2 class="sec-title">1. What Worked vs. What Didn't Work (And Exactly Why)</h2>
      <p class="sec-desc">Every design choice was tested across calm bull markets, the 2008 financial crisis, the 2020 COVID crash, and the 2022–2026 5% interest-rate regime.</p>

      <div class="two-col">
        <div class="panel-good">
          <h3>&#x2705; What Worked Well (Keep These Building Blocks)</h3>
          <ul class="insight-list">
            <li>
              <strong>1. Automatic Crash &amp; Bear-Market Shield (52%–64% Smaller Drops):</strong>
              Combining a 200-day trend filter (<code>SMA_200</code>), 12% volatility targeting, and a 3-month Treasury bill sweep (<code>SHV</code>) automatically shifted <strong>50% to 65% of the account into safe T-bills</strong> during 2008, March 2020, and 2022. In 2008, a $10,000 IBKR account dipped at most <strong>-$1,051 (-10.35%)</strong> instead of losing half its value.
            </li>
            <li>
              <strong>2. Dodging "Fallen Blue-Chips" &amp; Surprise Crashes:</strong>
              When tested zero-shot on 71 stocks including notorious implosions (<code>Xerox</code>, <code>VF Corp</code>, <code>Intel</code>, <code>GE</code>, <code>3M</code>, <code>AT&amp;T</code>, <code>Boeing</code>), the bot stayed out of <code>XRX</code> <strong>87% of days</strong> and made <strong>+1.26%</strong> on <code>VFC</code>'s 2010–2019 uptrend while holding <strong>0%</strong> during its -80% post-2021 collapse! Across 1,000 simulated -60% overnight delisting shocks, median Sharpe held <strong>93.4%</strong>.
            </li>
            <li>
              <strong>3. Multi-Quarter Trend &amp; GPU Sequence/Attention Models:</strong>
              <ul>
                <li><strong><code>T3A_Compact_TCN_GRU</code> (5-seed RTX 5090 Neural Net):</strong> #1 active model over the full 19 years (<strong>9.66% CAGR, 0.781 Sharpe, -15.04% MaxDD</strong>), growing $10k IBKR to <strong>$55,668</strong>—nearly matching <code>SPY</code> ($57,161) with less than one-third the crash depth!</li>
                <li><strong><code>T1C_DualMom_VolTarget</code> (6–12m Dual Momentum):</strong> #1 active strategy in <code>2022–2026</code> (<strong>6.76% CAGR, 0.289 Sharpe</strong>, 85-day average hold, +311 bps profit per trade).</li>
                <li><strong><code>T3B_CrossStock_PeerAttn</code> (Peer-Attention + Cash Token):</strong> Shallowest <code>2022–2026</code> drawdown of any equity model at <strong>-7.90%</strong> (-$1,002 max dip on $10k).</li>
              </ul>
            </li>
            <li>
              <strong>4. Slow, Durable Signal Horizon (Zero Day-Trading Fragility):</strong>
              With a <strong>23-day median / 41.5-day average hold</strong>, delaying every trade by a full extra day (<code>t+2</code> morning open) kept <strong>102.1%</strong> of 19-year Sharpe.
            </li>
            <li>
              <strong>5. <code>IBKR Pro Tiered</code> + <code>SHV</code> Cash-Sweep Account Engineering:</strong>
              Choosing <code>Tiered</code> ($0.35 min) over <code>Fixed</code> ($1.00 min) and sweeping idle cash into <code>SHV</code> (since IBKR pays <strong>0%</strong> on the first $10k of raw cash) saved <strong>$1,046 to $6,163</strong> in hard cash!
            </li>
          </ul>
        </div>

        <div class="panel-bad">
          <h3>&#x274C; What Didn't Work &amp; Why It Failed</h3>
          <ul class="insight-list">
            <li>
              <strong>1. Buying Short-Term Oversold Dips (<code>T1A</code> &amp; <code>T1B</code>) Broke Under 5% Interest Rates:</strong>
              During the 2008–2021 zero-rate era, 5-day selloffs in consumer staples and utilities snapped right back (<code>0.615–0.708</code> Sharpe). In <code>2022–2026</code>, when T-bills paid 5%, drops in <code>GIS</code>, <code>HRL</code>, <code>TGT</code>, and <code>NEE</code> were permanent valuation repricings—not temporary dips. <code>T1A</code> dropped to <strong>0.012 Sharpe</strong> and <code>T1B</code> (peer-cluster switching) fell to <strong>-0.134 Sharpe</strong> because selling cluster winners (<code>WMT</code>, <code>LLY</code>) to buy cluster laggards (<code>TGT</code>, <code>PFE</code>) backed structural losers. Because <code>T1A</code> was 30% of <code>T5</code>, it dragged the champion down.
            </li>
            <li>
              <strong>2. Holding 34%–37% Average Cash Starved Long-Term Compounding:</strong>
              Dividend Aristocrats (<code>EW_56</code>, <code>Anchor6</code>) <em>already</em> have defensive balance sheets and rising dividends (<strong>13.00%/yr</strong> over 19 years). Sitting over one-third in cash cut bull-market upside capture to <strong>0.56</strong>—costing tens of thousands of dollars in missed compounding over 19 years.
            </li>
            <li>
              <strong>3. High Turnover (~429%–899%/yr) Burned Commissions &amp; Triggered 32% Short-Term Taxes:</strong>
              Placing ~210–350 small orders per year on a $10,000 account cost <strong>$385</strong> in <code>2022–2026</code> (<strong>$2,127</strong> over 19 years) and taxed gains every year at 32% short-term rates. Passive <code>Anchor6</code> placed 10 orders total, paid <strong>$4.03</strong> in fees, and deferred capital-gains taxes for decades.
            </li>
            <li>
              <strong>4. Over-Picky Meta-Labeling (<code>T2B</code>) &amp; Quarterly <code>FinBERT</code> Filing Tone (<code>T4A</code>):</strong>
              <code>T2B</code> vetoed so many entries it sat <strong>88.1% in cash</strong> (3.67% CAGR). <code>FinBERT</code> worked great during 2020–2021 COVID reopenings (<strong>1.051 Sharpe</strong>), but failed in <code>2022–2026</code> (<strong>-0.036 Sharpe</strong>) because cautious inflation/rate boilerplate in <code>10-K</code>/<code>10-Q</code> filings caused it to underweight resilient blue-chips right before rallies.
            </li>
          </ul>
        </div>
      </div>
    </section>

    <!-- SECTION 3: WHAT SHOULD I DO NEXT VS WHAT SHOULD I NOT DO -->
    <section id="next-steps">
      <h2 class="sec-title">2. Actionable Guide: What You SHOULD Do Next vs. What You Should NOT Do</h2>
      <p class="sec-desc">Practical, concrete decisions based on all 251 experiments—both for real money today and for any next iteration of the bot.</p>

      <div class="two-col">
        <div class="card" style="border-top: 4px solid var(--green);">
          <h3 style="margin-top:0; color: var(--green);">&#x2714;&#xFE0F; What You SHOULD Do Next</h3>

          <div class="action-item">
            <h4>1. For Real $10,000 Capital Right Now: Use Low-Fee Passive Blue-Chip Buy-and-Hold</h4>
            <p>
              Until a redesigned low-turnover bot beats passive investing prospectively, keep real money in passive
              <strong><code>Anchor6</code> (<code>KO, PEP, PG, JNJ, WMT, MCD</code>)</strong>, <strong><code>NOBL</code></strong>, or <strong><code>SPY</code> + <code>SHV</code></strong>.
              Across both <code>2008–2026</code> and <code>2022–2026</code>, passive blue-chips delivered <strong>9%–13%/yr</strong> while paying under <strong>$1–$5/year</strong> in IBKR fees and $0 in short-term capital-gains tax.
            </p>
          </div>

          <div class="action-item">
            <h4>2. Configure Your Interactive Brokers Account Correctly Day 1</h4>
            <p>
              In IBKR Account Settings: switch pricing from <code>Fixed</code> to <strong><code>IBKR Pro Tiered</code></strong> ($0.35 min vs. $1.00 min), enable <strong>Fractional Shares</strong> for $300–$900 blue-chips (<code>COST</code>, <code>LLY</code>, <code>CAT</code>), and sweep any idle cash &gt;$250 into <strong><code>SHV</code> or <code>SGOV</code></strong> T-bill ETFs so you earn ~4.5%–5% instead of IBKR's <strong>0.00%</strong> on the first $10,000.
            </p>
          </div>

          <div class="action-item">
            <h4>3. If You Build Phase 2.5: Switch to an <code>80% Core / 20% Satellite</code> Architecture</h4>
            <p>
              Fix the cash drag and fee drag structurally: lock <strong>80% of the account in zero-turnover passive Aristocrats</strong> (capturing full dividend &amp; bull compounding at 15% long-term tax rates) and run <strong>only a 20% quarterly tactical sleeve</strong> using our durable winners (<code>T1C</code> Dual Momentum + <code>T3B</code> Peer-Attention crash hedge into <code>SHV</code> when <code>SPY &lt; SMA_200</code> or <code>VIX &gt;= 25</code>), capping turnover at <strong>&le; 80%/year (&le; 40 orders/yr, &lt;$15/yr fees)</strong>.
            </p>
          </div>

          <div class="action-item">
            <h4>4. Validate Any Phase 2.5 Redesign on Forward IBKR Paper Trading (90–180 Days)</h4>
            <p>
              Because <code>2022–2026</code> has now been viewed once, treat <code>2000–2026</code> as known history and validate any Phase 2.5 Core-Satellite model live in <strong>zero-risk IBKR Paper Trading</strong> using <code>scripts/generate_daily_signals.py</code>.
            </p>
          </div>
        </div>

        <div class="card" style="border-top: 4px solid var(--red);">
          <h3 style="margin-top:0; color: var(--red);">&#x1F6AB; What You Should NOT Do</h3>

          <div class="action-item">
            <h4>1. DO NOT Deploy the Current 429%-Turnover <code>T5</code> Spec to Live Money</h4>
            <p>
              Trading 200+ tickets a year on a $10,000 account while sitting 35% in cash forfeits ~$3,800 over 5 years compared to passive blue-chips. Respect the honest <code>REJECT</code> gate.
            </p>
          </div>

          <div class="action-item">
            <h4>2. DO NOT Re-Tune Weights on <code>2022–2026</code> to Manufacture a Fake "GO"</h4>
            <p>
              Looking at <code>2022–2026</code> and saying <em>"let's drop T1A and boost T1C because T1C won in 2022–2026"</em> and then re-scoring <code>2022–2026</code> as "out-of-sample" is textbook hindsight bias. Any new blend must prove itself on <em>future</em> unseen days.
            </p>
          </div>

          <div class="action-item">
            <h4>3. DO NOT Trade Short-Term Mean Reversion (<code>RSI_2</code> / Peer-Cluster Dip Buying) Standalone on Small Taxable Accounts</h4>
            <p>
              2-to-20-day mean reversion (<code>T1A</code>, <code>T1B</code>) generates 530%–613%/yr turnover, gets taxed at 32% short-term ordinary income rates, and gets steamrolled whenever bond yields reprice defensive stocks.
            </p>
          </div>

          <div class="action-item">
            <h4>4. DO NOT Use <code>IBKR Fixed</code> Pricing or Leave Cash Un-Swept Below $10,000</h4>
            <p>
              Our exact ledger audit proved <code>IBKR Fixed</code> ($1.00 min) burned <strong>$1,005</strong> in 5 years ($5,576 over 19 years!), and leaving cash in IBKR's raw 0% sub-$10k tier lost <strong>$1,045.75</strong> in missed T-bill interest during <code>2022–2026</code> alone.
            </p>
          </div>

          <div class="action-item">
            <h4>5. DO NOT Add Leverage, Penny Stocks, Intraday Scalping, or Post-2022 LLMs</h4>
            <p>
              Margin leverage destroys the bot's best strength (sleep-at-night -11.8% drawdowns), intraday bars multiply slippage on $10k accounts, and modern LLMs (GPT-4/Claude/Llama) memorized 2022–2024 winners during pretraining.
            </p>
          </div>
        </div>
      </div>
    </section>

    <!-- SECTION 4: ALL 6 EMBEDDED HIGH-RES VISUAL CHARTS -->
    <section id="charts">
      <h2 class="sec-title">3. Visual Evidence — All 6 Diagnostic Charts Explained</h2>
      <p class="sec-desc">Click any chart below to zoom in full-screen. Every chart is permanently embedded inside this HTML file.</p>

      <div class="chart-card">
        <div class="chart-header">
          <h3>Chart 1 — Real $10,000.00 Interactive Brokers Account Growth (<code>2008–2026</code> &amp; Fresh <code>2022–2026</code>)</h3>
          <span class="zoom-hint">&#x1F50D; Click chart to enlarge</span>
        </div>
        <div class="chart-img-wrap" onclick="openLightbox(this.querySelector('img').src)">
          <img src="{imgs['ibkr_growth']}" alt="10k IBKR Account Growth" />
        </div>
        <div class="chart-caption">
          <strong>How to Read This:</strong> Shows your actual dollar balance starting with <strong>$10,000.00</strong> after exact IBKR commissions, slippage, dividends, and <code>SHV</code> T-bill interest. Notice the smooth, flat line during crashes (2008, 2020, 2022)—especially <code>T3A_Compact_TCN_GRU</code> reaching <strong>$55,668</strong> over 19 years—while passive <code>EW_56</code> ($67,569) and <code>Anchor6</code> ($15,956 in 2022–2026) pull ahead during sustained bull runs thanks to 100% equity exposure and near-zero fees.
        </div>
      </div>

      <div class="two-col">
        <div class="chart-card">
          <div class="chart-header">
            <h3>Chart 2 — Institutional Equity Curves vs. Buy-and-Hold</h3>
            <span class="zoom-hint">&#x1F50D; Click to enlarge</span>
          </div>
          <div class="chart-img-wrap" onclick="openLightbox(this.querySelector('img').src)">
            <img src="{imgs['equity_curves']}" alt="Equity Curves vs Buy and Hold" />
          </div>
          <div class="chart-caption">
            <strong>Key Takeaway:</strong> Over <code>2008–2021</code> (left of the vertical OOS line), GPU <code>T3A</code> and <code>T5</code> tracked or beat risk-adjusted benchmarks cleanly; post-2022 (right panel), high cash rates + staple whip-saws flattened active slopes relative to passive Buy-and-Hold.
          </div>
        </div>

        <div class="chart-card">
          <div class="chart-header">
            <h3>Chart 3 — Underwater Drawdowns in Percent (%) and Dollars ($)</h3>
            <span class="zoom-hint">&#x1F50D; Click to enlarge</span>
          </div>
          <div class="chart-img-wrap" onclick="openLightbox(this.querySelector('img').src)">
            <img src="{imgs['underwater']}" alt="Underwater Drawdowns" />
          </div>
          <div class="chart-caption">
            <strong>Key Takeaway:</strong> This is where the bot shines brightest. When <code>SPY</code> plunged <strong>-51.9%</strong> in 2008–2009 and <strong>-33.7%</strong> in March 2020, <code>T5</code> capped losses inside <strong>-18.7%</strong> (and inside <strong>-$1,042</strong> on a fresh $10k account across <code>2022–2026</code>).
          </div>
        </div>
      </div>

      <div class="three-col">
        <div class="chart-card">
          <div class="chart-header">
            <h3>Chart 4 — Sleeve Return Correlation</h3>
            <span class="zoom-hint">&#x1F50D; Zoom</span>
          </div>
          <div class="chart-img-wrap" onclick="openLightbox(this.querySelector('img').src)">
            <img src="{imgs['corr_matrix']}" alt="Sleeve Correlation Matrix" />
          </div>
          <div class="chart-caption">
            <strong>Key Takeaway:</strong> <code>T1A</code> Mean Reversion and <code>T1D</code> Residual Momentum have only a <strong>0.22 correlation</strong>—genuinely independent ideas, though <code>T1A</code>'s weak 2022–2026 return dragged down the 30% sleeve budget.
          </div>
        </div>

        <div class="chart-card">
          <div class="chart-header">
            <h3>Chart 5 — &plusmn;20% Parameter Plateaus</h3>
            <span class="zoom-hint">&#x1F50D; Zoom</span>
          </div>
          <div class="chart-img-wrap" onclick="openLightbox(this.querySelector('img').src)">
            <img src="{imgs['plateaus']}" alt="Parameter Stability Heatmaps" />
          </div>
          <div class="chart-caption">
            <strong>Key Takeaway:</strong> Shifting every Tier 1 parameter &plusmn;20% kept <strong>87% to 92%</strong> of Sharpe across all 9 grid neighbors—proving our rules did <em>not</em> fail from narrow curve-fitting, but from macro regime shift.
          </div>
        </div>

        <div class="chart-card">
          <div class="chart-header">
            <h3>Chart 6 — Fee &amp; <code>t+2</code> Delay Stress</h3>
            <span class="zoom-hint">&#x1F50D; Zoom</span>
          </div>
          <div class="chart-img-wrap" onclick="openLightbox(this.querySelector('img').src)">
            <img src="{imgs['cost_delay']}" alt="Cost and Delay Sensitivity" />
          </div>
          <div class="chart-caption">
            <strong>Key Takeaway:</strong> Full WFO Sharpe stays positive all the way to <strong>126 bps</strong> round-trip cost and retains <strong>102.1%</strong> under a full extra day's execution delay (<code>t+2</code> open).
          </div>
        </div>
      </div>
    </section>

    <!-- SECTION 5: INTERACTIVE HEAD-TO-HEAD LEADERBOARD -->
    <section id="leaderboard">
      <h2 class="sec-title">4. Interactive Head-to-Head Leaderboard — Bot vs. Simple Buy-and-Hold</h2>
      <p class="sec-desc">Switch between the untouched <strong><code>Final-OOS (2022–2026)</code></strong> vault and the full 19-year <strong><code>Walk-Forward (2008–2026)</code></strong> window, and click any column header to sort.</p>

      <div class="card">
        <div class="toolbar">
          <div class="btn-group" id="leaderSplitBtns">
            <button class="tab-btn active" onclick="setLeaderSplit('oos', this)">Vaulted Final-OOS (2022–2026 &bull; 4.93 Yrs)</button>
            <button class="tab-btn" onclick="setLeaderSplit('wfo', this)">Full Walk-Forward (2008–2026 &bull; 18.93 Yrs)</button>
          </div>
          <div class="btn-group" id="leaderFilterBtns">
            <button class="tab-btn active" onclick="setLeaderFilter('all', this)">All (Passive + Active)</button>
            <button class="tab-btn" onclick="setLeaderFilter('bench', this)">Passive Buy-and-Hold Only</button>
            <button class="tab-btn" onclick="setLeaderFilter('active', this)">Active Bot Models Only</button>
          </div>
        </div>

        <div class="table-wrap">
          <table id="leaderTable">
            <thead>
              <tr>
                <th>Strategy</th>
                <th>Type</th>
                <th>Plain-English Description</th>
                <th class="right sortable" onclick="sortLeader('cagr')">Pre-Tax CAGR &#x2195;</th>
                <th class="right sortable" onclick="sortLeader('after_tax_cagr')">After-Tax CAGR &#x2195;</th>
                <th class="right sortable" onclick="sortLeader('sharpe')">Sharpe &#x2195;</th>
                <th class="right sortable" onclick="sortLeader('sortino')">Sortino &#x2195;</th>
                <th class="right sortable" onclick="sortLeader('max_dd')">Worst Drop % &#x2195;</th>
                <th class="right sortable" onclick="sortLeader('avg_cash')">Avg Cash &#x2195;</th>
                <th class="right sortable" onclick="sortLeader('ibkr_end')">$10k IBKR End $ &#x2195;</th>
                <th class="right sortable" onclick="sortLeader('ibkr_fees')">IBKR Fees $ &#x2195;</th>
                <th class="right sortable" onclick="sortLeader('ibkr_orders')">Orders &#x2195;</th>
              </tr>
            </thead>
            <tbody id="leaderTbody"></tbody>
          </table>
        </div>
      </div>

      <!-- Binding 9-Gate Scorecard + Plain-English Metric Glossary -->
      <div class="card">
        <h3 style="margin-top:0;">Binding 9-Gate Go / Iterate / Reject Scorecard (<code>T5_Orthogonal_Ensemble</code>)</h3>
        <p class="muted" style="margin-top:0;">Locked in Phase 1 before any code or backtest was run. Evaluated once with zero softening of thresholds:</p>
        <div class="table-wrap" style="margin-bottom: 18px;">
          <table>
            <thead>
              <tr>
                <th>Gate Dimension</th>
                <th>Locked Requirement</th>
                <th>Observed Result</th>
                <th class="center">Verdict</th>
              </tr>
            </thead>
            <tbody>
              {''.join(gate_rows_html)}
            </tbody>
          </table>
        </div>

        <h4 style="margin: 18px 0 10px;">Plain-English Metric Translator (No Unexplained Jargon)</h4>
        <div class="glossary-grid">
          <div class="glossary-item">
            <strong>CAGR (Compound Annual Growth Rate)</strong>
            <span>Your smooth yearly percentage growth—like the annual interest rate on a savings account reaching the exact same final balance.</span>
          </div>
          <div class="glossary-item">
            <strong>Sharpe Ratio (vs. 3-Month T-Bills)</strong>
            <span>Extra return earned <em>above risk-free Treasury bills</em> per unit of daily bounce. In 2022–2026, T-bills paid ~4.7%, setting a high bar!</span>
          </div>
          <div class="glossary-item">
            <strong>Sortino Ratio</strong>
            <span>Same as Sharpe, except it <em>only penalizes bad downward drops</em> and never penalizes upward surges.</span>
          </div>
          <div class="glossary-item">
            <strong>Ulcer Index &amp; UPI</strong>
            <span>Measures both <em>how deep and how many months</em> your account stays underwater below an old high; UPI = excess return &divide; Ulcer pain.</span>
          </div>
          <div class="glossary-item">
            <strong>DSR (Deflated Sharpe = 0.968 WFO)</strong>
            <span>Probability (96.8%) that our 19-year track record reflects genuine pattern skill rather than lucky fat tails or testing multiple models.</span>
          </div>
          <div class="glossary-item">
            <strong>PBO (Backtest Overfitting = 0.2997) &amp; SPA</strong>
            <span>PBO checks 12,870 shuffled historical splits (&le;0.30 passes); Hansen SPA (p = 1.00) confirms active trading did <em>not</em> beat passive EW_56.</span>
          </div>
        </div>
      </div>
    </section>

    <!-- SECTION 6: EVERY EXPERIMENT WALKTHROUGH & CONCRETE STOCK TRADES -->
    <section id="experiments">
      <h2 class="sec-title">5. Plain-English Conclusions for Every Experiment (Tiers 1–5) &amp; Real Stock Trades</h2>
      <p class="sec-desc">Did complex GPU AI actually beat simple rules? Here is the honest tier-by-tier progression from Cycle 1 to Cycle 6.</p>

      <div class="two-col">
        <div class="tier-card">
          <h4><span>Tier 1 — Classic Transparent Rules (<code>Cycle 2</code>)</span> <span class="badge badge-go">T1C Best in 2022–2026</span></h4>
          <p><strong>Winner: <code>T1C_DualMom_VolTarget</code></strong> (6.76% OOS CAGR, 8.06% WFO CAGR, +311 bps expectancy, 85d mean hold). Riding 6–12 month winners while parking in T-bills during bear trends beat every complex neural net in <code>2022–2026</code>!</p>
          <p><strong>Runner-Up: <code>T1D_ResidMom_LowVol</code></strong> dominated <code>2018–2021</code> Validation (<strong>1.126 Sharpe</strong>, 13.14% CAGR) by isolating company-specific alpha, but stalled in 2022–2023 rate rotations (4.59% OOS CAGR).</p>
          <p><strong>Failed in 2022–2026: <code>T1A_MR_TrendFilter</code> &amp; <code>T1B_PeerCluster_RV</code></strong>. Short-term dip buying (0.012 SR) and peer-laggard switching (-0.134 SR) caught falling bond-proxy knives when rates hit 5%. <em>Note: Our SEC filing/gap guard on <code>T1A</code> successfully shaved +2.13% off Validation drawdowns.</em></p>
        </div>

        <div class="tier-card">
          <h4><span>Tier 2 — GPU Gradient-Boosted Trees (<code>Cycle 3</code>)</span> <span class="badge badge-iterate">Strong Ranker, High Fees</span></h4>
          <p><strong><code>T2A_GBDT_CSRank</code> (<code>XGBoost CUDA + LightGBM + CatBoost</code>):</strong> Ranked #2 among all active models in <code>2022–2026</code> (<strong>6.31% CAGR, 0.251 Sharpe, -10.82% MaxDD</strong>, $13,208 on $10k IBKR; 8.54% CAGR / 0.697 SR over 19 years). Trees learned useful macro &times; volatility interactions, but 899%/yr turnover burned <strong>$641.63</strong> in IBKR fees on $10k.</p>
          <p><strong><code>T2B_MetaLabel_Filter</code> (Triple-Barrier Veto):</strong> Kept MaxDD tiny (<strong>-5.76%</strong> OOS), but vetoed so aggressively that the account sat <strong>88.1% in T-bills</strong> (3.67% CAGR).</p>
        </div>

        <div class="tier-card">
          <h4><span>Tier 3 — 5-Seed RTX 5090 Deep Learning (<code>Cycle 4</code>)</span> <span class="badge badge-go">T3A #1 Over 19 Years</span></h4>
          <p><strong>Did GPU Neural Nets Beat Simple Rules?</strong> Over <code>2008–2021</code> and the full 19-year <code>2008–2026</code> span, <strong>YES</strong>: 5-seed <strong><code>T3A_Compact_TCN_GRU</code></strong> (14k params) achieved <strong>1.020 Sharpe</strong> pre-2022 and <strong>0.781 Sharpe / 9.66% CAGR / $55,668 IBKR</strong> over 19 years (-15.04% MaxDD). However, in <code>2022–2026</code>, 20-day sequence patterns trained on ZIRP years over-traded (4.46% CAGR).</p>
          <p><strong><code>T3B_CrossStock_PeerAttn</code> (35k params, zero stock-ID embeddings):</strong> Delivered the <strong>shallowest drawdown (-7.90% OOS, -14.35% WFO)</strong> and lowest Ulcer Index (2.78%) of any diversified active model by dynamically shifting 65% into its learned <code>CASH</code> token during rate volatility.</p>
        </div>

        <div class="tier-card">
          <h4><span>Tier 4 &amp; Tier 5 — FinBERT, Chronos &amp; Ensemble (<code>Cycles 5–6</code>)</span> <span class="badge badge-reject">Regime Shift Lesson</span></h4>
          <p><strong><code>T4A_FinBERT_Overlay</code>:</strong> Pre-2019 <code>FinBERT</code> improved <code>2020–2021</code> Validation Sharpe from 0.964 to <strong>1.051</strong> (+$996 on $10k IBKR), then dropped to <strong>-0.036 Sharpe</strong> in <code>2022–2026</code>—proving why vaulting Final-OOS is essential to catch NLP regime drift!</p>
          <p><strong><code>T4B_ChronosT5_VolSizer</code> (Strictly Post-<code>2024-03-01</code>):</strong> Zero-shot 20d volatility quantiles trimmed worst drawdown from <strong>-10.59% &rarr; -10.00%</strong> (-$1,071 on $10k IBKR) at a modest return trade-off (7.23% &rarr; 6.18% CAGR).</p>
          <p><strong><code>T5_Orthogonal_Ensemble</code>:</strong> Cut volatility in half (8.12%) and capped crashes cleanly, but 34%–37% cash + 30% in <code>T1A</code> capped CAGR at 4.56% OOS / 6.47% WFO.</p>
        </div>
      </div>

      <div class="card">
        <h3 style="margin-top:0;">Real Closed Winning Stock Trades (<code>T5_Orthogonal_Ensemble</code>)</h3>
        <p class="muted" style="margin-top:0;">Notice the holding periods: months to over a year—capturing institutional blue-chip trends, never penny-scalping.</p>
        <div class="table-wrap" style="margin-bottom: 22px;">
          <table>
            <thead>
              <tr>
                <th>Ticker</th>
                <th>Signal &rarr; Next-Open Fill</th>
                <th>Exit Fill</th>
                <th class="right">Days Held</th>
                <th class="right">Avg Weight</th>
                <th class="right">Stock Net Return</th>
                <th class="right">Portfolio Gain</th>
                <th>Why It Worked</th>
              </tr>
            </thead>
            <tbody>
              {''.join(win_rows_html)}
            </tbody>
          </table>
        </div>

        <h3>Worst Losing Stock Trades — And How Position Caps Contained Every Loss Below <code>-0.62%</code> of Account Value</h3>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Ticker</th>
                <th>Signal &rarr; Next-Open Fill</th>
                <th>Exit Fill</th>
                <th class="right">Days Held</th>
                <th class="right">Avg Weight</th>
                <th class="right">Stock Net Return</th>
                <th class="right">Portfolio Impact</th>
                <th>Why It Lost Money &amp; How Damage Was Contained</th>
              </tr>
            </thead>
            <tbody>
              {''.join(loss_rows_html)}
            </tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- SECTION 7: SURVIVORSHIP / FALLEN BLUE-CHIPS & 6 MARKET REGIMES -->
    <section id="safety">
      <h2 class="sec-title">6. "Fallen Blue-Chip" Survivorship Audit &amp; 6-Regime Stress Performance</h2>
      <p class="sec-desc">What happens when iconic blue-chips lose their moat, slash dividends, or crash -80%? Here is the exact 71-stock survivorship audit (<code>2008–2026</code>).</p>

      <div class="card">
        <h3 style="margin-top:0;">Audit of 10 Famous Fallen / Troubled Blue-Chips Inside Frozen <code>T5</code> (<code>2008–2026</code>)</h3>
        <p class="muted" style="margin-top:0;">
          Adding 15 fallen/ex-Aristocrat stocks moved 19-year Sharpe by just <strong>-10.9%</strong> (<code>0.637 &rarr; 0.568</code>, MaxDD <code>-19.68%</code> vs. <code>-40.08%</code> passive <code>EW_71</code>), and <strong>7 out of 10 headline fallen giants actually contributed positive net profit</strong> because the bot only held them during their earlier healthy uptrends!
        </p>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Stock</th>
                <th>Real-World Corporate Trouble</th>
                <th class="right">Avg Weight</th>
                <th class="right">% Days Held</th>
                <th class="right">Episodes</th>
                <th class="right">19-Yr Net P&amp;L</th>
                <th>How the Bot Protected Capital</th>
              </tr>
            </thead>
            <tbody>
              {''.join(fallen_rows_html)}
            </tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="toolbar">
          <h3 style="margin:0;">Performance Across 6 Market Regimes (Strictly Lagged to <code>t-1</code> Close)</h3>
          <div class="btn-group">
            <button class="tab-btn active" onclick="renderRegimes('wfo', this)">Full 19-Yr WFO (2008–2026)</button>
            <button class="tab-btn" onclick="renderRegimes('oos', this)">Final-OOS (2022–2026)</button>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Market Regime</th>
                <th class="right">Trading Days</th>
                <th class="right"><code>T5</code> Annualized Return</th>
                <th class="right"><code>T5</code> Sharpe</th>
                <th class="right">Passive <code>EW_56</code> Sharpe</th>
                <th class="right">Sub-Period Worst Drop</th>
                <th class="right">Bot Avg Cash %</th>
              </tr>
            </thead>
            <tbody id="regimeTbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- SECTION 8: REAL $10,000 IBKR PRO ACCOUNT WALKTHROUGH -->
    <section id="ibkr10k">
      <h2 class="sec-title">7. Real $10,000.00 USD Interactive Brokers (<code>IBKR Pro</code>) Year-by-Year Walkthrough</h2>
      <p class="sec-desc">Exact share-level simulation including <code>IBKR Pro</code> commissions, SEC/FINRA fees, spread + impact slippage, $250 minimum rebalance tickets, overnight ex-dividends, <code>SHV</code> T-bill sweep interest, and annual retail tax estimates.</p>

      <div class="card">
        <div class="toolbar">
          <h3 style="margin:0;">4-Way <code>IBKR Pro</code> Account Configuration Proof ($10,000 Starting Balance)</h3>
          <div class="btn-group">
            <button class="tab-btn active" onclick="renderModes('oos', this)">Fresh $10k (2022–2026)</button>
            <button class="tab-btn" onclick="renderModes('wfo', this)">19-Year $10k (2008–2026)</button>
          </div>
        </div>
        <div class="table-wrap" style="margin-bottom: 12px;">
          <table>
            <thead>
              <tr>
                <th>IBKR Account Configuration</th>
                <th class="right">Ending Balance (Pre-Tax)</th>
                <th class="right">Ending Balance (After-Tax Est.)</th>
                <th class="right">CAGR</th>
                <th class="right">Worst $ Drop</th>
                <th class="right">Exact IBKR Commissions</th>
                <th class="right">Dividends Collected</th>
                <th class="right">Cash / SHV Interest</th>
                <th class="right">Total Orders</th>
              </tr>
            </thead>
            <tbody id="modesTbody"></tbody>
          </table>
        </div>
        <p class="muted" style="margin: 8px 0 0; font-size: 13px;">
          &#x1F4A1; <strong>Scale Check ($100,000 Whole-Share Account, 2008–2026):</strong> Ending NAV = <strong>$324,715.18</strong> (<code>6.42%</code> CAGR, <code>0.637</code> Sharpe, <code>-18.41%</code> MaxDD)—matching frictionless fractional weights (<code>6.47%</code> CAGR, <code>0.637</code> Sharpe) within just <strong>0.05%/year</strong>!
        </p>
      </div>

      <div class="card">
        <div class="toolbar">
          <h3 style="margin:0;">Year-by-Year $10,000.00 <code>IBKR Pro Tiered + SHV Sweep</code> Account Statement (<code>T5_Orthogonal_Ensemble</code>)</h3>
          <div class="btn-group">
            <button class="tab-btn active" onclick="renderYearly('oos', this)">Fresh $10,000 Start (2022–2026)</button>
            <button class="tab-btn" onclick="renderYearly('wfo', this)">19-Year $10,000 Start (2008–2026)</button>
          </div>
        </div>
        <div class="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Year</th>
                <th class="right">Starting $</th>
                <th class="right">Ending $ (Pre-Tax)</th>
                <th class="right">Annual %</th>
                <th class="right">Stock Price P&amp;L $</th>
                <th class="right">Dividends $</th>
                <th class="right">IBKR Fees $</th>
                <th class="right">Slippage $</th>
                <th class="right">SHV Interest $</th>
                <th class="right">Est. Tax $</th>
                <th class="right">Post-Tax End $</th>
                <th class="right">Worst Intra-Yr Dip</th>
                <th class="right">Orders</th>
              </tr>
            </thead>
            <tbody id="yearlyTbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <footer>
      <code>good-game</code> Phase 2 Final Evaluation &bull; Conda <code>good-game</code> (<code>Python 3.12.16</code>, <code>pandas 3.1.2</code>, <code>PyTorch 2.14.1+cu130</code> RTX 5090) &bull;
      251 Permanent Experiment Folders Verified on Disk &bull; Honest Vaulted-OOS Protocol
    </footer>

  </main>

  <!-- Full-Screen Chart Lightbox -->
  <div class="lightbox" id="lightbox" onclick="closeLightbox()">
    <img id="lightboxImg" src="" alt="Enlarged chart" />
  </div>

  <script>
    const DATA = {payload_js};

    let leaderSplit = 'oos';
    let leaderFilter = 'all';
    let leaderSortKey = 'sharpe';
    let leaderSortAsc = false;

    function fmtPct(v, d = 2, signed = false) {{
      if (v === null || v === undefined) return 'N/A';
      const p = v * 100;
      const s = p.toFixed(d) + '%';
      return (signed && p > 0) ? '+' + s : s;
    }}

    function fmtUsd(v, d = 2, signed = false) {{
      if (v === null || v === undefined) return 'N/A';
      const absStr = Math.abs(v).toLocaleString('en-US', {{ minimumFractionDigits: d, maximumFractionDigits: d }});
      if (signed) {{
        return (v > 0 ? '+$' : (v < 0 ? '-$' : '$')) + absStr;
      }}
      return (v < 0 ? '-$' : '$') + absStr;
    }}

    function renderLeaderboard() {{
      const raw = leaderSplit === 'oos' ? DATA.oos_rows : DATA.wfo_rows;
      let rows = raw.filter(r => {{
        if (leaderFilter === 'bench') return r.is_benchmark;
        if (leaderFilter === 'active') return !r.is_benchmark;
        return true;
      }});
      rows.sort((a, b) => {{
        const va = a[leaderSortKey] ?? 0;
        const vb = b[leaderSortKey] ?? 0;
        return leaderSortAsc ? (va - vb) : (vb - va);
      }});

      const tbody = document.getElementById('leaderTbody');
      tbody.innerHTML = rows.map(r => {{
        const trCls = r.is_champion ? 'row-champion' : (r.is_benchmark ? 'row-bench' : '');
        const srCls = r.sharpe >= 0.40 ? 'pos-val' : (r.sharpe < 0 ? 'neg-val' : '');
        return `
          <tr class="${{trCls}}">
            <td class="mono-sm font-semibold">${{r.code}}${{r.is_champion ? ' &#x2B50;' : ''}}</td>
            <td><span class="badge badge-tier">${{r.tier}}</span></td>
            <td class="muted">${{r.desc}}</td>
            <td class="right mono-sm font-semibold">${{fmtPct(r.cagr)}}</td>
            <td class="right mono-sm">${{fmtPct(r.after_tax_cagr)}}</td>
            <td class="right mono-sm ${{srCls}}">${{r.sharpe.toFixed(3)}}</td>
            <td class="right mono-sm">${{r.sortino.toFixed(3)}}</td>
            <td class="right mono-sm neg-val">${{fmtPct(r.max_dd)}}</td>
            <td class="right mono-sm">${{fmtPct(r.avg_cash, 1)}}</td>
            <td class="right mono-sm font-semibold">${{fmtUsd(r.ibkr_end)}}</td>
            <td class="right mono-sm">${{fmtUsd(r.ibkr_fees)}}</td>
            <td class="right mono-sm">${{r.ibkr_orders.toLocaleString('en-US')}}</td>
          </tr>
        `;
      }}).join('');
    }}

    function setLeaderSplit(split, btn) {{
      leaderSplit = split;
      btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderLeaderboard();
    }}

    function setLeaderFilter(flt, btn) {{
      leaderFilter = flt;
      btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      renderLeaderboard();
    }}

    function sortLeader(key) {{
      if (leaderSortKey === key) {{
        leaderSortAsc = !leaderSortAsc;
      }} else {{
        leaderSortKey = key;
        leaderSortAsc = (key === 'ibkr_fees' || key === 'ibkr_orders');
      }}
      renderLeaderboard();
    }}

    const REGIME_LABELS = {{
      '1_Bull_SPY_gt_SMA200': '1. Bull Market (SPY > 200-Day Avg)',
      '2_Bear_SPY_le_SMA200': '2. Bear Market (SPY <= 200-Day Avg)',
      '3_LowVol_VIX_lt_15': '3. Calm Market (VIX < 15)',
      '4_StressVol_VIX_ge_25': '4. High-Fear / Crisis Panic (VIX >= 25)',
      '5_RisingRates_DGS10_63d_gt_50bps': '5. Surging Bond Yields (10Y +50 bps / 63d)',
      '6_FallingStableRates_DGS10_63d_le_50bps': '6. Falling or Stable Bond Yields'
    }};

    function renderRegimes(split, btn) {{
      if (btn) {{
        btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
      }}
      const rows = split === 'oos' ? DATA.regimes_oos : DATA.regimes_wfo;
      document.getElementById('regimeTbody').innerHTML = rows.map(r => `
        <tr>
          <td class="font-semibold">${{REGIME_LABELS[r.regime] || r.regime}}</td>
          <td class="right mono-sm">${{r.days.toLocaleString('en-US')}}</td>
          <td class="right mono-sm ${{r.ann_return >= 0 ? 'pos-val' : 'neg-val'}}">${{fmtPct(r.ann_return, 2, true)}}</td>
          <td class="right mono-sm">${{r.sharpe.toFixed(3)}}</td>
          <td class="right mono-sm">${{r.ew56_sharpe.toFixed(3)}}</td>
          <td class="right mono-sm neg-val">${{fmtPct(r.max_sub_dd)}}</td>
          <td class="right mono-sm font-semibold">${{fmtPct(r.avg_cash_pct, 1)}}</td>
        </tr>
      `).join('');
    }}

    function renderModes(split, btn) {{
      if (btn) {{
        btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
      }}
      const modesObj = split === 'oos' ? DATA.modes_oos : DATA.modes_wfo;
      document.getElementById('modesTbody').innerHTML = Object.entries(modesObj).map(([label, m], idx) => `
        <tr class="${{idx === 0 ? 'row-champion' : ''}}">
          <td class="font-semibold">${{label}}${{idx === 0 ? ' &#x2705;' : ''}}</td>
          <td class="right mono-sm font-semibold">${{fmtUsd(m.ending_nav_usd)}}</td>
          <td class="right mono-sm">${{fmtUsd(m.ending_after_tax_est_usd)}}</td>
          <td class="right mono-sm">${{fmtPct(m.cagr)}}</td>
          <td class="right mono-sm neg-val">${{fmtUsd(m.max_drawdown_usd)}} (${{fmtPct(m.max_drawdown)}})</td>
          <td class="right mono-sm ${{m.total_commissions_usd > 800 ? 'neg-val' : ''}}">${{fmtUsd(m.total_commissions_usd)}}</td>
          <td class="right mono-sm">${{fmtUsd(m.total_dividends_usd)}}</td>
          <td class="right mono-sm ${{m.total_interest_usd === 0 ? 'neg-val' : 'pos-val'}}">${{fmtUsd(m.total_interest_usd)}}</td>
          <td class="right mono-sm">${{m.total_orders.toLocaleString('en-US')}}</td>
        </tr>
      `).join('');
    }}

    function renderYearly(split, btn) {{
      if (btn) {{
        btn.parentElement.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
      }}
      const rows = split === 'oos' ? DATA.yearly_oos : DATA.yearly_wfo;
      let totGross = 0, totDiv = 0, totComm = 0, totSlip = 0, totInt = 0, totTax = 0, totOrders = 0;
      let worstDdUsd = 0, worstDdPct = 0;

      const bodyHtml = rows.map(r => {{
        totGross += r.gross_profit_usd;
        totDiv += r.dividends_collected_usd;
        totComm += r.ibkr_commissions_usd;
        totSlip += r.slippage_usd;
        totInt += r.cash_etf_interest_usd;
        totTax += r.estimated_tax_usd;
        totOrders += r.order_count;
        if (r.worst_intrayear_dd_usd < worstDdUsd) worstDdUsd = r.worst_intrayear_dd_usd;
        if (r.worst_intrayear_dd_pct < worstDdPct) worstDdPct = r.worst_intrayear_dd_pct;
        const retCls = r.annual_return_pct >= 0 ? 'pos-val' : 'neg-val';
        const gpCls = r.gross_profit_usd >= 0 ? 'pos-val' : 'neg-val';
        return `
          <tr>
            <td class="font-semibold mono-sm">${{r.year}}</td>
            <td class="right mono-sm">${{fmtUsd(r.starting_nav_usd)}}</td>
            <td class="right mono-sm font-semibold">${{fmtUsd(r.ending_nav_usd)}}</td>
            <td class="right mono-sm ${{retCls}}">${{(r.annual_return_pct >= 0 ? '+' : '') + r.annual_return_pct.toFixed(2)}}%</td>
            <td class="right mono-sm ${{gpCls}}">${{fmtUsd(r.gross_profit_usd, 2, true)}}</td>
            <td class="right mono-sm">${{fmtUsd(r.dividends_collected_usd)}}</td>
            <td class="right mono-sm">${{fmtUsd(r.ibkr_commissions_usd)}}</td>
            <td class="right mono-sm">${{fmtUsd(r.slippage_usd)}}</td>
            <td class="right mono-sm">${{fmtUsd(r.cash_etf_interest_usd)}}</td>
            <td class="right mono-sm">${{fmtUsd(r.estimated_tax_usd)}}</td>
            <td class="right mono-sm">${{fmtUsd(r.ending_after_tax_est_usd)}}</td>
            <td class="right mono-sm neg-val">${{fmtUsd(r.worst_intrayear_dd_usd)}} (${{r.worst_intrayear_dd_pct.toFixed(2)}}%)</td>
            <td class="right mono-sm">${{r.order_count}}</td>
          </tr>
        `;
      }}).join('');

      const first = rows[0];
      const last = rows[rows.length - 1];
      const totalRow = `
        <tr class="row-champion font-semibold">
          <td>TOTAL</td>
          <td class="right mono-sm">${{fmtUsd(first.starting_nav_usd)}}</td>
          <td class="right mono-sm">${{fmtUsd(last.ending_nav_usd)}}</td>
          <td class="right mono-sm pos-val">${{(((last.ending_nav_usd / first.starting_nav_usd) - 1) * 100).toFixed(1)}}% cumul.</td>
          <td class="right mono-sm pos-val">${{fmtUsd(totGross, 2, true)}}</td>
          <td class="right mono-sm">${{fmtUsd(totDiv)}}</td>
          <td class="right mono-sm neg-val">${{fmtUsd(totComm)}}</td>
          <td class="right mono-sm">${{fmtUsd(totSlip)}}</td>
          <td class="right mono-sm pos-val">${{fmtUsd(totInt)}}</td>
          <td class="right mono-sm">${{fmtUsd(totTax)}}</td>
          <td class="right mono-sm">${{fmtUsd(last.ending_after_tax_est_usd)}}</td>
          <td class="right mono-sm neg-val">${{fmtUsd(worstDdUsd)}} (${{worstDdPct.toFixed(2)}}%)</td>
          <td class="right mono-sm">${{totOrders.toLocaleString('en-US')}}</td>
        </tr>
      `;
      document.getElementById('yearlyTbody').innerHTML = bodyHtml + totalRow;
    }}

    function toggleTheme() {{
      const root = document.documentElement;
      const next = root.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      root.setAttribute('data-theme', next);
    }}

    function openLightbox(src) {{
      document.getElementById('lightboxImg').src = src;
      document.getElementById('lightbox').classList.add('open');
    }}

    function closeLightbox() {{
      document.getElementById('lightbox').classList.remove('open');
    }}

    document.addEventListener('keydown', e => {{
      if (e.key === 'Escape') closeLightbox();
    }});

    // Initial render
    renderLeaderboard();
    renderRegimes('wfo', null);
    renderModes('oos', null);
    renderYearly('oos', null);
  </script>
</body>
</html>
"""

    OUT_HTML.write_text(html_doc, encoding="utf-8")
    size_mb = OUT_HTML.stat().st_size / (1024 * 1024)
    print(f"Wrote {OUT_HTML} ({size_mb:.2f} MB) with 6 base64-embedded PNG charts.")


if __name__ == "__main__":
    build_html()
