"""
modules/cleaning.py
-------------------
Cleans and normalises raw ingested scheme data into a tidy DataFrame.
Extended to include Beta, Alpha, Sharpe, Sortino, risk_rating.
"""

import re
import pandas as pd
import numpy as np
from typing import List, Optional, Dict


# ── AUM parsing ──────────────────────────────────────────────────────────────

def parse_aum(raw: str) -> Optional[float]:
    """Convert strings like '₹12,345 Cr' or '1234.56' to float (crores)."""
    if not raw:
        return None
    raw = str(raw).replace(",", "").replace("₹", "").replace("\u20b9", "").strip()
    m = re.search(r"([\d.]+)\s*(Cr|Crore|Lakh|K|M|B)?", raw, re.I)
    if not m:
        return None
    val = float(m.group(1))
    suffix = (m.group(2) or "").lower()
    if suffix in ("lakh",):
        val /= 100
    elif suffix in ("k",):
        val /= 1000
    elif suffix in ("m",):
        val /= 10
    elif suffix in ("b",):
        val = val * 100
    return round(val, 2)


# ── Formatter helpers ─────────────────────────────────────────────────────────

def fmt_pct(val, decimals=2):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    return f"{val:.{decimals}f}%"


def fmt_cr(val):
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "N/A"
    if val >= 1_00_000:
        return f"₹{val/1_00_000:.1f}L Cr"
    if val >= 1_000:
        return f"₹{val/1_000:.1f}K Cr"
    return f"₹{val:.0f} Cr"


# ── DataFrame builder ─────────────────────────────────────────────────────────

DISPLAY_COLS = [
    "sr", "short_name", "category", "weight",
    "nav", "nav_date",
    "aum_cr",
    "expense_ratio",
    "inception_cagr", "ret_1m", "ret_3m", "ret_6m", "ret_1y",
    "cagr_3y", "cagr_5y",
    "std_dev", "beta", "alpha", "sharpe_ratio", "sortino_ratio",
    "cat_rank",
    "num_stocks",
    "fund_manager",
    "launch_date",
]

RENAME = {
    "short_name":     "Fund",
    "category":       "Category",
    "weight":         "Wt %",
    "nav":            "NAV (₹)",
    "nav_date":       "NAV Date",
    "aum_cr":         "AUM (Cr)",
    "expense_ratio":  "Exp Ratio",
    "inception_cagr": "Since Inc.",
    "ret_1m":         "1M Ret",
    "ret_3m":         "3M Ret",
    "ret_6m":         "6M Ret",
    "ret_1y":         "1Y Ret",
    "cagr_3y":        "3Y CAGR",
    "cagr_5y":        "5Y CAGR",
    "std_dev":        "Std Dev",
    "beta":           "Beta",
    "alpha":          "Alpha",
    "sharpe_ratio":   "Sharpe",
    "sortino_ratio":  "Sortino",
    "cat_rank":       "Cat Rank",
    "num_stocks":     "# Stocks",
    "fund_manager":   "Fund Manager",
    "launch_date":    "Launch",
}


def build_summary_df(all_data: list) -> pd.DataFrame:
    """Convert list of enriched scheme dicts to a clean summary DataFrame."""
    rows = []
    for d in all_data:
        aum_cr = None
        aum_raw = d.get("aum_raw", "")
        if aum_raw:
            aum_cr = parse_aum(str(aum_raw))

        row = {
            "sr":             d.get("sr"),
            "short_name":     d.get("short_name", d.get("name", "")),
            "name":           d.get("name", ""),
            "category":       d.get("category", ""),
            "weight":         d.get("weight"),
            "mc_id":          d.get("mc_id"),
            "nav":            d.get("nav"),
            "nav_date":       d.get("nav_date"),
            "aum_cr":         aum_cr,
            "expense_ratio":  d.get("expense_ratio"),
            "inception_cagr": d.get("inception_cagr"),
            "ret_1m":         d.get("ret_1m"),
            "ret_3m":         d.get("ret_3m"),
            "ret_6m":         d.get("ret_6m"),
            "ret_1y":         d.get("ret_1y"),
            "cagr_3y":        d.get("cagr_3y"),
            "cagr_5y":        d.get("cagr_5y"),
            "std_dev":        d.get("std_dev"),
            "beta":           d.get("beta"),
            "alpha":          d.get("alpha"),
            "sharpe_ratio":   d.get("sharpe_ratio"),
            "sortino_ratio":  d.get("sortino_ratio"),
            "risk_rating":    d.get("risk_rating"),
            "cat_rank":       d.get("cat_rank"),
            "num_stocks":     d.get("num_stocks"),
            "fund_manager":   d.get("fund_manager", ""),
            "launch_date":    d.get("launch_date", ""),
            "_returns_source": d.get("_returns_source", ""),
            "_risk_source":   d.get("_risk_source", ""),
            "_sources_used":  ", ".join(d.get("_sources_used", [])),
            "fetched_at":     d.get("fetched_at", ""),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    return df


def to_display_df(df: pd.DataFrame) -> pd.DataFrame:
    """Subset & rename for display in Streamlit tables."""
    cols = [c for c in DISPLAY_COLS if c in df.columns]
    out = df[cols].copy()
    out = out.rename(columns=RENAME)
    return out


# ── Portfolio-level aggregations ──────────────────────────────────────────────

def compute_portfolio_summary(df: pd.DataFrame) -> dict:
    """
    Compute portfolio-level averages and totals across all 14 schemes.
    Returns a dict with PORTFOLIO_AVERAGE and PORTFOLIO_TOTAL keys.
    """
    def avg(col):
        s = df[col].dropna() if col in df.columns else pd.Series(dtype=float)
        return round(float(s.mean()), 3) if not s.empty else None

    def total(col):
        s = df[col].dropna() if col in df.columns else pd.Series(dtype=float)
        return round(float(s.sum()), 2) if not s.empty else None

    averages = {
        "avg_aum_cr":         avg("aum_cr"),
        "avg_expense_ratio":  avg("expense_ratio"),
        "avg_nav":            avg("nav"),
        "avg_inception_cagr": avg("inception_cagr"),
        "avg_ret_1m":         avg("ret_1m"),
        "avg_ret_3m":         avg("ret_3m"),
        "avg_ret_6m":         avg("ret_6m"),
        "avg_ret_1y":         avg("ret_1y"),
        "avg_cagr_3y":        avg("cagr_3y"),
        "avg_cagr_5y":        avg("cagr_5y"),
        "avg_std_dev":        avg("std_dev"),
        "avg_beta":           avg("beta"),
        "avg_alpha":          avg("alpha"),
        "avg_sharpe":         avg("sharpe_ratio"),
        "avg_sortino":        avg("sortino_ratio"),
        "avg_cat_rank":       avg("cat_rank"),
        "avg_num_stocks":     avg("num_stocks"),
    }

    totals = {
        "total_aum_cr":       total("aum_cr"),
        "total_num_stocks":   total("num_stocks"),
        "total_net_flows":    total("net_flow") if "net_flow" in df.columns else None,
    }

    # Portfolio health metrics (derived)
    health = {}
    if averages["avg_cagr_5y"] is not None:
        health["avg_portfolio_cagr"] = averages["avg_cagr_5y"]
    if averages["avg_std_dev"] is not None:
        health["avg_portfolio_risk"] = averages["avg_std_dev"]
    if averages["avg_sharpe"] is not None:
        health["avg_portfolio_sharpe"] = averages["avg_sharpe"]
    if averages["avg_alpha"] is not None:
        health["avg_portfolio_alpha"] = averages["avg_alpha"]

    # Portfolio health score (0–100)
    score_parts = []
    if averages["avg_cagr_5y"]:
        cagr_score = min(100, max(0, (averages["avg_cagr_5y"] / 20) * 30))
        score_parts.append(cagr_score)
    if averages["avg_sharpe"]:
        sharpe_score = min(100, max(0, (averages["avg_sharpe"] / 2) * 25))
        score_parts.append(sharpe_score)
    if averages["avg_alpha"]:
        alpha_score = min(100, max(0, (averages["avg_alpha"] / 10) * 25))
        score_parts.append(alpha_score)
    if averages["avg_std_dev"]:
        risk_penalty = min(20, averages["avg_std_dev"] / 25 * 20)
        score_parts.append(20 - risk_penalty)

    health["portfolio_health_score"] = round(sum(score_parts), 1) if score_parts else None

    # Diversification score: rough measure based on num holdings and categories
    num_schemes = len(df)
    num_categories = df["category"].nunique() if "category" in df.columns else 0
    avg_holdings = averages["avg_num_stocks"] or 0
    div_score = min(100, (num_schemes / 14 * 30) + (num_categories / 9 * 30) + (avg_holdings / 100 * 40))
    health["diversification_score"] = round(div_score, 1)

    return {
        "PORTFOLIO_AVERAGE": averages,
        "PORTFOLIO_TOTAL": totals,
        "PORTFOLIO_HEALTH": health,
    }


# ── Overlap Matrix ────────────────────────────────────────────────────────────

def compute_overlap_matrix(holdings_map: dict, scheme_ids: list) -> pd.DataFrame:
    """
    Compute pairwise Jaccard overlap of top-10 holdings per scheme.
    holdings_map: {mc_id: {"top_holdings": [(stock_name, pct), ...]}}
    Returns DataFrame with scheme short names as index/columns.
    """
    sets = {}
    for sid in scheme_ids:
        h = holdings_map.get(sid, {}).get("top_holdings", [])
        sets[sid] = set(s for s, _ in h)

    matrix = pd.DataFrame(index=scheme_ids, columns=scheme_ids, dtype=float)
    for a in scheme_ids:
        for b in scheme_ids:
            if a == b:
                matrix.loc[a, b] = 100.0
            else:
                inter = len(sets[a] & sets[b])
                union = len(sets[a] | sets[b])
                matrix.loc[a, b] = round(inter / union * 100, 1) if union else 0.0
    return matrix
