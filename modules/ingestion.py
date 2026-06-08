"""
modules/ingestion.py  (v2 – Value Research primary source)
-----------------------------------------------------------
Data hierarchy for each scheme:
  1. Value Research (overview, performance, risk, portfolio pages)
  2. MFAPI (NAV history → returns computation fallback)
  3. AMFI NAV feed (raw NAV fallback)

No hardcoded values. Missing data → None + logged.
"""

from __future__ import annotations

import re
import json
import time
import logging
from datetime import datetime, timedelta
from typing import Optional

import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# HTTP helpers
# ──────────────────────────────────────────────────────────────────────────────

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-IN,en;q=0.9",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Referer": "https://www.valueresearchonline.com/",
}

SESSION = requests.Session()
SESSION.headers.update(HEADERS)


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=5))
def _get(url: str, timeout: int = 20) -> requests.Response:
    resp = SESSION.get(url, timeout=timeout)
    resp.raise_for_status()
    return resp


def _safe_float(text: str) -> Optional[float]:
    """Extract first float from a string, return None if not found."""
    if not text:
        return None
    m = re.search(r"-?\d+\.?\d*", str(text).replace(",", ""))
    return float(m.group()) if m else None


def _safe_int(text: str) -> Optional[int]:
    if not text:
        return None
    m = re.search(r"\d+", str(text).replace(",", ""))
    return int(m.group()) if m else None


# ──────────────────────────────────────────────────────────────────────────────
# MFAPI (free, reliable NAV history)
# ──────────────────────────────────────────────────────────────────────────────

MFAPI_DETAIL = "https://api.mfapi.in/mf/{}"

# VR direct-plan IDs → MFAPI scheme codes
VR_TO_MFAPI = {
    42367: 119597,   # Quant Large Cap – Direct – Growth
    16240: 125494,   # SBI Large & Midcap – Direct – Growth
    16425: 119270,   # DSP Large Mid Cap – Direct – Growth
    16474: 145552,   # Bandhan Large & Mid Cap – Direct – Growth
    17134: 120503,   # Kotak Midcap – Direct – Growth
    37843: 120832,   # Invesco India Smallcap – Direct – Growth
    16617: 118989,   # HDFC Small Cap – Direct – Growth
    16026: 119598,   # HDFC Flexi Cap – Direct – Growth
    41707: 147946,   # Kotak Multicap – Direct – Growth
    43569: 147977,   # Canara Robeco Multicap – Direct – Growth
    17161: 125497,   # SBI Infrastructure – Direct – Growth
    17412: 120586,   # ICICI Pru Focused – Direct – Growth
    41096: 120840,   # Invesco India Focused – Direct – Growth
    26271: 120600,   # ICICI Pru Dividend Yield – Direct – Growth
}

# mc_id → MFAPI (legacy fallback)
MC_TO_MFAPI = {
    "MES082": 119597,
    "MSB501": 125494,
    "MDS580": 119270,
    "MAG091": 145552,
    "MKM099": 120503,
    "INVESCO_SC": 120832,
    "MMS025": 118989,
    "MHD1144": 119598,
    "MKM1397": 147946,
    "MCAA002": 147977,
    "MSB520": 125497,
    "MPI643": 120586,
    "MLI1122": 120840,
    "MPI2056": 120600,
}


def fetch_mfapi_data(mfapi_id: int) -> dict:
    try:
        r = _get(MFAPI_DETAIL.format(mfapi_id))
        return r.json()
    except Exception as e:
        logger.warning("mfapi fetch failed for %s: %s", mfapi_id, e)
        return {}


def nav_series_from_mfapi(data: dict) -> pd.Series:
    records = data.get("data", [])
    if not records:
        return pd.Series(dtype=float)
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
    df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
    df = df.dropna().sort_values("date").set_index("date")
    return df["nav"]


def compute_cagr(series: pd.Series, years: float) -> Optional[float]:
    if series.empty or years <= 0:
        return None
    end_date = series.index[-1]
    start_date = end_date - timedelta(days=int(years * 365.25))
    sub = series[series.index >= start_date]
    if len(sub) < 2:
        return None
    actual_years = (sub.index[-1] - sub.index[0]).days / 365.25
    if actual_years <= 0 or sub.iloc[0] <= 0:
        return None
    return round(((sub.iloc[-1] / sub.iloc[0]) ** (1 / actual_years) - 1) * 100, 2)


def compute_returns(series: pd.Series) -> dict:
    if series.empty:
        return {}
    latest_nav = series.iloc[-1]
    latest_date = series.index[-1]

    def pct(days):
        target = latest_date - timedelta(days=days)
        sub = series[series.index <= target]
        if sub.empty:
            return None
        old = sub.iloc[-1]
        return round(((latest_nav / old) - 1) * 100, 2) if old > 0 else None

    inception_years = (latest_date - series.index[0]).days / 365.25
    return {
        "nav":          round(latest_nav, 4),
        "nav_date":     latest_date.strftime("%d %b %Y"),
        "ret_1m":       pct(30),
        "ret_3m":       pct(91),
        "ret_6m":       pct(183),
        "ret_1y":       pct(365),
        "cagr_3y":      compute_cagr(series, 3),
        "cagr_5y":      compute_cagr(series, 5),
        "inception_cagr": compute_cagr(series, inception_years),
        "_returns_source": "mfapi",
    }


def compute_risk_from_nav(series: pd.Series, benchmark_series: Optional[pd.Series] = None) -> dict:
    """
    Compute annualised std-dev, beta, alpha, sharpe, sortino from daily NAV returns.
    benchmark_series: daily return series for Nifty 50 TRI (optional).
    """
    if len(series) < 60:
        return {}

    daily = series.pct_change().dropna()
    ann_factor = 252 ** 0.5
    std_dev = round(daily.std() * ann_factor * 100, 2)

    result = {"std_dev": std_dev, "_risk_source": "mfapi_nav"}

    # Sharpe (assuming risk-free rate ~6.5% p.a. = ~0.0178% daily)
    rf_daily = 6.5 / 252 / 100
    excess = daily - rf_daily
    if excess.std() > 0:
        sharpe = round((excess.mean() / excess.std()) * ann_factor, 2)
        result["sharpe_ratio"] = sharpe

    # Sortino (downside deviation)
    downside = daily[daily < rf_daily]
    if len(downside) > 0:
        dd = (downside ** 2).mean() ** 0.5
        if dd > 0:
            sortino = round((daily.mean() - rf_daily) / dd * ann_factor, 2)
            result["sortino_ratio"] = sortino

    # Beta / Alpha vs benchmark
    if benchmark_series is not None and not benchmark_series.empty:
        bm_daily = benchmark_series.pct_change().dropna()
        # Align
        aligned = pd.concat([daily, bm_daily], axis=1, join="inner")
        aligned.columns = ["fund", "bm"]
        if len(aligned) >= 60:
            cov = aligned["fund"].cov(aligned["bm"])
            var = aligned["bm"].var()
            if var > 0:
                beta = round(cov / var, 3)
                result["beta"] = beta
                # Alpha annualised: a = R_fund - (rf + beta*(R_bm - rf))
                r_fund_ann = (1 + aligned["fund"].mean()) ** 252 - 1
                r_bm_ann   = (1 + aligned["bm"].mean()) ** 252 - 1
                rf_ann     = 0.065
                alpha_ann  = round((r_fund_ann - (rf_ann + beta * (r_bm_ann - rf_ann))) * 100, 2)
                result["alpha"] = alpha_ann

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Nifty 50 TRI via NSE India (free, no auth)
# ──────────────────────────────────────────────────────────────────────────────

NSE_INDEX_URL = (
    "https://www.niftyindices.com/Backpage.aspx/getHistoricaldatatabletoString"
)
NIFTY_TRI_MFAPI = 120716  # NIFTY 50 TRI index fund as proxy (UTI Nifty 50 Index Direct)


def fetch_nifty_series() -> pd.Series:
    """
    Fetch Nifty 50 TRI daily series.
    Uses MFAPI proxy fund (UTI Nifty 50 Index Direct) as a highly correlated proxy.
    Returns empty series on failure – beta/alpha will be skipped.
    """
    try:
        r = _get(MFAPI_DETAIL.format(NIFTY_TRI_MFAPI))
        data = r.json()
        return nav_series_from_mfapi(data)
    except Exception as e:
        logger.warning("Nifty TRI fetch failed: %s", e)
        return pd.Series(dtype=float)


# ──────────────────────────────────────────────────────────────────────────────
# Value Research scraper
# ──────────────────────────────────────────────────────────────────────────────

def _vr_url(vr_base: str, section: str = "") -> str:
    base = vr_base.rstrip("/")
    return f"{base}/#{section}" if section else base


def _text(tag) -> str:
    return tag.get_text(strip=True) if tag else ""


def scrape_vr_overview(vr_base: str) -> dict:
    """
    Scrape the VR overview/main page.
    Extracts: fund name, category, AUM, expense ratio, fund manager, launch date, 
              NAV, category rank, number of stocks.
    """
    url = vr_base.rstrip("/") + "/"
    result = {"source_overview": f"ValueResearch:{url}", "_vr_overview_url": url}
    try:
        r = _get(url)
        soup = BeautifulSoup(r.text, "lxml")

        # ── NAV ──
        nav_tag = soup.find(class_=re.compile(r"nav-value|nav__value|fund-nav", re.I))
        if nav_tag:
            result["nav"] = _safe_float(_text(nav_tag))

        # ── AUM ──  look for "AUM" label → nearby value
        for tag in soup.find_all(string=re.compile(r"^\s*AUM\s*$", re.I)):
            parent = tag.find_parent()
            if parent:
                # Sibling or next element with value
                for sib in [parent.find_next_sibling(), parent.parent.find_next_sibling() if parent.parent else None]:
                    if sib:
                        t = _text(sib)
                        if re.search(r"\d", t):
                            result["aum_raw"] = t
                            break
            if "aum_raw" in result:
                break

        # Alternative: look for common VR AUM containers
        for cls in ["fund-overview__aum", "fund-details__aum"]:
            tag = soup.find(class_=cls)
            if tag and "aum_raw" not in result:
                result["aum_raw"] = _text(tag)

        # Try to find AUM in key-value pairs
        if "aum_raw" not in result:
            for item in soup.find_all("li"):
                txt = _text(item)
                if re.search(r"AUM", txt, re.I) and re.search(r"\d", txt):
                    m = re.search(r"([\d,]+\.?\d*)\s*(?:Cr|Crore|cr)", txt, re.I)
                    if m:
                        result["aum_raw"] = txt
                        break

        # ── Expense Ratio ──
        for tag in soup.find_all(string=re.compile(r"Expense Ratio", re.I)):
            parent = tag.find_parent()
            if parent:
                for sib in [parent.find_next_sibling(), parent.parent.find_next_sibling() if parent.parent else None]:
                    if sib:
                        t = _text(sib)
                        v = _safe_float(t)
                        if v is not None and 0 < v < 5:
                            result["expense_ratio"] = v
                            break
            if "expense_ratio" in result:
                break

        # ── Fund Manager ──
        for tag in soup.find_all(string=re.compile(r"Fund Manager", re.I)):
            parent = tag.find_parent()
            if parent:
                for sib in [parent.find_next_sibling(), parent.parent.find_next_sibling() if parent.parent else None]:
                    if sib:
                        t = _text(sib)
                        if t and len(t) > 3:
                            result["fund_manager"] = t[:100]
                            break
            if "fund_manager" in result:
                break

        # ── Launch Date ──
        for tag in soup.find_all(string=re.compile(r"Launch|Inception", re.I)):
            parent = tag.find_parent()
            if parent:
                for sib in [parent.find_next_sibling(), parent.parent.find_next_sibling() if parent.parent else None]:
                    if sib:
                        t = _text(sib)
                        if re.search(r"\d{4}", t):
                            result["launch_date"] = t[:30]
                            break
            if "launch_date" in result:
                break

        # ── Category Rank ──
        for tag in soup.find_all(string=re.compile(r"Category Rank|Rank in Category", re.I)):
            parent = tag.find_parent()
            if parent:
                for sib in [parent.find_next_sibling(), parent.parent.find_next_sibling() if parent.parent else None]:
                    if sib:
                        v = _safe_int(_text(sib))
                        if v:
                            result["cat_rank"] = v
                            break
            if "cat_rank" in result:
                break

        # ── Number of stocks ──
        for tag in soup.find_all(string=re.compile(r"No\.?\s*of\s*Stocks|No\.\s*of\s*Holdings|Stocks", re.I)):
            parent = tag.find_parent()
            if parent:
                for sib in [parent.find_next_sibling(), parent.parent.find_next_sibling() if parent.parent else None]:
                    if sib:
                        v = _safe_int(_text(sib))
                        if v and v > 1:
                            result["num_stocks"] = v
                            break
            if "num_stocks" in result:
                break

        # ── JSON-LD / structured data mining ──
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                jd = json.loads(script.string or "")
                if isinstance(jd, dict):
                    for k, v in jd.items():
                        if "aum" in k.lower() and "aum_raw" not in result:
                            result["aum_raw"] = str(v)
                        if "expense" in k.lower() and "expense_ratio" not in result:
                            result["expense_ratio"] = _safe_float(str(v))
            except Exception:
                pass

        # ── Try inline JS data (VR embeds JSON in <script> tags) ──
        for script in soup.find_all("script"):
            text = script.string or ""
            # AUM
            if "aum_raw" not in result:
                m = re.search(r'"aum"\s*:\s*"?([^",\}]+)"?', text, re.I)
                if m:
                    result["aum_raw"] = m.group(1).strip()
            # Expense ratio
            if "expense_ratio" not in result:
                m = re.search(r'"expense_ratio"\s*:\s*([\d.]+)', text, re.I)
                if m:
                    v = float(m.group(1))
                    if 0 < v < 5:
                        result["expense_ratio"] = v

    except Exception as e:
        logger.warning("VR overview scrape failed %s: %s", url, e)
        result["_vr_overview_error"] = str(e)

    return result


def scrape_vr_performance(vr_base: str) -> dict:
    """
    Scrape VR #performance section.
    Extracts: returns (1M, 3M, 6M, 1Y, 3Y, 5Y, Since inception).
    """
    url = _vr_url(vr_base, "performance")
    result = {"_vr_perf_url": url}
    try:
        r = _get(url)
        soup = BeautifulSoup(r.text, "lxml")

        # VR renders returns in a table. Try multiple patterns.
        # Pattern 1: table rows with period labels
        period_map = {
            "1 month": "ret_1m", "1m": "ret_1m", "1mo": "ret_1m",
            "3 month": "ret_3m", "3m": "ret_3m", "3mo": "ret_3m",
            "6 month": "ret_6m", "6m": "ret_6m", "6mo": "ret_6m",
            "1 year": "ret_1y",  "1y": "ret_1y",  "1yr": "ret_1y",
            "3 year": "cagr_3y", "3y": "cagr_3y", "3yr": "cagr_3y",
            "5 year": "cagr_5y", "5y": "cagr_5y", "5yr": "cagr_5y",
            "since inception": "inception_cagr", "since launch": "inception_cagr",
        }

        for row in soup.find_all("tr"):
            cells = row.find_all(["td", "th"])
            if not cells:
                continue
            label = cells[0].get_text(strip=True).lower()
            for k, field in period_map.items():
                if k in label and field not in result:
                    # Fund return is usually 2nd column (index 1)
                    for idx in range(1, min(4, len(cells))):
                        v = _safe_float(cells[idx].get_text(strip=True))
                        if v is not None:
                            result[field] = v
                            break
                    break

        # Pattern 2: VR sometimes uses div-based layout
        for div in soup.find_all("div", class_=re.compile(r"return|period|perf", re.I)):
            text = div.get_text(separator=" ", strip=True).lower()
            for k, field in period_map.items():
                if k in text and field not in result:
                    nums = re.findall(r"-?\d+\.?\d*", text)
                    if nums:
                        v = float(nums[0])
                        if -50 < v < 200:   # sanity check
                            result[field] = round(v, 2)
                    break

        # Pattern 3: JSON embedded in scripts
        for script in soup.find_all("script"):
            text = script.string or ""
            if "performance" in text.lower() or "return" in text.lower():
                for pattern, field in [
                    (r'"ret_1m"\s*:\s*([\d.-]+)', "ret_1m"),
                    (r'"ret_3m"\s*:\s*([\d.-]+)', "ret_3m"),
                    (r'"ret_6m"\s*:\s*([\d.-]+)', "ret_6m"),
                    (r'"ret_1y"\s*:\s*([\d.-]+)', "ret_1y"),
                    (r'"ret_3y"\s*:\s*([\d.-]+)', "cagr_3y"),
                    (r'"ret_5y"\s*:\s*([\d.-]+)', "cagr_5y"),
                ]:
                    m = re.search(pattern, text, re.I)
                    if m and field not in result:
                        result[field] = round(float(m.group(1)), 2)

    except Exception as e:
        logger.warning("VR performance scrape failed %s: %s", url, e)
        result["_vr_perf_error"] = str(e)

    return result


def scrape_vr_risk(vr_base: str) -> dict:
    """
    Scrape VR #risk section.
    Extracts: std_dev, beta, alpha, sharpe_ratio, sortino_ratio, risk rating.
    """
    url = _vr_url(vr_base, "risk")
    result = {"_vr_risk_url": url}
    try:
        r = _get(url)
        soup = BeautifulSoup(r.text, "lxml")

        field_map = {
            "standard deviation": "std_dev",
            "std dev": "std_dev",
            "beta": "beta",
            "alpha": "alpha",
            "sharpe": "sharpe_ratio",
            "sortino": "sortino_ratio",
            "mean return": "mean_return",
        }

        # Pattern 1: table rows
        for row in soup.find_all("tr"):
            cells = row.find_all(["td", "th"])
            if not cells:
                continue
            label = cells[0].get_text(strip=True).lower()
            for k, field in field_map.items():
                if k in label and field not in result:
                    for idx in range(1, min(4, len(cells))):
                        v = _safe_float(cells[idx].get_text(strip=True))
                        if v is not None:
                            result[field] = v
                            break
                    break

        # Pattern 2: key-value divs
        for item in soup.find_all(["div", "li", "span"]):
            text = item.get_text(separator=" ", strip=True).lower()
            for k, field in field_map.items():
                if k in text and field not in result:
                    nums = re.findall(r"-?\d+\.?\d*", text)
                    if nums:
                        v = float(nums[0])
                        # Sanity ranges
                        if field == "std_dev" and 0 < v < 100:
                            result[field] = round(v, 2)
                        elif field == "beta" and 0 < v < 5:
                            result[field] = round(v, 3)
                        elif field in ("sharpe_ratio", "sortino_ratio", "alpha") and -10 < v < 50:
                            result[field] = round(v, 2)
                    break

        # VR risk rating (Low / Below Average / Average / Above Average / High)
        for tag in soup.find_all(string=re.compile(r"risk grade|risk rating|risk level", re.I)):
            parent = tag.find_parent()
            if parent:
                sib = parent.find_next_sibling()
                if sib:
                    result["risk_rating"] = _text(sib)[:30]

        # Pattern 3: embedded JSON
        for script in soup.find_all("script"):
            text = script.string or ""
            for pattern, field in [
                (r'"std_dev"\s*:\s*([\d.-]+)', "std_dev"),
                (r'"beta"\s*:\s*([\d.-]+)', "beta"),
                (r'"alpha"\s*:\s*([\d.-]+)', "alpha"),
                (r'"sharpe"\s*:\s*([\d.-]+)', "sharpe_ratio"),
                (r'"sortino"\s*:\s*([\d.-]+)', "sortino_ratio"),
            ]:
                m = re.search(pattern, text, re.I)
                if m and field not in result:
                    result[field] = round(float(m.group(1)), 3)

    except Exception as e:
        logger.warning("VR risk scrape failed %s: %s", url, e)
        result["_vr_risk_error"] = str(e)

    return result


def scrape_vr_portfolio(vr_base: str) -> dict:
    """
    Scrape VR #fund-portfolio section.
    Extracts: top holdings (name, weight %), sector allocation, market cap allocation,
              cash %, num_stocks.
    """
    url = _vr_url(vr_base, "fund-portfolio")
    result = {
        "_vr_portfolio_url": url,
        "top_holdings": [],
        "sector": [],
        "market_cap": [],
        "num_stocks": None,
        "cash_pct": None,
    }
    try:
        r = _get(url)
        soup = BeautifulSoup(r.text, "lxml")

        # ── Top Holdings ──
        # VR shows holdings in a table with stock name + weight
        holdings = []
        for table in soup.find_all("table"):
            rows = table.find_all("tr")
            for row in rows:
                cells = row.find_all(["td", "th"])
                if len(cells) >= 2:
                    name = _text(cells[0])
                    pct_text = _text(cells[1])
                    pct = _safe_float(pct_text)
                    # Filter: name should look like a stock name, pct 0-30%
                    if name and pct is not None and 0 < pct <= 30 and len(name) > 2:
                        if not re.match(r"^[\d.%]+$", name):
                            holdings.append((name, round(pct, 2)))

        # Deduplicate, keep top 10 by weight
        seen = set()
        unique_holdings = []
        for name, pct in sorted(holdings, key=lambda x: -x[1]):
            if name not in seen:
                seen.add(name)
                unique_holdings.append((name, pct))
            if len(unique_holdings) >= 10:
                break
        result["top_holdings"] = unique_holdings

        # ── Sector Allocation ──
        sectors = []
        for tag in soup.find_all(string=re.compile(r"sector|industry", re.I)):
            parent = tag.find_parent("table") or tag.find_parent("div")
            if parent:
                for row in parent.find_all("tr"):
                    cells = row.find_all(["td", "th"])
                    if len(cells) >= 2:
                        s_name = _text(cells[0])
                        pct = _safe_float(_text(cells[-1]))
                        if s_name and pct and 0 < pct <= 100 and len(s_name) > 2:
                            if not re.match(r"^[\d.%]+$", s_name):
                                sectors.append((s_name, round(pct, 1)))
                if sectors:
                    break

        if sectors:
            # Top 8 sectors
            result["sector"] = sorted(sectors, key=lambda x: -x[1])[:8]

        # ── Market Cap ──
        mcap_labels = {
            "large": "Large Cap", "giant": "Large Cap",
            "mid": "Mid Cap", "small": "Small Cap",
            "micro": "Micro Cap", "cash": "Cash",
        }
        mcap = {}
        for tag in soup.find_all(string=re.compile(r"market cap|market capitalisation|large cap|mid cap|small cap", re.I)):
            parent = tag.find_parent("table") or tag.find_parent("div")
            if parent:
                for row in parent.find_all("tr"):
                    cells = row.find_all(["td", "th"])
                    if len(cells) >= 2:
                        label = _text(cells[0]).lower()
                        pct = _safe_float(_text(cells[-1]))
                        for k, v in mcap_labels.items():
                            if k in label and pct and 0 < pct <= 100:
                                mcap[v] = round(pct, 1)
                if mcap:
                    break

        if mcap:
            result["market_cap"] = list(mcap.items())

        # ── Cash / num_stocks ──
        for tag in soup.find_all(string=re.compile(r"cash|number of stocks|no\.\s*of\s*stocks", re.I)):
            parent = tag.find_parent()
            if parent:
                sib = parent.find_next_sibling()
                if sib:
                    t = _text(sib)
                    if "cash" in tag.get_text(strip=True).lower():
                        v = _safe_float(t)
                        if v is not None and 0 <= v <= 50:
                            result["cash_pct"] = v
                    else:
                        v = _safe_int(t)
                        if v and v > 1:
                            result["num_stocks"] = v

        # If holdings found, derive num_stocks if still missing
        if not result["num_stocks"] and unique_holdings:
            # VR often shows total on the page
            for tag in soup.find_all(string=re.compile(r"(\d+)\s+stocks?|stocks?\s*:\s*(\d+)", re.I)):
                m = re.search(r"(\d+)", _text(tag.find_parent() or tag))
                if m:
                    v = int(m.group(1))
                    if v > 10:
                        result["num_stocks"] = v
                        break

    except Exception as e:
        logger.warning("VR portfolio scrape failed %s: %s", url, e)
        result["_vr_portfolio_error"] = str(e)

    return result


def scrape_vr_other(vr_base: str) -> dict:
    """
    Scrape VR #other section.
    Extracts: flows (net, inflow, outflow).
    """
    url = _vr_url(vr_base, "other")
    result = {"_vr_other_url": url}
    try:
        r = _get(url)
        soup = BeautifulSoup(r.text, "lxml")

        flow_map = {
            "net flow": "net_flow", "net flows": "net_flow",
            "inflow": "inflow", "purchases": "inflow",
            "outflow": "outflow", "redemption": "outflow",
        }
        for tag in soup.find_all(string=re.compile(r"flow|inflow|outflow|redemption|purchase", re.I)):
            parent = tag.find_parent()
            label = tag.get_text(strip=True).lower()
            for k, field in flow_map.items():
                if k in label and field not in result:
                    if parent:
                        sib = parent.find_next_sibling()
                        if sib:
                            v = _safe_float(_text(sib))
                            if v is not None:
                                result[field] = v
                    break

    except Exception as e:
        logger.warning("VR other scrape failed %s: %s", url, e)
        result["_vr_other_error"] = str(e)

    return result


# ──────────────────────────────────────────────────────────────────────────────
# AMFI NAV feed (fallback for raw NAV)
# ──────────────────────────────────────────────────────────────────────────────

AMFI_NAV_URL = "https://www.amfiindia.com/spages/NAVAll.txt"


def fetch_amfi_nav(scheme_code: int) -> dict:
    try:
        r = _get(AMFI_NAV_URL, timeout=25)
        for line in r.text.splitlines():
            parts = line.split(";")
            if len(parts) >= 5 and str(scheme_code) in parts[0]:
                return {
                    "amfi_nav": _safe_float(parts[4]),
                    "amfi_date": parts[7].strip() if len(parts) > 7 else None,
                }
    except Exception as e:
        logger.warning("AMFI NAV fetch failed: %s", e)
    return {}


# ──────────────────────────────────────────────────────────────────────────────
# Top-level: fetch all data for one scheme
# ──────────────────────────────────────────────────────────────────────────────

def fetch_scheme_data(scheme: dict) -> dict:
    """
    Aggregate all data for one scheme dict (from schemes.py).
    Returns enriched dict ready for display/cleaning.

    Priority:
      Value Research → MFAPI → AMFI
    """
    mc_id   = scheme["mc_id"]
    vr_id   = scheme.get("vr_id")
    vr_base = scheme.get("vr_base", "")
    mfapi_id = VR_TO_MFAPI.get(vr_id) or MC_TO_MFAPI.get(mc_id)

    result = {
        **scheme,
        "fetched_at": datetime.now().isoformat(),
        "_sources_used": [],
    }

    # ── 1. MFAPI: NAV history (most reliable free source) ──
    nav_series = pd.Series(dtype=float)
    if mfapi_id:
        raw = fetch_mfapi_data(mfapi_id)
        nav_series = nav_series_from_mfapi(raw)
        mfapi_meta = raw.get("meta", {})
        result["mfapi_id"] = mfapi_id
        if mfapi_meta.get("fund_house"):
            result["fund_house"] = mfapi_meta["fund_house"]
        if mfapi_meta.get("scheme_start_date") and not result.get("launch_date"):
            result["launch_date"] = mfapi_meta["scheme_start_date"]
        if not nav_series.empty:
            result["_sources_used"].append("mfapi_nav")

    # ── 2. Compute returns from NAV history ──
    mfapi_returns = {}
    if not nav_series.empty:
        mfapi_returns = compute_returns(nav_series)
        result.update(mfapi_returns)

    # ── 3. Fetch Nifty TRI series for beta/alpha ──
    nifty_series = fetch_nifty_series()

    # ── 4. Compute risk metrics from NAV history ──
    if not nav_series.empty:
        risk = compute_risk_from_nav(nav_series, nifty_series if not nifty_series.empty else None)
        result.update(risk)
        if risk:
            result["_sources_used"].append("mfapi_risk")

    # ── 5. Keep 3Y NAV series for charts ──
    if not nav_series.empty:
        cutoff = nav_series.index[-1] - timedelta(days=3 * 365)
        result["_nav_series"] = nav_series[nav_series.index >= cutoff]
    else:
        result["_nav_series"] = nav_series

    # ── 6. Value Research – Overview (AUM, expense ratio, fund manager, etc.) ──
    if vr_base:
        vr_overview = scrape_vr_overview(vr_base)
        # Only overwrite if VR provides a value and current is missing
        for k, v in vr_overview.items():
            if v is not None and not str(k).startswith("_"):
                if k not in result or result[k] is None:
                    result[k] = v
        if not any(k.startswith("_vr_overview_error") for k in vr_overview):
            result["_sources_used"].append("vr_overview")

        # ── 7. Value Research – Performance (returns – overwrite MFAPI if available) ──
        vr_perf = scrape_vr_performance(vr_base)
        perf_fields = ["ret_1m", "ret_3m", "ret_6m", "ret_1y", "cagr_3y", "cagr_5y", "inception_cagr"]
        vr_perf_found = 0
        for k in perf_fields:
            if k in vr_perf and vr_perf[k] is not None:
                result[k] = vr_perf[k]
                vr_perf_found += 1
        if vr_perf_found > 0:
            result["_returns_source"] = "value_research"
            result["_sources_used"].append("vr_performance")

        # ── 8. Value Research – Risk (overwrite computed values if available) ──
        vr_risk = scrape_vr_risk(vr_base)
        risk_fields = ["std_dev", "beta", "alpha", "sharpe_ratio", "sortino_ratio", "risk_rating"]
        vr_risk_found = 0
        for k in risk_fields:
            if k in vr_risk and vr_risk[k] is not None:
                result[k] = vr_risk[k]
                vr_risk_found += 1
        if vr_risk_found > 0:
            result["_risk_source"] = "value_research"
            result["_sources_used"].append("vr_risk")

        # ── 9. Value Research – Portfolio (holdings, sectors) ──
        vr_port = scrape_vr_portfolio(vr_base)
        if vr_port.get("top_holdings"):
            result["_vr_holdings"]  = vr_port["top_holdings"]
            result["_vr_sector"]    = vr_port.get("sector", [])
            result["_vr_market_cap"]= vr_port.get("market_cap", [])
            result["_vr_cash_pct"]  = vr_port.get("cash_pct")
            if vr_port.get("num_stocks") and not result.get("num_stocks"):
                result["num_stocks"] = vr_port["num_stocks"]
            result["_sources_used"].append("vr_portfolio")

        # ── 10. VR Other (flows) ──
        vr_other = scrape_vr_other(vr_base)
        for k in ["net_flow", "inflow", "outflow"]:
            if vr_other.get(k) is not None and result.get(k) is None:
                result[k] = vr_other[k]
        if any(k in vr_other for k in ["net_flow", "inflow", "outflow"]):
            result["_sources_used"].append("vr_flows")

    # ── 11. Log missing critical fields ──
    for field in ["aum_raw", "expense_ratio", "fund_manager", "nav", "cagr_5y"]:
        if not result.get(field):
            logger.info("[%s] Field '%s' unavailable from all sources", mc_id, field)

    return result


# ──────────────────────────────────────────────────────────────────────────────
# Holdings accessor (uses VR scraped data, falls back to empty)
# ──────────────────────────────────────────────────────────────────────────────

def get_holdings(mc_id: str, scheme_data: Optional[dict] = None) -> dict:
    """
    Return holdings dict for a scheme.
    If scheme_data (from fetch_scheme_data) is provided, uses live VR data.
    Returns empty structure if no live data available — no hardcoded fallback.
    """
    empty = {
        "top_holdings": [],
        "sector": [],
        "market_cap": [],
        "num_stocks": None,
        "cash_pct": None,
        "_source": "unavailable",
    }

    if scheme_data is None:
        return empty

    holdings = scheme_data.get("_vr_holdings", [])
    if not holdings:
        return empty

    return {
        "top_holdings": holdings,
        "sector":       scheme_data.get("_vr_sector", []),
        "market_cap":   scheme_data.get("_vr_market_cap", []),
        "num_stocks":   scheme_data.get("num_stocks"),
        "cash_pct":     scheme_data.get("_vr_cash_pct"),
        "_source":      "value_research",
    }
