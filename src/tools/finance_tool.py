"""src/tools/finance_tool.py — live stock data via lightweight HTTP requests."""

import logging
import re
from datetime import datetime, timezone
from typing import Optional

import requests
from langchain_core.tools import Tool

logger = logging.getLogger(__name__)

_NAME_TO_TICKER = {
    "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL", "alphabet": "GOOGL",
    "amazon": "AMZN", "meta": "META", "facebook": "META", "tesla": "TSLA",
    "nvidia": "NVDA", "netflix": "NFLX", "berkshire": "BRK-B", "visa": "V",
    "jpmorgan": "JPM", "walmart": "WMT",
}

_YAHOO_URLS = (
    "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}",
    "https://query2.finance.yahoo.com/v8/finance/chart/{symbol}",
)
_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _resolve_ticker(text: str) -> str:
    """Company name -> ticker (whole-word match); otherwise assume it is already a ticker."""
    s = text.strip()
    for word in re.findall(r"[a-z]+", s.lower()):
        if word in _NAME_TO_TICKER:
            return _NAME_TO_TICKER[word]
    return s.upper()


def _fmt_money(value: Optional[float], currency: str) -> str:
    return "N/A" if value is None else f"{value:,.2f} {currency}"


def _fetch_yahoo_meta(symbol: str) -> Optional[dict]:
    """Fetch quote metadata from Yahoo Finance v8 chart API without yfinance/pandas."""
    for template in _YAHOO_URLS:
        try:
            resp = requests.get(
                template.format(symbol=symbol),
                headers=_HEADERS,
                timeout=10,
            )
            if resp.status_code != 200:
                continue
            payload = resp.json()
            results = (payload.get("chart") or {}).get("result") or []
            if results and isinstance(results[0], dict):
                meta = results[0].get("meta") or {}
                if meta.get("regularMarketPrice") is not None:
                    return meta
        except Exception:
            continue
    return None


def create_finance_tool() -> Tool:
    def get_stock_data(text: str) -> str:
        symbol = _resolve_ticker(text)
        if not symbol:
            return "ERROR: no ticker or company name provided."

        try:
            meta = _fetch_yahoo_meta(symbol)
            if not meta:
                return (
                    f"ERROR: no market data found for '{text}' (tried '{symbol}'). "
                    "Check the ticker symbol."
                )

            price = meta.get("regularMarketPrice")
            currency = meta.get("currency") or "USD"
            high = meta.get("fiftyTwoWeekHigh")
            low = meta.get("fiftyTwoWeekLow")
            prev_close = meta.get("chartPreviousClose") or meta.get("previousClose")
            change_pct = meta.get("regularMarketChangePercent")
            if change_pct is None and price is not None and prev_close:
                change_pct = ((price - prev_close) / prev_close) * 100.0

            change_str = f"{change_pct:+.2f}%" if change_pct is not None else "N/A"
            name = meta.get("shortName") or meta.get("longName") or symbol
            as_of = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            return (
                f"Stock: {name} ({symbol}) | Price: {_fmt_money(price, currency)} | "
                f"Change: {change_str} | 52W High: {_fmt_money(high, currency)} | "
                f"52W Low: {_fmt_money(low, currency)} | "
                f"Retrieved {as_of} (Yahoo Finance; may be delayed ~15 min)"
            )
        except Exception:
            logger.exception("Stock lookup failed for %s", symbol)
            return (
                f"ERROR: could not retrieve stock data for '{text}'. "
                "The ticker may be invalid or the data service unavailable."
            )

    return Tool(
        name="get_stock_data",
        func=get_stock_data,
        description=(
            "Get live market data (price, daily change, 52-week range) for ONE publicly "
            "traded company. Do not use for company news or strategy; use web_search or "
            "search_knowledge_base for those. "
            "Input: a ticker symbol (AAPL) or a well-known company name (Apple)."
        ),
    )
