"""src/tools/finance_tool.py — live stock data via yfinance."""

import logging
import re
from datetime import datetime, timezone

import yfinance as yf
from langchain_core.tools import Tool

logger = logging.getLogger(__name__)

_NAME_TO_TICKER = {
    "apple": "AAPL", "microsoft": "MSFT", "google": "GOOGL", "alphabet": "GOOGL",
    "amazon": "AMZN", "meta": "META", "facebook": "META", "tesla": "TSLA",
    "nvidia": "NVDA", "netflix": "NFLX", "berkshire": "BRK-B", "visa": "V",
    "jpmorgan": "JPM", "walmart": "WMT",
}


def _resolve_ticker(text: str) -> str:
    """Company name -> ticker (whole-word match); otherwise assume it is already a ticker."""
    s = text.strip()
    for word in re.findall(r"[a-z]+", s.lower()):
        if word in _NAME_TO_TICKER:
            return _NAME_TO_TICKER[word]
    return s.upper()


def _safe_attr(obj, attr):
    try:
        return getattr(obj, attr)
    except Exception:
        return None


def _fmt_money(value, currency: str) -> str:
    return "N/A" if value is None else f"{value:,.2f} {currency}"


def _fmt_cap(cap, currency: str) -> str:
    if cap is None:
        return "N/A"
    for limit, suffix in ((1e12, "T"), (1e9, "B"), (1e6, "M")):
        if cap >= limit:
            return f"{cap / limit:.2f}{suffix} {currency}"
    return f"{cap:,.0f} {currency}"


def create_finance_tool() -> Tool:
    def get_stock_data(text: str) -> str:
        symbol = _resolve_ticker(text)
        if not symbol:
            return "ERROR: no ticker or company name provided."

        try:
            ticker = yf.Ticker(symbol)
            fast = ticker.fast_info
            price = _safe_attr(fast, "last_price")
            if price is None:
                return (
                    f"ERROR: no market data found for '{text}' (tried '{symbol}'). "
                    "Check the ticker symbol."
                )
            currency = _safe_attr(fast, "currency") or "USD"
            high = _safe_attr(fast, "year_high")
            low = _safe_attr(fast, "year_low")
            cap = _safe_attr(fast, "market_cap")

            # .info is slow and flaky; if it fails we still return the price.
            pe = None
            try:
                pe = ticker.info.get("trailingPE")
            except Exception:
                logger.info("P/E unavailable for %s", symbol)

            as_of = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            return (
                f"Stock: {symbol} | Price: {_fmt_money(price, currency)} | "
                f"52W High: {_fmt_money(high, currency)} | 52W Low: {_fmt_money(low, currency)} | "
                f"P/E: {f'{pe:.1f}' if pe else 'N/A'} | Market cap: {_fmt_cap(cap, currency)} | "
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
            "Get live market data (price, 52-week range, P/E, market cap) for ONE publicly "
            "traded company. Do not use for company news or strategy; use web_search or "
            "search_knowledge_base for those. "
            "Input: a ticker symbol (AAPL) or a well-known company name (Apple)."
        ),
    )