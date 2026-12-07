"""src/tool_registry.py — builds the tool list from configuration."""

import os
from dataclasses import dataclass
from typing import List, Optional

from langchain_core.tools import BaseTool, StructuredTool
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools import WikipediaQueryRun
import requests
import time


@dataclass
class ToolConfig:
    domain_description: str = "the user's uploaded documents"
    tavily_api_key: Optional[str] = None
    openweathermap_api_key: Optional[str] = None


def _env(name: str) -> Optional[str]:
    """Return an env var, or None if it is empty or still a placeholder."""
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith("your_") or value.lower().endswith("_here"):
        return None
    return value


def _search_knowledge_base(vector_store, query: str) -> str:
    """Search the local FAISS index for relevant documents."""
    if vector_store is None:
        return "ERROR: Knowledge base not available (no documents indexed)."

    try:
        docs = vector_store.similarity_search_with_relevance_scores(query, k=4)
    except Exception as e:
        return f"ERROR: Vector search failed: {e}"

    if not docs:
        return "No relevant documents found in the knowledge base."

    results = []
    for i, (doc, score) in enumerate(docs, 1):
        if score < 0.3:
            continue
        src = doc.metadata.get("source", f"doc_{i}")
        results.append(f"[{i}] ({src}) {doc.page_content[:500]}")

    if not results:
        return "No relevant documents found in the knowledge base."

    return "Knowledge base results:\n" + "\n".join(results)


def _get_stock_data(symbol: str) -> str:
    """Get current stock price using free APIs with fallback."""
    symbol = symbol.upper()

    # Primary: Financial Modeling Prep (free demo key works)
    try:
        url = f"https://financialmodelingprep.com/api/v3/quote/{symbol}?apikey=demo"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            if data and isinstance(data, list) and len(data) > 0:
                d = data[0]
                price = d.get("price")
                name = d.get("name", symbol)
                change = d.get("change")
                change_pct = d.get("changesPercentage")
                if price:
                    change_str = ""
                    if change is not None and change_pct is not None:
                        direction = "▲" if change >= 0 else "▼"
                        change_str = f" {direction} {abs(change):.2f} ({abs(change_pct):.2f}%)"
                    return f"Stock: {name} ({symbol}) | Price: {price:.2f} USD{change_str} [via FMP]"
    except Exception:
        pass

    # Fallback: Twelve Data (free tier)
    try:
        url = f"https://api.twelvedata.com/price?symbol={symbol}&apikey=demo"
        resp = requests.get(url, timeout=10)
        if resp.status_code == 200:
            data = resp.json()
            price = data.get("price")
            if price:
                return f"Stock: {symbol} | Price: {float(price):.2f} USD [via TwelveData]"
    except Exception:
        pass

    # Last resort: yfinance with longer delay
    try:
        import yfinance as yf
        time.sleep(1)
        ticker = yf.Ticker(symbol)
        info = ticker.info
        price = info.get("currentPrice") or info.get("regularMarketPrice")
        if price:
            return f"Stock: {symbol} | Price: {price:.2f} USD [via Yahoo]"
    except Exception:
        pass

    return "ERROR: Stock data fetch failed — rate limited or API unavailable."


def _get_weather(city: str) -> str:
    """Get current weather for a city. Requires OPENWEATHERMAP_API_KEY."""
    api_key = _env("OPENWEATHERMAP_API_KEY")
    if not api_key:
        return "ERROR: Weather tool not configured (missing OPENWEATHERMAP_API_KEY)."

    try:
        url = "https://api.openweathermap.org/data/2.5/weather"
        params = {"q": city, "appid": api_key, "units": "metric"}
        resp = requests.get(url, params=params, timeout=10)
        if resp.status_code != 200:
            return f"ERROR: Weather API returned {resp.status_code}: {resp.text}"

        data = resp.json()
        temp = data["main"]["temp"]
        desc = data["weather"][0]["description"]
        humidity = data["main"]["humidity"]
        wind = data["wind"]["speed"]
        return f"Weather in {city}: {temp:.1f}°C, {desc}, humidity {humidity}%, wind {wind} m/s"
    except Exception as e:
        return f"ERROR: Weather fetch failed: {e}"


def _web_search(query: str) -> str:
    """Search the web for recent information. Requires TAVILY_API_KEY."""
    api_key = _env("TAVILY_API_KEY")
    if not api_key:
        return "ERROR: Web search not configured (missing TAVILY_API_KEY)."

    try:
        url = "https://api.tavily.com/search"
        payload = {
            "api_key": api_key,
            "query": query,
            "max_results": 5,
            "search_depth": "basic",
            "include_answer": True,
        }
        resp = requests.post(url, json=payload, timeout=15)
        if resp.status_code != 200:
            return f"ERROR: Web search API returned {resp.status_code}: {resp.text}"

        data = resp.json()
        answer = data.get("answer", "")
        results = data.get("results", [])

        lines = []
        if answer:
            lines.append(f"Answer: {answer}")
        for i, r in enumerate(results, 1):
            title = r.get("title", "")
            url = r.get("url", "")
            content = r.get("content", "")[:300]
            lines.append(f"[{i}] {title} ({url})\n{content}")

        if not lines:
            return "Web search returned no results."

        return "Web search results:\n" + "\n\n".join(lines)
    except Exception as e:
        return f"ERROR: Web search failed: {e}"


def _search_wikipedia(query: str) -> str:
    """Search Wikipedia for background information."""
    try:
        wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=3, doc_content_chars_max=800))
        result = wiki.run(query)
        if not result or "not found" in result.lower():
            return f"Wikipedia: No article found for '{query}'."
        return f"Wikipedia result:\n{result}"
    except Exception as e:
        return f"ERROR: Wikipedia search failed: {e}"


def build_tool_registry(vector_store, config: ToolConfig) -> List[BaseTool]:
    """Build the list of tools available to the agent."""
    tools: List[BaseTool] = []

    # Knowledge base search (always available, but warns if empty)
    if vector_store is None:
        print("⚠️  Skipping search_knowledge_base: no documents indexed.")
    else:
        tools.append(StructuredTool.from_function(
            func=lambda q: _search_knowledge_base(vector_store, q),
            name="search_knowledge_base",
            description=f"Search {config.domain_description}. Use for questions about 'our', 'my', or internal documents, policies, or strategy.",
        ))

    # Stock data (always available via free APIs)
    tools.append(StructuredTool.from_function(
        func=_get_stock_data,
        name="get_stock_data",
        description="Get live stock price and market data for a listed company (e.g., AAPL, NVDA).",
    ))

    # Weather (conditional on API key)
    if _env("OPENWEATHERMAP_API_KEY"):
        tools.append(StructuredTool.from_function(
            func=_get_weather,
            name="get_weather",
            description="Get current weather (not forecasts) for a city.",
        ))
    else:
        print("⚠️  Skipping get_weather: OPENWEATHERMAP_API_KEY not set.")

    # Web search (conditional on API key)
    if _env("TAVILY_API_KEY"):
        tools.append(StructuredTool.from_function(
            func=_web_search,
            name="web_search",
            description="Search the web for recent news and facts that may have changed recently.",
        ))
    else:
        print("⚠️  Skipping web_search: TAVILY_API_KEY not set.")

    # Wikipedia (always available)
    tools.append(StructuredTool.from_function(
        func=_search_wikipedia,
        name="search_wikipedia",
        description="Get stable background information on a named person, place, concept, or event.",
    ))

    return tools


def get_tool_descriptions(tools: List[BaseTool]) -> str:
    """Generate a human-readable list of enabled tools."""
    lines = ["Enabled tools:"]
    for t in tools:
        lines.append(f"  • {t.name}: {t.description}")
    return "\n".join(lines)