"""Tests for all tools in src/tools/."""

from types import SimpleNamespace

import requests
import wikipedia
from langchain_core.documents import Document

from src.knowledge_indexer import LocalVectorStore
from src.tools.finance_tool import _resolve_ticker, create_finance_tool
from src.tools.rag_tool import create_rag_tool
from src.tools.weather_tool import create_weather_tool
from src.tools.web_search_tool import create_web_search_tool
from src.tools.wiki_tool import create_wiki_tool


def test_rag_tool_formats_pages_and_filters_distance():
    docs = [
        Document(
            page_content="Acme Phase 1 pilots an internal support assistant.",
            metadata={"source": "ai_plan.pdf", "page": 0},
        ),
        Document(
            page_content="Cafeteria menu serves pasta on Tuesdays.",
            metadata={"source": "menu.txt"},
        ),
    ]
    vs = LocalVectorStore.from_documents(docs, mode="tfidf")
    tool = create_rag_tool(vs, domain_description="company docs", max_distance=1.6)

    out = tool.func("Phase 1 support assistant")
    assert "(ai_plan.pdf, page 1)" in out
    assert "pasta" not in out

    empty = tool.func("submarine propulsion")
    assert "No relevant information" in empty


def test_finance_tool_ticker_resolution_and_http(mocker):
    assert _resolve_ticker("Apple") == "AAPL"
    assert _resolve_ticker("nvda") == "NVDA"

    mock_resp = mocker.Mock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "chart": {
            "result": [
                {
                    "meta": {
                        "shortName": "Apple Inc.",
                        "currency": "USD",
                        "regularMarketPrice": 225.5,
                        "chartPreviousClose": 220.0,
                        "fiftyTwoWeekHigh": 240.0,
                        "fiftyTwoWeekLow": 165.0,
                    }
                }
            ]
        }
    }
    mocker.patch("src.tools.finance_tool.requests.get", return_value=mock_resp)

    tool = create_finance_tool()
    res = tool.func("Apple")
    assert "AAPL" in res
    assert "225.50 USD" in res
    assert "+2.50%" in res

    mock_fail = mocker.Mock(status_code=404)
    mocker.patch("src.tools.finance_tool.requests.get", return_value=mock_fail)
    err = tool.func("INVALIDTICKER")
    assert err.startswith("ERROR:")


def test_weather_tool_success_and_no_key_leak(mocker):
    secret_key = "SUPER_SECRET_OWM_KEY"
    tool = create_weather_tool(secret_key)

    ok_resp = mocker.Mock(status_code=200)
    ok_resp.json.return_value = {
        "name": "London",
        "sys": {"country": "GB"},
        "main": {"temp": 14.2, "feels_like": 13.0, "humidity": 72},
        "weather": [{"description": "light rain"}],
        "wind": {"speed": 5.0},
    }
    mocker.patch("src.tools.weather_tool.requests.get", return_value=ok_resp)
    res = tool.func("London")
    assert "London, GB" in res
    assert "14.2°C" in res

    # Simulate HTTPError whose exception text contains the secret URL key
    err_resp = mocker.Mock(status_code=500)
    http_err = requests.exceptions.HTTPError(
        f"500 Server Error for url: https://api.openweathermap.org?appid={secret_key}",
        response=err_resp,
    )
    err_resp.raise_for_status.side_effect = http_err
    mocker.patch("src.tools.weather_tool.requests.get", return_value=err_resp)
    out = tool.func("London")
    assert out == "ERROR: weather service returned HTTP 500."
    assert secret_key not in out


def test_wiki_tool_success_and_disambiguation(mocker):
    tool = create_wiki_tool()

    mocker.patch("src.tools.wiki_tool.wikipedia.search", return_value=["Transformer (deep learning)"])
    mocker.patch(
        "src.tools.wiki_tool.wikipedia.page",
        return_value=SimpleNamespace(
            title="Transformer (deep learning)",
            url="https://en.wikipedia.org/wiki/Transformer_(deep_learning)",
            summary="A transformer is a deep learning architecture.",
        ),
    )
    res = tool.func("transformer neural networks")
    assert "https://en.wikipedia.org/wiki/Transformer_(deep_learning)" in res

    mocker.patch("src.tools.wiki_tool.wikipedia.search", return_value=["Python"])
    mocker.patch(
        "src.tools.wiki_tool.wikipedia.page",
        side_effect=wikipedia.exceptions.DisambiguationError("Python", ["Python (programming language)", "Python (snake)"]),
    )
    amb = tool.func("Python")
    assert amb.startswith("AMBIGUOUS:")
    assert "Python (programming language)" in amb


def test_web_search_tool_success_and_error(mocker):
    mock_client = mocker.Mock()
    mock_client.search.return_value = {
        "results": [
            {
                "title": "AI News",
                "url": "https://example.com/ai",
                "content": "Latest developments in AI.",
            }
        ]
    }
    mocker.patch("src.tools.web_search_tool.TavilyClient", return_value=mock_client)

    tool = create_web_search_tool("tvly-test")
    res = tool.func("latest AI news")
    assert "https://example.com/ai" in res

    mock_client.search.side_effect = RuntimeError("network down")
    err = tool.func("latest AI news")
    assert err == "ERROR: web search unavailable."
