"""Tests for src/response_formatter.py."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.response_formatter import (
    extract_current_turn_messages,
    extract_sources,
    extract_tool_calls,
    format_response,
)


def test_multi_turn_langgraph_isolation_and_sources():
    messages = [
        # Previous turn
        HumanMessage(content="Old question"),
        AIMessage(content="", tool_calls=[{"name": "get_weather", "args": {"city": "Paris"}, "id": "1"}]),
        ToolMessage(content="Current weather in Paris, FR: 20.0°C", name="get_weather", tool_call_id="1"),
        AIMessage(content="It is 20°C in Paris."),
        # Current turn
        HumanMessage(content="NVDA price and AI strategy GPU budget?"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "get_stock_data", "args": {"text": "NVDA"}, "id": "2"},
                {"name": "search_knowledge_base", "args": {"query": "GPU budget"}, "id": "3"},
                {"name": "web_search", "args": {"query": "NVDA news"}, "id": "4"},
            ],
        ),
        ToolMessage(
            content="Stock: NVIDIA (NVDA) | Price: 140.00 USD",
            name="get_stock_data",
            tool_call_id="2",
        ),
        ToolMessage(
            content="Knowledge base results:\n[1] (sample_ai_strategy.txt) GPU compute capped at 1.2M.",
            name="search_knowledge_base",
            tool_call_id="3",
        ),
        ToolMessage(
            content="ERROR: web search unavailable.",
            name="web_search",
            tool_call_id="4",
        ),
        AIMessage(content="NVDA is $140 and GPU budget is $1.2M."),
    ]

    turn = extract_current_turn_messages(messages)
    used, failed = extract_tool_calls(turn)
    sources = extract_sources(turn)
    formatted = format_response("NVDA is $140 and GPU budget is $1.2M.", turn)

    assert used == ["get_stock_data", "search_knowledge_base"]
    assert failed == ["web_search"]
    assert "get_weather" not in used
    assert sources == ["Yahoo Finance", "sample_ai_strategy.txt"]
    assert "OpenWeatherMap" not in sources
    assert "Tools used: get_stock_data, search_knowledge_base" in formatted
    assert "Tools that failed: web_search" in formatted
    assert "  - sample_ai_strategy.txt" in formatted
