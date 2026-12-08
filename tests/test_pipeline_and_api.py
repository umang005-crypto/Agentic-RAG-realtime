"""Tests for src/pipeline.py and api/index.py."""

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import Tool

import api.index as api_module
from src import pipeline


def _clear_provider_env(monkeypatch):
    for var in (
        "LLM_PROVIDER",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "GROQ_API_KEY",
        "TOGETHER_API_KEY",
        "OPENAI_API_KEY",
        "GEMINI_API_KEY",
        "TAVILY_API_KEY",
        "OPENWEATHERMAP_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(pipeline, "load_dotenv", lambda *a, **kw: False)


def test_load_settings_all_providers(monkeypatch):
    _clear_provider_env(monkeypatch)

    s_ollama = pipeline.load_settings(provider="ollama")
    assert s_ollama.llm_provider == "ollama"
    assert s_ollama.llm_api_key is None
    assert s_ollama.llm_base_url == "http://localhost:11434"

    with pytest.raises(SystemExit):
        pipeline.load_settings(provider="groq")

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    assert pipeline.load_settings(provider="groq").llm_api_key == "gsk_test"

    monkeypatch.setenv("TOGETHER_API_KEY", "together_test")
    s_tog = pipeline.load_settings(provider="together")
    assert s_tog.llm_base_url == "https://api.together.xyz/v1"

    monkeypatch.setenv("OPENAI_API_KEY", "sk_test")
    assert pipeline.load_settings(provider="openai").llm_model == "gpt-4o-mini"

    monkeypatch.setenv("GEMINI_API_KEY", "gem_test")
    assert pipeline.load_settings(provider="gemini").llm_model == "gemini-1.5-flash"


def test_api_endpoints(mocker, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr(api_module, "_agent", None)
    monkeypatch.setattr(api_module, "_agent_tools", None)
    monkeypatch.setattr(api_module, "_agent_settings", None)

    fake_agent = mocker.Mock()
    fake_agent.invoke.return_value = {
        "messages": [
            HumanMessage(content="What is AAPL price?"),
            AIMessage(content="", tool_calls=[{"name": "get_stock_data", "args": {"text": "AAPL"}, "id": "1"}]),
            ToolMessage(content="Stock: Apple (AAPL) | Price: 225.00 USD", name="get_stock_data", tool_call_id="1"),
            AIMessage(content="AAPL is currently 225.00 USD."),
        ]
    }
    fake_tools = [Tool(name="get_stock_data", func=lambda x: x, description="Stock quotes")]
    mocker.patch("api.index.build_agent", return_value=(fake_agent, fake_tools))

    client = TestClient(api_module.app)

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/").status_code == 200

    tools_res = client.get("/tools?provider=groq")
    assert tools_res.status_code == 200
    assert tools_res.json()["tools"][0]["name"] == "get_stock_data"

    q_res = client.post(
        "/query",
        json={"query": "What is AAPL price?", "provider": "groq", "thread_id": "thread-123"},
    )
    assert q_res.status_code == 200
    body = q_res.json()
    assert body["answer"] == "AAPL is currently 225.00 USD."
    assert body["tools_used"] == ["get_stock_data"]
    assert body["sources"] == ["Yahoo Finance"]
    assert body["thread_id"] == "thread-123"
    assert fake_agent.invoke.call_args.kwargs["config"] == {
        "configurable": {"thread_id": "thread-123"}
    }
