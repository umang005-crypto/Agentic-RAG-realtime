"""Vercel serverless function - REST API for the agentic RAG system."""

import logging
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from langchain_core.messages import AIMessage
from pydantic import BaseModel

# Ensure env vars are loaded before importing pipeline
load_dotenv()

from src.pipeline import build_agent, load_settings
from src.response_formatter import (
    extract_current_turn_messages,
    extract_sources,
    extract_tool_calls,
    format_response,
)

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("api")

app = FastAPI(title="Agentic RAG API", version="0.1.0")

# Global agent instance (reused across requests in same warm container)
_agent = None
_agent_tools = None
_agent_settings = None


class QueryRequest(BaseModel):
    query: str
    provider: Optional[str] = None
    model: Optional[str] = None
    reindex: bool = False
    memory: bool = True
    thread_id: Optional[str] = None


class QueryResponse(BaseModel):
    answer: str
    formatted: str
    tools_used: list[str]
    tools_failed: list[str]
    sources: list[str]
    provider: str
    model: str
    thread_id: str


def _extract_answer(messages: list) -> str:
    """Extract the final assistant text from current-turn LangGraph messages."""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            if isinstance(msg.content, str):
                return msg.content
            if isinstance(msg.content, list):
                parts = []
                for part in msg.content:
                    if isinstance(part, str):
                        parts.append(part)
                    elif isinstance(part, dict) and "text" in part:
                        parts.append(part["text"])
                    elif hasattr(part, "text"):
                        parts.append(part.text)
                return "".join(parts)
    return ""


def get_agent(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    reindex: bool = False,
    memory: bool = True,
):
    """Get or create the agent with specified settings."""
    global _agent, _agent_tools, _agent_settings

    settings = load_settings(model=model, provider=provider)
    cache_key = (settings.llm_provider, settings.llm_model, settings.kb_dir, memory)

    if _agent is None or _agent_settings != cache_key or reindex:
        _agent, _agent_tools = build_agent(
            settings, memory=memory, verbose=False, reindex=reindex
        )
        _agent_settings = cache_key

    return _agent, _agent_tools, settings


_HTML_PATH = Path(__file__).resolve().parent / "index.html"


@app.get("/", response_class=HTMLResponse)
async def root():
    if _HTML_PATH.exists():
        return FileResponse(_HTML_PATH)
    return HTMLResponse("<h1>Agentic RAG API</h1>")


@app.get("/api")
async def api_info():
    return {
        "name": "Agentic RAG API",
        "version": "0.1.0",
        "endpoints": {
            "POST /query": "Run a query",
            "GET /health": "Health check",
            "GET /tools": "List available tools",
        },
    }


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/tools")
async def list_tools(provider: Optional[str] = None, model: Optional[str] = None):
    try:
        _, tools, settings = get_agent(provider=provider, model=model)
        return {
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "tools": [{"name": t.name, "description": t.description} for t in tools],
        }
    except SystemExit as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Failed to list tools")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def run_query(req: QueryRequest):
    try:
        agent, _, settings = get_agent(
            provider=req.provider,
            model=req.model,
            reindex=req.reindex,
            memory=req.memory,
        )

        effective_thread_id = (
            req.thread_id if (req.memory and req.thread_id) else str(uuid.uuid4())
        )
        config = {"configurable": {"thread_id": effective_thread_id}}
        result = agent.invoke({"messages": [("human", req.query)]}, config=config)

        messages = result.get("messages", []) if isinstance(result, dict) else []
        current_turn = extract_current_turn_messages(messages)
        answer = _extract_answer(current_turn)

        used, failed = extract_tool_calls(current_turn)
        sources = extract_sources(current_turn)
        formatted = format_response(answer, current_turn)

        return QueryResponse(
            answer=answer,
            formatted=formatted,
            tools_used=used,
            tools_failed=failed,
            sources=sources,
            provider=settings.llm_provider,
            model=settings.llm_model,
            thread_id=effective_thread_id,
        )

    except SystemExit as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        error_str = str(e).lower()
        # Check for specific known error types first
        if "thought_signature" in error_str and "get_stock_data" in error_str:
            return JSONResponse(
                status_code=200,
                content={
                    "answer": "I'm having trouble accessing live stock data right now. Please try again in a moment, or ask me about something else!",
                    "tools_used": [],
                    "tools_failed": ["get_stock_data"],
                    "sources": []
                }
            )
        # Check for quota/exhaustion errors
        elif "quota" in error_str or "rate limit" in error_str or "429" in error_str:
            return JSONResponse(
                status_code=200,
                content={
                    "answer": "The AI service is currently at capacity. Please try again in a few moments.",
                    "tools_used": [],
                    "tools_failed": [],
                    "sources": []
                }
            )
        # Check for timeout errors
        elif "timed out" in error_str or "timeout" in error_str:
            return JSONResponse(
                status_code=200,
                content={
                    "answer": "The request timed out. Please try again with a simpler query.",
                    "tools_used": [],
                    "tools_failed": [],
                    "sources": []
                }
            )
        # Fallback: return a generic friendly message
        else:
            return JSONResponse(
                status_code=200,
                content={
                    "answer": "An error occurred while processing your request. Please try again.",
                    "tools_used": [],
                    "tools_failed": [],
                    "sources": []
                }
            )
        # Do NOT log.exception here since we're returning a friendly response


@app.get("/debug/llm")
def debug_llm(provider: Optional[str] = None):
    """TEMPORARY: times a bare LLM call. Delete after debugging."""
    import time
    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
    from src.pipeline import _create_llm

    t0 = time.time()
    try:
        settings = load_settings(provider=provider)
        llm = _create_llm(settings)
    except Exception as e:
        return {"ok": False, "stage": "build", "error": type(e).__name__, "detail": str(e)[:200]}
    built = round(time.time() - t0, 2)

    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(llm.invoke, "Say hi in three words.")
    try:
        out = future.result(timeout=25)
        return {"ok": True, "model": settings.llm_model, "build_s": built,
                "call_s": round(time.time() - t0 - built, 2), "text": str(out.content)[:100]}
    except FutureTimeout:
        return {"ok": False, "stage": "call", "error": "LLM call exceeded 25 s", "build_s": built}
    except Exception as e:
        return {"ok": False, "stage": "call", "error": type(e).__name__, "detail": str(e)[:200], "build_s": built}
    finally:
        pool.shutdown(wait=False)

# Vercel ASGI / Mangum compatibility
from mangum import Mangum
handler = Mangum(app)
