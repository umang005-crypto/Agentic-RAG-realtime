"""Vercel serverless function - REST API for the agentic RAG system."""

import os
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Ensure env vars are loaded before importing pipeline
from dotenv import load_dotenv
load_dotenv()

from src.pipeline import build_agent, load_settings
from src.response_formatter import format_response

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger("api")

app = FastAPI(title="Agentic RAG API", version="0.1.0")

# Global agent instance (reused across requests in same container)
_agent = None
_agent_tools = None
_agent_settings = None


class QueryRequest(BaseModel):
    query: str
    provider: Optional[str] = None
    model: Optional[str] = None
    reindex: bool = False
    memory: bool = True


class QueryResponse(BaseModel):
    answer: str
    formatted: str
    tools_used: list[str]
    tools_failed: list[str]
    sources: list[str]
    provider: str
    model: str


def get_agent(provider: Optional[str] = None, model: Optional[str] = None, reindex: bool = False):
    """Get or create the agent with specified settings."""
    global _agent, _agent_tools, _agent_settings

    settings = load_settings(model=model, provider=provider)

    # Rebuild if settings changed or reindex requested
    if (_agent is None or _agent_settings != (settings.llm_provider, settings.llm_model, settings.kb_dir)
            or reindex):
        _agent, _agent_tools = build_agent(settings, memory=True, verbose=False, reindex=reindex)
        _agent_settings = (settings.llm_provider, settings.llm_model, settings.kb_dir)

    return _agent, _agent_tools, settings


@app.get("/")
async def root():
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
        from src.tool_registry import get_tool_descriptions
        return {
            "provider": settings.llm_provider,
            "model": settings.llm_model,
            "tools": [{"name": t.name, "description": t.description} for t in tools],
        }
    except Exception as e:
        logger.exception("Failed to list tools")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def run_query(req: QueryRequest):
    try:
        agent, tools, settings = get_agent(
            provider=req.provider,
            model=req.model,
            reindex=req.reindex,
        )

        result = agent.invoke({"input": req.query})
        answer = result.get("output", "")
        steps = result.get("intermediate_steps", [])

        # Extract structured info
        from src.response_formatter import extract_tool_calls, extract_sources
        used, failed = extract_tool_calls(steps)
        sources = extract_sources(steps)
        formatted = format_response(answer, steps)

        return QueryResponse(
            answer=answer,
            formatted=formatted,
            tools_used=used,
            tools_failed=failed,
            sources=sources,
            provider=settings.llm_provider,
            model=settings.llm_model,
        )

    except SystemExit as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Query failed")
        raise HTTPException(status_code=500, detail=str(e))


# Vercel handler
from mangum import Mangum
handler = Mangum(app)