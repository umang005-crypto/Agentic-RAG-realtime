"""src/pipeline.py — builds the whole agent from settings (used by main.py and evals)."""

import os
from asyncio import timeout
from dataclasses import dataclass
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.tools import BaseTool

from src.agent import create_agent
from src.knowledge_indexer import index_knowledge_base
from src.tool_registry import ToolConfig, build_tool_registry


@dataclass
class Settings:
    # LLM settings (without defaults first)
    llm_provider: str  # "groq", "openai", "together", "ollama", or "gemini"
    llm_model: str
    kb_dir: str
    tool_config: ToolConfig

    # LLM API settings (with defaults second)
    llm_api_key: Optional[str] = None
    llm_base_url: Optional[str] = None


def _env(name: str) -> Optional[str]:
    """Return an env var, or None if it is empty or still a placeholder."""
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith("your_") or value.lower().endswith("_here"):
        return None
    return value


def load_settings(kb_dir: Optional[str] = None, model: Optional[str] = None, provider: Optional[str] = None) -> Settings:
    load_dotenv()

    # Determine provider: explicit arg > env > default (ollama for free local)
    llm_provider = (provider or os.getenv("LLM_PROVIDER") or "ollama").lower()
    if llm_provider not in ("groq", "openai", "together", "ollama", "gemini"):
        raise SystemExit(f"[ERROR] Unknown LLM_PROVIDER: {llm_provider}. Use 'groq', 'openai', 'together', 'ollama', or 'gemini'.")

    # Get API key and base URL for selected provider
    if llm_provider == "gemini":
        llm_api_key = _env("GEMINI_API_KEY")
        if not llm_api_key:
            raise SystemExit("[ERROR] GEMINI_API_KEY is required. Add it to your .env file.")
        default_model = "gemini-3.5-flash"
        llm_base_url = None
    elif llm_provider == "groq":
        llm_api_key = _env("GROQ_API_KEY")
        if not llm_api_key:
            raise SystemExit("[ERROR] GROQ_API_KEY is required. Add it to your .env file (free at console.groq.com).")
        default_model = "llama-3.1-8b-instant"
        llm_base_url = None
    elif llm_provider == "together":
        llm_api_key = _env("TOGETHER_API_KEY")
        if not llm_api_key:
            raise SystemExit("[ERROR] TOGETHER_API_KEY is required. Add it to your .env file (free $5 at api.together.xyz).")
        default_model = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        llm_base_url = "https://api.together.xyz/v1"
    elif llm_provider == "openai":
        llm_api_key = _env("OPENAI_API_KEY")
        if not llm_api_key:
            raise SystemExit("[ERROR] OPENAI_API_KEY is required. Add it to your .env file.")
        default_model = "gpt-4o-mini"
        llm_base_url = None
    else:  # ollama (default)
        llm_api_key = None
        llm_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        default_model = "llama3.1"

    llm_model = model or os.getenv(f"{llm_provider.upper()}_MODEL", default_model)

    return Settings(
        llm_provider=llm_provider,
        llm_model=llm_model,
        llm_api_key=llm_api_key,
        llm_base_url=llm_base_url,
        kb_dir=kb_dir or os.getenv("KNOWLEDGE_BASE_DIR", "data/knowledge_base"),
        tool_config=ToolConfig(
            domain_description=os.getenv("KB_DOMAIN_DESCRIPTION", "the user's uploaded documents"),
            tavily_api_key=_env("TAVILY_API_KEY"),
            openweathermap_api_key=_env("OPENWEATHERMAP_API_KEY"),
        ),
    )


def _create_llm(settings: Settings):
    """Create a LangChain chat model instance from a Settings dataclass."""
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            temperature=0,
        )
    elif settings.llm_provider == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(
            model=settings.llm_model,
            temperature=0,
            api_key=settings.llm_api_key,
        )
    elif settings.llm_provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.llm_model,
            temperature=0,
            api_key=settings.llm_api_key,
        )
    elif settings.llm_provider == "together":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.llm_model,
            temperature=0,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
        )
    elif settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            temperature=0,
            google_api_key=settings.llm_api_key,
            timeout=20,
            max_retries=1,
            transport="rest",
        )
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")


def build_agent(
    settings: Settings,
    memory: bool = True,
    verbose: bool = True,
    reindex: bool = False,
) -> Tuple[object, List[BaseTool]]:
    """Build the agent from settings."""
    # 1) Index knowledge base
    vector_store = index_knowledge_base(settings.kb_dir, force=reindex)

    # 2) Build tool registry
    tools = build_tool_registry(vector_store, settings.tool_config)

    # 3) Create LLM
    llm = _create_llm(settings)

    # 4) Create agent
    agent = create_agent(tools=tools, llm=llm, memory=memory, verbose=verbose)

    return agent, tools