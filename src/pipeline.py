"""src/pipeline.py — builds the whole agent from settings (used by main.py and evals)."""

import os
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from dotenv import load_dotenv
from langchain_core.tools import BaseTool

from src.agent import create_agent
from src.knowledge_indexer import index_knowledge_base
from src.tool_registry import ToolConfig, build_tool_registry


@dataclass
class Settings:
    # Knowledge base
    kb_dir: str

    # LLM settings
    llm_provider: str  # "groq", "openai", "together", or "ollama"
    llm_model: str
    llm_api_key: str
    llm_base_url: Optional[str] = None  # for Ollama

    # Tools
    tool_config: ToolConfig = field(default_factory=ToolConfig)


def _env(name: str) -> Optional[str]:
    """Return an env var, or None if it is empty or still a placeholder."""
    value = os.getenv(name, "").strip()
    if not value or value.lower().startswith("your_") or value.lower().endswith("_here"):
        return None
    return value


def load_settings(kb_dir: Optional[str] = None, model: Optional[str] = None, provider: Optional[str] = None) -> Settings:
    load_dotenv()

    # Determine provider: explicit arg > env > default (ollama for completely free local)
    llm_provider = (provider or os.getenv("LLM_PROVIDER") or "ollama").lower()
    if llm_provider not in ("groq", "openai", "together", "ollama"):
        raise SystemExit(f"[ERROR] Unknown LLM_PROVIDER: {llm_provider}. Use 'groq', 'openai', 'together', or 'ollama'.")

    # Get API key for selected provider
    if llm_provider == "ollama":
        llm_api_key = "ollama"  # dummy, not used
        default_model = "llama3.1"
        llm_base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    elif llm_provider == "together":
        llm_api_key = _env("TOGETHER_API_KEY")
        if not llm_api_key:
            raise SystemExit("[ERROR] TOGETHER_API_KEY is required. Add it to your .env file (free $5 at api.together.xyz).")
        default_model = "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo"
        llm_base_url = None
    elif llm_provider == "groq":
        llm_api_key = _env("GROQ_API_KEY")
        if not llm_api_key:
            raise SystemExit("[ERROR] GROQ_API_KEY is required. Add it to your .env file (free at console.groq.com).")
        default_model = "llama-3.1-8b-instant"
        llm_base_url = None
    else:
        llm_api_key = _env("OPENAI_API_KEY")
        if not llm_api_key:
            raise SystemExit("[ERROR] OPENAI_API_KEY is required. Add it to your .env file.")
        default_model = "gpt-4o-mini"
        llm_base_url = None

    llm_model = model or os.getenv(f"{llm_provider.upper()}_MODEL") or default_model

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


def build_agent(
    settings: Settings,
    memory: bool = True,
    verbose: bool = True,
    reindex: bool = False,
) -> Tuple[object, List[BaseTool]]:
    vector_store = index_knowledge_base(settings.kb_dir, force=reindex)
    tools = build_tool_registry(vector_store, settings.tool_config)

    # Create LLM based on provider
    if settings.llm_provider == "ollama":
        from langchain_ollama import ChatOllama
        llm = ChatOllama(
            model=settings.llm_model,
            base_url=settings.llm_base_url,
            temperature=0,
        )
    elif settings.llm_provider == "together":
        from langchain_together import ChatTogether
        llm = ChatTogether(
            model=settings.llm_model,
            together_api_key=settings.llm_api_key,
            temperature=0,
        )
    elif settings.llm_provider == "groq":
        from langchain_groq import ChatGroq
        llm = ChatGroq(
            model=settings.llm_model,
            groq_api_key=settings.llm_api_key,
            temperature=0,
        )
    else:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(
            model=settings.llm_model,
            openai_api_key=settings.llm_api_key,
            temperature=0,
        )

    return create_agent(tools, llm, memory=memory, verbose=verbose), tools