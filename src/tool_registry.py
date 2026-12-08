"""src/tool_registry.py — builds the tool list from configuration."""

from dataclasses import dataclass
from typing import List, Optional

from langchain_core.tools import BaseTool

from src.tools.finance_tool import create_finance_tool
from src.tools.weather_tool import create_weather_tool
from src.tools.web_search_tool import create_web_search_tool
from src.tools.wiki_tool import create_wiki_tool
from src.tools.rag_tool import create_rag_tool


@dataclass
class ToolConfig:
    domain_description: str = "the user's uploaded documents"
    tavily_api_key: Optional[str] = None
    openweathermap_api_key: Optional[str] = None


def build_tool_registry(vector_store, config: ToolConfig) -> List[BaseTool]:
    """Build the list of tools available to the agent."""
    tools: List[BaseTool] = []

    # Knowledge base search
    if vector_store is not None:
        tools.append(create_rag_tool(vector_store, config.domain_description))
    else:
        print("⚠️  Skipping search_knowledge_base: no documents indexed.")

    # Stock data
    tools.append(create_finance_tool())

    # Weather (conditional on API key from config)
    if config.openweathermap_api_key:
        tools.append(create_weather_tool(config.openweathermap_api_key))
    else:
        print("⚠️  Skipping get_weather: OPENWEATHERMAP_API_KEY not set.")

    # Web search (conditional on API key from config)
    if config.tavily_api_key:
        tools.append(create_web_search_tool(config.tavily_api_key))
    else:
        print("⚠️  Skipping web_search: TAVILY_API_KEY not set.")

    # Wikipedia (always available)
    tools.append(create_wiki_tool())

    return tools


def get_tool_descriptions(tools: List[BaseTool]) -> str:
    """Generate a human-readable list of enabled tools."""
    lines = ["Enabled tools:"]
    for t in tools:
        lines.append(f"  • {t.name}: {t.description}")
    return "\n".join(lines)