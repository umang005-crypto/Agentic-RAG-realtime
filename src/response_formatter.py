"""src/response_formatter.py — answer box and sources."""

import re
import textwrap
from typing import List, Optional, Tuple

_BOX_WIDTH = 56
_URL = re.compile(r"https?://[^\s)>\]]+")
_KB_LABEL = re.compile(r"^\[\d+\] \(([^)]+)\)", re.MULTILINE)
_FIXED_SOURCES = {"get_stock_data": "Yahoo Finance (yfinance)", "get_weather": "OpenWeatherMap"}


def _is_error(observation) -> bool:
    return str(observation).lstrip().startswith("ERROR")


def extract_tool_calls(steps: Optional[list]) -> Tuple[List[str], List[str]]:
    """Return (tools that worked, tools that failed), de-duplicated, in call order."""
    used: List[str] = []
    failed: List[str] = []
    for step in steps or []:
        try:
            action, observation = step[0], step[1]
        except (IndexError, TypeError):
            continue
        name = getattr(action, "tool", None)
        if not name:
            continue
        bucket = failed if _is_error(observation) else used
        if name not in bucket:
            bucket.append(name)
    return used, failed


def extract_sources(steps: Optional[list]) -> List[str]:
    """Collect citations from successful tool outputs."""
    sources: List[str] = []
    for step in steps or []:
        try:
            action, observation = step[0], str(step[1])
        except (IndexError, TypeError):
            continue
        if _is_error(observation):
            continue
        tool = getattr(action, "tool", "")
        if tool == "search_knowledge_base":
            found = _KB_LABEL.findall(observation)
        elif tool in {"web_search", "search_wikipedia"}:
            found = _URL.findall(observation)
        else:
            found = [_FIXED_SOURCES[tool]] if tool in _FIXED_SOURCES else []
        for s in found:
            if s not in sources:
                sources.append(s)
    return sources


def _rows(text: str) -> List[str]:
    return ["│" + (" " + chunk).ljust(_BOX_WIDTH) + "│" for chunk in textwrap.wrap(text, _BOX_WIDTH - 2)]


def format_response(answer: str, steps: Optional[list] = None) -> str:
    used, failed = extract_tool_calls(steps)
    sources = extract_sources(steps)

    lines = [
        "╔" + "═" * _BOX_WIDTH + "╗",
        "║" + "  ANSWER".ljust(_BOX_WIDTH) + "║",
        "╚" + "═" * _BOX_WIDTH + "╝",
        answer,
    ]

    # Only show tools section if any tools were used
    if used or failed:
        lines.append("")
        lines.append("┌" + "─" * _BOX_WIDTH + "┐")
        if used:
            lines += _rows(f"Tools used: {', '.join(used)}")
        if failed:
            lines += _rows(f"Tools that failed: {', '.join(failed)}")
        lines.append("└" + "─" * _BOX_WIDTH + "┘")

    if sources:
        lines.append("Sources:")
        lines += [f"  - {s}" for s in sources]

    return "\n".join(lines)