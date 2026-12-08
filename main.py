"""
main.py — Agentic RAG with real-time tools.

    python main.py --query "What is AAPL's current stock price?"
    python main.py --interactive
    python main.py --interactive --reindex      # force a knowledge-base rebuild
    python main.py --query "..." --provider groq --model llama-3.3-70b-versatile
"""

import argparse
import logging
import sys
import uuid
from typing import Any

from langchain_core.messages import HumanMessage, AIMessage

from src.pipeline import build_agent, load_settings
from src.response_formatter import format_response, extract_current_turn_messages
from src.tool_registry import get_tool_descriptions

logger = logging.getLogger("main")

EXAMPLES = [
    "What is the current price of AAPL?",
    "What's the weather in London right now?   (needs OPENWEATHERMAP_API_KEY)",
    "Give me background on transformer neural networks",
    "What does our AI strategy document say about adoption phases?   (sample document included)",
    "What is NVDA's price, and what does our strategy say about GPU spending?",
    "What are the latest AI news stories?   (needs TAVILY_API_KEY)",
]


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Agentic RAG with real-time tools.")
    p.add_argument("--kb-dir", default=None, help="Knowledge base folder (default: $KNOWLEDGE_BASE_DIR or data/knowledge_base)")
    p.add_argument("--model", default=None, help="Model name (overrides $GROQ_MODEL or $OPENAI_MODEL)")
    p.add_argument("--provider", default=None, choices=["groq", "openai", "together", "ollama", "gemini"], help="LLM provider (overrides $LLM_PROVIDER)")
    p.add_argument("--query", default=None, help="Run a single query and exit.")
    p.add_argument("--interactive", action="store_true", help="Start an interactive session.")
    p.add_argument("--no-memory", action="store_true", help="Disable conversation memory.")
    p.add_argument("--reindex", action="store_true", help="Rebuild the knowledge-base index.")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--verbose", dest="verbose", action="store_true", default=True, help="Show the agent trace (default).")
    g.add_argument("--no-verbose", dest="verbose", action="store_false", help="Hide the agent trace.")
    return p.parse_args()


def run_query(agent, query: str, thread_id: str = None) -> bool:
    print(f"\n[Query] {query}\n")
    try:
        config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
        result = agent.invoke({"messages": [("human", query)]}, config=config)
    except KeyboardInterrupt:
        print("\n[Cancelled]")
        return False
    except Exception:
        logger.exception("Agent run failed")
        print("\n[Error] The agent failed; see the log above.")
        return False

    # Extract output from LangGraph result: last AIMessage content
    output = ""
    current_turn = []
    if isinstance(result, dict):
        messages = result.get("messages", [])
        current_turn = extract_current_turn_messages(messages)
        for msg in reversed(current_turn):
            if isinstance(msg, AIMessage) and msg.content:
                if isinstance(msg.content, str):
                    output = msg.content
                elif isinstance(msg.content, list):
                    text_parts = []
                    for part in msg.content:
                        if isinstance(part, str):
                            text_parts.append(part)
                        elif isinstance(part, dict) and "text" in part:
                            text_parts.append(part["text"])
                        elif hasattr(part, "text"):
                            text_parts.append(part.text)
                    output = "".join(text_parts)
                break

    print("\n" + format_response(output, current_turn))
    return True


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args = _parse_args()
    settings = load_settings(kb_dir=args.kb_dir, model=args.model, provider=args.provider)

    agent, tools = build_agent(
        settings,
        memory=not args.no_memory,
        verbose=args.verbose,
        reindex=args.reindex,
    )
    print(f"\nProvider: {settings.llm_provider.upper()} | Model: {settings.llm_model}")
    print("\n" + get_tool_descriptions(tools))

    thread_id = str(uuid.uuid4())

    if args.query:
        sys.exit(0 if run_query(agent, args.query, thread_id) else 1)

    if args.interactive:
        print("\nExample queries:")
        for e in EXAMPLES:
            print(f"  • {e}")
        print("\nType 'quit' or 'exit' to end.\n")
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nGoodbye!")
                break
            if not user_input:
                continue
            if user_input.lower() in {"quit", "exit", "q"}:
                print("Goodbye!")
                break
            run_query(agent, user_input, thread_id)
        return

    print("\nNo mode selected. Use --query or --interactive (see --help).")


if __name__ == "__main__":
    main()