# Agentic RAG with Real-Time Tools

A **LangGraph-based Agentic RAG** research assistant that dynamically routes questions across **private documents** (`LocalVectorStore`) and **real-time external tools**—live stock data, Wikipedia, optional Tavily web search, and OpenWeatherMap—and combines multiple sources in a single turn. Every answer includes deterministic citations (`tools_used`, `tools_failed`, and verified `sources`).

**Runs free locally with Ollama, or deploys cleanly to Vercel serverless with Gemini, Groq, Together AI, or OpenAI.**

---

## Features

- **LangGraph ReAct routing** — LLM decides when to query private docs, call live tools, combine both, or answer directly (`create_react_agent` + `MemorySaver` for `thread_id` memory).
- **Lightweight serverless RAG** — `LocalVectorStore` indexes `.txt`, `.md`, and `.pdf` files using **Gemini / OpenAI / Together** embeddings when configured, or falls back to **pure-Python TF-IDF** (no `torch` or `sentence-transformers` required) with `max_distance` filtering.
- **Self-updating JSON index cache** — MD5 fingerprinting rebuilds only when documents or embedding modes change (stored in `/tmp/knowledge_base/index` on Vercel).
- **Real-time tools (`src/tools/`)** — Live stock prices via Yahoo Finance HTTP (`get_stock_data`), Wikipedia with disambiguation handling (`search_wikipedia`), plus optional Tavily (`web_search`) and OpenWeatherMap (`get_weather`).
- **Five LLM providers** — **Ollama (local, free)**, **Google Gemini (free tier)**, **Groq (free tier)**, **Together AI**, and **OpenAI**.
- **Prompt-injection defense & deterministic citations** — Tool outputs are framed as untrusted data, API keys never leak in errors, and `response_formatter.py` isolates only the current turn's `ToolMessage`s for verified citations.

---

## Supported Local & Cloud Integrations

This project works out of the box with both a **local LLM server** and **cloud AI/data APIs**:

- **Local LLM Server:** **Ollama** (`http://localhost:11434`, e.g., `llama3.1`) — completely free and private on your own machine.
- **Cloud LLM Providers:** **Google Gemini**, **Groq**, **OpenAI**, and **Together AI**.
- **Cloud Embeddings (RAG):** **Gemini** (`models/text-embedding-004`), **OpenAI** (`text-embedding-3-small`), and **Together AI**, with an automatic pure-Python TF-IDF fallback when no embedding API key is configured.
- **Real-Time External APIs:** **Tavily API** (live web search), **OpenWeatherMap / Weather API** (current city weather), **Yahoo Finance** (live stock quotes), and **Wikipedia** (encyclopedic background).

---

## Architecture & Request Flow

```mermaid
flowchart TD
    U["User Query via CLI (main.py) or Web UI (api/index.html -> POST /query)"] --> M["LangGraph ReAct Agent + MemorySaver (loads thread_id history)"]
    M --> LLM["Selected LLM (Gemini / Groq / Together / OpenAI / Ollama)"]

    LLM -->|"Greeting or direct answer"| FMT["response_formatter.py (isolates current turn messages)"]
    LLM -->|"Needs private docs"| RAG["search_knowledge_base Tool (src/tools/rag_tool.py)"]
    LLM -->|"Needs live or world data"| EXT["External Tools: Stock / Weather / Wikipedia / Tavily"]

    RAG --> IDX["LocalVectorStore (src/knowledge_indexer.py)"]
    IDX -->|"API key set: Gemini, OpenAI, or Together"| EMB["Dense Cosine Similarity Search"]
    IDX -->|"No embedding key"| TFIDF["Pure-Python TF-IDF Search"]
    EMB --> FILT["Distance Filter (score <= max_distance) + Top-k Chunks"]
    TFIDF --> FILT
    FILT -->|"ToolMessage (chunks + file/page labels)"| LLM

    EXT -->|"ToolMessage (live data or ERROR)"| LLM
    FMT -->|"Extracts tools_used, tools_failed, and verified sources"| OUT["Final Answer + Citations Returned to User"]
```

---

## Quick Start

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd 05-agentic-rag-realtime

python -m venv venv
source venv/bin/activate
pip install -r requirements-dev.txt
```

> Use `requirements.txt` for lean Vercel serverless production builds and `requirements-dev.txt` for local CLI, Ollama, `uvicorn`, and `pytest`.

### 2. Run Locally (Free with Ollama)

```bash
# Install and start Ollama (one-time)
brew install ollama
ollama serve &
ollama pull llama3.1

# Run queries — no API keys needed!
python main.py --query "What does our AI strategy document say about GPU budget?" --reindex
python main.py --query "What is AAPL's current stock price?"
python main.py --interactive
```

### 3. Cloud LLM Providers (Gemini, Groq, Together AI, OpenAI)

```bash
cp .env.example .env
```

Edit `.env` and add **one** LLM provider key:

```bash
# Option A: Google Gemini (free tier + powers dense RAG embeddings automatically)
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_gemini_api_key

# Option B: Groq (free tier, very fast)
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx

# Option C: Together AI
LLM_PROVIDER=together
TOGETHER_API_KEY=together_xxxxxxxxxxxxxxxxxxxxxxxx

# Option D: OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxx
```

Optional tools (leave empty to disable):

```bash
TAVILY_API_KEY=tvly-xxxxxxxx        # Web search (tavily.com)
OPENWEATHERMAP_API_KEY=xxxxxx       # Weather (openweathermap.org)
```

Run with a specific provider from CLI:

```bash
python main.py --provider gemini --query "What is NVDA's price and what does our strategy say about GPU spending?"
```

### 4. Add Documents

Place `.txt`, `.md`, or `.pdf` files in `data/knowledge_base/`. A sample [`sample_ai_strategy.txt`](data/knowledge_base/sample_ai_strategy.txt) is included.

---

## Example Queries

| Query | Tools Used |
| :--- | :--- |
| `"What is AAPL's current stock price?"` | `get_stock_data` |
| `"What does our AI strategy document say about GPU budget?"` | `search_knowledge_base` |
| `"What is NVDA's price and what does our strategy say about GPU spending?"` | `get_stock_data` + `search_knowledge_base` |
| `"Latest AI news this week"` | `web_search` (needs `TAVILY_API_KEY`) |
| `"Background on transformer neural networks"` | `search_wikipedia` |

---

## Project Structure

```text
.
├── main.py                        # CLI entry point (--query, --interactive, --reindex)
├── requirements.txt               # Lean production dependencies (Vercel-ready)
├── requirements-dev.txt           # Local dev, Ollama, uvicorn, and pytest dependencies
├── .env.example                   # Config template (NO secrets)
├── .gitignore
├── vercel.json                    # Vercel Python serverless & static UI routing
├── test_imports.py                # Quick import sanity check
├── data/
│   └── knowledge_base/            # Your documents (.txt, .md, .pdf)
│       └── sample_ai_strategy.txt
├── api/
│   ├── index.py                   # FastAPI server (LangGraph + Mangum)
│   └── index.html                 # Web UI with provider selector & thread_id chat
├── src/
│   ├── __init__.py
│   ├── agent.py                   # LangGraph ReAct agent + MemorySaver checkpointer
│   ├── knowledge_indexer.py       # LocalVectorStore (API embeddings + TF-IDF fallback)
│   ├── pipeline.py                # Settings loader, LLM factory, and agent builder
│   ├── response_formatter.py      # Current-turn ToolMessage citation & status parser
│   ├── tool_registry.py           # Registers enabled tools from ToolConfig
│   └── tools/
│       ├── __init__.py
│       ├── rag_tool.py            # Knowledge base search with distance filtering
│       ├── finance_tool.py        # Live stock quotes (Yahoo Finance HTTP)
│       ├── weather_tool.py        # OpenWeatherMap current weather
│       ├── web_search_tool.py     # Tavily live web search
│       └── wiki_tool.py           # Wikipedia background + disambiguation handling
└── tests/                         # Pytest suite (mocked unit & FastAPI tests)
    ├── test_knowledge_indexer.py
    ├── test_pipeline_and_api.py
    ├── test_response_formatter.py
    └── test_tools.py
```

---

## Configuration

| Variable | Required | Default / Notes |
| :--- | :--- | :--- |
| `LLM_PROVIDER` | No | `ollama` (local default), `gemini`, `groq`, `together`, or `openai` |
| `OLLAMA_BASE_URL` | No | `http://localhost:11434` |
| `OLLAMA_MODEL` | No | `llama3.1` |
| `GEMINI_API_KEY` | If `gemini` | Also enables Gemini dense embeddings (`models/text-embedding-004`) |
| `GEMINI_MODEL` | No | `gemini-1.5-flash` |
| `GROQ_API_KEY` | If `groq` | Free tier at console.groq.com |
| `GROQ_MODEL` | No | `llama-3.1-8b-instant` |
| `TOGETHER_API_KEY` | If `together` | Also enables Together embeddings |
| `TOGETHER_MODEL` | No | `meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo` |
| `OPENAI_API_KEY` | If `openai` | Also enables OpenAI embeddings (`text-embedding-3-small`) |
| `OPENAI_MODEL` | No | `gpt-4o-mini` |
| `TAVILY_API_KEY` | No | Enables `web_search` |
| `OPENWEATHERMAP_API_KEY` | No | Enables `get_weather` |
| `KNOWLEDGE_BASE_DIR` | No | `data/knowledge_base` |

---

## Testing

```bash
# Run unit & API test suite
./venv/bin/pytest -v

# Quick import & Vercel simulation check
./venv/bin/python test_imports.py
VERCEL=1 ./venv/bin/python -c "import api.index; print('Vercel import OK')"
```

---

## Web API & Vercel Deployment

### Local API Development

```bash
uvicorn api.index:app --reload
```

Test with `curl`:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is AAPL stock price?", "provider": "gemini"}'
```

### API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/` | API info (served as `api/index.html` UI on Vercel) |
| `GET` | `/health` | Health check |
| `GET` | `/tools` | List enabled tools for the selected provider |
| `POST` | `/query` | Run a query (`query`, `provider`, `model`, `reindex`, `memory`, `thread_id`) |

### Deploy to Vercel

1. **Check `.gitignore`:** If deploying via Vercel's GitHub integration, ensure `vercel.json` is not excluded in `.gitignore` so Vercel picks up routes and `includeFiles: "data/knowledge_base/**"`.
2. **Import project on [vercel.com/new](https://vercel.com/new)** (Vercel auto-detects `api/index.py` via `vercel.json`).
3. **Set Environment Variables in Vercel Dashboard:**
   - `LLM_PROVIDER=gemini` (or `groq`, `together`, `openai`)
   - `GEMINI_API_KEY=<your-key>` (or your chosen provider's key)
   - Optional: `TAVILY_API_KEY`, `OPENWEATHERMAP_API_KEY`
4. **Deploy** (`vercel --prod` or push to GitHub).

> **Serverless notes:** `LocalVectorStore` writes its cached JSON index to `/tmp/knowledge_base/index` automatically on Vercel and uses API embeddings (or TF-IDF fallback) to stay well within Vercel's 50 MB zipped Python lambda limit.

---

## License

MIT — see [LICENSE](LICENSE) for details.
