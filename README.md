# Agentic RAG with Real-Time Tools

A LangChain-based AI agent that intelligently routes questions across multiple tools — private documents (FAISS), live stock data, Wikipedia, and web search — and combines them when a question needs several sources. Every answer includes sources (file names, URLs).

**Runs completely free locally with Ollama — no API keys required.**

## Features

- **Multi-tool routing** — LLM decides which tool(s) to use via native tool calling
- **Private knowledge base** — FAISS + sentence-transformers for document search
- **Real-time data** — Live stock prices (free APIs: FMP, TwelveData), Wikipedia, optional web search (Tavily)
- **Citations** — Every answer shows sources (file names, URLs)
- **Self-updating index** — FAISS rebuilds automatically when documents change
- **Four LLM providers** — **Ollama (free, local)**, Together AI (free $5 credit), Groq (free tier), OpenAI
- **Safe failure handling** — Tools return clear errors, API keys never leak, prompt-injection mitigated
- **Clean output** — Answer box with sources only (no verbose tool logging)

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      User Query                              │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              Tool-Calling Agent (Ollama/Groq/Together/OpenAI) │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────┐   │
│  │ Knowledge   │  │ Stock Data  │  │ Wikipedia / Web     │   │
│  │ Base (FAISS)│  │ (FMP/12Data)│  │ Search (Tavily)     │   │
│  └─────────────┘  └─────────────┘  └─────────────────────┘   │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│              Formatted Answer + Sources                      │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd agentic-rag-realtime

python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Run Locally (Free with Ollama) — **Recommended**

```bash
# Install Ollama (one-time)
brew install ollama
ollama serve &
ollama pull llama3.1

# Run queries - no API keys needed!
python main.py --query "What is AAPL's current stock price?" --reindex
python main.py --query "What does our AI strategy say about GPU budget?"
```

### 3. Optional: Cloud LLM Providers

```bash
cp .env.example .env
```

Edit `.env` and add **one** LLM provider key:

**Option A: Together AI (Free $5 credit, stable models)**
```bash
TOGETHER_API_KEY=together_xxxxxxxxxxxxxxxxxxxxxxxx  # Get key at api.together.xyz
```

**Option B: Groq (Free tier, fast)**
```bash
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxxxxxx  # Get free key at console.groq.com
```

**Option C: OpenAI (Paid, best reliability)**
```bash
OPENAI_API_KEY=sk_xxxxxxxxxxxxxxxxxxxxxxxx  # Get key at platform.openai.com
```

**Optional tools (leave empty to disable):**
```bash
TAVILY_API_KEY=tvly-xxxxxxxx  # Web search (free tier at tavily.com)
OPENWEATHERMAP_API_KEY=xxxxxx  # Weather (free tier at openweathermap.org)
```

**Use cloud provider:**
```bash
python main.py --provider together --query "What is AAPL's stock price?"
```

### 4. Add Documents (Optional)

Place `.txt`, `.md`, or `.pdf` files in `data/knowledge_base/`. A sample `sample_ai_strategy.txt` is included.

## Example Queries

| Query | Tools Used |
|-------|------------|
| `"What is AAPL's current stock price?"` | `get_stock_data` |
| `"What does our AI strategy say about GPU budget?"` | `search_knowledge_base` |
| `"What's NVDA's price and what does our strategy say about GPU spending?"` | `get_stock_data` + `search_knowledge_base` |
| `"Latest AI news this week"` | `web_search` (needs Tavily key) |
| `"Background on transformer neural networks"` | `search_wikipedia` |

## Project Structure

```
.
├── main.py                    # CLI entry point
├── requirements.txt           # Dependencies
├── .env.example              # Config template (NO secrets)
├── .gitignore
├── vercel.json               # Vercel deployment config
├── data/
│   └── knowledge_base/       # Your documents (.txt, .md, .pdf)
│       └── sample_ai_strategy.txt
├── api/
│   ├── index.py              # FastAPI server (Vercel)
│   └── index.html            # Web UI
└── src/
    ├── __init__.py
    ├── agent.py              # Tool-calling agent setup (langgraph)
    ├── knowledge_indexer.py  # FAISS index build/load
    ├── pipeline.py           # Agent assembly (provider-agnostic)
    ├── response_formatter.py # Answer + sources formatting
    └── tool_registry.py      # Tool definitions & config
```

## Configuration

| Variable | Required | Description |
|----------|----------|-------------|
| `OLLAMA_BASE_URL` | Optional | Default: `http://localhost:11434` (Ollama server URL) |
| `OLLAMA_MODEL` | No | Default: `llama3.1` (run `ollama pull llama3.1` first) |
| `TOGETHER_API_KEY` | One of four | Free Together AI key (api.together.xyz) — $5 credit |
| `GROQ_API_KEY` | One of four | Free Groq API key (console.groq.com) |
| `OPENAI_API_KEY` | One of four | OpenAI API key (platform.openai.com) |
| `LLM_PROVIDER` | No | `ollama` (default), `together`, `groq`, or `openai` |
| `TOGETHER_MODEL` | No | Default: `meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo` |
| `GROQ_MODEL` | No | Default: `llama-3.1-8b-instant` |
| `OPENAI_MODEL` | No | Default: `gpt-4o-mini` |
| `TAVILY_API_KEY` | No | Web search (tavily.com) |
| `OPENWEATHERMAP_API_KEY` | No | Weather (openweathermap.org) |
| `KNOWLEDGE_BASE_DIR` | No | Default: `data/knowledge_base` |

## Security Notes

- **`.env` is in `.gitignore`** — never committed to Git
- **`.env.example` contains ONLY placeholders** — no real keys
- **Tool outputs treated as untrusted data** — prompt-injection mitigation
- **API keys never appear in logs or output**
- **Ollama runs 100% locally** — your data never leaves your machine
- **Vercel deployment** — only add API keys in Vercel dashboard (not in repo)

## Testing

```bash
# Quick import check
python -c "import src.pipeline, main; print('imports OK')"

# Run queries
python main.py --query "What is AAPL's current stock price?" --reindex
python main.py --interactive
```

## Web API Deployment (Vercel)

This project includes a FastAPI web API (`api/index.py`) deployable to Vercel.

### Deploy to Vercel

1. **Push to GitHub** (see steps below)

2. **Import on Vercel:**
   - Go to [vercel.com/new](https://vercel.com/new)
   - Import your GitHub repository
   - Vercel auto-detects Python via `vercel.json`

3. **Configure Environment Variables** in Vercel dashboard:
   - `TOGETHER_API_KEY` — required for cloud LLM (free $5 at api.together.xyz)
   - `TAVILY_API_KEY` — optional, for web search
   - `OPENWEATHERMAP_API_KEY` — optional, for weather
   - `KNOWLEDGE_BASE_DIR` — set to `data/knowledge_base` (default)

4. **Deploy** — Vercel builds and deploys automatically

> **Note:** Ollama won't work on Vercel (requires local GPU). Use Together AI or Groq for cloud deployment.

### Local API Development

```bash
# Run locally with uvicorn
uvicorn api.index:app --reload

# Test
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is AAPL stock price?", "provider": "together"}'
```

### API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | API info |
| `GET` | `/health` | Health check |
| `GET` | `/tools` | List enabled tools |
| `POST` | `/query` | Run a query |

**Request body for `/query`:**
```json
{
  "query": "What is AAPL's current stock price?",
  "provider": "together",
  "model": "meta-llama/Meta-Llama-3.1-70B-Instruct-Turbo",
  "reindex": false,
  "memory": true
}
```

### Vercel Notes

- **Filesystem:** Vercel uses `/tmp` for writable storage. FAISS index rebuilds on cold start.
- **Timeout:** Max 60s per request (configured in `vercel.json`).
- **Bundle size:** Keep under 50MB (configured in `vercel.json`).
- **Free tier:** Vercel Hobby plan includes generous serverless execution.

## License

MIT — see [LICENSE](LICENSE) for details.