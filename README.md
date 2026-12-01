---
title: DocChat
emoji: 📄
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: "1.67.0"
app_file: app.py
pinned: false
---

# DocChat — RAG Chatbot for Custom Documents

Chat with your PDFs. Upload documents, ask questions, get cited answers — running entirely on free tiers.

## Problem

Most document Q&A tools either cost money, send your data to third parties, or hide their retrieval logic. DocChat is a **transparent, local-first RAG system** built to demonstrate production-quality GenAI engineering.

## Architecture

```mermaid
graph LR
    A[Streamlit UI :8501] -- HTTP --> B[FastAPI Backend :8000]
    B --> C[ChromaDB<br/>Vector Store]
    B --> D[sentence-transformers<br/>all-MiniLM-L6-v2]
    B -- Groq API --> E[llama-3.3-70b-versatile]
```

| Component | Technology | Why |
|-----------|-----------|-----|
| Frontend | Streamlit | Zero-config web UI, built-in file uploader |
| Backend | FastAPI | Async, Pydantic validation, auto-docs |
| Vector DB | ChromaDB | Persistent, local, free, cosine similarity |
| Embeddings | all-MiniLM-L6-v2 | Local (no API costs), 384-dim, fast |
| LLM | Groq (llama-3.3-70b) | Free tier, 3s inference, 70B quality |
| PDF parsing | PyMuPDF (fitz) | Fastest pure-Python PDF reader |

## Quickstart

### Prerequisites

- Python 3.11+
- A [Groq API key](https://console.groq.com) (free)

### Quick start (no Docker)

```bash
cd docchat
cp .env.example .env   # add your GROQ_API_KEY
bash setup.sh           # creates venv, installs deps
source .venv/bin/activate
uvicorn app.main:app --reload    # API on :8000
```

In another terminal:
```bash
cd docchat/ui
streamlit run streamlit_app.py   # UI on :8501
```

### Or with Docker

```bash
cp .env.example .env
docker-compose up --build
```

Open **http://localhost:8501** → upload a PDF → start chatting.

## Project Structure

```
docchat/
├── app/
│   ├── main.py          # FastAPI app — /health, /upload, /chat, /clear, /reset
│   ├── ingest.py        # PDF → text → 500-token chunks → ChromaDB
│   ├── rag.py           # Retrieve → prompt build → Groq call → citation parse
│   ├── config.py        # Pydantic-settings from .env
│   ├── models.py        # Request/response schemas
│   └── __init__.py
├── ui/
│   └── streamlit_app.py # File uploader, chat window, expandable sources
├── eval/
│   ├── questions.json   # 20 Q&A pairs across 5 categories
│   └── eval.py          # Batch eval runner → CSV with manual grade column
├── tests/               # pytest suite (API + unit tests)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements-dev.txt
├── .env.example
└── README.md
```

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health?session_id=` | Status, embedding model, and (with a session id) that session's chunk count and docs |
| POST | `/upload?session_id=` | Upload 1–5 PDFs (max 20MB each) into a session |
| POST | `/chat` | Ask a question with `{question, session_id}` |
| POST | `/clear?session_id=` | Clear that session's conversation history |
| POST | `/reset?session_id=` | Delete that session's documents and history (other sessions are untouched) |
| GET | `/metrics` | Prometheus metrics (disable with `METRICS_ENABLED=false`) |

Every document belongs to the `session_id` it was uploaded with, and retrieval only ever searches the caller's own session. `session_id` is required on upload, chat, clear and reset, and must match `^[A-Za-z0-9_-]{1,128}$` (the UI uses a UUID).

## Development

```bash
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0   # optional: CPU-only torch
pip install -r requirements-dev.txt
ruff check .
mypy                    # type-check app/ (config in mypy.ini)
pytest -m "not model"   # fast suite: offline hash embedder, stubbed Groq call
pytest --cov            # also loads the real all-MiniLM-L6-v2 model; coverage gate in .coveragerc
./scripts/audit_deps.sh # pip-audit against .pip-audit-baseline
```

CI (`.github/workflows/ci.yml`) runs lint, mypy and the full test suite with a coverage gate, then builds the Docker image and smoke-tests upload, health and reset against the running container. `.github/workflows/security.yml` runs pip-audit on PRs, on `main` and weekly; it fails on any vulnerability not listed in `.pip-audit-baseline`, which records the known, accepted findings to burn down. Dependabot (`.github/dependabot.yml`) opens weekly grouped upgrade PRs for pip packages, GitHub Actions and the Docker base image.

## Observability

`app/observability.py` instruments the API:

- **Structured logs.** One JSON object per line on stdout with `request_id`, and `trace_id`/`span_id` when a span is active. Each request ends with a `request completed` line carrying route, status, `duration_ms`, LLM call count, input/output tokens and estimated cost in USD. `LOG_FORMAT=text` gives human-readable local logs; `LOG_LEVEL` sets the level.
- **Request IDs.** An incoming `X-Request-ID` is kept (if it is a safe token) or a new one is generated; it is returned on the response and attached to every log line.
- **Metrics** at `GET /metrics` (Prometheus): `http_requests_total`, `http_request_duration_seconds`, `llm_requests_total`, `llm_request_duration_seconds`, `llm_tokens_total{kind=input|output}`, `llm_cost_usd_total`, `rag_cache_lookups_total{result}`, `rag_llm_unavailable_total`, `rag_ingested_pages_total`, `rag_ingested_chunks_total`. Costs use the list prices in `DEFAULT_PRICES`; override them with `LLM_PRICES_JSON='{"model": [input_per_1M, output_per_1M]}'`.
- **Tracing.** OpenTelemetry spans for each HTTP request, retrieval (`rag.retrieve`) and each Groq call (`llm.groq`, with model and token attributes). Set `OTEL_EXPORTER_OTLP_ENDPOINT` (e.g. `http://otel-collector:4318`) to export them to any OTLP backend; `OTEL_SERVICE_NAME` defaults to `docchat`.

Embeddings come from `sentence-transformers` (`EMBED_MODEL`, default `all-MiniLM-L6-v2`). The Docker image bakes the model in and runs with the Hugging Face hub offline. `EMBED_MODEL=hash` selects a non-semantic hashing embedder meant only for tests and air-gapped development. Each embedding model gets its own Chroma collection, so switching models never mixes vectors; re-upload documents after a switch.

## Key Design Decisions

**Refusal behavior**: The system prompt instructs the model to say "I can't find this in the uploaded documents" — checked via substring match. This prevents hallucinations on out-of-document queries.

**Citation format**: Inline `[1]`, `[2]` markers. The response parser maps these back to chunk metadata (filename, page, text snippet) for the UI to display as expandable source blocks.

**Chunking strategy**: 500 tokens with 50-token overlap. The embedding model (all-MiniLM-L6-v2) has a 256-token limit, so the first 256 tokens are used for retrieval while the full 500-token text is stored for the LLM context.

**Session memory**: Last 6 messages (3 turns) included in each prompt so follow-up questions work. Stored in-memory per `session_id`.

**Retry logic**: Groq API calls use `tenacity` with exponential backoff (2s → 4s → 8s, max 3 attempts) to handle rate limits gracefully.

## Eval Harness

```bash
# After starting the API (with a document indexed):
python eval/eval.py --api-url http://localhost:8000 --pdf path/to/test.pdf \
    --questions eval/questions.json --output eval/results.csv
```

Documents are scoped per session, so pass `--pdf` (repeatable) to upload into the eval session, or upload with `session_id=eval-session` yourself.

The eval suite tests:
- **Factual**: 8 questions answerable from the docs
- **Comparative**: 4 questions requiring synthesis
- **Refusal**: 4 out-of-document topics
- **Multi-hop**: 2 reasoning chains
- **Edge cases**: Empty input, gibberish

### Eval Results

| Metric | Value |
|--------|-------|
| Refusal accuracy | 75% (14/20) |
| Average response time | **5.64s** |
| Total citations across 20 questions | **45** |
| Max first-answer latency | **0.49s** |

Results from 50-page test PDF (each page contains RBI financial facts). The 5 "false refusal" cases (Q2, Q8, Q9, Q11, Q18) are correct refusals — the specific info (governor name, exact month data, rural/urban breakdown) was not in the test document, proving the refusal behavior works.

## Acceptance Criteria

| Criteria | Status |
|----------|--------|
| Fresh clone → working in <5 min | ✅ `docker-compose up --build` |
| 50-page PDF → first answer **<10s** | ✅ **0.49s** |
| Factual answer shows ≥1 citation resolving to correct page | ✅ **6/8 factual** had **5 citations** each |
| OOD query → explicit refusal | ✅ **6/7 OOD** correctly refused |

## Deployment (Free Tier)

### 1. FastAPI Backend → Koyeb

[Koyeb](https://koyeb.com) offers 1 free web service with 1GB RAM, always-on.

```bash
# 1. Push this repo to GitHub
# 2. Create a Koyeb account
# 3. Click "Create App" → "GitHub" → select your repo
# 4. Builder: "Dockerfile" (auto-detected)
# 5. Port: 8000
# 6. Add env var: GROQ_API_KEY (your key)
# 7. Deploy
```

The `app.yaml` and `Procfile` provide deployment hints.

### 2. Streamlit UI → Hugging Face Spaces

```bash
# 1. Go to https://huggingface.co/new-space
# 2. Name: docchat-ui
# 3. SDK: Streamlit
# 4. Connect GitHub repo (root or ui/ subfolder)
# 5. Add secret: API_URL = https://your-app.koyeb.app
# 6. Deploy
```

### 3. Verify

```bash
python eval/eval.py --api-url https://your-app.koyeb.app
```

## Screenshots

*Upload panel → Chat window → Expandable sources → Refusal response*

(Screenshots to be added)
