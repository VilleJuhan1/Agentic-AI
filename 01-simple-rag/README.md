# 01 — Simple Agentic RAG

A minimal proof-of-concept for **Retrieval-Augmented Generation** using:

| Component       | Technology                    |
|-----------------|-------------------------------|
| LLM             | Ollama — `qwen3:4b` (free)    |
| Embeddings      | Ollama — `nomic-embed-text`   |
| Vector Store    | PostgreSQL + pgvector (Docker)|
| Framework       | LangChain + LCEL              |
| Terminal UI     | Rich                          |

---

## Prerequisites

1. **Docker** — for the PostgreSQL/pgvector container
2. **Ollama** — install from [ollama.com](https://ollama.com)
3. **Python 3.12+**

---

## Quick Start

### 1. Pull the Ollama models

```bash
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

### 2. Create and activate the Python venv

```bash
# from the repo root (AI/)
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Start PostgreSQL with pgvector

```bash
cd 01-simple-rag
docker compose up -d
```

### 4. Add documents to the knowledge base

Place `.txt` or `.md` files in `01-simple-rag/docs/`, then run:

```bash
python ingest.py
```

Or ingest a single file:

```bash
python ingest.py /path/to/your/document.txt
```

### 5. Start the agent

```bash
# Default role
python agent.py

# Custom role
python agent.py \
  --role "Senior Data Engineer" \
  --expertise "SQL, dbt, Airflow, data modelling" \
  --personality "concise, uses examples, prefers practical solutions"
```

Type **`exit`** or **`quit`** to end the session.

---

## Project Structure

```
01-simple-rag/
├── agent.py              # Interactive terminal agent loop
├── config.py             # Centralised settings (reads .env)
├── docker-compose.yml    # pgvector container
├── init.sql              # Auto-enables vector extension
├── ingest.py             # Document ingestion pipeline
├── prompt_templates.py   # Customisable preprompt / role templates
├── docs/                 # Place your knowledge base files here
│   ├── langchain_overview.txt
│   └── rag_best_practices.txt
├── .env                  # Environment variables
└── README.md             # This file
```

---

## Customising the Agent Role

Edit `prompt_templates.py` to change defaults, or pass CLI args:

```python
# prompt_templates.py — change these defaults
DEFAULT_ROLE        = "Helpful AI Assistant"
DEFAULT_EXPERTISE   = "general knowledge and problem-solving"
DEFAULT_PERSONALITY = "friendly, thorough, and accurate"
```

The template injects `role`, `expertise`, and `personality` into the system prompt,
giving the agent a consistent persona throughout the conversation.

---

## Configuration (.env)

| Variable           | Default              | Description                    |
|--------------------|----------------------|--------------------------------|
| `OLLAMA_BASE_URL`  | `http://localhost:11434` | Ollama API endpoint         |
| `LLM_MODEL`        | `qwen3:4b`           | Chat model                     |
| `EMBEDDING_MODEL`  | `nomic-embed-text`   | Embedding model                |
| `POSTGRES_USER`    | `raguser`            | DB username                    |
| `POSTGRES_PASSWORD`| `ragpass`             | DB password                    |
| `POSTGRES_HOST`    | `localhost`           | DB host                        |
| `POSTGRES_PORT`    | `5433`               | DB port (5433 to avoid clashes)|
| `POSTGRES_DB`      | `ragdb`              | Database name                  |
| `COLLECTION_NAME`  | `rag_documents`      | pgvector collection name       |
| `CHUNK_SIZE`       | `1000`               | Text chunk size (chars)        |
| `CHUNK_OVERLAP`    | `200`                | Overlap between chunks         |

---

## Teardown

```bash
docker compose down         # stop container (data persists)
docker compose down -v      # stop and delete all data
```
