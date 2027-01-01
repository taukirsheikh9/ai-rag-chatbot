# AI RAG Chatbot

A production-style **Retrieval-Augmented Generation (RAG) API** for chatting with your PDF documents. Upload PDFs, ask questions in natural language and get concise answers that are **grounded only in your documents**, with **source citations** (file, page and passage) and support for **follow-up questions**.

Built with FastAPI, LangChain, LangGraph, ChromaDB and OpenAI.

## Features

- **PDF ingestion**: text extraction with PyMuPDF, cleanup, and chunking with page-aware metadata (filename, page number, chunk id).
- **Semantic search**: OpenAI embeddings stored in a persistent ChromaDB collection, with configurable top-k and a minimum relevance score.
- **Grounded answers**: the model answers only from retrieved passages and explicitly reports when the documents do not contain the answer instead of guessing.
- **Citations**: every answer lists the passages it used, with document, page, similarity score and excerpt; `[n]` markers in the answer match the citations.
- **Follow-up questions**: a LangGraph workflow rewrites questions such as *"and for refurbished ones?"* into standalone questions using the conversation history.
- **Document management**: upload, list, inspect and delete documents; re-uploading the same file replaces it instead of duplicating it.
- **Robust API**: input validation, upload size limits, filename sanitization and a consistent JSON error format with meaningful HTTP status codes.
- **Tested**: 150 offline tests (no API key or network needed), covering ingestion, retrieval, prompting, conversations and every endpoint.
- **Docker-ready**: small, non-root container image with a health check and a persistent data volume.

## How it works

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF upload] --> B[Extract text<br/>PyMuPDF]
        B --> C[Split into chunks<br/>+ page metadata]
        C --> D[Embed<br/>OpenAI]
        D --> E[(ChromaDB)]
    end
    subgraph "Chat (LangGraph)"
        Q[Question] --> R[Condense with history]
        R --> S[Retrieve top-k chunks]
        E --> S
        S -->|relevant chunks| G[Generate grounded answer<br/>+ citations]
        S -->|nothing relevant| N[Not found answer]
    end
```

1. **Ingestion**: each PDF is identified by a hash of its content, split into overlapping chunks per page and embedded. Pages without extractable text (for example scanned images) are reported back to the client.
2. **Condense**: for follow-up questions, the recent conversation is used to rewrite the question so that retrieval works on its full meaning. The first question of a conversation skips this step.
3. **Retrieve**: the most similar chunks are fetched from ChromaDB. Chunks below `RETRIEVAL_MIN_SCORE` are discarded, so unrelated questions never reach the model.
4. **Generate**: the model receives the numbered sources and returns a structured result (`answer`, `answer_found`). Citation markers are validated against the sources actually provided, and invalid ones are removed.

## Tech stack

| Area | Technology |
| --- | --- |
| API | FastAPI, Pydantic v2, Pydantic Settings, Uvicorn |
| PDF processing | PyMuPDF |
| LLM and embeddings | OpenAI via `langchain-openai` (`gpt-4o-mini`, `text-embedding-3-small` by default) |
| Orchestration | LangGraph (conversation workflow and memory), LangChain Core (prompts, structured output) |
| Vector store | ChromaDB (embedded, persistent) |
| Testing | pytest, FastAPI TestClient, offline fake models |
| Deployment | Docker, Docker Compose |

## Project structure

```text
app/
├── main.py              # Application factory, startup, upload size guard
├── api/
│   ├── dependencies.py  # Service wiring and FastAPI dependencies
│   ├── errors.py        # Exception -> HTTP status and JSON error mapping
│   ├── router.py
│   └── routes/          # health, documents, chat endpoints
├── core/                # Settings, logging, domain exceptions
├── ingestion/           # PDF extraction, chunking, ingestion pipeline
├── retrieval/           # Embeddings and ChromaDB vector store
├── rag/                 # Prompts, citations, RAG service, LangGraph conversation
└── models/              # Request and response schemas
tests/                   # Unit and API tests with offline fakes
```

## Getting started

### Prerequisites

- Python 3.12+
- An [OpenAI API key](https://platform.openai.com/api-keys)
- Docker (optional)

### Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env             # then set OPENAI_API_KEY in .env
uvicorn app.main:app --reload
```

The interactive API documentation is available at <http://localhost:8000/docs>.

### Run with Docker

```bash
cp .env.example .env             # then set OPENAI_API_KEY in .env
docker compose up --build
```

The API is published on `http://localhost:${API_PORT:-8000}`. Vectors are stored in the `chroma-data` volume and survive container restarts. `docker compose down -v` removes them.

If your network uses a TLS-inspecting proxy, pass its CA bundle to the dependency install step as a build secret (it is not stored in the image):

```bash
docker build --secret id=pip_ca,src=path/to/ca-bundle.pem -t ai-rag-chatbot .
```

## API

All endpoints are served under `API_PREFIX` (default `/api/v1`).

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Service status and whether OpenAI is configured |
| `POST` | `/documents` | Upload and index a PDF (`multipart/form-data`, field `file`) |
| `GET` | `/documents` | List indexed documents, newest first |
| `GET` | `/documents/{document_id}` | Get one document's details |
| `DELETE` | `/documents/{document_id}` | Delete a document and all of its chunks |
| `POST` | `/chat` | Ask a question, optionally within a conversation |
| `DELETE` | `/conversations/{conversation_id}` | Forget a conversation's history |

### Upload a document

```bash
curl -F "file=@manual.pdf" http://localhost:8000/api/v1/documents
```

```json
{
  "document_id": "3f2a9c4e1b7d8a60",
  "filename": "manual.pdf",
  "page_count": 12,
  "chunk_count": 31,
  "uploaded_at": "2026-12-02T09:15:04Z",
  "empty_pages": [12]
}
```

### Ask a question

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "How long is the warranty for manufacturing defects?"}'
```

```json
{
  "conversation_id": "9b1c0e6f5a2d4e7f8a3b2c1d0e9f8a7b",
  "answer": "Manufacturing defects are covered for two years [1].",
  "answer_found": true,
  "standalone_question": "How long is the warranty for manufacturing defects?",
  "citations": [
    {
      "source_number": 1,
      "document_id": "3f2a9c4e1b7d8a60",
      "filename": "manual.pdf",
      "page_number": 3,
      "chunk_id": "3f2a9c4e1b7d8a60-p3-c4",
      "score": 0.71,
      "excerpt": "The warranty covers manufacturing defects for two years..."
    }
  ]
}
```

For a follow-up, send the returned `conversation_id`:

```bash
curl -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "And for refurbished devices?", "conversation_id": "9b1c0e6f5a2d4e7f8a3b2c1d0e9f8a7b"}'
```

Optional request fields: `document_ids` (search only these documents) and `conversation_id` (letters, digits, `-` and `_`, up to 64 characters).

When the documents do not contain the answer, the response has `"answer_found": false`, an explicit *"I couldn't find information about this in the uploaded documents."* answer and no citations.

### Errors

Every error uses the same shape:

```json
{"error": {"code": "document_not_found", "message": "Document '3f2a9c4e1b7d8a60' was not found.", "details": null}}
```

| Status | Code | When |
| --- | --- | --- |
| 404 | `document_not_found` | Unknown document id |
| 413 | `file_too_large` | Upload exceeds `MAX_UPLOAD_SIZE_MB` |
| 415 | `unsupported_file_type` | The file is not a PDF (checked by content, not extension) |
| 422 | `invalid_document` | Corrupted, empty or password-protected PDF |
| 422 | `no_extractable_text` | PDF has no text layer (for example scanned images) |
| 422 | `validation_error` | Invalid request; `details` lists each problem field |
| 502 | `llm_failed` / `embedding_failed` | The OpenAI API failed or returned an invalid response |
| 503 | `service_not_configured` | `OPENAI_API_KEY` is not set |
| 503 | `vector_store_unavailable` | ChromaDB could not be read or written |
| 500 | `internal_error` | Unexpected error (details are logged, never returned) |

## Configuration

All settings are read from environment variables or a `.env` file (see [.env.example](.env.example)).

| Variable | Default | Description |
| --- | --- | --- |
| `OPENAI_API_KEY` | *(required)* | OpenAI API key. Without it, only `/health` works. |
| `OPENAI_CHAT_MODEL` | `gpt-4o-mini` | Chat model used for answers and question rewriting |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature |
| `OPENAI_TIMEOUT_SECONDS` | `30` | Request timeout for OpenAI calls |
| `OPENAI_MAX_RETRIES` | `2` | Retries for failed OpenAI calls |
| `MAX_UPLOAD_SIZE_MB` | `20` | Maximum PDF size |
| `CHUNK_SIZE` | `1000` | Chunk size in characters |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks |
| `CHROMA_PERSIST_DIR` | `./data/chroma` | ChromaDB storage directory |
| `CHROMA_COLLECTION_NAME` | `documents` | ChromaDB collection |
| `RETRIEVAL_TOP_K` | `4` | Chunks retrieved per question (1-50) |
| `RETRIEVAL_MIN_SCORE` | `0.25` | Minimum cosine similarity (0-1) for a chunk to be used; `0` disables |
| `CONVERSATION_MAX_TURNS` | `5` | Previous question/answer pairs kept per conversation |
| `APP_NAME` | `AI RAG Chatbot` | Shown in the API docs and health check |
| `ENVIRONMENT` | `development` | `development`, `production` or `test` |
| `LOG_LEVEL` | `INFO` | Logging level |
| `LOG_FORMAT` | `json` | `json` (structured) or `text` |
| `API_PREFIX` | `/api/v1` | URL prefix for all endpoints |
| `API_PORT` | `8000` | Host port used by Docker Compose |

**Tuning `RETRIEVAL_MIN_SCORE`:** the right threshold depends on the embedding model and your documents. If relevant questions return "not found", lower it (for example to `0.15`); if unrelated questions produce answers from weak matches, raise it.

**Changing the embedding model:** a collection remembers the model it was built with, and the API refuses to start with a different one, because vectors from different models cannot be compared. Use a new `CHROMA_COLLECTION_NAME` (or delete the data) and re-upload the documents.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

The tests run fully offline: embeddings and chat models are replaced by deterministic fakes, and ChromaDB runs in memory. They exercise real PDFs (generated on the fly), real LangChain structured-output parsing and the real LangGraph workflow.

## Design decisions and limitations

- **Grounding over fluency**: answers are limited to retrieved sources, low-relevance chunks are filtered out before generation and the model must report `answer_found: false` rather than guess. Retrieved document text is treated as untrusted to reduce prompt-injection risk.
- **Conversation memory is in-process**: history lives in memory (LangGraph `InMemorySaver`), so it is lost on restart and not shared between processes. The server therefore runs with a single worker. For multiple replicas, use a persistent LangGraph checkpointer (for example SQLite or Postgres).
- **Embedded vector store**: ChromaDB runs inside the API process, which keeps deployment simple but limits the store to one writer process. For larger deployments, use ChromaDB in client/server mode.
- **No OCR**: scanned, image-only pages have no text layer and are reported in `empty_pages`; fully scanned PDFs are rejected with `no_extractable_text`.
- **PyMuPDF 1.x**: PyMuPDF 2.x adds layout/ML extras (onnxruntime, numpy, networkx) that plain text extraction does not need, so 1.x is used to keep the image small.
- **Synchronous work off the event loop**: PDF parsing, embedding and model calls are blocking and run in a thread pool, so the API stays responsive during uploads.
- **No authentication**: the API is intended to run behind your own gateway or on a private network. Add authentication before exposing it publicly.
