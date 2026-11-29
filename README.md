# OpenHealth Atlas

Multi-country **public-health guidance** RAG chatbot. Ask questions scoped to **Pakistan**, **Canada**, or **WHO Global**; answers are retrieved from your guideline/factsheet corpus, grounded in that scope, and returned with citations (including PDF passage highlighting).

> Not personal medical advice. Always verify sources and consult a qualified health professional for individual care decisions.

## How it works

```text
User question + country/scope
        │
        ▼
   FastAPI (/api/chat/stream)
        │
        ▼
   Retriever pipeline
        │
   ┌────┴────────────────────────────────────────┐
   │ 1. Structured SQL? (MetadataDB / Postgres)  │── yes → metadata answer
   │ 2. Intent + query expansion (Gemini #1)     │
   │ 3. Generic & non-grounded?                  │── yes → careful literacy answer
   │ 4. Hybrid search in Qdrant (dense + sparse) │
   │ 5. RRF fusion → MMR re-ranking              │
   │ 6. Self-RAG retry if evidence is weak       │
   │ 7. Grounded answer (Gemini #2, streamed)    │
   └─────────────────────────────────────────────┘
        │
        ▼
   SSE events → chat UI (thinking / tokens / sources / PDF highlights)
```

### Scopes & document types

| Scope | Qdrant collection (default) |
| --- | --- |
| Pakistan | `pakistan` |
| Canada | `canada` |
| WHO Global | `who_global` |

Within each collection, documents are split by `doc_type`:

- **Guideline** — protocols / clinical or public-health guidelines  
- **Factsheet** — advisories, schedules, public notices, short WHO/MoH fact sheets  

### Pipeline notes

- Country binding uses `jurisdiction_registry.py` (health vocab + agency hints).  
- Intent routing maps guideline ↔ factsheet (hybrid when both are needed).  
- Answers include a fixed non-diagnostic disclaimer.  
- Citation chips open PDFs via `/api/documents/{id}/file` (S3 streamed server-side) with line-level highlights from the PDF.js text layer.

## Stack

| Layer | Technology |
| --- | --- |
| Web UI | Static HTML/CSS/JS (Clinical Calm theme) |
| API | FastAPI + Uvicorn |
| Embeddings | BAAI/bge-m3 (dense + sparse) |
| Vector DB | Qdrant |
| Metadata DB | PostgreSQL |
| LLM | Google Gemini |
| Optional files | Local PDF dir or AWS S3 |

## Quick start

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Set GEMINI_API_KEY, QDRANT_*, DATABASE_URL, and (optional) AWS_* for PDFs
uvicorn api:app --reload --port 8000
```

Open [http://localhost:8000](http://localhost:8000). Wait until `/health` reports `ready: true`.

### Ingest expectations

Rebuild collections with health PDFs and payloads such as:

```json
{
  "jurisdiction": "Pakistan",
  "doc_type": "Guideline",
  "parent_id": 12,
  "file_url": "https://...",
  "highlights": [{"page": 3, "bbox": [x0, y0, x1, y1]}],
  "text": "..."
}
```

Use `Factsheet` for advisories. Collection names should match the three scopes above (override with `QDRANT_PAKISTAN_COLLECTION`, `QDRANT_CANADA_COLLECTION`, `QDRANT_WHO_GLOBAL_COLLECTION`).

## Project layout

```text
api.py                   # FastAPI server, chat SSE, document & eval routes
retriever.py             # HealthRetriever pipeline (guidelines + factsheets)
jurisdiction_registry.py # Pakistan / Canada / WHO Global configs
structured_query.py      # PostgreSQL metadata lookups
middleware.py            # Scope context helpers
frontend/                # Chat UI (Clinical Calm)
ingestion/               # Country ingest pipelines (guidelines + factsheets)
evaluation/              # Golden-set eval harness + matrix report
```

## Main API endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Retriever readiness |
| `GET` | `/api/jurisdictions` | Supported scopes |
| `POST` | `/api/chat/stream` | Chat (SSE) |
| `GET` | `/api/documents/{doc_id}` | Document metadata |
| `GET` | `/api/documents/{doc_id}/file` | PDF stream (local or S3) |

## Notes

- Secrets stay in `.env` (gitignored).  
- Prefer official open sources (WHO, MoH, PHAC) when building the corpus.  
- This product is for **guidance retrieval**, not diagnosis or treatment.
