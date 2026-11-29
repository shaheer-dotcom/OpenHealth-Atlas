# OpenHealth Atlas — Ingestion

Country/agency-scoped PDF ingest pipelines for the public-health RAG.

| Folder | Scope | Guidelines script | Factsheets script | Qdrant collection |
| --- | --- | --- | --- | --- |
| `pakistan/` | Pakistan | `PK_guidelines.py` | `PK_factsheets.py` | `pakistan` |
| `canada/` | Canada | `CA_guidelines.py` | `CA_factsheets.py` | `canada` |
| `who_global/` | WHO Global | `WHO_guidelines.py` | `WHO_factsheets.py` | `who_global` |

Each collection stores both document types, split by payload `doc_type`:

- `Guideline` — protocols / clinical or public-health guidelines  
- `Factsheet` — advisories, schedules, short public notices  

## Run (example: Pakistan guidelines)

```bash
cd ingestion/pakistan
# copy .env from .env.example and fill keys
python PK_guidelines.py
python PK_factsheets.py
```

Place PDFs under the configured input folders (defaults like `pakistan_guidelines/`, `pakistan_factsheets/`).

## Notes

- Postgres tables use health names: `*_guideline_metadata` / `*_factsheet_metadata`.
- Fields are health-native (`title`, `issuing_agency`, `document_id`, …) — no legal case/legislation schema.
