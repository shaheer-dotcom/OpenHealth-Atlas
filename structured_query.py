"""
structured_query.py — Relational metadata layer for OpenHealth Atlas
====================================================================
Exact-match SQL lookups over guideline / factsheet metadata,
complementing Qdrant vector search for structured queries like:
  - "All dengue guidelines issued by NIH after 2020"
  - "Factsheets citing EPI schedule"
  - "PHAC advisories effective after January 2023"
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date
from typing import Any, Optional

from sqlalchemy import create_engine, text

from config import Config

log = logging.getLogger(__name__)


@dataclass
class GuidelineRecord:
    doc_id: str
    title: str
    citation: str
    agency: str
    year: int
    jurisdiction: str
    topic: str
    audience: str
    doc_type: str = "Guideline"
    qdrant_id: Optional[str] = None
    file_name: Optional[str] = None

@dataclass
class FactsheetRecord:
    doc_id: str
    title: str
    document_id: str
    jurisdiction: str
    effective_date: Optional[date]
    doc_type: str = "Factsheet"
    qdrant_id: Optional[str] = None
    file_name: Optional[str] = None


class MetadataDB:
    """PostgreSQL-backed metadata store for structured health-document queries."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = database_url or Config.DATABASE_URL
        if not self.database_url.startswith("postgresql"):
            raise ValueError(
                "MetadataDB requires PostgreSQL DATABASE_URL. "
                "Please set Config.DATABASE_URL to a postgres URL."
            )
        self._engine = create_engine(self.database_url, future=True, pool_pre_ping=True)
        self._create_schema()
        log.info("MetadataDB initialised on PostgreSQL (guidelines / factsheets)")

    def _create_schema(self) -> None:
        ddl = [
            """
            CREATE TABLE IF NOT EXISTS guidelines (
                doc_id       TEXT PRIMARY KEY,
                title        TEXT NOT NULL,
                citation     TEXT,
                agency       TEXT,
                year         INTEGER,
                jurisdiction TEXT NOT NULL,
                topic        TEXT,
                audience     TEXT,
                qdrant_id    TEXT,
                file_name    TEXT,
                created_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_guidelines_jurisdiction ON guidelines(jurisdiction)",
            "CREATE INDEX IF NOT EXISTS idx_guidelines_agency ON guidelines(agency)",
            "CREATE INDEX IF NOT EXISTS idx_guidelines_year ON guidelines(year)",
            "CREATE INDEX IF NOT EXISTS idx_guidelines_citation ON guidelines(citation)",
            """
            CREATE TABLE IF NOT EXISTS factsheets (
                doc_id         TEXT PRIMARY KEY,
                title          TEXT NOT NULL,
                document_id    TEXT,
                jurisdiction   TEXT NOT NULL,
                effective_date DATE,
                qdrant_id      TEXT,
                file_name      TEXT,
                created_at     TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_factsheets_jurisdiction ON factsheets(jurisdiction)",
            "CREATE INDEX IF NOT EXISTS idx_factsheets_document_id ON factsheets(document_id)",
            "CREATE INDEX IF NOT EXISTS idx_factsheets_eff_date ON factsheets(effective_date)",
            """
            CREATE TABLE IF NOT EXISTS guideline_citations (
                citing_doc_id TEXT NOT NULL,
                cited_doc_id  TEXT NOT NULL,
                PRIMARY KEY (citing_doc_id, cited_doc_id),
                FOREIGN KEY (citing_doc_id) REFERENCES guidelines(doc_id),
                FOREIGN KEY (cited_doc_id)  REFERENCES guidelines(doc_id)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_gcit_cited ON guideline_citations(cited_doc_id)",
            """
            CREATE TABLE IF NOT EXISTS guideline_factsheet_refs (
                guideline_doc_id TEXT NOT NULL,
                factsheet_doc_id TEXT NOT NULL,
                PRIMARY KEY (guideline_doc_id, factsheet_doc_id),
                FOREIGN KEY (guideline_doc_id) REFERENCES guidelines(doc_id),
                FOREIGN KEY (factsheet_doc_id) REFERENCES factsheets(doc_id)
            )
            """,
            "CREATE INDEX IF NOT EXISTS idx_gfs_factsheet ON guideline_factsheet_refs(factsheet_doc_id)",
        ]
        with self._engine.begin() as conn:
            for stmt in ddl:
                conn.execute(text(stmt))

    def upsert_guideline(self, rec: GuidelineRecord) -> None:
        sql = text(
            """
            INSERT INTO guidelines
                (doc_id, title, citation, agency, year,
                 jurisdiction, topic, audience, qdrant_id, file_name)
            VALUES
                (:doc_id, :title, :citation, :agency, :year,
                 :jurisdiction, :topic, :audience, :qdrant_id, :file_name)
            ON CONFLICT (doc_id) DO UPDATE SET
                title = EXCLUDED.title,
                citation = EXCLUDED.citation,
                agency = EXCLUDED.agency,
                year = EXCLUDED.year,
                jurisdiction = EXCLUDED.jurisdiction,
                topic = EXCLUDED.topic,
                audience = EXCLUDED.audience,
                qdrant_id = EXCLUDED.qdrant_id,
                file_name = EXCLUDED.file_name
            """
        )
        with self._engine.begin() as conn:
            conn.execute(
                sql,
                {
                    "doc_id": rec.doc_id,
                    "title": rec.title,
                    "citation": rec.citation,
                    "agency": rec.agency,
                    "year": rec.year,
                    "jurisdiction": rec.jurisdiction,
                    "topic": rec.topic,
                    "audience": rec.audience,
                    "qdrant_id": rec.qdrant_id,
                    "file_name": rec.file_name,
                },
            )

    def upsert_factsheet(self, rec: FactsheetRecord) -> None:
        sql = text(
            """
            INSERT INTO factsheets
                (doc_id, title, document_id, jurisdiction, effective_date,
                 qdrant_id, file_name)
            VALUES
                (:doc_id, :title, :document_id, :jurisdiction, :effective_date,
                 :qdrant_id, :file_name)
            ON CONFLICT (doc_id) DO UPDATE SET
                title = EXCLUDED.title,
                document_id = EXCLUDED.document_id,
                jurisdiction = EXCLUDED.jurisdiction,
                effective_date = EXCLUDED.effective_date,
                qdrant_id = EXCLUDED.qdrant_id,
                file_name = EXCLUDED.file_name
            """
        )
        with self._engine.begin() as conn:
            conn.execute(
                sql,
                {
                    "doc_id": rec.doc_id,
                    "title": rec.title,
                    "document_id": rec.document_id,
                    "jurisdiction": rec.jurisdiction,
                    "effective_date": rec.effective_date,
                    "qdrant_id": rec.qdrant_id,
                    "file_name": rec.file_name,
                },
            )

    def add_citation(self, citing_id: str, cited_id: str) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO guideline_citations (citing_doc_id, cited_doc_id) "
                    "VALUES (:a,:b) ON CONFLICT DO NOTHING"
                ),
                {"a": citing_id, "b": cited_id},
            )

    def add_leg_ref(self, guideline_id: str, factsheet_id: str) -> None:
        with self._engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO guideline_factsheet_refs "
                    "(guideline_doc_id, factsheet_doc_id) VALUES (:a,:b) "
                    "ON CONFLICT DO NOTHING"
                ),
                {"a": guideline_id, "b": factsheet_id},
            )

    def find_guidelines(
        self,
        jurisdiction: str,
        *,
        agency: Optional[str] = None,
        year: Optional[int] = None,
        year_from: Optional[int] = None,
        year_to: Optional[int] = None,
        audience: Optional[str] = None,
        topic: Optional[str] = None,
        citation_contains: Optional[str] = None,
        limit: int = 50,
    ) -> list[GuidelineRecord]:
        clauses = ["jurisdiction = :jurisdiction"]
        params: dict[str, Any] = {"jurisdiction": jurisdiction, "limit": limit}

        if agency:
            clauses.append("agency ILIKE :agency")
            params["agency"] = f"%{agency}%"
        if year:
            clauses.append("year = :year")
            params["year"] = year
        if year_from:
            clauses.append("year >= :year_from")
            params["year_from"] = year_from
        if year_to:
            clauses.append("year <= :year_to")
            params["year_to"] = year_to
        if audience:
            clauses.append("audience ILIKE :audience")
            params["audience"] = f"%{audience}%"
        if topic:
            clauses.append("topic ILIKE :topic")
            params["topic"] = f"%{topic}%"
        if citation_contains:
            clauses.append("citation ILIKE :citation_contains")
            params["citation_contains"] = f"%{citation_contains}%"

        sql = text(
            f"SELECT * FROM guidelines WHERE {' AND '.join(clauses)} "
            "ORDER BY year DESC NULLS LAST LIMIT :limit"
        )
        with self._engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().all()
        return [self._row_to_guideline(r) for r in rows]

    def find_guidelines_citing_factsheet(
        self, factsheet_doc_id: str, jurisdiction: str, limit: int = 50
    ) -> list[GuidelineRecord]:
        sql = text(
            """
            SELECT g.* FROM guidelines g
            JOIN guideline_factsheet_refs r ON r.guideline_doc_id = g.doc_id
            WHERE r.factsheet_doc_id = :factsheet_doc_id
              AND g.jurisdiction = :jurisdiction
            ORDER BY g.year DESC NULLS LAST LIMIT :limit
            """
        )
        with self._engine.connect() as conn:
            rows = conn.execute(
                sql,
                {
                    "factsheet_doc_id": factsheet_doc_id,
                    "jurisdiction": jurisdiction,
                    "limit": limit,
                },
            ).mappings().all()
        return [self._row_to_guideline(r) for r in rows]

    def find_guidelines_citing_guideline(
        self, cited_doc_id: str, jurisdiction: str, limit: int = 50
    ) -> list[GuidelineRecord]:
        sql = text(
            """
            SELECT g.* FROM guidelines g
            JOIN guideline_citations c ON c.citing_doc_id = g.doc_id
            WHERE c.cited_doc_id = :cited_doc_id AND g.jurisdiction = :jurisdiction
            ORDER BY g.year DESC NULLS LAST LIMIT :limit
            """
        )
        with self._engine.connect() as conn:
            rows = conn.execute(
                sql,
                {
                    "cited_doc_id": cited_doc_id,
                    "jurisdiction": jurisdiction,
                    "limit": limit,
                },
            ).mappings().all()
        return [self._row_to_guideline(r) for r in rows]

    def get_citation_graph(self, doc_id: str, depth: int = 2) -> dict[str, list[str]]:
        graph: dict[str, list[str]] = {}
        frontier = {doc_id}
        with self._engine.connect() as conn:
            for _ in range(depth):
                if not frontier:
                    break
                rows = conn.execute(
                    text(
                        """
                        SELECT citing_doc_id, cited_doc_id
                        FROM guideline_citations
                        WHERE citing_doc_id = ANY(:frontier)
                        """
                    ),
                    {"frontier": list(frontier)},
                ).mappings().all()
                next_frontier: set[str] = set()
                for r in rows:
                    citing = str(r["citing_doc_id"])
                    cited = str(r["cited_doc_id"])
                    graph.setdefault(citing, []).append(cited)
                    next_frontier.add(cited)
                frontier = next_frontier - set(graph.keys())
        return graph

    def find_factsheets(
        self,
        jurisdiction: str,
        *,
        document_id: Optional[str] = None,
        title_contains: Optional[str] = None,
        effective_after: Optional[date] = None,
        effective_before: Optional[date] = None,
        limit: int = 50,
    ) -> list[FactsheetRecord]:
        clauses = ["jurisdiction = :jurisdiction"]
        params: dict[str, Any] = {"jurisdiction": jurisdiction, "limit": limit}

        if document_id:
            clauses.append("document_id ILIKE :document_id")
            params["document_id"] = f"%{document_id}%"
        if title_contains:
            clauses.append("title ILIKE :title_contains")
            params["title_contains"] = f"%{title_contains}%"
        if effective_after:
            clauses.append("effective_date >= :effective_after")
            params["effective_after"] = effective_after
        if effective_before:
            clauses.append("effective_date <= :effective_before")
            params["effective_before"] = effective_before

        sql = text(
            f"SELECT * FROM factsheets WHERE {' AND '.join(clauses)} "
            "ORDER BY effective_date DESC NULLS LAST LIMIT :limit"
        )
        with self._engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().all()
        return [self._row_to_factsheet(r) for r in rows]

    def get_factsheet_by_document_id(
        self, document_id: str, jurisdiction: str
    ) -> Optional[FactsheetRecord]:
        with self._engine.connect() as conn:
            row = conn.execute(
                text(
                    """
                    SELECT * FROM factsheets
                    WHERE document_id = :document_id AND jurisdiction = :jurisdiction
                    LIMIT 1
                    """
                ),
                {"document_id": document_id, "jurisdiction": jurisdiction},
            ).mappings().first()
        return self._row_to_factsheet(row) if row else None

    @classmethod
    def is_structured_query(cls, query: str) -> bool:
        return any(p.search(query or "") for p in cls._STRUCTURED_PATTERNS)

    def structured_query(
        self, query: str, jurisdiction: str, limit: int = 20
    ) -> dict[str, Any]:
        q = query.lower()
        result_type = "unknown"
        results: list[Any] = []

        years = [int(m.group(0)) for m in re.finditer(r"\b(?:19|20)\d{2}\b", query)]
        year_from = min(years) if len(years) >= 2 else None
        year_to = max(years) if len(years) >= 2 else None
        single_year = years[0] if len(years) == 1 else None

        audience_match = re.search(
            r"\b(?:for|audience)\s+(clinicians?|nurses?|public|programme managers?)\b",
            query,
            re.I,
        )
        audience = audience_match.group(1).strip() if audience_match else None

        agency_match = re.search(
            r"(ministry of (?:national )?health[^,]*)|"
            r"(public health agency of canada|phac|health canada|naci|"
            r"world health organization|who|nih|epi pakistan)",
            query,
            re.I,
        )
        agency = agency_match.group(0) if agency_match else None

        if "citing" in q:
            cit_match = re.search(r"citing\s+([A-Z0-9\s\.\-/]+)", query, re.I)
            if cit_match:
                citation_fragment = cit_match.group(1).strip()
                results = self.find_guidelines(
                    jurisdiction,
                    citation_contains=citation_fragment,
                    limit=limit,
                )
                result_type = "guideline_citations"
        elif any(k in q for k in ("factsheet", "fact sheet", "advisory", "schedule")):
            eff_after = date(year_from, 1, 1) if year_from else None
            eff_before = date(year_to, 12, 31) if year_to else None
            results = self.find_factsheets(
                jurisdiction,
                effective_after=eff_after,
                effective_before=eff_before,
                limit=limit,
            )
            result_type = "factsheets"
        else:
            results = self.find_guidelines(
                jurisdiction,
                agency=agency,
                year=single_year,
                year_from=year_from,
                year_to=year_to,
                audience=audience,
                limit=limit,
            )
            result_type = "guidelines"

        answered = len(results) > 0
        return {
            "results": results,
            "answered": answered,
            "result_type": result_type,
            "count": len(results),
        }

    @staticmethod
    def _row_to_guideline(row: Any) -> GuidelineRecord:
        return GuidelineRecord(
            doc_id=row["doc_id"],
            title=row["title"],
            citation=row.get("citation") or "",
            agency=row.get("agency") or "",
            year=row.get("year") or 0,
            jurisdiction=row["jurisdiction"],
            topic=row.get("topic") or "",
            audience=row.get("audience") or "",
            qdrant_id=row.get("qdrant_id"),
            file_name=row.get("file_name"),
        )

    @staticmethod
    @staticmethod
    def _row_to_factsheet(row: Any) -> FactsheetRecord:
        eff: Optional[date] = row.get("effective_date")
        if isinstance(eff, str):
            try:
                eff = date.fromisoformat(eff)
            except ValueError:
                eff = None
        return FactsheetRecord(
            doc_id=row["doc_id"],
            title=row["title"],
            document_id=row.get("document_id") or "",
            jurisdiction=row["jurisdiction"],
            effective_date=eff,
            qdrant_id=row.get("qdrant_id"),
            file_name=row.get("file_name"),
        )

    @staticmethod
    def close(self) -> None:
        self._engine.dispose()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
