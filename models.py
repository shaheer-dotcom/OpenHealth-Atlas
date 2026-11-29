"""
models.py — Per-scope Postgres metadata for OpenHealth Atlas
============================================================
One table per (scope × document_type):

  Guidelines:  pk_guideline_metadata | ca_guideline_metadata | who_guideline_metadata
  Factsheets:  pk_factsheet_metadata | ca_factsheet_metadata | who_factsheet_metadata

Qdrant uses one collection per scope (`pakistan`, `canada`, `who_global`).
Guideline and Factsheet chunks share a collection and split on `doc_type`.
"""

from __future__ import annotations

from typing import Any, Optional, Type

from sqlalchemy import BigInteger, Text, create_engine as sa_create_engine, text
from sqlalchemy.engine.url import make_url
from sqlmodel import Field, Session as _Session, SQLModel, create_engine

from config import Config


engine = create_engine(Config.DATABASE_URL, echo=False)


# =============================================================================
# BASE MODELS
# =============================================================================

class BaseGuidelineMetadata(SQLModel, table=False):
    """Shared schema for guideline / protocol metadata tables."""

    id: int | None = Field(default=None, primary_key=True, sa_type=BigInteger)
    file_name: str = Field(default="", index=True)
    file_hash: str = Field(default="", index=True)

    title: str = Field(default="")
    jurisdiction: str = Field(default="", index=True)
    jurisdiction_key: str = Field(default="", index=True)

    document_id: str = Field(default="", index=True)
    citation: str = Field(default="", index=True)
    issuing_agency: str = Field(default="", index=True)
    country: str = Field(default="")
    document_subtype: str = Field(default="")  # clinical guideline / SOP / …
    publication_date: str = Field(default="")
    year: int = Field(default=0, index=True)

    topic: str = Field(default="")
    audience: str = Field(default="")
    secondary_topic: str = Field(default="")

    revision_dates: str = Field(default="", sa_type=Text)
    summary: str = Field(default="", sa_type=Text)
    related_documents: str = Field(default="", sa_type=Text)
    key_issues: str = Field(default="", sa_type=Text)
    key_points: str = Field(default="", sa_type=Text)
    keywords: str = Field(default="", sa_type=Text)
    key_phrases: str = Field(default="", sa_type=Text)
    category: str = Field(default="", index=True)

    file_url: str | None = Field(default=None)
    ingest_status: str = Field(default="success")
    ingest_error: str | None = Field(default=None)


class BaseFactsheetMetadata(SQLModel, table=False):
    """Shared schema for factsheet / advisory metadata tables."""

    id: int | None = Field(default=None, primary_key=True, sa_type=BigInteger)
    file_name: str = Field(default="", index=True)
    file_hash: str = Field(default="", index=True)

    title: str = Field(default="")
    jurisdiction: str = Field(default="", index=True)
    jurisdiction_key: str = Field(default="", index=True)

    document_id: str = Field(default="", index=True)
    document_label: str = Field(default="")
    document_number: str = Field(default="")
    full_document_id: str = Field(default="")
    version: str = Field(default="")
    effective_date: str = Field(default="", index=True)

    document_subtype: str = Field(default="")  # factsheet / advisory / schedule
    summary: str = Field(default="", sa_type=Text)
    country: str = Field(default="")
    related_documents: str = Field(default="", sa_type=Text)
    key_sections: str = Field(default="", sa_type=Text)
    key_points: str = Field(default="", sa_type=Text)
    keywords: str = Field(default="", sa_type=Text)
    key_phrases: str = Field(default="", sa_type=Text)

    file_url: str | None = Field(default=None)
    ingest_status: str = Field(default="success")
    ingest_error: str | None = Field(default=None)


# =============================================================================
# PAKISTAN
# =============================================================================

class PakGuidelineMetadata(BaseGuidelineMetadata, table=True):
    __tablename__ = "pk_guideline_metadata"
    province: str = Field(default="")
    language: str = Field(default="")


class PakFactsheetMetadata(BaseFactsheetMetadata, table=True):
    __tablename__ = "pk_factsheet_metadata"
    jurisdiction_level: str = Field(default="")
    province: str = Field(default="")


# =============================================================================
# CANADA
# =============================================================================

class CAGuidelineMetadata(BaseGuidelineMetadata, table=True):
    __tablename__ = "ca_guideline_metadata"
    province: str = Field(default="", index=True)
    language: str = Field(default="")


class CAFactsheetMetadata(BaseFactsheetMetadata, table=True):
    __tablename__ = "ca_factsheet_metadata"
    jurisdiction_level: str = Field(default="")
    province: str = Field(default="")


# =============================================================================
# WHO GLOBAL
# =============================================================================

class WHOGuidelineMetadata(BaseGuidelineMetadata, table=True):
    __tablename__ = "who_guideline_metadata"
    language: str = Field(default="")


class WHOFactsheetMetadata(BaseFactsheetMetadata, table=True):
    __tablename__ = "who_factsheet_metadata"
    jurisdiction_level: str = Field(default="")


# =============================================================================
# REGISTRIES
# =============================================================================

GUIDELINE_MODEL_REGISTRY: dict[str, Type[BaseGuidelineMetadata]] = {
    "pakistan": PakGuidelineMetadata,
    "canada": CAGuidelineMetadata,
    "who_global": WHOGuidelineMetadata,
}

FACTSHEET_MODEL_REGISTRY: dict[str, Type[BaseFactsheetMetadata]] = {
    "pakistan": PakFactsheetMetadata,
    "canada": CAFactsheetMetadata,
    "who_global": WHOFactsheetMetadata,
}

TABLE_TO_SCOPE: dict[str, str] = {
    model.__tablename__: jkey
    for jkey, model in {**GUIDELINE_MODEL_REGISTRY, **FACTSHEET_MODEL_REGISTRY}.items()
}


def get_guideline_model(jurisdiction_key: str) -> Type[BaseGuidelineMetadata]:
    model = GUIDELINE_MODEL_REGISTRY.get(jurisdiction_key)
    if not model:
        raise ValueError(f"No guideline model for scope='{jurisdiction_key}'")
    return model


def get_factsheet_model(jurisdiction_key: str) -> Type[BaseFactsheetMetadata]:
    model = FACTSHEET_MODEL_REGISTRY.get(jurisdiction_key)
    if not model:
        raise ValueError(f"No factsheet model for scope='{jurisdiction_key}'")
    return model


def ensure_database_exists(database_url: str | None = None) -> None:
    """Create the Postgres database named in DATABASE_URL if missing."""
    url = make_url(database_url or Config.DATABASE_URL)

    if not url.drivername.startswith("postgresql"):
        return

    db_name = url.database
    if not db_name:
        raise ValueError("DATABASE_URL must include a database name")

    admin_url = url.set(database="postgres")
    admin_engine = sa_create_engine(admin_url, isolation_level="AUTOCOMMIT")

    with admin_engine.connect() as conn:
        exists = conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname = :name"),
            {"name": db_name},
        ).scalar()
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{db_name}"'))


def init_db() -> None:
    """Create Postgres database (if needed) and all scope metadata tables."""
    ensure_database_exists()
    SQLModel.metadata.create_all(engine)


def _lookup_keys(doc_id: str) -> list[Any]:
    keys: list[Any] = [doc_id]
    try:
        keys.append(int(doc_id))
    except (TypeError, ValueError):
        pass
    return keys


def _get_row(session: _Session, model: Any, doc_id: str) -> Any | None:
    for key in _lookup_keys(doc_id):
        try:
            row = session.get(model, key)
        except Exception:
            try:
                session.rollback()
            except Exception:
                pass
            continue
        if row is not None:
            return row
    return None


def get_document_metadata(doc_id: str) -> Optional[dict[str, Any]]:
    with _Session(engine) as session:
        for model in GUIDELINE_MODEL_REGISTRY.values():
            row = _get_row(session, model, doc_id)
            if row:
                return {
                    "doc_id": str(getattr(row, "id", doc_id)),
                    "file_name": row.file_name,
                    "doc_name": row.title,
                    "doc_type": "Guideline",
                    "file_url": row.file_url,
                    "jurisdiction": row.jurisdiction,
                }
        for model in FACTSHEET_MODEL_REGISTRY.values():
            row = _get_row(session, model, doc_id)
            if row:
                return {
                    "doc_id": str(getattr(row, "id", doc_id)),
                    "file_name": row.file_name,
                    "doc_name": row.title,
                    "doc_type": "Factsheet",
                    "file_url": row.file_url,
                    "jurisdiction": row.jurisdiction,
                }
    return None
