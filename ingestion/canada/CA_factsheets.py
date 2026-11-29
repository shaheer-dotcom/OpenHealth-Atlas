"""
Canada factsheet ingestion - single-file pipeline.

Everything except configuration (config.py) and secrets (.env) lives here:
environment bootstrap, BGE-M3 embeddings (dense + learned sparse), Postgres models,
PDF extraction, legislation chunking with highlight mapping, Qdrant helpers,
S3 upload, and the Gemini-driven ingestion flow.

All chunks are written to one Qdrant collection (Config.QDRANT_CANADA_COLLECTION)
and differentiated by the "doc_type" payload field ("Factsheet").
"""

from __future__ import annotations

# =============================================================================
# ENV BOOTSTRAP  — must run before any third-party imports
# =============================================================================
import os
import shutil
import site
import sys
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

_user_site = site.getusersitepackages()
if _user_site:
    sys.path[:] = [path for path in sys.path if path != _user_site]


def _ensure_java_on_path() -> None:
    """OpenDataLoader needs java on PATH; winget installs may not be visible."""
    if shutil.which("java"):
        return

    candidates: list[Path] = []
    for env_key in ("JAVA_HOME",):
        raw = os.environ.get(env_key)
        if raw:
            candidates.append(Path(raw))

    for root in (
        Path(r"C:\Program Files\Eclipse Adoptium"),
        Path(r"C:\Program Files\Java"),
        Path(r"C:\Program Files\Microsoft"),
    ):
        if root.is_dir():
            candidates.extend(sorted(root.glob("jdk*"), reverse=True))

    for jdk_home in candidates:
        java_bin = jdk_home / "bin"
        java_exe = java_bin / "java.exe"
        if java_exe.is_file():
            os.environ["JAVA_HOME"] = str(jdk_home)
            os.environ["PATH"] = str(java_bin) + os.pathsep + os.environ.get("PATH", "")
            return


_ensure_java_on_path()


def _patch_ssl_for_windows_cert_store() -> None:
    """Avoid aiohttp/google-genai import failures from corrupt Windows CA store entries."""
    if os.name != "nt":
        return
    try:
        import ssl

        import certifi
    except ImportError:
        return

    ca_bundle = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", ca_bundle)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", ca_bundle)

    def _create_default_context(
        purpose=ssl.Purpose.SERVER_AUTH,
        *,
        cafile=None,
        capath=None,
        cadata=None,
    ):
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        context.verify_mode = ssl.CERT_REQUIRED
        context.check_hostname = True
        context.load_verify_locations(
            cafile=cafile or ca_bundle,
            capath=capath,
            cadata=cadata,
        )
        return context

    ssl.create_default_context = _create_default_context  # type: ignore[method-assign]


_patch_ssl_for_windows_cert_store()

# =============================================================================
# IMPORTS
# =============================================================================
import hashlib
import json
import logging
import re
import tempfile
import threading
import time
import uuid
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Literal

from google import genai
from qdrant_client import QdrantClient, models as qmodels
from sqlalchemy import BigInteger, Column, Text, create_engine as sa_create_engine, text
from sqlalchemy.engine.url import make_url
from sqlmodel import Field, Session, SQLModel, create_engine, select
from langchain_text_splitters import RecursiveCharacterTextSplitter

from bge_m3_embeddings import dense_dimension, embed_chunks

try:
    import opendataloader_pdf
except ImportError:  # pragma: no cover - optional at install time
    opendataloader_pdf = None

from pypdf import PdfReader

try:
    import boto3
except ImportError:  # pragma: no cover - optional at install time
    boto3 = None

from config import Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)


# =============================================================================
# POSTGRES MODEL  (Canada: ca_legis_metadata)
# Table name and columns match retrieval/models.py.
# =============================================================================
_db_pool_size = max(5, Config.INGEST_WORKERS)
engine = create_engine(
    Config.DATABASE_URL,
    echo=False,
    pool_size=_db_pool_size,
    max_overflow=_db_pool_size,
    pool_pre_ping=True,
)


class BaseLegisMetadata(SQLModel, table=False):
    """Shared schema for every jurisdiction's legislation table."""

    id: int | None = Field(
        default=None,
        sa_column=Column(BigInteger, primary_key=True, autoincrement=True),
    )
    file_name: str = Field(default="", index=True)
    file_hash: str = Field(default="", index=True)

    legislation_name: str = Field(default="")
    jurisdiction: str = Field(default="", index=True)
    jurisdiction_key: str = Field(default="", index=True)

    act_number: str = Field(default="", index=True)
    act_label: str = Field(default="")
    legislation_number: str = Field(default="")
    full_legislation_number: str = Field(default="")
    legislation_version: str = Field(default="")
    legislation_effective_date: str = Field(default="", index=True)

    legislation_type: str = Field(default="")
    legislation_summary: str = Field(default="", sa_type=Text)
    legislation_country: str = Field(default="")
    legislation_legal_references: str = Field(default="", sa_type=Text)
    legislation_key_sections: str = Field(default="", sa_type=Text)
    legislation_key_points: str = Field(default="", sa_type=Text)
    legislation_keywords: str = Field(default="", sa_type=Text)
    legislation_key_phrases: str = Field(default="", sa_type=Text)

    file_url: str | None = Field(default=None)
    ingest_status: str = Field(default="success")
    ingest_error: str | None = Field(default=None)


class CALegisMetadata(BaseLegisMetadata, table=True):
    __tablename__ = "ca_legis_metadata"

    rsc_reference: str = Field(default="")
    jurisdiction_level: str = Field(default="")
    province: str = Field(default="")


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
    """Create Postgres database (if needed) and the legislation table."""
    ensure_database_exists()
    SQLModel.metadata.create_all(engine)


# =============================================================================
# PDF EXTRACTION  (OpenDataLoader batch -> elements w/ coordinates; pypdf fallback)
# =============================================================================
TEXT_ELEMENT_TYPES = frozenset(
    {
        "paragraph",
        "heading",
        "list",
        "caption",
        "title",
        "subtitle",
        "header",
        "footer",
        "list_item",
        "text",
    }
)


@dataclass
class PdfElement:
    element_id: int | None
    element_type: str
    page: int
    bbox: list[float]
    content: str


@dataclass
class ExtractedDocument:
    file_path: str
    file_name: str
    text: str
    elements: list[PdfElement] = field(default_factory=list)
    source_type: str = "pdf_fallback"


def _extract_docx_text(file_path: str) -> str:
    from docx import Document

    doc = Document(file_path)
    return "\n".join(p.text for p in doc.paragraphs)


def _extract_pdf_text_pypdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _output_path(pdf_path: str, output_dir: str, extension: str) -> str:
    stem = os.path.splitext(os.path.basename(pdf_path))[0]
    return os.path.join(output_dir, f"{stem}.{extension}")


def _read_markdown_for_pdf(pdf_path: str, output_dir: str) -> str | None:
    md_path = _output_path(pdf_path, output_dir, "md")
    if not os.path.isfile(md_path):
        return None
    with open(md_path, encoding="utf-8") as handle:
        return handle.read()


def _read_json_for_pdf(pdf_path: str, output_dir: str) -> dict[str, Any] | None:
    json_path = _output_path(pdf_path, output_dir, "json")
    if not os.path.isfile(json_path):
        return None
    with open(json_path, encoding="utf-8") as handle:
        return json.load(handle)


def _content_to_string(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            part = _content_to_string(item)
            if part:
                parts.append(part)
        return "\n".join(parts).strip()
    if isinstance(content, dict):
        return _content_to_string(content.get("content"))
    return str(content).strip()


def _normalize_bbox(raw_bbox: Any) -> list[float] | None:
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        return [float(v) for v in raw_bbox]
    except (TypeError, ValueError):
        return None


def _normalize_page(raw_page: Any, fallback: int | None) -> int | None:
    if isinstance(raw_page, int) and raw_page > 0:
        return raw_page
    if isinstance(raw_page, str) and raw_page.isdigit():
        page = int(raw_page)
        return page if page > 0 else None
    return fallback


def _append_element(node: dict[str, Any], page_fallback: int | None, elements: list[PdfElement]) -> None:
    page = _normalize_page(node.get("page number", node.get("page_number")), page_fallback)
    bbox = _normalize_bbox(node.get("bounding box", node.get("bounding_box")))
    element_type = str(node.get("type") or "unknown").lower()
    content = _content_to_string(node.get("content"))

    if not content or bbox is None or page is None:
        return

    # Include known text types; also accept any node with string content and bbox.
    if element_type not in TEXT_ELEMENT_TYPES and element_type not in {
        "table",
        "table_cell",
        "cell",
    }:
        if not isinstance(node.get("content"), str):
            return

    element_id = node.get("id")
    if element_id is not None and not isinstance(element_id, int):
        try:
            element_id = int(element_id)
        except (TypeError, ValueError):
            element_id = None

    elements.append(
        PdfElement(
            element_id=element_id,
            element_type=element_type,
            page=page,
            bbox=bbox,
            content=content,
        )
    )


def _walk_node(node: Any, page_fallback: int | None, elements: list[PdfElement]) -> None:
    if isinstance(node, list):
        for item in node:
            _walk_node(item, page_fallback, elements)
        return

    if not isinstance(node, dict):
        return

    page = _normalize_page(node.get("page number", node.get("page_number")), page_fallback)
    node_type = str(node.get("type") or "").lower()

    if node_type == "page":
        page = page or page_fallback

    if node_type in TEXT_ELEMENT_TYPES or (
        node.get("content") is not None and node.get("bounding box") is not None
    ) or (
        node.get("content") is not None and node.get("bounding_box") is not None
    ):
        _append_element(node, page, elements)

    child_container_keys = ("children", "pages", "elements", "kids", "list items")
    for key in child_container_keys:
        value = node.get(key)
        if isinstance(value, list):
            for child in value:
                _walk_node(child, page, elements)


def parse_opendataloader_json(json_path: str) -> list[PdfElement]:
    """Parse OpenDataLoader JSON into a flat list of text elements with coordinates."""
    with open(json_path, encoding="utf-8") as handle:
        data = json.load(handle)

    elements: list[PdfElement] = []
    _walk_node(data, None, elements)
    return elements


def list_ingest_files(folder: str) -> tuple[list[str], list[str]]:
    """Return (pdf_paths, docx_paths) sorted by file name."""
    pdf_paths: list[str] = []
    docx_paths: list[str] = []
    for file_name in sorted(os.listdir(folder)):
        file_path = os.path.join(folder, file_name)
        if not os.path.isfile(file_path):
            continue
        lower = file_name.lower()
        if lower.endswith(".pdf"):
            pdf_paths.append(file_path)
        elif lower.endswith(".docx"):
            docx_paths.append(file_path)
    return pdf_paths, docx_paths


def _build_extracted_pdf_document(
    pdf_path: str,
    output_dir: str,
    *,
    markdown: str | None,
    json_data: dict[str, Any] | None,
) -> ExtractedDocument:
    file_name = os.path.basename(pdf_path)
    elements: list[PdfElement] = []

    if json_data is not None:
        json_path = _output_path(pdf_path, output_dir, "json")
        if os.path.isfile(json_path):
            elements = parse_opendataloader_json(json_path)
        else:
            elements_buffer: list[PdfElement] = []
            _walk_node(json_data, None, elements_buffer)
            elements = elements_buffer

    if elements:
        text_content = markdown if markdown else "\n\n".join(el.content for el in elements)
        return ExtractedDocument(
            file_path=pdf_path,
            file_name=file_name,
            text=text_content,
            elements=elements,
            source_type="pdf",
        )

    fallback_text = markdown if markdown else _extract_pdf_text_pypdf(pdf_path)
    logging.warning(
        "No coordinate-bearing elements for %s; highlights will be unavailable.",
        file_name,
    )
    return ExtractedDocument(
        file_path=pdf_path,
        file_name=file_name,
        text=fallback_text,
        elements=[],
        source_type="pdf_fallback",
    )


def batch_extract_pdfs(
    pdf_paths: list[str],
    output_dir: str | None = None,
) -> dict[str, ExtractedDocument]:
    """
    Extract text and coordinates from PDFs using one OpenDataLoader convert() call.
    Falls back to pypdf per file when OpenDataLoader is unavailable or fails.
    """
    if not pdf_paths:
        return {}

    if output_dir is None:
        output_dir = Config.PDF_EXTRACT_CACHE_DIR or os.path.join(
            tempfile.gettempdir(), "hkingest_pdf_extract"
        )
    os.makedirs(output_dir, exist_ok=True)

    documents: dict[str, ExtractedDocument] = {}

    if opendataloader_pdf is not None:
        try:
            logging.info(
                "Batch extracting %d PDF(s) via OpenDataLoader (single JVM)",
                len(pdf_paths),
            )
            opendataloader_pdf.convert(
                input_path=pdf_paths,
                output_dir=output_dir,
                format=Config.PDF_EXTRACT_FORMAT,
                image_output="off",
                quiet=True,
            )
            for pdf_path in pdf_paths:
                markdown = _read_markdown_for_pdf(pdf_path, output_dir)
                json_data = _read_json_for_pdf(pdf_path, output_dir)
                if markdown is None and json_data is None:
                    logging.warning(
                        "OpenDataLoader outputs missing for %s; falling back to pypdf",
                        os.path.basename(pdf_path),
                    )
                    documents[pdf_path] = ExtractedDocument(
                        file_path=pdf_path,
                        file_name=os.path.basename(pdf_path),
                        text=_extract_pdf_text_pypdf(pdf_path),
                        elements=[],
                        source_type="pdf_fallback",
                    )
                else:
                    documents[pdf_path] = _build_extracted_pdf_document(
                        pdf_path,
                        output_dir,
                        markdown=markdown,
                        json_data=json_data,
                    )
            return documents
        except Exception as exc:
            logging.warning(
                "OpenDataLoader batch extract failed (%s); falling back to pypdf",
                exc,
            )

    for pdf_path in pdf_paths:
        documents[pdf_path] = ExtractedDocument(
            file_path=pdf_path,
            file_name=os.path.basename(pdf_path),
            text=_extract_pdf_text_pypdf(pdf_path),
            elements=[],
            source_type="pdf_fallback",
        )
    return documents


def extract_documents_from_folder(
    folder: str,
    *,
    pdf_paths: Iterable[str] | None = None,
    docx_paths: Iterable[str] | None = None,
    cache_dir: str | None = None,
) -> list[ExtractedDocument]:
    """
    Extract text for ingest files in folder.
    PDFs are converted in one batch JVM call; DOCX files are read directly.
    """
    if pdf_paths is None or docx_paths is None:
        discovered_pdf, discovered_docx = list_ingest_files(folder)
        pdf_paths = discovered_pdf if pdf_paths is None else list(pdf_paths)
        docx_paths = discovered_docx if docx_paths is None else list(docx_paths)
    else:
        pdf_paths = list(pdf_paths)
        docx_paths = list(docx_paths)

    if not cache_dir:
        cache_dir = (
            Config.PDF_EXTRACT_CACHE_DIR
            or os.path.join(folder, Config.PDF_EXTRACT_CACHE_SUBDIR)
        )

    results: list[ExtractedDocument] = []
    pdf_documents = batch_extract_pdfs(pdf_paths, output_dir=cache_dir)

    for pdf_path in pdf_paths:
        results.append(pdf_documents.get(
            pdf_path,
            ExtractedDocument(
                file_path=pdf_path,
                file_name=os.path.basename(pdf_path),
                text="",
                elements=[],
                source_type="pdf_fallback",
            ),
        ))

    for docx_path in docx_paths:
        results.append(
            ExtractedDocument(
                file_path=docx_path,
                file_name=os.path.basename(docx_path),
                text=_extract_docx_text(docx_path),
                elements=[],
                source_type="docx",
            )
        )

    return results


# =============================================================================
# CHUNKING  (legislation recursive splitter, with PDF highlight mapping)
# =============================================================================
@dataclass
class ElementSpan:
    char_start: int
    char_end: int
    element: PdfElement


@dataclass
class ElementChunk:
    text: str
    highlights: list[dict]
    element_ids: list[int | None]


def element_to_highlight(element: PdfElement) -> dict:
    return {
        "page": element.page,
        "bbox": element.bbox,
        "element_id": element.element_id,
        "element_type": element.element_type,
    }


def build_canonical_text_and_spans(elements: list[PdfElement]) -> tuple[str, list[ElementSpan]]:
    """Join element text in reading order and record char offsets for each element."""
    if not elements:
        return "", []

    parts: list[str] = []
    spans: list[ElementSpan] = []
    offset = 0

    for index, element in enumerate(elements):
        if index > 0:
            parts.append("\n\n")
            offset += 2
        char_start = offset
        parts.append(element.content)
        offset += len(element.content)
        spans.append(ElementSpan(char_start=char_start, char_end=offset, element=element))

    return "".join(parts), spans


def highlights_for_char_range(
    char_start: int,
    char_end: int,
    element_spans: list[ElementSpan],
) -> list[dict]:
    """Return highlight dicts for PDF elements overlapping a chunk's char range."""
    highlights: list[dict] = []
    seen: set[tuple] = set()

    for span in element_spans:
        if span.char_end <= char_start or span.char_start >= char_end:
            continue
        key = (
            span.element.element_id,
            span.element.page,
            tuple(span.element.bbox),
        )
        if key in seen:
            continue
        seen.add(key)
        highlights.append(element_to_highlight(span.element))

    return highlights


def _locate_chunk_spans(
    canonical: str,
    chunk_texts: list[str],
    *,
    search_overlap: int,
) -> list[tuple[int, int]]:
    """Map each chunk string back to char offsets in the canonical document text."""
    ranges: list[tuple[int, int]] = []
    cursor = 0

    for chunk in chunk_texts:
        if not chunk:
            ranges.append((cursor, cursor))
            continue

        pos = canonical.find(chunk, cursor)
        if pos < 0:
            pos = canonical.find(chunk)
        if pos < 0:
            pos = cursor

        end = pos + len(chunk)
        ranges.append((pos, end))
        cursor = max(0, end - search_overlap)

    return ranges


def _chunks_with_highlights(
    canonical: str,
    element_spans: list[ElementSpan],
    chunk_texts: list[str],
    *,
    search_overlap: int,
) -> list[ElementChunk]:
    located = _locate_chunk_spans(
        canonical,
        chunk_texts,
        search_overlap=search_overlap,
    )
    chunks: list[ElementChunk] = []

    for chunk_text, (char_start, char_end) in zip(chunk_texts, located):
        highlights = highlights_for_char_range(char_start, char_end, element_spans)
        chunks.append(
            ElementChunk(
                text=chunk_text,
                highlights=highlights,
                element_ids=[highlight["element_id"] for highlight in highlights],
            )
        )

    return chunks


def _split_legislation_recursive(canonical: str) -> list[str]:
    """Legislation strategy: recursive structure splitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=Config.CHUNK_MAX_CHARS_LEGIS,
        chunk_overlap=Config.CHUNK_OVERLAP,
        separators=["\nSection ", "\nArticle ", "\n\n", ". "],
    )
    return splitter.split_text(canonical)


def build_plain_text_chunks(
    text_content: str,
    *,
    max_chars: int,
    chunk_overlap: int | None = None,
) -> list[ElementChunk]:
    """Fallback chunking for DOCX / pypdf sources without coordinates."""
    if not text_content.strip():
        return []

    overlap = chunk_overlap if chunk_overlap is not None else Config.CHUNK_OVERLAP
    overlap = min(overlap, max(0, max_chars - 1))
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max_chars,
        chunk_overlap=overlap,
        separators=["\nSection ", "\nArticle ", "\n\n", ". "],
    )
    return [
        ElementChunk(text=chunk, highlights=[], element_ids=[])
        for chunk in splitter.split_text(text_content)
    ]


def build_legislation_chunks(document: ExtractedDocument) -> list[ElementChunk]:
    """Legislation ingest: recursive splitter on coordinate-aligned text, with highlight mapping."""
    if not document.elements:
        return build_plain_text_chunks(document.text, max_chars=Config.CHUNK_MAX_CHARS_LEGIS)

    canonical, element_spans = build_canonical_text_and_spans(document.elements)
    if not canonical.strip():
        return []

    chunk_texts = _split_legislation_recursive(canonical)
    return _chunks_with_highlights(
        canonical,
        element_spans,
        chunk_texts,
        search_overlap=Config.CHUNK_OVERLAP,
    )


# =============================================================================
# QDRANT HELPERS
# =============================================================================
def make_qdrant_client() -> QdrantClient:
    return QdrantClient(
        url=Config.QDRANT_URL,
        api_key=Config.QDRANT_API_KEY,
        timeout=Config.QDRANT_TIMEOUT,
        # Avoid zstd decompression failures from the remote Qdrant server.
        metadata={"Accept-Encoding": "identity"},
    )


def upsert_points_batched(
    client: QdrantClient,
    collection_name: str,
    points: list[qmodels.PointStruct],
) -> None:
    batch_size = max(1, Config.QDRANT_UPSERT_BATCH_SIZE)
    total = len(points)
    if total == 0:
        return

    logging.info(
        "Upserting %s point(s) to Qdrant collection %s in batches of %s...",
        total,
        collection_name,
        batch_size,
    )
    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = points[start:end]
        logging.info("Upserting points %s-%s of %s", start + 1, end, total)
        client.upsert(collection_name=collection_name, points=batch)


# =============================================================================
# S3 STORAGE
# =============================================================================
_s3_client = None


def _get_s3_client():
    """Lazily build a boto3 S3 client from env credentials (or None if unset)."""
    global _s3_client
    if _s3_client is not None:
        return _s3_client
    if boto3 is None:
        log.warning("boto3 not installed; S3 upload disabled.")
        return None
    if not (Config.AWS_ACCESS_KEY_ID and Config.AWS_SECRET_ACCESS_KEY and Config.S3_BUCKET):
        log.warning("AWS credentials or S3 bucket not configured; S3 upload disabled.")
        return None
    _s3_client = boto3.client(
        "s3",
        aws_access_key_id=Config.AWS_ACCESS_KEY_ID,
        aws_secret_access_key=Config.AWS_SECRET_ACCESS_KEY,
        region_name=Config.AWS_REGION,
    )
    return _s3_client


def store_pdf(source_path: str, file_name: str) -> str | None:
    """
    Upload a PDF to s3://{S3_BUCKET}/{CA_LEGIS_S3_FOLDER_PATH}/{file_name}.
    Returns an https URL for the object, or None if upload is disabled/fails.
    """
    if not source_path or not os.path.isfile(source_path):
        return None
    if not source_path.lower().endswith(".pdf"):
        return None

    client = _get_s3_client()
    if client is None:
        return None

    s3_file_name = os.path.basename(file_name)
    object_key = f"{Config.CA_LEGIS_S3_FOLDER_PATH.rstrip('/')}/{s3_file_name}"
    try:
        client.upload_file(source_path, Config.S3_BUCKET, object_key)
    except Exception as exc:
        log.error("S3 upload failed for %s: %s", source_path, exc)
        return None

    log.info("Stored PDF %s at s3://%s/%s", s3_file_name, Config.S3_BUCKET, object_key)
    return f"https://{Config.S3_BUCKET}.s3.{Config.AWS_REGION}.amazonaws.com/{object_key}"


# =============================================================================
# CHECKPOINT + INGEST OUTCOMES
# =============================================================================
def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class IngestOutcome:
    status: Literal["ingested", "skipped"]
    file_name: str
    reason: str = ""
    doc_id: str | None = None
    detail: str | None = None


class CheckpointStore:
    """Cumulative JSON checkpoint for ingested and skipped files."""

    def __init__(self, path: str) -> None:
        self.path = path
        self.data: dict[str, Any] = {"updated_at": "", "ingested": [], "skipped": []}
        self._ingested_names: set[str] = set()

    def load(self) -> None:
        if os.path.isfile(self.path):
            with open(self.path, encoding="utf-8") as handle:
                self.data = json.load(handle)
        self._ingested_names = {
            entry["file_name"]
            for entry in self.data.get("ingested", [])
            if isinstance(entry, dict) and entry.get("file_name")
        }

    def is_ingested(self, file_name: str) -> bool:
        return file_name in self._ingested_names

    def mark_ingested(self, file_name: str, doc_id: str) -> None:
        self.data.setdefault("ingested", []).append(
            {"file_name": file_name, "doc_id": doc_id, "recorded_at": _utc_now_iso()}
        )
        self._ingested_names.add(file_name)
        self._save()

    def mark_skipped(self, file_name: str, reason: str, detail: str | None = None) -> None:
        entry: dict[str, Any] = {
            "file_name": file_name,
            "reason": reason,
            "recorded_at": _utc_now_iso(),
        }
        if detail:
            entry["detail"] = detail
        self.data.setdefault("skipped", []).append(entry)
        self._save()

    def _save(self) -> None:
        self.data["updated_at"] = _utc_now_iso()
        directory = os.path.dirname(self.path) or "."
        os.makedirs(directory, exist_ok=True)
        tmp_path = f"{self.path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(self.data, handle, indent=2)
        os.replace(tmp_path, self.path)


def _log_skip(file_name: str, reason: str, detail: str | None = None) -> None:
    if detail:
        logging.warning("SKIPPED: %s — %s (%s)", file_name, reason, detail)
    else:
        logging.warning("SKIPPED: %s — %s", file_name, reason)


def _print_ingest_summary(title: str, stats: dict[str, int], checkpoint_path: str) -> None:
    ingested = stats.get("ingested", 0)
    skipped = sum(v for k, v in stats.items() if k != "ingested")
    logging.info("=== %s ===", title)
    logging.info("Ingested: %s", ingested)
    logging.info("Skipped:  %s", skipped)
    for reason, count in sorted(stats.items()):
        if reason == "ingested" or count == 0:
            continue
        logging.info("  %s: %s", reason, count)
    logging.info("Checkpoint: %s", checkpoint_path)


def _is_pdf_document(document: ExtractedDocument) -> bool:
    return document.file_path.lower().endswith(".pdf")


def _record_skip(
    checkpoint: CheckpointStore,
    stats: Counter,
    file_name: str,
    reason: str,
    detail: str | None = None,
) -> IngestOutcome:
    _log_skip(file_name, reason, detail)
    checkpoint.mark_skipped(file_name, reason, detail)
    stats[reason] += 1
    return IngestOutcome(status="skipped", file_name=file_name, reason=reason, detail=detail)


# =============================================================================
# INGESTION
# =============================================================================
PROMPT_TEMPLATE = """
You are a public-health document analyzer for Canada PHAC / Health Canada factsheets and advisories.
Extract structured information in valid JSON only.
Return valid JSON only, with no markdown and no extra text.

Rules:
- Always return valid JSON only.
- Use "" for missing strings and [] for missing lists.
- Never invent statistics, schedules, or agency names not in the text.

JSON Output Structure:
{
  "legislation_name": "",
  "legislation_number": "",
  "full_legislation_number": "",
  "act_number": "",
  "act_label": "",
  "legislation_version": "",
  "legislation_effective_date": "",
  "legislation_type": "",
  "legislation_summary": "",
  "legislation_country": "",
  "legislation_legal_references": "",
  "legislation_key_sections": "",
  "legislation_key_points": "",
  "legislation_keywords": "",
  "legislation_key_phrases": ""
}

Field Guidance (map health fields into this schema):
- legislation_name: Official factsheet / advisory title.
- legislation_number: Document ID / circular number if present.
- full_legislation_number: Expanded ID string if present.
- act_number: Short ID code for filtering.
- act_label: Short label (e.g. "Dengue advisory 2024").
- legislation_version: Version / revision if printed.
- legislation_effective_date: Publication date YYYY-MM-DD when available.
- legislation_type: "factsheet" | "advisory" | "schedule" | "public notice".
- legislation_summary: Neutral 2-4 sentence summary.
- legislation_country: Always "Canada".
- legislation_legal_references: Related documents cited.
- legislation_key_sections: Key headings / sections.
- legislation_key_points: Main public actions / precautions.
- legislation_keywords: Comma-separated keywords.
- legislation_key_phrases: Short phrase hooks.

Document:
\"\"\"{document_text}\"\"\"
"""

gemini_client = genai.Client(api_key=Config.GEMINI_API_KEY)
q_client = make_qdrant_client()

# Serialize the CPU-heavy embedding step while network and database I/O overlap
# across workers.
_embed_lock = threading.Lock()


def _compute_file_hash(file_path: str) -> str:
    with open(file_path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _build_prompt(text_content: str) -> str:
    return PROMPT_TEMPLATE.replace("{document_text}", (text_content or "")[:Config.INGEST_PROMPT_CHARS])


def _parse_json_response(raw_text: str) -> dict[str, Any]:
    if not raw_text:
        raise ValueError("Empty Gemini response")
    clean = re.sub(r"```json|```", "", raw_text).strip()
    match = re.search(r"\{.*\}", clean, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found")
    meta = json.loads(match.group(0))
    if not isinstance(meta, dict):
        raise ValueError("JSON is not an object")
    return meta


def _to_csv(value: Any) -> str:
    if isinstance(value, list):
        return ", ".join(str(v).strip() for v in value if str(v).strip())
    if isinstance(value, str):
        return value.strip()
    return ""


def _already_ingested(file_hash: str) -> bool:
    if not file_hash:
        return False
    with Session(engine) as session:
        row = session.exec(
            select(CALegisMetadata).where(CALegisMetadata.file_hash == file_hash)
        ).first()
        return row is not None


def _ensure_qdrant_collection() -> None:
    """Create the single Canada collection if missing, using current vector size."""
    collection_name = Config.QDRANT_CANADA_COLLECTION

    if q_client.collection_exists(collection_name):
        info = q_client.get_collection(collection_name)
        vectors = info.config.params.vectors
        existing_size = None
        if isinstance(vectors, dict):
            dense_cfg = vectors.get(Config.DENSE_VECTOR_NAME)
            if dense_cfg is not None:
                existing_size = dense_cfg.size
        expected_size = dense_dimension()
        if existing_size is not None and existing_size != expected_size:
            logging.error(
                "Qdrant collection %s has dense size %s but %s expects %s. "
                "Delete the collection and re-ingest.",
                collection_name,
                existing_size,
                Config.EMBEDDING_MODEL,
                expected_size,
            )
        logging.info(f"Qdrant collection exists: {collection_name}")
        return

    vector_size = dense_dimension()
    q_client.create_collection(
        collection_name=collection_name,
        vectors_config={
            Config.DENSE_VECTOR_NAME: qmodels.VectorParams(
                size=vector_size,
                distance=qmodels.Distance.COSINE,
            ),
        },
        sparse_vectors_config={
            Config.SPARSE_VECTOR_NAME: qmodels.SparseVectorParams(),
        },
    )
    logging.info(
        f"Created Qdrant collection: {collection_name} "
        f"(dense={Config.DENSE_VECTOR_NAME} size={vector_size}, "
        f"sparse={Config.SPARSE_VECTOR_NAME})"
    )


def _save_legislation_metadata(
    *,
    file_hash: str,
    file_name: str,
    file_url: str | None,
    meta: dict[str, Any],
) -> int:
    legislation_number = _to_csv(meta.get("legislation_number"))
    full_legislation_number = _to_csv(meta.get("full_legislation_number"))
    jurisdiction = _to_csv(meta.get("legislation_jurisdiction")) or Config.CA_JURISDICTION
    normalized_jurisdiction = jurisdiction.casefold()
    is_federal = normalized_jurisdiction in {"canada", "federal", "federal canada"}

    row = CALegisMetadata(
        file_name=file_name,
        file_hash=file_hash,
        legislation_name=_to_csv(meta.get("legislation_name")),
        jurisdiction=jurisdiction,
        jurisdiction_key=Config.CA_JURISDICTION_KEY,
        act_number=legislation_number,
        act_label=full_legislation_number or legislation_number,
        legislation_number=legislation_number,
        full_legislation_number=full_legislation_number,
        legislation_version=_to_csv(meta.get("legislation_version")),
        legislation_effective_date=_to_csv(meta.get("legislation_effective_date")),
        legislation_type=_to_csv(meta.get("legislation_cap_type")),
        legislation_summary=_to_csv(meta.get("legislation_summary")),
        legislation_country=_to_csv(meta.get("legislation_country")) or "Canada",
        legislation_legal_references=_to_csv(meta.get("legislation_legal_references")),
        legislation_key_sections="",
        legislation_key_points=_to_csv(meta.get("legislation_key_points")),
        legislation_keywords=_to_csv(meta.get("legislation_keywords")),
        legislation_key_phrases=_to_csv(meta.get("legislation_key_phrases")),
        file_url=file_url,
        ingest_status="success",
        rsc_reference=(
            legislation_number
            if re.search(r"\bR\.?S\.?C\.?\b", legislation_number, re.IGNORECASE)
            else ""
        ),
        jurisdiction_level="federal" if is_federal else "provincial",
        province="" if is_federal else jurisdiction,
    )
    with Session(engine) as session:
        session.add(row)
        session.commit()
        session.refresh(row)
        if row.id is None:
            raise RuntimeError(f"Failed to obtain database id for {file_name}")
        logging.info("Successfully committed %s to database with ID %s.", file_name, row.id)
        return row.id


def ingest_factsheet(document: ExtractedDocument, law_name=None) -> IngestOutcome:
    """
    Ingests a Canadian legislation document using recursive chunking with highlight
    metadata. All chunks go to the single Canada collection with doc_type="Factsheet".
    """
    file_name = document.file_name
    text_content = document.text
    file_path = document.file_path

    ingest_start = time.perf_counter()
    file_hash = _compute_file_hash(file_path) if os.path.exists(file_path) else ""

    if not _is_pdf_document(document):
        return IngestOutcome(
            status="skipped",
            file_name=file_name,
            reason="not_pdf",
            detail=f"source_type={document.source_type}",
        )

    if not text_content.strip():
        return IngestOutcome(status="skipped", file_name=file_name, reason="empty_text")

    if document.source_type == "pdf_fallback" or not document.elements:
        detail = f"source_type={document.source_type}, elements={len(document.elements)}"
        return IngestOutcome(
            status="skipped",
            file_name=file_name,
            reason="no_pdf_coordinates",
            detail=detail,
        )

    element_chunks = build_legislation_chunks(document)
    if not element_chunks:
        return IngestOutcome(status="skipped", file_name=file_name, reason="no_chunks")

    if not any(chunk.highlights for chunk in element_chunks):
        return IngestOutcome(
            status="skipped",
            file_name=file_name,
            reason="no_chunk_highlights",
            detail=f"chunks={len(element_chunks)}",
        )

    chunk_texts = [chunk.text for chunk in element_chunks]
    logging.info("Split %s into %s chunk(s).", file_name, len(chunk_texts))

    prompt = _build_prompt(text_content)
    try:
        resp = gemini_client.models.generate_content(
            model=Config.GEMINI_MODEL,
            contents=prompt,
            config={
                "temperature": Config.GEMINI_TEMPERATURE,
                "max_output_tokens": Config.GEMINI_MAX_OUTPUT_TOKENS,
                "response_mime_type": "text/plain",
            },
        )
        meta = _parse_json_response(resp.text or "")
    except Exception as e:
        logging.warning(f"Legislation metadata extraction failed for {file_name}: {e}")
        meta = {"legislation_name": law_name or "Unknown Factsheet"}

    legislation_name = meta.get("legislation_name") or law_name or "Unknown Factsheet"
    legislation_number = meta.get("legislation_number", "")
    full_legislation_number = meta.get("full_legislation_number", "")

    file_url = store_pdf(file_path, file_name)
    if file_url is None:
        return IngestOutcome(
            status="skipped",
            file_name=file_name,
            reason="s3_upload_failed",
            detail="S3 upload returned no URL",
        )

    try:
        with _embed_lock:
            dense_vectors, sparse_vectors = embed_chunks(chunk_texts)
    except Exception as e:
        logging.error(f"Embedding failed: {e}")
        ingest_latency_ms = (time.perf_counter() - ingest_start) * 1000
        logging.info(
            "Ingestion latency (factsheet, failed): file=%s latency_ms=%.2f",
            file_name,
            ingest_latency_ms,
        )
        return IngestOutcome(
            status="skipped",
            file_name=file_name,
            reason="embedding_failed",
            detail=str(e),
        )

    db_id = _save_legislation_metadata(
        file_hash=file_hash,
        file_name=file_name,
        file_url=file_url,
        meta=meta,
    )
    parent_id = str(db_id)

    points = []
    for i, (chunk, dense_vec, sparse_vec) in enumerate(
        zip(element_chunks, dense_vectors, sparse_vectors)
    ):
        points.append(
            qmodels.PointStruct(
                id=str(uuid.uuid4()),
                vector={
                    Config.DENSE_VECTOR_NAME: dense_vec,
                    Config.SPARSE_VECTOR_NAME: sparse_vec,
                },
                payload={
                    "text": chunk.text,
                    "doc_type": "Factsheet",
                    "jurisdiction": Config.CA_JURISDICTION,
                    "jurisdiction_key": Config.CA_JURISDICTION_KEY,
                    "doc_name": legislation_name,
                    "file_name": file_name,
                    "parent_id": parent_id,
                    "chunk_index": i,
                    "legislation_number": legislation_number,
                    "full_legislation_number": full_legislation_number,
                    "legislation_cap_type": meta.get("legislation_cap_type", ""),
                    "file_url": file_url,
                    "source_type": document.source_type,
                    "highlights": chunk.highlights,
                },
            )
        )

    if not points:
        return IngestOutcome(status="skipped", file_name=file_name, reason="no_chunks")

    logging.info(f"Prepared {len(points)} legislation chunks for {file_name}.")
    upsert_points_batched(q_client, Config.QDRANT_CANADA_COLLECTION, points)

    ingest_latency_ms = (time.perf_counter() - ingest_start) * 1000
    logging.info(
        "Successfully ingested legislation: %s with %s chunks.",
        legislation_name,
        len(points),
    )
    logging.info(
        "Ingestion latency (legislation): file=%s latency_ms=%.2f",
        file_name,
        ingest_latency_ms,
    )
    return IngestOutcome(status="ingested", file_name=file_name, doc_id=parent_id)


def main():
    init_db()
    _ensure_qdrant_collection()
    if not os.path.isdir(Config.CA_LEGISLATION_INPUT_FOLDER):
        logging.error(f"Legislation input folder not found: {Config.CA_LEGISLATION_INPUT_FOLDER}")
        return

    checkpoint = CheckpointStore(Config.CA_LEGIS_CHECKPOINT_FILE)
    checkpoint.load()
    stats: Counter = Counter()

    pdf_paths, docx_paths = list_ingest_files(Config.CA_LEGISLATION_INPUT_FOLDER)
    pending_pdf_paths: list[str] = []
    pending_hashes: set[str] = set()

    for file_path in pdf_paths + docx_paths:
        file_name = os.path.basename(file_path)
        if checkpoint.is_ingested(file_name):
            _record_skip(
                checkpoint,
                stats,
                file_name,
                "already_in_checkpoint",
            )
            continue
        file_hash = _compute_file_hash(file_path)
        if file_hash in pending_hashes or _already_ingested(file_hash):
            _record_skip(checkpoint, stats, file_name, "already_ingested")
            continue
        if not file_path.lower().endswith(".pdf"):
            _record_skip(
                checkpoint,
                stats,
                file_name,
                "not_pdf",
                detail=os.path.splitext(file_name)[1].lower() or "unknown",
            )
            continue
        pending_hashes.add(file_hash)
        pending_pdf_paths.append(file_path)

    documents = extract_documents_from_folder(
        Config.CA_LEGISLATION_INPUT_FOLDER,
        pdf_paths=pending_pdf_paths,
        docx_paths=[],
    )

    progress_lock = threading.Lock()

    def _process_document(document: ExtractedDocument) -> None:
        file_name = document.file_name
        try:
            outcome = ingest_factsheet(document)
            with progress_lock:
                if outcome.status == "ingested":
                    checkpoint.mark_ingested(file_name, outcome.doc_id or "")
                    stats["ingested"] += 1
                    logging.info("INGESTED: %s (doc_id=%s)", file_name, outcome.doc_id)
                else:
                    _record_skip(
                        checkpoint,
                        stats,
                        file_name,
                        outcome.reason,
                        outcome.detail,
                    )
        except Exception as e:
            logging.error(f"Unexpected ingestion failure for {file_name}: {e}")
            with progress_lock:
                _record_skip(
                    checkpoint,
                    stats,
                    file_name,
                    "unexpected_error",
                    str(e),
                )

    workers = max(1, Config.INGEST_WORKERS)
    if workers == 1 or len(documents) <= 1:
        for document in documents:
            _process_document(document)
    else:
        logging.info(
            "Ingesting %d document(s) with %d parallel worker(s)...",
            len(documents),
            workers,
        )
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(_process_document, document) for document in documents
            ]
            for future in as_completed(futures):
                future.result()

    _print_ingest_summary(
        "Legislation ingestion summary",
        dict(stats),
        Config.CA_LEGIS_CHECKPOINT_FILE,
    )


if __name__ == "__main__":
    main()
