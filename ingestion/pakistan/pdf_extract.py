"""
Pakistan PDF extraction helpers.

Default extractor is LiteParse (fast, no Java). Coordinates are converted to the
same OpenDataLoader-compatible highlight shape used by Canada/HK pipelines:

    bbox = [left, bottom, right, top]   # PDF points, origin bottom-left, Y up

Set PDF_EXTRACTOR=opendataloader to keep the previous path.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from config import Config

log = logging.getLogger(__name__)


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

try:
    from liteparse import LiteParse
except ImportError:  # pragma: no cover
    LiteParse = None  # type: ignore[misc, assignment]

try:
    import opendataloader_pdf
except ImportError:  # pragma: no cover
    opendataloader_pdf = None


TEXT_ELEMENT_TYPES = {
    "text",
    "paragraph",
    "heading",
    "title",
    "list",
    "list_item",
    "caption",
    "footnote",
    "header",
    "footer",
    "code",
    "quote",
    "table",
    "table_cell",
    "cell",
    "figure",
    "grid_fallback",
    "rule",
}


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


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------
def _extract_pdf_text_pypdf(file_path: str) -> str:
    reader = PdfReader(file_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def pypdf_fallback_document(pdf_path: str) -> ExtractedDocument:
    return ExtractedDocument(
        file_path=pdf_path,
        file_name=os.path.basename(pdf_path),
        text=_extract_pdf_text_pypdf(pdf_path),
        elements=[],
        source_type="pdf_fallback",
    )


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


def xywh_to_opendataloader_bbox(
    x: float,
    y: float,
    width: float,
    height: float,
    page_height: float,
) -> list[float]:
    """
    Convert LiteParse top-left (x, y, width, height) into OpenDataLoader-style
    [left, bottom, right, top] with PDF bottom-left origin.
    """
    left = float(x)
    right = float(x) + float(width)
    top = float(page_height) - float(y)
    bottom = float(page_height) - (float(y) + float(height))
    return [left, bottom, right, top]


# ---------------------------------------------------------------------------
# LiteParse adapter
# ---------------------------------------------------------------------------
_liteparse_parser: Any = None


def _get_liteparse_parser():
    global _liteparse_parser
    if LiteParse is None:
        return None
    if _liteparse_parser is None:
        kwargs: dict[str, Any] = {
            "ocr_enabled": Config.LITEPARSE_OCR_ENABLED,
            "ocr_language": Config.LITEPARSE_OCR_LANGUAGE,
            "output_format": "json",
            "extract_blocks": Config.LITEPARSE_EXTRACT_BLOCKS,
            "quiet": True,
            "num_workers": max(1, Config.LITEPARSE_WORKERS),
        }
        _liteparse_parser = LiteParse(**kwargs)
        log.info(
            "Initialized LiteParse (ocr=%s, extract_blocks=%s, workers=%s)",
            Config.LITEPARSE_OCR_ENABLED,
            Config.LITEPARSE_EXTRACT_BLOCKS,
            Config.LITEPARSE_WORKERS,
        )
    return _liteparse_parser


def _layout_block_text(block: Any) -> str:
    text = getattr(block, "text", None)
    if text and str(text).strip():
        return str(text).strip()

    lines = getattr(block, "lines", None)
    if lines:
        return "\n".join(str(line) for line in lines if str(line).strip()).strip()

    kind = str(getattr(block, "kind", "") or "").lower()
    if kind == "table":
        rows: list[str] = []
        header = getattr(block, "header", None) or []
        if header:
            rows.append(" | ".join(str(getattr(cell, "text", "") or "") for cell in header))
        for row in getattr(block, "rows", None) or []:
            rows.append(" | ".join(str(getattr(cell, "text", "") or "") for cell in row))
        return "\n".join(r for r in rows if r.strip()).strip()

    return ""


def elements_from_liteparse_result(result: Any) -> list[PdfElement]:
    """Map a LiteParse ParseResult into PdfElement list with ODL-compatible bboxes."""
    elements: list[PdfElement] = []
    next_id = 1

    for page in getattr(result, "pages", None) or []:
        page_num = int(getattr(page, "page_num", 0) or 0)
        page_height = float(getattr(page, "height", 0.0) or 0.0)
        if page_num <= 0 or page_height <= 0:
            continue

        blocks = getattr(page, "blocks", None)
        if blocks:
            for block in blocks:
                content = _layout_block_text(block)
                bbox_obj = getattr(block, "bbox", None)
                if not content or bbox_obj is None:
                    continue
                bbox = xywh_to_opendataloader_bbox(
                    getattr(bbox_obj, "x", 0.0),
                    getattr(bbox_obj, "y", 0.0),
                    getattr(bbox_obj, "width", 0.0),
                    getattr(bbox_obj, "height", 0.0),
                    page_height,
                )
                elements.append(
                    PdfElement(
                        element_id=next_id,
                        element_type=str(getattr(block, "kind", "") or "paragraph").lower(),
                        page=page_num,
                        bbox=bbox,
                        content=content,
                    )
                )
                next_id += 1
            continue

        for item in getattr(page, "text_items", None) or []:
            content = str(getattr(item, "text", "") or "").strip()
            if not content:
                continue
            bbox = xywh_to_opendataloader_bbox(
                getattr(item, "x", 0.0),
                getattr(item, "y", 0.0),
                getattr(item, "width", 0.0),
                getattr(item, "height", 0.0),
                page_height,
            )
            elements.append(
                PdfElement(
                    element_id=next_id,
                    element_type="paragraph",
                    page=page_num,
                    bbox=bbox,
                    content=content,
                )
            )
            next_id += 1

    return elements


def _document_text_from_liteparse(result: Any, elements: list[PdfElement]) -> str:
    text = str(getattr(result, "text", "") or "").strip()
    if text:
        return text
    if elements:
        return "\n\n".join(el.content for el in elements if el.content)
    return ""


def extract_pdf_with_liteparse(pdf_path: str) -> ExtractedDocument:
    parser = _get_liteparse_parser()
    if parser is None:
        log.warning("liteparse not installed; falling back to pypdf for %s", pdf_path)
        return pypdf_fallback_document(pdf_path)

    try:
        result = parser.parse(pdf_path)
        elements = elements_from_liteparse_result(result)
        text = _document_text_from_liteparse(result, elements)
        if not elements:
            log.warning(
                "LiteParse returned no coordinate-bearing elements for %s; "
                "highlights will be unavailable.",
                os.path.basename(pdf_path),
            )
            return ExtractedDocument(
                file_path=pdf_path,
                file_name=os.path.basename(pdf_path),
                text=text or _extract_pdf_text_pypdf(pdf_path),
                elements=[],
                source_type="pdf_fallback",
            )
        return ExtractedDocument(
            file_path=pdf_path,
            file_name=os.path.basename(pdf_path),
            text=text,
            elements=elements,
            source_type="pdf",
        )
    except Exception as exc:
        log.warning(
            "LiteParse failed for %s (%s); falling back to pypdf",
            os.path.basename(pdf_path),
            exc,
        )
        return pypdf_fallback_document(pdf_path)


def batch_extract_pdfs_liteparse(pdf_paths: list[str]) -> dict[str, ExtractedDocument]:
    if not pdf_paths:
        return {}

    documents: dict[str, ExtractedDocument] = {}
    workers = max(1, Config.LITEPARSE_WORKERS)
    total = len(pdf_paths)
    log.info(
        "Extracting %d PDF(s) via LiteParse with %d worker(s)",
        total,
        workers,
    )

    if workers == 1 or total == 1:
        for path in pdf_paths:
            documents[path] = extract_pdf_with_liteparse(path)
        return documents

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(extract_pdf_with_liteparse, path): path for path in pdf_paths
        }
        done = 0
        for future in as_completed(futures):
            path = futures[future]
            try:
                documents[path] = future.result()
            except Exception as exc:
                log.warning(
                    "LiteParse worker failed for %s (%s); using pypdf fallback",
                    os.path.basename(path),
                    exc,
                )
                documents[path] = pypdf_fallback_document(path)
            done += 1
            if done % 50 == 0 or done == total:
                log.info("LiteParse progress: %d/%d", done, total)

    return documents


# ---------------------------------------------------------------------------
# OpenDataLoader path (optional fallback)
# ---------------------------------------------------------------------------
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


def _append_element(
    node: dict[str, Any],
    page_fallback: int | None,
    elements: list[PdfElement],
) -> None:
    page = _normalize_page(node.get("page number", node.get("page_number")), page_fallback)
    bbox = _normalize_bbox(node.get("bounding box", node.get("bounding_box")))
    element_type = str(node.get("type") or "unknown").lower()
    content = _content_to_string(node.get("content"))

    if not content or bbox is None or page is None:
        return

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

    for key in ("children", "pages", "elements", "kids", "list items"):
        value = node.get(key)
        if isinstance(value, list):
            for child in value:
                _walk_node(child, page, elements)


def parse_opendataloader_json(json_path: str) -> list[PdfElement]:
    with open(json_path, encoding="utf-8") as handle:
        data = json.load(handle)
    elements: list[PdfElement] = []
    _walk_node(data, None, elements)
    return elements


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
    log.warning(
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


def batch_extract_pdfs_opendataloader(
    pdf_paths: list[str],
    output_dir: str | None = None,
) -> dict[str, ExtractedDocument]:
    if not pdf_paths:
        return {}

    if output_dir is None:
        output_dir = Config.PDF_EXTRACT_CACHE_DIR or os.path.join(
            tempfile.gettempdir(), "pk_pdf_extract"
        )
    os.makedirs(output_dir, exist_ok=True)

    if opendataloader_pdf is None:
        log.warning("OpenDataLoader not installed; extracting all PDFs with pypdf.")
        return {path: pypdf_fallback_document(path) for path in pdf_paths}

    _ensure_java_on_path()

    batch_size = max(1, Config.PDF_EXTRACT_BATCH_SIZE)
    total = len(pdf_paths)
    documents: dict[str, ExtractedDocument] = {}
    log.info(
        "Extracting %d PDF(s) via OpenDataLoader in batches of %d",
        total,
        batch_size,
    )

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = pdf_paths[start:end]
        try:
            opendataloader_pdf.convert(
                input_path=batch,
                output_dir=output_dir,
                format=Config.PDF_EXTRACT_FORMAT,
                image_output="off",
                quiet=True,
            )
            for pdf_path in batch:
                markdown = _read_markdown_for_pdf(pdf_path, output_dir)
                json_data = _read_json_for_pdf(pdf_path, output_dir)
                if markdown is None and json_data is None:
                    documents[pdf_path] = pypdf_fallback_document(pdf_path)
                else:
                    documents[pdf_path] = _build_extracted_pdf_document(
                        pdf_path,
                        output_dir,
                        markdown=markdown,
                        json_data=json_data,
                    )
        except Exception as exc:
            log.warning(
                "OpenDataLoader batch %d-%d failed (%s); falling back to pypdf",
                start + 1,
                end,
                exc,
            )
            for pdf_path in batch:
                documents[pdf_path] = pypdf_fallback_document(pdf_path)

    return documents


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------
def batch_extract_pdfs(
    pdf_paths: list[str],
    output_dir: str | None = None,
) -> dict[str, ExtractedDocument]:
    """
    Extract text + highlight coordinates for PDFs.

    Uses LiteParse by default (Config.PDF_EXTRACTOR=liteparse). Set
    PDF_EXTRACTOR=opendataloader to use the Java OpenDataLoader path.
    """
    extractor = (Config.PDF_EXTRACTOR or "liteparse").strip().lower()
    if extractor in {"opendataloader", "odl", "open_data_loader"}:
        return batch_extract_pdfs_opendataloader(pdf_paths, output_dir=output_dir)
    if extractor not in {"liteparse", "lite_parse", "lp"}:
        log.warning(
            "Unknown PDF_EXTRACTOR=%r; defaulting to liteparse",
            Config.PDF_EXTRACTOR,
        )
    return batch_extract_pdfs_liteparse(pdf_paths)
