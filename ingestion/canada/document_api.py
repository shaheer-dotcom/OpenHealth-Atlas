"""
Canada document download API — presigned S3 URLs for cases and legislation.

Run:
    uvicorn document_api:app --reload --port 8080

Examples:
    GET /api/canada/cases/download?file_name=2026ONCA1.pdf
    GET /api/canada/cases/1/download
    GET /api/canada/cases/1/file          (302 redirect to presigned URL)
"""

from __future__ import annotations

import os
import site
import sys
from typing import Any
from urllib.parse import unquote, urlparse

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_user_site = site.getusersitepackages()
if _user_site:
    sys.path[:] = [path for path in sys.path if path != _user_site]


def _patch_ssl_for_windows_cert_store() -> None:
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

import logging

import boto3
from botocore.exceptions import ClientError
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import RedirectResponse
from sqlalchemy import create_engine, text
from sqlmodel import Session

from config import Config

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
log = logging.getLogger(__name__)

engine = create_engine(Config.DATABASE_URL, echo=False)
_s3_client = None

DEFAULT_EXPIRES = int(os.getenv("S3_PRESIGN_EXPIRES_SECONDS", "3600"))
LEGIS_TABLE = "ca_legis_metadata"

app = FastAPI(
    title="Canada Document Download API",
    description="Generate presigned S3 download links for Canada case and legislation PDFs.",
)


def _get_s3_client():
    global _s3_client
    if _s3_client is not None:
        return _s3_client
    if not Config.AWS_ACCESS_KEY_ID or not Config.AWS_SECRET_ACCESS_KEY or not Config.S3_BUCKET:
        return None
    _s3_client = boto3.client(
        "s3",
        aws_access_key_id=Config.AWS_ACCESS_KEY_ID,
        aws_secret_access_key=Config.AWS_SECRET_ACCESS_KEY,
        region_name=Config.AWS_REGION,
    )
    return _s3_client


def object_key_from_file_url(file_url: str) -> str:
    """Extract S3 object key from https://bucket.s3.region.amazonaws.com/key/path.pdf"""
    if file_url.startswith("s3://"):
        without_scheme = file_url[5:]
        bucket, _, key = without_scheme.partition("/")
        if bucket != Config.S3_BUCKET:
            log.warning("s3:// URL bucket %s does not match Config.S3_BUCKET %s", bucket, Config.S3_BUCKET)
        return unquote(key)

    path = unquote(urlparse(file_url).path).lstrip("/")
    if not path:
        raise ValueError(f"Could not parse S3 key from URL: {file_url}")
    return path


def presigned_download_url(object_key: str, expires_in: int = DEFAULT_EXPIRES) -> str:
    client = _get_s3_client()
    if client is None:
        raise RuntimeError("S3 is not configured (AWS credentials or S3_BUCKET missing)")
    return client.generate_presigned_url(
        ClientMethod="get_object",
        Params={"Bucket": Config.S3_BUCKET, "Key": object_key},
        ExpiresIn=expires_in,
    )


def _download_payload(
    *,
    object_key: str,
    stored_file_url: str | None,
    expires_in: int,
    extra: dict[str, Any],
) -> dict[str, Any]:
    try:
        download_url = presigned_download_url(object_key, expires_in)
    except (RuntimeError, ClientError) as exc:
        raise HTTPException(status_code=500, detail=f"Failed to generate download URL: {exc}") from exc

    return {
        **extra,
        "bucket": Config.S3_BUCKET,
        "stored_file_url": stored_file_url,
        "object_key": object_key,
        "download_url": download_url,
        "expires_in_seconds": expires_in,
    }


def _resolve_object_key(stored_file_url: str | None, fallback_key: str) -> str:
    if stored_file_url:
        try:
            return object_key_from_file_url(stored_file_url)
        except ValueError:
            log.warning("Invalid stored file_url %r; using fallback key %s", stored_file_url, fallback_key)
    return fallback_key


def _get_case_row_by_id(case_id: int) -> dict[str, Any]:
    with Session(engine) as session:
        row = session.execute(
            text(
                "SELECT id, file_name, file_url FROM ca_case_metadata WHERE id = :case_id"
            ),
            {"case_id": case_id},
        ).mappings().first()
    if not row:
        raise HTTPException(status_code=404, detail=f"Case not found: id={case_id}")
    return dict(row)


def _get_case_row_by_filename(file_name: str) -> dict[str, Any]:
    with Session(engine) as session:
        row = session.execute(
            text(
                "SELECT id, file_name, file_url FROM ca_case_metadata "
                "WHERE file_name = :file_name ORDER BY id DESC LIMIT 1"
            ),
            {"file_name": file_name},
        ).mappings().first()
    if not row:
        raise HTTPException(status_code=404, detail=f"Case not found: file_name={file_name}")
    return dict(row)


def _get_legislation_row_by_id(legislation_id: int) -> dict[str, Any]:
    with Session(engine) as session:
        row = session.execute(
            text(
                f"SELECT id, file_name, file_url "
                f"FROM {LEGIS_TABLE} WHERE id = :legislation_id"
            ),
            {"legislation_id": legislation_id},
        ).mappings().first()
    if not row:
        raise HTTPException(status_code=404, detail=f"Legislation not found: id={legislation_id}")
    return dict(row)


def _get_legislation_row_by_filename(file_name: str) -> dict[str, Any]:
    with Session(engine) as session:
        row = session.execute(
            text(
                f"SELECT id, file_name, file_url "
                f"FROM {LEGIS_TABLE} "
                f"WHERE file_name = :file_name "
                f"ORDER BY id DESC LIMIT 1"
            ),
            {"file_name": file_name},
        ).mappings().first()
    if not row:
        raise HTTPException(status_code=404, detail=f"Legislation not found: file_name={file_name}")
    return dict(row)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/canada/cases/{case_id}/download")
def download_case_by_id(
    case_id: int,
    expires_in: int = Query(DEFAULT_EXPIRES, ge=60, le=86400),
) -> dict[str, Any]:
    row = _get_case_row_by_id(case_id)
    file_name = row["file_name"]
    fallback_key = f"{Config.S3_FOLDER_PATH.rstrip('/')}/{os.path.basename(file_name)}"
    object_key = _resolve_object_key(row.get("file_url"), fallback_key)
    return _download_payload(
        object_key=object_key,
        stored_file_url=row.get("file_url"),
        expires_in=expires_in,
        extra={"case_id": case_id, "file_name": file_name},
    )


@app.get("/api/canada/cases/{case_id}/file")
def redirect_case_by_id(
    case_id: int,
    expires_in: int = Query(DEFAULT_EXPIRES, ge=60, le=86400),
) -> RedirectResponse:
    payload = download_case_by_id(case_id=case_id, expires_in=expires_in)
    return RedirectResponse(url=payload["download_url"], status_code=302)


@app.get("/api/canada/cases/download")
def download_case_by_filename(
    file_name: str = Query(..., description="Original PDF file name, e.g. 2026ONCA1.pdf"),
    expires_in: int = Query(DEFAULT_EXPIRES, ge=60, le=86400),
) -> dict[str, Any]:
    row = _get_case_row_by_filename(file_name)
    fallback_key = f"{Config.S3_FOLDER_PATH.rstrip('/')}/{os.path.basename(file_name)}"
    object_key = _resolve_object_key(row.get("file_url"), fallback_key)
    return _download_payload(
        object_key=object_key,
        stored_file_url=row.get("file_url"),
        expires_in=expires_in,
        extra={"case_id": row["id"], "file_name": file_name},
    )


@app.get("/api/canada/cases/file")
def redirect_case_by_filename(
    file_name: str = Query(..., description="Original PDF file name, e.g. 2026ONCA1.pdf"),
    expires_in: int = Query(DEFAULT_EXPIRES, ge=60, le=86400),
) -> RedirectResponse:
    payload = download_case_by_filename(file_name=file_name, expires_in=expires_in)
    return RedirectResponse(url=payload["download_url"], status_code=302)


@app.get("/api/canada/legislation/{legislation_id}/download")
def download_legislation_by_id(
    legislation_id: int,
    expires_in: int = Query(DEFAULT_EXPIRES, ge=60, le=86400),
) -> dict[str, Any]:
    row = _get_legislation_row_by_id(legislation_id)
    file_name = row["file_name"] or ""
    fallback_key = f"{Config.CA_LEGIS_S3_FOLDER_PATH.rstrip('/')}/{os.path.basename(file_name)}"
    object_key = _resolve_object_key(row.get("file_url"), fallback_key)
    return _download_payload(
        object_key=object_key,
        stored_file_url=row.get("file_url"),
        expires_in=expires_in,
        extra={"legislation_id": legislation_id, "file_name": file_name},
    )


@app.get("/api/canada/legislation/{legislation_id}/file")
def redirect_legislation_by_id(
    legislation_id: int,
    expires_in: int = Query(DEFAULT_EXPIRES, ge=60, le=86400),
) -> RedirectResponse:
    payload = download_legislation_by_id(legislation_id=legislation_id, expires_in=expires_in)
    return RedirectResponse(url=payload["download_url"], status_code=302)


@app.get("/api/canada/legislation/download")
def download_legislation_by_filename(
    file_name: str = Query(..., description="Original legislation PDF file name"),
    expires_in: int = Query(DEFAULT_EXPIRES, ge=60, le=86400),
) -> dict[str, Any]:
    row = _get_legislation_row_by_filename(file_name)
    fallback_key = f"{Config.CA_LEGIS_S3_FOLDER_PATH.rstrip('/')}/{os.path.basename(file_name)}"
    object_key = _resolve_object_key(row.get("file_url"), fallback_key)
    return _download_payload(
        object_key=object_key,
        stored_file_url=row.get("file_url"),
        expires_in=expires_in,
        extra={"legislation_id": row["id"], "file_name": file_name},
    )


@app.get("/api/canada/legislation/file")
def redirect_legislation_by_filename(
    file_name: str = Query(..., description="Original legislation PDF file name"),
    expires_in: int = Query(DEFAULT_EXPIRES, ge=60, le=86400),
) -> RedirectResponse:
    payload = download_legislation_by_filename(file_name=file_name, expires_in=expires_in)
    return RedirectResponse(url=payload["download_url"], status_code=302)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("DOCUMENT_API_PORT", "8080"))
    uvicorn.run("document_api:app", host="0.0.0.0", port=port, reload=True)
