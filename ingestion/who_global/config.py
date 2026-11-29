import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

_REPO_ROOT = Path(__file__).resolve().parents[1]
_WHO_DIR = Path(__file__).resolve().parent


class Config:
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
    QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

    DATABASE_URL = os.getenv(
        "DATABASE_URL", "postgresql://postgres:admin@localhost:5432/legal_db"
    )
    QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
    QDRANT_WHO_GLOBAL_COLLECTION = os.getenv(
        "QDRANT_WHO_GLOBAL_COLLECTION", "who_global"
    )
    # Alias used by adapted scripts that still reference the Pakistan-style name
    QDRANT_PAKISTAN_COLLECTION = QDRANT_WHO_GLOBAL_COLLECTION
    QDRANT_TIMEOUT = int(os.getenv("QDRANT_TIMEOUT", "300"))
    QDRANT_UPSERT_BATCH_SIZE = int(os.getenv("QDRANT_UPSERT_BATCH_SIZE", "16"))

    INGEST_CPU_THREADS = int(
        os.getenv("INGEST_CPU_THREADS") or str(os.cpu_count() or 8)
    )
    INGEST_WORKERS = int(os.getenv("INGEST_WORKERS", "3"))
    USE_SEMANTIC_CHUNKING = os.getenv("USE_SEMANTIC_CHUNKING", "true").lower() in (
        "1",
        "true",
        "yes",
    )
    INGEST_STAGE_TIMING = os.getenv("INGEST_STAGE_TIMING", "false").lower() in (
        "1",
        "true",
        "yes",
    )

    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
    EMBEDDING_BATCH_SIZE = int(os.getenv("EMBEDDING_BATCH_SIZE", "8"))
    BGE_M3_USE_FP16 = os.getenv("BGE_M3_USE_FP16", "false").lower() in ("1", "true", "yes")
    BGE_M3_MAX_LENGTH = int(os.getenv("BGE_M3_MAX_LENGTH", "8192"))
    DENSE_VECTOR_NAME = os.getenv("DENSE_VECTOR_NAME", "text-dense")
    SPARSE_VECTOR_NAME = os.getenv("SPARSE_VECTOR_NAME", "text-sparse")

    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    GEMINI_REQUEST_TIMEOUT = int(os.getenv("GEMINI_REQUEST_TIMEOUT", "120"))
    GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
    GEMINI_MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "65536"))
    INGEST_PROMPT_CHARS = int(os.getenv("INGEST_PROMPT_CHARS", "8000"))

    WHO_JURISDICTION = "WHO Global"
    WHO_JURISDICTION_KEY = "who_global"
    # Compatibility aliases for adapted pipeline code
    PK_JURISDICTION = WHO_JURISDICTION
    PK_JURISDICTION_KEY = WHO_JURISDICTION_KEY

    WHO_INPUT_FOLDER = os.getenv(
        "WHO_INPUT_FOLDER", str(_WHO_DIR / "who_guidelines")
    )
    PK_INPUT_FOLDER = WHO_INPUT_FOLDER
    WHO_FACTSHEET_INPUT_FOLDER = os.getenv(
        "WHO_FACTSHEET_INPUT_FOLDER", str(_WHO_DIR / "who_factsheets")
    )
    PK_LEGISLATION_INPUT_FOLDER = WHO_FACTSHEET_INPUT_FOLDER

    PDF_EXTRACT_CACHE_SUBDIR = os.getenv("PDF_EXTRACT_CACHE_SUBDIR", ".pdf_extract_cache")
    PDF_EXTRACT_CACHE_DIR = os.getenv("PDF_EXTRACT_CACHE_DIR", "")
    PDF_EXTRACT_FORMAT = os.getenv("PDF_EXTRACT_FORMAT", "json,markdown")
    PDF_EXTRACT_BATCH_SIZE = int(os.getenv("PDF_EXTRACT_BATCH_SIZE", "250"))
    PDF_EXTRACTOR = os.getenv("PDF_EXTRACTOR", "liteparse").strip().lower()
    LITEPARSE_OCR_ENABLED = os.getenv("LITEPARSE_OCR_ENABLED", "false").lower() in (
        "1",
        "true",
        "yes",
    )
    LITEPARSE_OCR_LANGUAGE = os.getenv("LITEPARSE_OCR_LANGUAGE", "eng")
    LITEPARSE_EXTRACT_BLOCKS = os.getenv("LITEPARSE_EXTRACT_BLOCKS", "true").lower() in (
        "1",
        "true",
        "yes",
    )
    LITEPARSE_WORKERS = int(os.getenv("LITEPARSE_WORKERS", "4"))
    CHUNK_MAX_CHARS_CASES = int(os.getenv("CHUNK_MAX_CHARS_GUIDELINES", "1500"))
    CHUNK_MAX_CHARS_LEGIS = int(os.getenv("CHUNK_MAX_CHARS_FACTSHEETS", "800"))
    CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
    CASES_SEMANTIC_GUARD_CHARS = int(os.getenv("GUIDELINES_SEMANTIC_GUARD_CHARS", "2000"))

    AWS_ACCESS_KEY_ID = os.getenv("AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY = os.getenv("AWS_SECRET_ACCESS_KEY")
    AWS_REGION = os.getenv("AWS_REGION", "eu-west-1")
    S3_BUCKET = os.getenv("S3_BUCKET")
    S3_FOLDER_PATH = os.getenv("S3_FOLDER_PATH", "public/who_global/guidelines")
    WHO_FACTSHEET_S3_FOLDER_PATH = os.getenv(
        "WHO_FACTSHEET_S3_FOLDER_PATH", "public/who_global/factsheets"
    )
    PK_LEGIS_S3_FOLDER_PATH = WHO_FACTSHEET_S3_FOLDER_PATH

    WHO_GUIDELINES_CHECKPOINT_FILE = os.getenv(
        "WHO_GUIDELINES_CHECKPOINT_FILE", "./checkpoints/guidelines_ingest.json"
    )
    WHO_FACTSHEETS_CHECKPOINT_FILE = os.getenv(
        "WHO_FACTSHEETS_CHECKPOINT_FILE", "./checkpoints/factsheets_ingest.json"
    )
    PK_CASES_CHECKPOINT_FILE = WHO_GUIDELINES_CHECKPOINT_FILE
    PK_LEGIS_CHECKPOINT_FILE = WHO_FACTSHEETS_CHECKPOINT_FILE

    PDF_STORAGE_DIR = os.getenv(
        "PDF_STORAGE_DIR", str(_REPO_ROOT / "storage" / "pdfs")
    )
