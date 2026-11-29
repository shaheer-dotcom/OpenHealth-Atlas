"""
Convert nested .docx trees under pakistan_cases / pakistan_legislations to PDF.

Outputs (flat — no subfolders):
  pakistan_pdfcases/   <- all case PDFs in one folder
  pakistan_pdflegis/   <- all legislation PDFs in one folder

Checklist (resumable):
  checkpoints/docx_to_pdf_checklist.json

Backends:
  - Linux/Ubuntu: LibreOffice (soffice --headless)  [default]
  - Windows: Microsoft Word + pywin32, or LibreOffice if installed
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent

SOURCES = {
    "cases": {
        "src": ROOT / "pakistan_cases",
        "dst": ROOT / "pakistan_pdfcases",
        "label": "cases",
    },
    "legis": {
        "src": ROOT / "pakistan_legislations",
        "dst": ROOT / "pakistan_pdflegis",
        "label": "legislation",
    },
}

CHECKLIST_PATH = ROOT / "checkpoints" / "docx_to_pdf_checklist.json"
# Recycle Word / LibreOffice profile periodically on long runs.
ENGINE_RESTART_EVERY = 200
# wdFormatPDF
WD_FORMAT_PDF = 17
# Per-file LibreOffice conversion timeout (seconds).
LIBREOFFICE_TIMEOUT = 300


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def path_for_word(path: Path) -> str:
    """Absolute path string for Word COM (avoid \\\\?\\ — Word rejects it)."""
    return str(path.resolve())


def rel_key(kind: str, rel: Path) -> str:
    return f"{kind}:{rel.as_posix()}"


def load_checklist(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {
            "created_at": utc_now(),
            "updated_at": utc_now(),
            "stats": {"done": 0, "failed": 0, "skipped": 0, "pending": 0},
            "files": {},
        }
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("files", {})
    data.setdefault("stats", {})
    return data


def save_checklist(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = utc_now()
    files = data.get("files", {})
    stats = {"done": 0, "failed": 0, "skipped": 0, "pending": 0}
    for entry in files.values():
        status = entry.get("status", "pending")
        if status in stats:
            stats[status] += 1
        else:
            stats["pending"] += 1
    data["stats"] = stats
    tmp = path.with_suffix(".json.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def discover_docx(src: Path) -> list[Path]:
    if not src.is_dir():
        raise FileNotFoundError(f"Source folder not found: {src}")
    files: list[Path] = []
    for p in src.rglob("*.docx"):
        # Skip Word/LibreOffice lock / temp files (~$foo.docx).
        if p.name.startswith("~$"):
            continue
        files.append(p)
    return sorted(files, key=lambda p: str(p).lower())


def ensure_output_dirs() -> None:
    for cfg in SOURCES.values():
        cfg["dst"].mkdir(parents=True, exist_ok=True)
    CHECKLIST_PATH.parent.mkdir(parents=True, exist_ok=True)


def safe_flat_name(rel: Path, used: set[str]) -> str:
    """
    Place every PDF directly in the output root.
    Prefer the original basename; on collision append a short path hash.
    """
    stem = re.sub(r'[<>:"/\\|?*]', "_", rel.stem).strip(" .")
    if not stem:
        stem = "document"
    candidate = f"{stem}.pdf"
    if candidate not in used:
        used.add(candidate)
        return candidate
    digest = hashlib.md5(rel.as_posix().encode("utf-8")).hexdigest()[:8]
    candidate = f"{stem}__{digest}.pdf"
    # Extremely unlikely double collision; keep extending if needed.
    n = 2
    while candidate in used:
        candidate = f"{stem}__{digest}_{n}.pdf"
        n += 1
    used.add(candidate)
    return candidate


@dataclass
class Job:
    kind: str
    src: Path
    dst: Path
    rel: Path
    key: str


def build_jobs(kinds: list[str]) -> list[Job]:
    jobs: list[Job] = []
    for kind in kinds:
        cfg = SOURCES[kind]
        src_root: Path = cfg["src"]
        dst_root: Path = cfg["dst"]
        used_names: set[str] = set()
        for docx in discover_docx(src_root):
            rel = docx.relative_to(src_root)
            pdf_name = safe_flat_name(rel, used_names)
            jobs.append(
                Job(
                    kind=kind,
                    src=docx,
                    dst=dst_root / pdf_name,
                    rel=rel,
                    key=rel_key(kind, rel),
                )
            )
    return jobs


class Converter(Protocol):
    name: str

    def start(self) -> None: ...
    def close(self) -> None: ...
    def convert(self, src: Path, dst: Path) -> None: ...


class WordConverter:
    """Microsoft Word via pywin32 (Windows)."""

    name = "word"

    def __init__(self) -> None:
        self._word = None
        self._converted_since_restart = 0
        self._Dispatch = None

    def _import_dispatch(self):
        if self._Dispatch is None:
            try:
                import win32com.client  # type: ignore

                self._Dispatch = win32com.client.Dispatch
            except ImportError as exc:
                raise RuntimeError(
                    "pywin32 (win32com) is required for --engine word. "
                    "Install with: pip install pywin32"
                ) from exc
        return self._Dispatch

    def start(self) -> None:
        Dispatch = self._import_dispatch()
        self.close()
        word = Dispatch("Word.Application")
        word.Visible = False
        word.DisplayAlerts = 0
        self._word = word
        self._converted_since_restart = 0

    def close(self) -> None:
        if self._word is None:
            return
        try:
            self._word.Quit()
        except Exception:
            pass
        self._word = None

    def maybe_restart(self) -> None:
        if self._converted_since_restart >= ENGINE_RESTART_EVERY:
            print(f"  [word] restarting after {self._converted_since_restart} conversions")
            self.start()

    def convert(self, src: Path, dst: Path) -> None:
        if self._word is None:
            self.start()
        assert self._word is not None

        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()

        src_s = path_for_word(src)
        dst_s = path_for_word(dst)
        if len(src_s) >= 260 or len(dst_s) >= 260:
            raise RuntimeError(
                f"Path exceeds Windows MAX_PATH (260); shorten or enable long paths. "
                f"src_len={len(src_s)} dst_len={len(dst_s)}"
            )

        doc = None
        try:
            # Positional args are more reliable with late-bound Word COM.
            doc = self._word.Documents.Open(src_s, False, True, False)
            if doc is None:
                raise RuntimeError("Word Documents.Open returned None")
            try:
                # Prefer ExportAsFixedFormat (PDF); fall back to SaveAs.
                doc.ExportAsFixedFormat(dst_s, 17)  # wdExportFormatPDF = 17
            except Exception:
                doc.SaveAs(dst_s, WD_FORMAT_PDF)
        finally:
            if doc is not None:
                try:
                    doc.Close(False)
                except Exception:
                    pass
        self._converted_since_restart += 1
        self.maybe_restart()


def find_soffice() -> str | None:
    for name in ("soffice", "libreoffice"):
        path = shutil.which(name)
        if path:
            return path
    # Common Ubuntu / snap paths when not on PATH for non-interactive shells.
    for candidate in (
        "/usr/bin/soffice",
        "/usr/bin/libreoffice",
        "/snap/bin/libreoffice",
    ):
        if Path(candidate).is_file():
            return candidate
    return None


def path_to_file_uri(path: Path) -> str:
    """file:// URI for LibreOffice -env:UserInstallation (POSIX-friendly)."""
    resolved = path.resolve().as_posix()
    if not resolved.startswith("/"):
        # Windows: C:/Users/... -> /C:/Users/...
        resolved = "/" + resolved
    return "file://" + quote(resolved, safe="/:")


class LibreOfficeConverter:
    """LibreOffice / soffice headless (Linux server default; also works on Windows)."""

    name = "libreoffice"

    def __init__(self, soffice: str | None = None) -> None:
        self._soffice = soffice or find_soffice()
        if not self._soffice:
            raise RuntimeError(
                "LibreOffice not found. On Ubuntu install with:\n"
                "  sudo apt-get install -y libreoffice-writer libreoffice-java-common"
            )
        self._converted_since_restart = 0
        self._profile_dir: Path | None = None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None

    def start(self) -> None:
        self.close()
        self._tmpdir = tempfile.TemporaryDirectory(prefix="lo_profile_")
        self._profile_dir = Path(self._tmpdir.name) / "profile"
        self._profile_dir.mkdir(parents=True, exist_ok=True)
        self._converted_since_restart = 0
        print(f"  [libreoffice] using {self._soffice}")

    def close(self) -> None:
        if self._tmpdir is not None:
            try:
                self._tmpdir.cleanup()
            except Exception:
                pass
        self._tmpdir = None
        self._profile_dir = None

    def maybe_restart(self) -> None:
        if self._converted_since_restart >= ENGINE_RESTART_EVERY:
            print(
                f"  [libreoffice] recycling profile after "
                f"{self._converted_since_restart} conversions"
            )
            self.start()

    def convert(self, src: Path, dst: Path) -> None:
        if self._profile_dir is None:
            self.start()
        assert self._profile_dir is not None

        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            dst.unlink()

        profile_uri = path_to_file_uri(self._profile_dir)
        env = os.environ.copy()
        # Headless-friendly rendering on servers without a display.
        env.setdefault("SAL_USE_VCLPLUGIN", "svp")

        with tempfile.TemporaryDirectory(prefix="lo_out_") as out_td:
            outdir = Path(out_td)
            cmd = [
                self._soffice,
                "--headless",
                "--norestore",
                "--nofirststartwizard",
                "--nologo",
                f"-env:UserInstallation={profile_uri}",
                "--convert-to",
                "pdf",
                "--outdir",
                str(outdir),
                str(src.resolve()),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=LIBREOFFICE_TIMEOUT,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(
                    f"LibreOffice timed out after {LIBREOFFICE_TIMEOUT}s"
                ) from exc

            pdfs = sorted(outdir.glob("*.pdf"))
            if not pdfs:
                err = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(
                    f"LibreOffice produced no PDF (exit={proc.returncode}). {err[:500]}"
                )
            shutil.move(str(pdfs[0]), str(dst))

        self._converted_since_restart += 1
        self.maybe_restart()


def create_converter(engine: str) -> Converter:
    engine = engine.lower().strip()
    if engine == "auto":
        if sys.platform.startswith("linux"):
            engine = "libreoffice"
        elif sys.platform == "win32":
            # Prefer Word on Windows when available; else LibreOffice.
            if find_soffice() and os.environ.get("FORCE_LIBREOFFICE"):
                engine = "libreoffice"
            else:
                try:
                    import win32com.client  # noqa: F401

                    engine = "word"
                except ImportError:
                    engine = "libreoffice" if find_soffice() else "word"
        else:
            engine = "libreoffice"

    if engine == "word":
        return WordConverter()
    if engine == "libreoffice":
        return LibreOfficeConverter()
    raise ValueError(f"Unknown engine: {engine!r} (use auto|word|libreoffice)")


def sync_checklist(jobs: list[Job], checklist: dict[str, Any], force: bool) -> list[Job]:
    """Register jobs in checklist; return jobs that still need conversion."""
    files = checklist["files"]
    todo: list[Job] = []
    for job in jobs:
        entry = files.get(job.key)
        pdf_ok = job.dst.is_file() and job.dst.stat().st_size > 0

        if entry is None:
            files[job.key] = {
                "kind": job.kind,
                "source": str(job.src.relative_to(ROOT)),
                "pdf": str(job.dst.relative_to(ROOT)),
                "status": "pending",
                "updated_at": utc_now(),
            }
            todo.append(job)
            continue

        if not force and entry.get("status") == "done" and pdf_ok:
            continue
        if not force and pdf_ok:
            entry["status"] = "done"
            entry["updated_at"] = utc_now()
            entry.pop("error", None)
            continue

        entry["status"] = "pending"
        entry["pdf"] = str(job.dst.relative_to(ROOT))
        entry["source"] = str(job.src.relative_to(ROOT))
        entry["updated_at"] = utc_now()
        entry.pop("error", None)
        todo.append(job)
    return todo


def mark(
    checklist: dict[str, Any],
    job: Job,
    status: str,
    error: str | None = None,
) -> None:
    entry = checklist["files"].setdefault(
        job.key,
        {
            "kind": job.kind,
            "source": str(job.src.relative_to(ROOT)),
            "pdf": str(job.dst.relative_to(ROOT)),
        },
    )
    entry["status"] = status
    entry["updated_at"] = utc_now()
    if error:
        entry["error"] = error[:2000]
    else:
        entry.pop("error", None)


def print_summary(checklist: dict[str, Any], discovered: int, todo: int) -> None:
    stats = checklist.get("stats", {})
    print(
        f"Discovered={discovered}  todo={todo}  "
        f"done={stats.get('done', 0)}  failed={stats.get('failed', 0)}  "
        f"pending={stats.get('pending', 0)}"
    )


def run(args: argparse.Namespace) -> int:
    ensure_output_dirs()

    kinds = []
    if args.only in (None, "all", "cases"):
        kinds.append("cases")
    if args.only in (None, "all", "legis"):
        kinds.append("legis")
    # Deduplicate while preserving order when only=all / None
    kinds = list(dict.fromkeys(kinds))

    print("Source / destination map:")
    for kind in kinds:
        cfg = SOURCES[kind]
        print(f"  [{kind}] {cfg['src'].name}  ->  {cfg['dst'].name}")

    print("Scanning for .docx files (this can take a minute)...")
    jobs = build_jobs(kinds)
    if args.limit and args.limit > 0:
        jobs = jobs[: args.limit]

    checklist = load_checklist(CHECKLIST_PATH)
    todo = sync_checklist(jobs, checklist, force=args.force)
    save_checklist(CHECKLIST_PATH, checklist)
    print_summary(checklist, len(jobs), len(todo))
    print(f"Checklist: {CHECKLIST_PATH}")

    if args.dry_run:
        print("Dry run — no conversions performed.")
        for job in todo[:20]:
            print(f"  would convert: {job.key}")
        if len(todo) > 20:
            print(f"  ... and {len(todo) - 20} more")
        return 0

    if not todo:
        print("Nothing to convert.")
        return 0

    converter = create_converter(args.engine)
    print(f"Engine: {converter.name}")
    ok = 0
    fail = 0
    t0 = time.time()
    try:
        converter.start()
        for i, job in enumerate(todo, start=1):
            try:
                converter.convert(job.src, job.dst)
                if not job.dst.is_file() or job.dst.stat().st_size == 0:
                    raise RuntimeError("PDF missing or empty after conversion")
                mark(checklist, job, "done")
                ok += 1
                status = "OK"
            except Exception as exc:
                mark(checklist, job, "failed", error=f"{exc}\n{traceback.format_exc()}")
                fail += 1
                status = f"FAIL: {exc}"

            if i % args.save_every == 0 or i == len(todo):
                save_checklist(CHECKLIST_PATH, checklist)

            elapsed = time.time() - t0
            rate = ok / elapsed if elapsed > 0 and ok else 0.0
            print(
                f"[{i}/{len(todo)}] {status}  "
                f"ok={ok} fail={fail}  {rate:.2f}/s  {job.rel}"
            )
    finally:
        converter.close()
        save_checklist(CHECKLIST_PATH, checklist)

    print_summary(checklist, len(jobs), 0)
    print(f"Finished in {time.time() - t0:.1f}s  ok={ok} fail={fail}")
    return 1 if fail else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Convert pakistan_cases / pakistan_legislations DOCX trees to PDF."
    )
    p.add_argument(
        "--only",
        choices=["all", "cases", "legis"],
        default="all",
        help="Convert only cases, only legislation, or both (default: all).",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Convert at most N discovered files (0 = no limit). Useful for smoke tests.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-convert even if checklist says done / PDF already exists.",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan and update checklist pending entries without converting.",
    )
    p.add_argument(
        "--save-every",
        type=int,
        default=25,
        help="Flush checklist to disk every N conversions (default: 25).",
    )
    p.add_argument(
        "--engine",
        choices=["auto", "libreoffice", "word"],
        default="auto",
        help="Conversion backend: auto (Linux->libreoffice, Windows->word), "
        "libreoffice, or word (default: auto).",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()
    try:
        raise SystemExit(run(args))
    except KeyboardInterrupt:
        print("\nInterrupted — checklist saved on last flush.", file=sys.stderr)
        raise SystemExit(130)


if __name__ == "__main__":
    main()
