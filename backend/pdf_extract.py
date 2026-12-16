"""Parent-side interface to pdf_worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from config import Settings
from errors import AppError

WORKER = Path(__file__).with_name("pdf_worker.py")

_ERRORS: dict[str, tuple[int, str]] = {
    "encrypted": (422, "This PDF needs a password. Enter it in the upload dialog."),
    "password": (422, "Incorrect PDF password. Check it and try again."),
    "ocr_install": (
        503,
        "Local OCR dependencies missing. Install requirements.txt and restart.",
    ),
    "empty": (422, "The PDF has no pages."),
    "too_many_pages": (413, "The PDF has too many pages. Split it into smaller PDFs."),
    "too_much_text": (413, "The PDF contains too much text. Split it into smaller PDFs."),
}
_UNREADABLE = (
    400,
    "The PDF is malformed or too complex to process. Try exporting a fresh PDF.",
)


def _run(
    command: str,
    source: Path,
    args: list[int],
    timeout: float,
    *,
    password: str = "",
    tessdata: Path | None = None,
    language: str = "eng",
) -> bytes:
    with tempfile.TemporaryDirectory(prefix="docmind-pdf-") as workdir:
        output = Path(workdir) / "result"
        argv = [sys.executable, "-I", str(WORKER), command, str(source), str(output)]
        # Keep application credentials out of the parser process.
        env = {
            k: os.environ[k]
            for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "LANG")
            if k in os.environ
        }
        env["OPENBLAS_NUM_THREADS"] = "1"
        if tessdata:
            env["TESSDATA_PREFIX"] = str(tessdata)
            env["OCR_LANGUAGE"] = language
        try:
            result = subprocess.run(
                argv + [str(a) for a in args],
                # Avoid exposing the PDF password through argv, env or disk.
                input=password.encode("utf-8"),
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise AppError(
                422, "Processing the PDF took too long. Try splitting it into smaller PDFs."
            ) from None
        if result.returncode == 0 and output.is_file():
            return output.read_bytes()
        code = ""
        if result.returncode == 3 and output.is_file():
            code = str(json.loads(output.read_bytes()).get("error", ""))
        raise AppError(*_ERRORS.get(code, _UNREADABLE))


def inspect_pdf(source: Path, settings: Settings, password: str = "") -> int:
    raw = _run(
        "inspect",
        source,
        [settings.max_pdf_pages],
        settings.pdf_timeout_seconds,
        password=password,
    )
    return int(json.loads(raw)["page_count"])


@dataclass
class Extraction:
    pages: dict[int, str]
    warnings: list[str]
    ocr_pages: int


def read_pdf(
    source: Path,
    settings: Settings,
    *,
    password: str = "",
    force_ocr: bool = False,
    progress: Callable[[int, int], None] | None = None,
) -> Extraction:
    """Resume scan-heavy PDFs in bounded workers. Enforce limits across all batches."""
    if force_ocr and not settings.tessdata:
        raise AppError(
            422, "Local OCR is unavailable. Install the OCR language data first."
        )
    pages: dict[int, str] = {}
    warnings: list[str] = []
    failed: list[int] = []
    attempted = skipped = 0
    remaining = settings.max_document_chars
    count = 0
    deadline = time.monotonic() + settings.ocr_timeout_seconds
    while not pages or len(pages) < count:
        timeout = settings.pdf_timeout_seconds
        if settings.tessdata:
            timeout = min(timeout, deadline - time.monotonic())
            if timeout <= 0:
                raise AppError(
                    422, "Local OCR took too long. Split the PDF into smaller files."
                )
        raw = _run(
            "extract",
            source,
            [settings.max_pdf_pages, remaining, len(pages), int(force_ocr)],
            timeout,
            password=password,
            tessdata=settings.tessdata,
            language=settings.ocr_language,
        )
        data = json.loads(raw)
        count = int(data["page_count"])
        if not data["pages"]:
            raise AppError(*_UNREADABLE)
        for text in data["pages"]:
            pages[len(pages) + 1] = text
            remaining -= len(text)
        failed.extend(data["failed"])
        attempted += data["attempted"]
        skipped += data["skipped"]
        if progress and len(pages) < count:
            progress(len(pages), count)
    if failed:
        numbers = ", ".join(map(str, failed[:10])) + ("…" if len(failed) > 10 else "")
        warnings.append(f"Some content could not be read on pages {numbers}.")
    if skipped:
        warnings.append(f"Local OCR is off. {skipped} pages may contain unindexed scans.")
    return Extraction(pages, warnings, attempted)


def extract_pages(source: Path, settings: Settings) -> tuple[int, dict[int, str]]:
    """Return (page count, {1-based viewer page number: extracted text})."""
    result = read_pdf(source, settings)
    return len(result.pages), result.pages


def render_page(source: Path, index: int, settings: Settings, password: str = "") -> bytes:
    return _run(
        "render",
        source,
        [index, settings.manga_max_image_px],
        settings.pdf_timeout_seconds,
        password=password,
    )


def read_comic(
    source: Path,
    settings: Settings,
    *,
    password: str,
    progress: Callable[[int, int], None],
) -> Extraction:
    """Read a whole comic in two independent, memory-limited parser processes."""
    if not settings.tessdata:
        return read_pdf(source, settings, password=password, progress=progress)
    count = inspect_pdf(source, settings, password)
    pages: dict[int, str] = {}
    failed: list[int] = []
    attempted = 0
    remaining = settings.max_document_chars
    deadline = time.monotonic() + settings.ocr_timeout_seconds
    batch = 8
    progress(0, count)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for start in range(0, count, 2 * batch):
            timeout = min(settings.pdf_timeout_seconds, deadline - time.monotonic())
            if timeout <= 0:
                raise AppError(
                    422, "Local OCR took too long. Split the PDF into smaller files."
                )
            jobs = [
                pool.submit(
                    _run,
                    "comic",
                    source,
                    [settings.max_pdf_pages, remaining, offset, 0, batch],
                    timeout,
                    password=password,
                    tessdata=settings.tessdata,
                    language=settings.ocr_language,
                )
                for offset in range(start, min(start + 2 * batch, count), batch)
            ]
            for job in jobs:
                data = json.loads(job.result())
                if len(data["pages"]) != min(batch, count - len(pages)):
                    raise AppError(*_UNREADABLE)
                for text in data["pages"]:
                    pages[len(pages) + 1] = text
                    remaining -= len(text)
                    if remaining < 0:
                        raise AppError(*_ERRORS["too_much_text"])
                attempted += data["attempted"]
                failed.extend(data["failed"])
                progress(len(pages), count)
    warnings = []
    if failed:
        warnings.append(f"Local OCR failed on {len(failed)} pages.")
    return Extraction(pages, warnings, attempted)
