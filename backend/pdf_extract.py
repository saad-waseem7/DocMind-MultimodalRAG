"""Parent-side interface to pdf_worker."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from config import Settings
from errors import AppError

WORKER = Path(__file__).with_name("pdf_worker.py")

_ERRORS: dict[str, tuple[int, str]] = {
    "encrypted": (422, "Encrypted or password-protected PDFs are not supported."),
    "empty": (422, "The PDF has no pages."),
    "too_many_pages": (413, "The PDF has too many pages."),
    "too_much_text": (413, "The PDF contains too much text."),
}
_UNREADABLE = (400, "The PDF is malformed or too complex to process.")


def _run(
    command: str,
    source: Path,
    args: list[int],
    timeout: float,
    tessdata: Path | None = None,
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
        if tessdata:
            env["TESSDATA_PREFIX"] = str(tessdata)
        try:
            result = subprocess.run(
                argv + [str(a) for a in args],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=timeout,
                env=env,
                check=False,
            )
        except subprocess.TimeoutExpired:
            raise AppError(422, "Processing the PDF took too long.") from None
        if result.returncode == 0 and output.is_file():
            return output.read_bytes()
        code = ""
        if result.returncode == 3 and output.is_file():
            code = str(json.loads(output.read_bytes()).get("error", ""))
        raise AppError(*_ERRORS.get(code, _UNREADABLE))


def inspect_pdf(source: Path, settings: Settings) -> int:
    raw = _run("inspect", source, [settings.max_pdf_pages], settings.pdf_timeout_seconds)
    return int(json.loads(raw)["page_count"])


def extract_pages(source: Path, settings: Settings) -> tuple[int, dict[int, str]]:
    """Return (page count, {1-based viewer page number: text layer})."""
    raw = _run(
        "extract",
        source,
        [settings.max_pdf_pages, settings.max_document_chars],
        settings.pdf_timeout_seconds,
        settings.tessdata,
    )
    data = json.loads(raw)
    return int(data["page_count"]), dict(enumerate(data["pages"], start=1))


def render_page(source: Path, index: int, settings: Settings) -> bytes:
    return _run(
        "render",
        source,
        [index, settings.manga_max_image_px],
        settings.pdf_timeout_seconds,
    )
