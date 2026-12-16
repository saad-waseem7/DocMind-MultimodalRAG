"""Parses one untrusted PDF in a throwaway process.

Run as:  python -I pdf_worker.py <command> <pdf> <output> <args...>

PyMuPDF is not thread safe, and a hostile file can hang or crash MuPDF. A separate
process gives each parse a hard timeout, a memory ceiling (POSIX) and crash isolation.
Results go to a file because MuPDF may print warnings on stdout.
"""

from __future__ import annotations

import contextlib
import json
import os
import sys
from pathlib import Path

import pymupdf

# Return control periodically for progress, a fresh memory limit and a new timeout.
OCR_BATCH = 8
MAX_OCR_EDGE = 3200
MEMORY_LIMIT_BYTES = 3 * 1024**3


def _limit_memory() -> None:
    if sys.platform == "win32":
        return  # No RLIMIT_AS on Windows; the parent's timeout still applies.
    import resource

    # Some macOS setups refuse; the parent's timeout still applies.
    with contextlib.suppress(OSError, ValueError):
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_LIMIT_BYTES, MEMORY_LIMIT_BYTES))


def _fail(output: Path, code: str) -> None:
    output.write_text(json.dumps({"error": code}), encoding="utf-8")
    raise SystemExit(3)


def _damaged(text: str) -> bool:
    return text.count("\ufffd") > len(text) * 0.1


def _native(page: pymupdf.Page) -> tuple[str, bool]:
    # Include image bounds, including inline scans. Avoid decoding the image bytes.
    flags = (
        pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_PRESERVE_IMAGES
    ) & ~pymupdf.TEXT_USE_CID_FOR_UNKNOWN_UNICODE
    layer = page.get_textpage(flags=flags)
    text = layer.extractText().strip()
    if not text:
        # Outlined letters are vector paths. A truly blank page needs no OCR.
        return "", bool(page.get_bboxlog())
    if _damaged(text):
        return text, True
    # Keep dense text and existing OCR layers intact. OCR on every page remains
    # available for figures, small inserts and bad font encodings.
    if len(text) > 300:
        return text, False
    # A selectable header or footer does not make a scanned body searchable.
    area = page.rect.get_area()
    images = sum(pymupdf.Rect(b[:4]).get_area() for b in layer.extractBLOCKS() if b[6] == 1)
    return text, images >= 0.15 * area and area > 0


def _recognize(page: pymupdf.Page, full: bool, tessdata: str) -> str:
    longest = max(page.rect.width, page.rect.height, 1.0)
    dpi = min(200, int(MAX_OCR_EDGE * 72 / longest))
    if dpi < 1:
        raise ValueError("Page is too large to rasterize")

    language = os.environ["OCR_LANGUAGE"]
    if not (full and page.rotation):
        layer = page.get_textpage_ocr(
            full=full, dpi=dpi, tessdata=tessdata, language=language
        )
        return str(page.get_text(textpage=layer)).strip()

    # Reading rotated OCR boxes back through the original crop box can clip
    # words. Extract directly from the rendered image in each orientation.
    def recognize(angle: int) -> str:
        matrix = pymupdf.Matrix(dpi / 72, dpi / 72).prerotate(angle)
        image = page.get_pixmap(matrix=matrix, alpha=False)
        image.set_dpi(dpi, dpi)
        data = image.pdfocr_tobytes(tessdata=tessdata, language=language, compress=False)
        with pymupdf.open(stream=data) as ocr:
            return str(ocr[0].get_text()).strip()

    # Sideways scans often produce isolated glyphs. Prefer longer intact words,
    # keeping the displayed orientation on ties.
    def score(value: str) -> int:
        return sum(len(word) for word in value.split() if len(word) > 2 and word.isalnum())

    text = recognize(0)
    with contextlib.suppress(RuntimeError, ValueError):
        text = max(text, recognize(-page.rotation), key=score)
    return text


def _extract(
    document: pymupdf.Document, output: Path, max_chars: int, start: int, force: int
) -> None:
    pages: list[str] = []
    failed: list[int] = []
    total = attempted = skipped = 0
    tessdata = os.getenv("TESSDATA_PREFIX")
    for index in range(start, document.page_count):
        raw = ""
        try:
            page = document[index]
            try:
                raw, candidate = _native(page)
            except (RuntimeError, ValueError):
                # A damaged text layer can still render successfully.
                candidate = True
            if candidate or force:
                if tessdata:
                    attempted += 1
                    full = bool(force or not raw or _damaged(raw))
                    recognized = _recognize(page, full, tessdata)
                    if recognized:
                        raw = recognized
                    elif raw:
                        failed.append(index + 1)
                else:
                    skipped += 1
        except Exception:
            # Treat a page-local parser/OCR error as incomplete coverage. Retain
            # native text if available and keep all subsequent page IDs stable.
            failed.append(index + 1)
        text = raw.encode("utf-8", "replace").decode("utf-8").replace("\x00", "").strip()
        total += len(text)
        if total > max_chars:
            _fail(output, "too_much_text")
        pages.append(text)
        if attempted >= OCR_BATCH:
            break
    output.write_text(
        json.dumps(
            {
                "page_count": document.page_count,
                "pages": pages,
                "attempted": attempted,
                "skipped": skipped,
                "failed": failed,
            }
        ),
        encoding="utf-8",
    )


def main(argv: list[str]) -> None:
    command, source, output = argv[0], argv[1], Path(argv[2])
    _limit_memory()
    with pymupdf.open(source, filetype="pdf") as document:
        if not document.is_pdf:
            _fail(output, "invalid")
        if document.needs_pass or document.is_encrypted:
            password = sys.stdin.buffer.read().decode("utf-8")
            if not password:
                _fail(output, "encrypted")
            if not document.authenticate(password):
                _fail(output, "password")
        page_count = document.page_count
        if page_count < 1:
            _fail(output, "empty")

        if command in ("inspect", "extract") and page_count > int(argv[3]):
            _fail(output, "too_many_pages")
        if command == "inspect":
            output.write_text(json.dumps({"page_count": page_count}), encoding="utf-8")
        elif command == "extract":
            _extract(document, output, int(argv[4]), int(argv[5]), int(argv[6]))
        elif command == "render":
            index, max_px = int(argv[3]), int(argv[4])
            page = document[index]
            longest = max(page.rect.width, page.rect.height, 1.0)
            # 150 DPI, scaled down so that neither side exceeds max_px.
            zoom = min(150 / 72, max_px / longest)
            pixmap = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            output.write_bytes(pixmap.tobytes("png"))
        else:
            _fail(output, "unknown_command")


if __name__ == "__main__":
    main(sys.argv[1:])
