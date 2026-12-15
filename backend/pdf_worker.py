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


def main(argv: list[str]) -> None:
    command, source, output = argv[0], argv[1], Path(argv[2])
    _limit_memory()
    with pymupdf.open(source, filetype="pdf") as document:
        if not document.is_pdf:
            _fail(output, "invalid")
        if document.needs_pass or document.is_encrypted:
            _fail(output, "encrypted")
        page_count = document.page_count
        if page_count < 1:
            _fail(output, "empty")

        if command == "inspect":
            max_pages = int(argv[3])
            if page_count > max_pages:
                _fail(output, "too_many_pages")
            output.write_text(json.dumps({"page_count": page_count}), encoding="utf-8")
        elif command == "extract":
            max_pages, max_chars = int(argv[3]), int(argv[4])
            if page_count > max_pages:
                _fail(output, "too_many_pages")
            pages: list[str] = []
            total = 0
            for page in document:
                raw = page.get_text().strip()
                tessdata = os.getenv("TESSDATA_PREFIX")
                if not raw and tessdata and page.get_images():
                    ocr = page.get_textpage_ocr(full=True, dpi=150, tessdata=tessdata)
                    raw = page.get_text(textpage=ocr).strip()
                text = raw.encode("utf-8", "replace").decode("utf-8")
                total += len(text)
                if total > max_chars:
                    _fail(output, "too_much_text")
                pages.append(text)
            output.write_text(
                json.dumps({"page_count": page_count, "pages": pages}), encoding="utf-8"
            )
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
