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


def _comic_text(page: pymupdf.Page, tessdata: str) -> str:
    """Remove panel lines and shading before reading dark lettering on light paper."""
    import cv2 as cv
    import numpy as np

    cv.setNumThreads(1)
    zoom = min(3.0, 2200 / max(page.rect.width, page.rect.height, 1.0))
    image = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), colorspace=pymupdf.csGRAY)
    source = np.frombuffer(image.samples_mv, dtype=np.uint8).reshape(
        image.height, image.width
    )
    _, ink = cv.threshold(source, 158, 255, cv.THRESH_BINARY_INV)
    _, labels, stats, _ = cv.connectedComponentsWithStats(ink)
    x, y, w, h, area = stats.T
    # Candidate glyphs at the normalized resolution. Exclude specks, frame
    # borders, and large connected regions of illustration.
    valid = (
        (w >= 2)
        & (w <= 125)
        & (h >= 5)
        & (h <= 64)
        & (area >= 12)
        & (area <= 2200)
        & (w < 6 * h)
        & (h < 10 * w)
    )
    valid[0] = False
    letters = valid[labels].astype(np.uint8)
    # Keep clusters of nearby glyphs, discarding isolated marks in the art.
    groups = cv.dilate(letters, cv.getStructuringElement(cv.MORPH_RECT, (17, 4)))
    count, regions, bounds, _ = cv.connectedComponentsWithStats(groups)
    counts = np.bincount(regions[y[valid], x[valid]], minlength=count)
    keep = (
        (counts >= 2) & (bounds[:, 2] >= 26) & (bounds[:, 3] < 78) & (bounds[:, 2] < 1100)
    )
    keep[0] = False
    cleaned = np.where((letters == 1) & keep[regions], source, 255).astype(np.uint8)
    # Pack nearby lines together to avoid interleaving separate speech bubbles.
    blocks = cv.dilate(
        (cleaned < 180).astype(np.uint8), cv.getStructuringElement(cv.MORPH_RECT, (16, 16))
    )
    _, _, boxes, _ = cv.connectedComponentsWithStats(blocks)
    crops = []
    height = 30
    for left, top, width, high, size in boxes[1:].tolist():
        if not (42 <= width <= 1200 and 26 <= high <= 1200 and size >= 900):
            continue
        crop = cleaned[top : top + high, left : left + width]
        if (crop < 180).sum() < max(130, size * 0.055):
            continue
        height += high + 24
        if height > 8000:
            break
        crops.append((top, left, crop))
    if not crops:
        # Large captions can fall outside the dialogue-size filter.
        return _recognize(page, True, tessdata)
    width = max(item[2].shape[1] for item in crops) + 50
    sheet = np.full((height, width), 255, np.uint8)
    row = 15
    for _, _, crop in sorted(crops, key=lambda item: (item[0] // 110, -item[1])):
        high, wide = crop.shape
        sheet[row : row + high, 20 : 20 + wide] = crop
        row += high + 24
    rgb = cv.cvtColor(sheet, cv.COLOR_GRAY2RGB)
    pix = pymupdf.Pixmap(pymupdf.csRGB, width, height, rgb.tobytes(), False)
    pix.set_dpi(190, 190)
    data = pix.pdfocr_tobytes(
        tessdata=tessdata, language=os.environ["OCR_LANGUAGE"], compress=False
    )
    with pymupdf.open(stream=data) as ocr:
        return str(ocr[0].get_text()).strip()


def _extract(
    document: pymupdf.Document,
    output: Path,
    max_chars: int,
    start: int,
    force: int,
    comic_batch: int = 0,
) -> None:
    pages: list[str] = []
    failed: list[int] = []
    total = attempted = skipped = 0
    tessdata = os.getenv("TESSDATA_PREFIX")
    end = (
        min(start + comic_batch, document.page_count)
        if comic_batch
        else document.page_count
    )
    for index in range(start, end):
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
                    if comic_batch:
                        dialogue = _comic_text(page, tessdata)
                        recognized = dialogue if full else (raw + "\n" + dialogue).strip()
                    else:
                        recognized = _recognize(page, full, tessdata)
                    if recognized:
                        raw = recognized
                    elif raw:
                        failed.append(index + 1)
                else:
                    skipped += 1
        except ImportError:
            _fail(output, "ocr_install")
        except Exception:
            # Treat a page-local parser/OCR error as incomplete coverage. Retain
            # native text if available and keep all subsequent page IDs stable.
            failed.append(index + 1)
        text = raw.encode("utf-8", "replace").decode("utf-8").replace("\x00", "").strip()
        total += len(text)
        if total > max_chars:
            _fail(output, "too_much_text")
        pages.append(text)
        if not comic_batch and attempted >= OCR_BATCH:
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

        if command in ("inspect", "extract", "comic") and page_count > int(argv[3]):
            _fail(output, "too_many_pages")
        if command == "inspect":
            output.write_text(json.dumps({"page_count": page_count}), encoding="utf-8")
        elif command in ("extract", "comic"):
            _extract(
                document,
                output,
                int(argv[4]),
                int(argv[5]),
                int(argv[6]),
                int(argv[7]) if command == "comic" else 0,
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
