"""Environment-driven settings. Importing this module has no side effects."""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
MIN_TOKEN_LENGTH = 24


def _fast_indexing(value: str | None) -> bool:
    if value in ("0", "1"):
        return value == "1"
    if value is not None:
        raise ValueError("FAST_INDEXING must be 0 or 1")
    # Only auto-enable on CPUs with native vector integer dot products.
    if sys.platform == "linux":
        with suppress(OSError):
            flags = Path("/proc/cpuinfo").read_text(errors="replace").split()
            return "avx512_vnni" in flags or "avx_vnni" in flags
    return False


@dataclass(frozen=True, slots=True)
class Settings:
    data_dir: Path = BACKEND_DIR / "data"
    host: str = "127.0.0.1"
    port: int = 8000
    auth_token: str | None = field(default=None, repr=False)
    allowed_hosts: frozenset[str] = LOOPBACK_HOSTS
    allowed_origins: frozenset[str] = frozenset()

    gemini_api_key: str | None = field(default=None, repr=False)
    gemini_model: str = "gemini-3.6-flash"
    llm_timeout_seconds: float = 90.0
    llm_max_attempts: int = 4
    llm_retry_base_seconds: float = 2.0
    llm_max_concurrency: int = 4

    max_upload_bytes: int = 150 * 1024 * 1024
    max_json_bytes: int = 2 * 1024 * 1024
    tessdata: Path | None = None
    ocr_language: str = "eng"
    ocr_timeout_seconds: float = 1800.0
    max_pdf_pages: int = 2000
    max_document_chars: int = 5_000_000
    pdf_timeout_seconds: float = 120.0
    fast_indexing: bool = False

    retriever_k: int = 12
    max_history_turns: int = 6
    global_batch_chars: int = 12_000
    global_batch_chars_ceiling: int = 100_000
    max_global_batches: int = 25
    global_batch_delay_seconds: float = 1.0
    summary_timeout_seconds: float = 600.0

    max_manga_pages: int = 60
    manga_page_delay_seconds: float = 1.5
    manga_max_image_px: int = 2000
    manga_max_failure_ratio: float = 0.2
    manga_timeout_seconds: float = 900.0

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        source = os.environ if env is None else env
        defaults = cls()

        def text(name: str) -> str | None:
            return source.get(name, "").strip() or None

        def integer(name: str, default: int, low: int, high: int) -> int:
            raw = text(name)
            if raw is None:
                return default
            try:
                value = int(raw)
            except ValueError:
                raise ValueError(f"{name} must be an integer") from None
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
            return value

        def number(name: str, default: float, low: float, high: float) -> float:
            raw = text(name)
            if raw is None:
                return default
            try:
                value = float(raw)
            except ValueError:
                raise ValueError(f"{name} must be a number") from None
            if not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}")
            return value

        def names(name: str) -> frozenset[str]:
            return frozenset(
                part.strip().lower().rstrip("/")
                for part in (text(name) or "").split(",")
                if part.strip()
            )

        token = text("APP_AUTH_TOKEN")
        if token is not None and (len(token) < MIN_TOKEN_LENGTH or not token.isascii()):
            raise ValueError(
                f"APP_AUTH_TOKEN must be at least {MIN_TOKEN_LENGTH} ASCII characters"
            )
        data_dir = Path(text("DATA_DIR") or defaults.data_dir)
        if not data_dir.is_absolute():
            data_dir = BACKEND_DIR / data_dir

        tessdata = text("TESSDATA_PREFIX")
        languages = text("OCR_LANGUAGE") or "eng"
        if not re.fullmatch(r"[a-zA-Z0-9_]+(?:\+[a-zA-Z0-9_]+)*", languages):
            raise ValueError("OCR_LANGUAGE must contain language codes such as eng+fra")
        candidates = (
            [Path(tessdata)]
            if tessdata
            else [
                Path(sys.prefix) / "share" / "tessdata",
                Path("/usr/share/tesseract-ocr/5/tessdata"),
                Path("/usr/share/tessdata"),
            ]
        )
        data = next(
            (
                folder
                for folder in candidates
                if all(
                    (folder / f"{lang}.traineddata").is_file()
                    for lang in languages.split("+")
                )
            ),
            None,
        )
        if data is None and (tessdata or text("OCR_LANGUAGE")):
            raise ValueError(
                "Missing Tesseract data for OCR_LANGUAGE. Check TESSDATA_PREFIX."
            )
        return cls(
            fast_indexing=_fast_indexing(text("FAST_INDEXING")),
            tessdata=data.resolve() if data else None,
            ocr_language=languages,
            ocr_timeout_seconds=number("OCR_TIMEOUT_SECONDS", 1800.0, 5.0, 7200.0),
            data_dir=data_dir,
            host=text("HOST") or defaults.host,
            port=integer("PORT", defaults.port, 1, 65535),
            auth_token=token,
            allowed_hosts=LOOPBACK_HOSTS | names("ALLOWED_HOSTS"),
            allowed_origins=names("ALLOWED_ORIGINS"),
            gemini_api_key=text("GEMINI_API_KEY") or text("GOOGLE_API_KEY"),
            gemini_model=text("GEMINI_MODEL") or defaults.gemini_model,
            # The Gemini API rejects request deadlines shorter than 10 seconds.
            llm_timeout_seconds=number("LLM_TIMEOUT_SECONDS", 90.0, 10.0, 600.0),
            llm_max_attempts=integer("LLM_MAX_ATTEMPTS", 4, 1, 8),
            llm_max_concurrency=integer("LLM_MAX_CONCURRENCY", 4, 1, 32),
            max_upload_bytes=integer("MAX_UPLOAD_MB", 150, 1, 1024) * 1024 * 1024,
            max_pdf_pages=integer("MAX_PDF_PAGES", 2000, 1, 10_000),
            max_document_chars=integer("MAX_DOCUMENT_CHARS", 5_000_000, 1_000, 50_000_000),
            pdf_timeout_seconds=number("PDF_TIMEOUT_SECONDS", 120.0, 5.0, 900.0),
            retriever_k=integer("LOCAL_RETRIEVER_K", 12, 1, 50),
            max_history_turns=integer("MAX_HISTORY_TURNS", 6, 0, 20),
            global_batch_chars=integer("GLOBAL_BATCH_CHAR_SIZE", 12_000, 1_000, 100_000),
            max_global_batches=integer("MAX_GLOBAL_BATCHES", 25, 1, 100),
            global_batch_delay_seconds=number("GLOBAL_BATCH_DELAY_SECONDS", 1.0, 0, 60),
            summary_timeout_seconds=number("SUMMARY_TIMEOUT_SECONDS", 600.0, 30, 3600),
            max_manga_pages=integer("MAX_MANGA_PAGES", 60, 1, 500),
            manga_page_delay_seconds=number("MANGA_PAGE_DELAY_SECONDS", 1.5, 0, 60),
            manga_timeout_seconds=number("MANGA_TIMEOUT_SECONDS", 900.0, 30, 7200),
        )

    def validate_exposure(self) -> None:
        """Refuse to listen on the network without authentication."""
        if self.host.lower() not in LOOPBACK_HOSTS and self.auth_token is None:
            raise ValueError(
                f"HOST={self.host} exposes the API beyond this machine. "
                "Set APP_AUTH_TOKEN (and ALLOWED_HOSTS) or use HOST=127.0.0.1."
            )
