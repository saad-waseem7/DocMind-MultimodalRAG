"""One active document per mode, replaced atomically.

Every upload gets a random document id, its own Chroma collection (doc_<id>) and its
own page file. A single os.replace of active/<mode>.json switches both at once. Readers
hold a lease, so a replaced document is deleted only after its last query finishes.
Single process only; a lock file enforces that.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sqlite3
import sys
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing, contextmanager, suppress
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any, Literal, get_args

import chromadb
from chromadb.config import Settings as ChromaSettings

from errors import AppError

BookType = Literal["coding", "novel", "manga"]
BOOK_TYPES: tuple[BookType, ...] = get_args(BookType)
Embedder = Callable[[list[str]], list[list[float]]]

_PREFIX = "doc_"
_BATCH = 64
_CORRUPT = "Stored data for this mode is damaged. Upload the document again."
log = logging.getLogger("docmind.store")


@dataclass(frozen=True, slots=True)
class DocumentInfo:
    document_id: str
    filename: str
    page_count: int
    processed_pages: int = 0
    text_pages: int = 0
    byte_count: int = 0
    indexed_at: str = ""
    warnings: tuple[str, ...] = ()
    extraction: str = "text"
    mode: BookType | None = None


@dataclass(frozen=True, slots=True)
class Chunk:
    page: int
    text: str


@dataclass(frozen=True, slots=True)
class ActiveDocument:
    info: DocumentInfo
    pages: dict[int, str]
    _collection: Any
    _index_lock: threading.Lock

    def search(self, embedding: list[float], k: int) -> list[Chunk]:
        try:
            with self._index_lock:
                count = self._collection.count()
                if count == 0:
                    raise AppError(503, _CORRUPT)
                result = self._collection.query(
                    query_embeddings=[embedding],
                    n_results=min(k, count),
                    include=["documents", "metadatas"],
                )
            return [
                Chunk(page=int(meta["page"]), text=text)
                for text, meta in zip(
                    result["documents"][0], result["metadatas"][0], strict=True
                )
            ]
        except AppError:
            raise
        except Exception as exc:
            log.error("vector query failed: %s", type(exc).__name__)
            raise AppError(503, _CORRUPT) from exc


def _check_version(info: DocumentInfo | None, expected: str | None) -> None:
    if expected is not None and (info.document_id if info else "empty") != expected:
        raise AppError(409, "This document changed. Refresh the library and try again.")


def _is_uuid(value: str) -> bool:
    try:
        uuid.UUID(value)
    except ValueError:
        return False
    return True


def _write_json(path: Path, value: object) -> None:
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _lock_file(path: Path) -> IO[bytes]:
    handle = path.open("a+b")
    try:
        if sys.platform == "win32":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        handle.close()
        raise RuntimeError(
            "Another DocMind process is using this data directory. Run one worker only."
        ) from exc
    return handle


class DocumentStore:
    def __init__(self, data_dir: Path) -> None:
        self._docs = data_dir / "documents"
        self._active = data_dir / "active"
        self._chroma = data_dir / "chroma"
        self.temp_dir = data_dir / "tmp"
        for directory in (data_dir, self._docs, self._active, self.temp_dir):
            directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        self._process_lock = _lock_file(data_dir / ".lock")
        self._lock = threading.Lock()
        # Overlapping native Chroma queries and collection changes can fail
        # on Windows. Serialize database calls only, never embedding or OCR.
        self._index_lock = threading.Lock()
        self._leases: dict[str, int] = {}
        self._retired: set[str] = set()
        self._pages: dict[str, tuple[tuple[int, ...], dict[int, str]]] = {}
        self._client: Any = chromadb.PersistentClient(
            path=str(self._chroma),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collect_garbage()

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()
        self._process_lock.close()

    def _manifest(self, mode: BookType) -> Path:
        return self._active / f"{mode}.json"

    def _read_info(self, mode: BookType) -> DocumentInfo | None:
        try:
            data = json.loads(self._manifest(mode).read_text(encoding="utf-8"))
            if data.get("mode", mode) != mode:
                raise ValueError("workspace mismatch")
            return DocumentInfo(
                mode=data.get("mode"),
                document_id=uuid.UUID(hex=data["document_id"]).hex,
                filename=str(data["filename"]),
                page_count=int(data["page_count"]),
                processed_pages=int(data.get("processed_pages", 0)),
                text_pages=int(data.get("text_pages", 0)),
                byte_count=int(data.get("byte_count", 0)),
                indexed_at=str(data.get("indexed_at", "")),
                warnings=tuple(data.get("warnings", ())),
                extraction=str(
                    data.get("extraction", "dialogue" if mode == "manga" else "text")
                ),
            )
        except FileNotFoundError:
            return None
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            log.error("manifest for mode %s is unreadable", mode)
            raise AppError(503, _CORRUPT) from exc

    def describe(self) -> dict[BookType, DocumentInfo | None]:
        result: dict[BookType, DocumentInfo | None] = {}
        for mode in BOOK_TYPES:
            try:
                with self._lock:
                    result[mode] = self._read_info(mode)
            except AppError:
                result[mode] = None
        return result

    def check_upload(
        self, mode: BookType, expected: str | None, filename: str, reuse_key: str
    ) -> DocumentInfo | None:
        """Check the version even on a cache hit. Damaged indexes can be repaired."""
        with self._lock:
            try:
                info = self._read_info(mode)
            except AppError:
                info = None  # A new upload can repair a damaged manifest.
            _check_version(info, expected)
        if not reuse_key or not info or info.filename != filename or info.mode != mode:
            return None
        try:
            with self.lease(mode, info.document_id) as document, self._index_lock:
                if document:
                    collection = document._collection
                    metadata = collection.metadata
                    if (
                        metadata.get("reuse_key") == reuse_key
                        and metadata.get("chunk_count") == collection.count()
                    ):
                        return info
        except AppError as exc:
            if exc.status_code != 503:
                raise
        except Exception as exc:
            log.warning("index validation failed: %s", type(exc).__name__)
        return None

    def replace(
        self,
        mode: BookType,
        filename: str,
        page_count: int,
        pages: dict[int, str],
        chunks: Sequence[Chunk],
        embed: Embedder,
        *,
        expected: str | None = None,
        byte_count: int = 0,
        warnings: Sequence[str] = (),
        extraction: str = "text",
        reuse_key: str = "",
        progress: Callable[[int, int], None] | None = None,
    ) -> DocumentInfo:
        """Build the new document fully, then switch. Failures leave the old one."""
        if not chunks:
            raise AppError(422, "No extractable text was found in this document.")
        info = DocumentInfo(
            uuid.uuid4().hex,
            filename,
            page_count,
            len(pages),
            sum(bool(t.strip()) for t in pages.values()),
            byte_count,
            datetime.now(UTC).isoformat(),
            tuple(warnings),
            extraction,
            mode,
        )
        try:
            with self._index_lock:
                collection = self._client.create_collection(
                    name=_PREFIX + info.document_id,
                    embedding_function=None,
                    metadata={
                        "hnsw:space": "cosine",
                        "mode": mode,
                        "document_id": info.document_id,
                        "reuse_key": reuse_key,
                        "chunk_count": len(chunks),
                    },
                )
            for start in range(0, len(chunks), _BATCH):
                batch = chunks[start : start + _BATCH]
                if progress:
                    progress(start, len(chunks))
                texts = [c.text for c in batch]
                vectors = embed(texts)
                with self._index_lock:
                    collection.add(
                        ids=[str(start + i) for i in range(len(batch))],
                        documents=texts,
                        embeddings=vectors,
                        metadatas=[{"page": c.page} for c in batch],
                    )
            _write_json(
                self._docs / f"{info.document_id}.json",
                {"document_id": info.document_id, "mode": mode, "pages": pages},
            )
            with self._lock:
                try:
                    previous = self._read_info(mode)
                except AppError:
                    previous = None  # A new upload repairs a damaged manifest.
                _check_version(previous, expected)
                _write_json(self._manifest(mode), asdict(info))
                if previous:
                    self._retired.add(previous.document_id)
                    self._delete_if_unused(previous.document_id)
        except BaseException:
            self._delete(info.document_id)
            raise
        return info

    def remove(self, mode: BookType, expected: str) -> None:
        with self._lock:
            _check_version(self._read_info(mode), expected)
            self._manifest(mode).unlink()
            self._retired.add(expected)
            self._delete_if_unused(expected)

    def _read_pages(self, info: DocumentInfo, mode: BookType) -> dict[int, str]:
        """Share immutable page strings only while the backing file is unchanged."""
        path = self._docs / f"{info.document_id}.json"
        stat = path.stat()
        stamp = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        with self._lock:
            cached = self._pages.get(info.document_id)
            if cached and cached[0] == stamp and info.mode == mode:
                return cached[1].copy()
        raw = json.loads(path.read_text(encoding="utf-8"))
        if info.mode:
            if raw["document_id"] != info.document_id or raw["mode"] != mode:
                raise ValueError("page file mismatch")
            raw = raw["pages"]
        pages = {int(number): str(text) for number, text in raw.items()}
        if info.mode and stat.st_size <= 12 * 1024 * 1024:
            with self._lock:
                if info.document_id not in self._retired:
                    self._pages[info.document_id] = (stamp, pages.copy())
        return pages

    @contextmanager
    def lease(
        self, mode: BookType, expected: str | None = None
    ) -> Iterator[ActiveDocument | None]:
        with self._lock:
            info = self._read_info(mode)
            _check_version(info, expected)
            if info:
                self._leases[info.document_id] = self._leases.get(info.document_id, 0) + 1
        if info is None:
            yield None
            return
        try:
            try:
                pages = self._read_pages(info, mode)
                with self._index_lock:
                    collection = self._client.get_collection(
                        _PREFIX + info.document_id, embedding_function=None
                    )
                if info.mode and (
                    collection.metadata.get("mode") != mode
                    or collection.metadata.get("document_id") != info.document_id
                    or len(pages) != info.processed_pages
                ):
                    raise ValueError("index mismatch")
            except Exception as exc:
                log.error("document for mode %s is damaged: %s", mode, type(exc).__name__)
                raise AppError(503, _CORRUPT) from exc
            yield ActiveDocument(info, pages, collection, self._index_lock)
        finally:
            with self._lock:
                self._leases[info.document_id] -= 1
                if not self._leases[info.document_id]:
                    del self._leases[info.document_id]
                    self._delete_if_unused(info.document_id)

    def _delete_if_unused(self, document_id: str) -> None:
        if document_id in self._retired:
            self._pages.pop(document_id, None)
        if document_id in self._retired and document_id not in self._leases:
            self._retired.discard(document_id)
            self._delete(document_id)

    def _delete(self, document_id: str) -> None:
        # Best effort: anything left behind is removed at the next start.
        with self._index_lock:
            with suppress(Exception):
                self._client.delete_collection(_PREFIX + document_id)
            with suppress(OSError):
                (self._docs / f"{document_id}.json").unlink(missing_ok=True)
            self._sweep_index_directories()

    def _sweep_index_directories(self) -> None:
        """Chroma 1.5 leaves a deleted collection's vector index on disk.

        Directories are listed before the segment table is read, so one created in
        between cannot be mistaken for an orphan. Anything unexpected is left alone.
        """
        try:
            candidates = [
                p for p in self._chroma.iterdir() if p.is_dir() and _is_uuid(p.name)
            ]
            uri = (self._chroma / "chroma.sqlite3").resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True, timeout=5)) as database:
                live = {row[0] for row in database.execute("SELECT id FROM segments")}
        except (OSError, sqlite3.Error) as exc:
            log.warning("index cleanup skipped: %s", type(exc).__name__)
            return
        for path in candidates:
            if path.name not in live:
                shutil.rmtree(path, ignore_errors=True)

    def _collect_garbage(self) -> None:
        for leftover in self.temp_dir.iterdir():
            if (
                leftover.is_file()
                and leftover.name.startswith("tmp")
                and leftover.suffix == ".pdf"
            ):
                leftover.unlink(missing_ok=True)
        try:
            live = {
                info.document_id for mode in BOOK_TYPES if (info := self._read_info(mode))
            }
        except AppError:
            return  # Keep everything so a damaged manifest can be investigated.
        stored = {p.stem for p in self._docs.glob("*.json")}
        stored.update(
            item.name.removeprefix(_PREFIX)
            for item in self._client.list_collections()
            if item.name.startswith(_PREFIX)
        )
        for document_id in stored - live:
            if len(document_id) == 32 and _is_uuid(document_id):
                self._delete(document_id)
        self._sweep_index_directories()
