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
from pathlib import Path
from typing import IO, Any, Literal, get_args

import chromadb
from chromadb.config import Settings as ChromaSettings

from errors import AppError

BookType = Literal["coding", "novel", "manga"]
BOOK_TYPES: tuple[BookType, ...] = get_args(BookType)
Embedder = Callable[[list[str]], list[list[float]]]

_PREFIX = "doc_"
_BATCH = 128
_CORRUPT = "Stored data for this mode is damaged. Upload the document again."
log = logging.getLogger("docmind.store")


@dataclass(frozen=True, slots=True)
class DocumentInfo:
    document_id: str
    filename: str
    page_count: int


@dataclass(frozen=True, slots=True)
class Chunk:
    page: int
    text: str


@dataclass(frozen=True, slots=True)
class ActiveDocument:
    info: DocumentInfo
    pages: dict[int, str]
    _collection: Any

    def search(self, embedding: list[float], k: int) -> list[Chunk]:
        try:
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
        self._leases: dict[str, int] = {}
        self._retired: set[str] = set()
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
            return DocumentInfo(
                document_id=uuid.UUID(hex=data["document_id"]).hex,
                filename=str(data["filename"]),
                page_count=int(data["page_count"]),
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

    def replace(
        self,
        mode: BookType,
        filename: str,
        page_count: int,
        pages: dict[int, str],
        chunks: Sequence[Chunk],
        embed: Embedder,
    ) -> DocumentInfo:
        """Build the new document fully, then switch. Failures leave the old one."""
        if not chunks:
            raise AppError(422, "No extractable text was found in this document.")
        info = DocumentInfo(uuid.uuid4().hex, filename, page_count)
        try:
            collection = self._client.create_collection(
                name=_PREFIX + info.document_id,
                embedding_function=None,
                metadata={"hnsw:space": "cosine"},
            )
            for start in range(0, len(chunks), _BATCH):
                batch = chunks[start : start + _BATCH]
                texts = [c.text for c in batch]
                collection.add(
                    ids=[str(start + i) for i in range(len(batch))],
                    documents=texts,
                    embeddings=embed(texts),
                    metadatas=[{"page": c.page} for c in batch],
                )
            _write_json(
                self._docs / f"{info.document_id}.json",
                {str(number): text for number, text in pages.items()},
            )
            with self._lock:
                try:
                    previous = self._read_info(mode)
                except AppError:
                    previous = None  # A new upload repairs a damaged manifest.
                _write_json(self._manifest(mode), asdict(info))
                if previous:
                    self._retired.add(previous.document_id)
                    self._delete_if_unused(previous.document_id)
        except BaseException:
            self._delete(info.document_id)
            raise
        return info

    @contextmanager
    def lease(self, mode: BookType) -> Iterator[ActiveDocument | None]:
        with self._lock:
            info = self._read_info(mode)
            if info:
                self._leases[info.document_id] = self._leases.get(info.document_id, 0) + 1
        if info is None:
            yield None
            return
        try:
            try:
                path = self._docs / f"{info.document_id}.json"
                raw = json.loads(path.read_text(encoding="utf-8"))
                pages = {int(number): str(text) for number, text in raw.items()}
                collection = self._client.get_collection(
                    _PREFIX + info.document_id, embedding_function=None
                )
            except Exception as exc:
                log.error("document for mode %s is damaged: %s", mode, type(exc).__name__)
                raise AppError(503, _CORRUPT) from exc
            yield ActiveDocument(info, pages, collection)
        finally:
            with self._lock:
                self._leases[info.document_id] -= 1
                if not self._leases[info.document_id]:
                    del self._leases[info.document_id]
                    self._delete_if_unused(info.document_id)

    def _delete_if_unused(self, document_id: str) -> None:
        if document_id in self._retired and document_id not in self._leases:
            self._retired.discard(document_id)
            self._delete(document_id)

    def _delete(self, document_id: str) -> None:
        # Best effort: anything left behind is removed at the next start.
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
            if leftover.is_file():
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
            self._delete(document_id)
        self._sweep_index_directories()
