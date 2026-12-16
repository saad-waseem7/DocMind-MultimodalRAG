"""FastAPI application: request validation, uploads and static files."""

from __future__ import annotations

import hashlib
import logging
import mimetypes
import tempfile
import unicodedata
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, BinaryIO, Literal

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.exceptions import HTTPException

from config import BACKEND_DIR, Settings
from errors import AppError
from llm import ChatModel, LLMClient, build_model
from local_embeddings import Embeddings, LazyEmbeddings
from rag_engine import RagService
from retrieval import matches
from security import SecurityMiddleware
from store import BookType, DocumentStore

FRONTEND_DIR = BACKEND_DIR.parent / "frontend"
MAX_MESSAGE_CHARS = 4_000
MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_CONTENT_CHARS = 20_000
_CHUNK = 1024 * 1024
# Windows can map these wrongly in the registry, and with nosniff the UI would not run.
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")
mimetypes.add_type("image/svg+xml", ".svg")


DocumentID = Annotated[str, StringConstraints(pattern=r"^[a-f0-9]{32}$")]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    term: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)
    ]


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    role: Literal["user", "assistant"]
    content: str = Field(max_length=MAX_HISTORY_CONTENT_CHARS)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    message: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS
        ),
    ]
    book_type: BookType = "coding"
    document_id: DocumentID | None = None
    history: list[ChatMessage] = Field(
        default_factory=list, max_length=MAX_HISTORY_MESSAGES
    )


def display_name(raw: str | None) -> str:
    """For display only. Client filenames are never used as filesystem paths."""
    name = (raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = "".join(c for c in name if not unicodedata.category(c).startswith("C"))
    name = name.strip()
    if not name.lower().endswith(".pdf"):
        raise AppError(415, "Only .pdf files are supported.")
    return name if len(name) <= 120 else name[:116] + ".pdf"


def save_upload(source: BinaryIO, directory: Path, limit: int) -> tuple[Path, str]:
    """Stream to a server-named file, enforcing the size and the PDF signature."""
    with tempfile.NamedTemporaryFile(dir=directory, suffix=".pdf", delete=False) as target:
        path = Path(target.name)
        try:
            chunk = source.read(_CHUNK)
            if chunk.startswith(b"version https://git-lfs.github.com/spec/v1"):
                raise AppError(
                    415,
                    "This file is a Git LFS placeholder. In the repository, run "
                    "git lfs pull, then select the downloaded PDF again.",
                )
            # Some exporters prepend a UTF-8 byte order mark.
            if not chunk.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"%PDF-"):
                raise AppError(
                    415,
                    "This file has no PDF header. Check the download or export it as PDF.",
                )
            digest = hashlib.sha256()
            size = 0
            while chunk:
                size += len(chunk)
                if size > limit:
                    raise AppError(413, "The file is too large.")
                digest.update(chunk)
                target.write(chunk)
                chunk = source.read(_CHUNK)
        except BaseException:
            target.close()
            path.unlink(missing_ok=True)
            raise
    return path, digest.hexdigest()


def create_app(
    settings: Settings,
    *,
    embeddings: Embeddings | None = None,
    model: ChatModel | None = None,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store = DocumentStore(settings.data_dir)
        llm = LLMClient(model or build_model(settings), settings)
        app.state.service = RagService(
            settings, store, llm, embeddings or LazyEmbeddings(settings.fast_indexing)
        )
        if not llm.available:
            logging.getLogger("docmind").warning("GEMINI_API_KEY is not set")
        try:
            yield
        finally:
            store.close()

    app = FastAPI(
        title="DocMind API",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.add_middleware(SecurityMiddleware, settings=settings)

    def service(request: Request) -> RagService:
        value: RagService = request.app.state.service
        return value

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError) -> JSONResponse:
        return JSONResponse({"error": exc.message}, status_code=exc.status_code)

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse({"error": str(exc.detail)}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        field_name = errors[0].get("loc", ())[-1:] if errors else ()
        hints = {
            "document_id": "Check the document ID.",
            "page": "Use a valid page number.",
            "term": "Search for 1 to 120 characters.",
            "message": "Enter a question of 1 to 4000 characters.",
            "book_type": "Choose a supported workspace.",
            "password": "Check the PDF password (up to 256 characters).",
        }
        problems = hints.get(
            str(field_name[0]) if field_name else "", "Check the file and request fields."
        )
        return JSONResponse({"error": f"Invalid request. {problems}"}, status_code=422)

    @app.get("/api/health")
    async def health(request: Request) -> dict[str, object]:
        return {"status": "ok", "llm_configured": service(request).llm.available}

    # Plain `def` endpoints run in a worker thread, so slow work never blocks the loop.
    @app.get("/api/documents")
    def documents(request: Request) -> dict[str, object]:
        return {
            mode: asdict(info) if info else None
            for mode, info in service(request).store.describe().items()
        }

    @app.get("/api/progress/{mode}")
    async def progress(request: Request, mode: BookType) -> dict[str, object]:
        return asdict(service(request).progress[mode])

    @app.get("/api/settings")
    def capabilities(request: Request) -> dict[str, object]:
        return {
            "llm_configured": service(request).llm.available,
            "local_ocr": bool(settings.tessdata),
            "ocr_language": settings.ocr_language,
            "max_upload_bytes": settings.max_upload_bytes,
            "max_manga_pages": settings.max_manga_pages,
            "max_pdf_pages": settings.max_pdf_pages,
        }

    @app.get("/api/documents/{mode}/{document_id}/pages/{page}")
    def read_page(
        request: Request, mode: BookType, document_id: DocumentID, page: int
    ) -> dict[str, object]:
        with service(request).store.lease(mode, document_id) as doc:
            if doc is None or not 1 <= page <= doc.info.page_count:
                raise AppError(404, "Page does not exist.")
            return {
                "page": page,
                "text": doc.pages.get(page),
                "page_count": doc.info.page_count,
            }

    @app.post("/api/documents/{mode}/{document_id}/search")
    def search(
        request: Request, mode: BookType, document_id: DocumentID, body: SearchRequest
    ) -> dict[str, object]:
        with service(request).store.lease(mode, document_id) as doc:
            if doc is None:
                raise AppError(404, "Document does not exist.")
            return {"matches": matches(doc.pages, body.term)}

    @app.delete("/api/documents/{mode}/{document_id}")
    def remove(
        request: Request, mode: BookType, document_id: DocumentID
    ) -> dict[str, bool]:
        service(request).store.remove(mode, document_id)
        return {"deleted": True}

    @app.post("/api/upload")
    def upload(
        request: Request,
        file: Annotated[UploadFile, File()],
        book_type: Annotated[BookType, Form()] = "coding",
        expected: Annotated[str | None, Form(pattern="^(empty|[a-f0-9]{32})$")] = None,
        password: Annotated[str, Form(max_length=256)] = "",
        force_ocr: Annotated[bool, Form()] = False,
        manga_engine: Annotated[Literal["local", "gemini"], Form()] = "local",
    ) -> dict[str, object]:
        rag = service(request)
        name = display_name(file.filename)
        path, digest = save_upload(file.file, rag.store.temp_dir, settings.max_upload_bytes)
        try:
            result = rag.ingest(
                book_type,
                path,
                name,
                expected,
                password=password,
                force_ocr=force_ocr,
                digest=digest,
                manga_engine=manga_engine,
            )
        finally:
            path.unlink(missing_ok=True)
        return {
            "document": asdict(result.info),
            "reused": result.reused,
            "message": result.message,
            "warnings": result.warnings,
            "document_id": result.info.document_id,
        }

    @app.post("/api/chat")
    def chat(request: Request, body: ChatRequest) -> dict[str, object]:
        history = [(m.role, m.content) for m in body.history]
        if history and body.document_id is None:
            raise AppError(409, "Conversation history requires a document ID.")
        answer = service(request).answer(
            body.book_type, body.message, history, body.document_id
        )
        return {
            **({"cited_pages": list(answer.cited)} if answer.cited else {}),
            "answer": answer.text,
            "sources": answer.sources,
            "document_id": answer.document_id,
        }

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


load_dotenv(BACKEND_DIR / ".env")
settings = Settings.from_env()
app = create_app(settings)


def run() -> None:
    import uvicorn

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    settings.validate_exposure()
    # proxy_headers=False: X-Forwarded-For must not influence the loopback check.
    uvicorn.run(app, host=settings.host, port=settings.port, proxy_headers=False)


if __name__ == "__main__":
    run()
