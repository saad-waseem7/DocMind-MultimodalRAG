from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import BaseMessage

from config import Settings
from main import create_app


class FakeEmbeddings:
    """Deterministic bag-of-words vectors, so related texts really do rank higher."""

    def __init__(self) -> None:
        self.fail = False

    def embed_query(self, text: str) -> list[float]:
        vector = [0.0] * 256
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[hashlib.sha256(word.encode()).digest()[0]] += 1.0
        vector[0] += 0.01
        return vector

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self.fail:
            raise RuntimeError(" ".join(["secret", "internal", "detail"]))
        return [self.embed_query(t) for t in texts]


class Reply:
    def __init__(self, content: Any) -> None:
        self.content = content


class FakeModel:
    """Records every request. `handler` may return content or raise."""

    def __init__(self) -> None:
        self.calls: list[list[BaseMessage]] = []
        self.handler: Callable[[list[BaseMessage]], Any] = lambda _: "model answer"
        self._lock = threading.Lock()

    def invoke(self, input: list[BaseMessage]) -> Reply:
        with self._lock:
            self.calls.append(input)
        return Reply(self.handler(input))

    @property
    def last_user(self) -> str:
        return str(self.calls[-1][-1].content)


class ApiError(Exception):
    def __init__(self, code: int, message: str = "provider detail SECRET") -> None:
        super().__init__(message)
        self.code = code


def make_pdf(*pages: str, password: str | None = None) -> bytes:
    with pymupdf.open() as document:
        for text in pages:
            document.new_page().insert_text((72, 72), text)
        if password:
            return document.tobytes(
                encryption=pymupdf.PDF_ENCRYPT_AES_256,
                user_pw=password,
                owner_pw=password,
            )
        return document.tobytes()


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        llm_retry_base_seconds=0,
        global_batch_delay_seconds=0,
        manga_page_delay_seconds=0,
    )


@pytest.fixture
def model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def embeddings() -> FakeEmbeddings:
    return FakeEmbeddings()


def client_for(
    settings: Settings,
    model: FakeModel | None,
    embeddings: FakeEmbeddings,
    address: str = "127.0.0.1",
) -> TestClient:
    app = create_app(settings, model=model, embeddings=embeddings)
    return TestClient(app, base_url="http://localhost", client=(address, 50000))


@pytest.fixture
def client(
    settings: Settings, model: FakeModel, embeddings: FakeEmbeddings
) -> Iterator[TestClient]:
    with client_for(settings, model, embeddings) as value:
        yield value


def upload(
    client: TestClient,
    data: bytes,
    mode: str = "coding",
    name: str = "book.pdf",
    *,
    manga_engine: str = "local",
) -> Any:
    return client.post(
        "/api/upload",
        files={"file": (name, data, "application/pdf")},
        data={"book_type": mode, "manga_engine": manga_engine},
    )


def chat(client: TestClient, message: str, mode: str = "coding", **extra: Any) -> Any:
    if extra.get("history") and "document_id" not in extra:
        extra["document_id"] = client.get("/api/documents").json()[mode]["document_id"]
    return client.post("/api/chat", json={"message": message, "book_type": mode, **extra})
