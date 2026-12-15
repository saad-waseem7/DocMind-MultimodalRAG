"""Regression tests for document-bound operations, OCR and retrieval."""

from __future__ import annotations

import threading
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest
from conftest import FakeEmbeddings, FakeModel, chat, client_for, make_pdf, upload
from fastapi.testclient import TestClient

import pdf_extract
from config import Settings
from llm import LLMClient, LLMError
from retrieval import matches, select_chunks
from store import Chunk


def test_stale_tab_cannot_access_replacement(client: TestClient, model: FakeModel) -> None:
    old = upload(client, make_pdf("previous secret")).json()["document_id"]
    new = upload(client, make_pdf("current document")).json()["document_id"]
    root = f"/api/documents/coding/{old}"
    history = [{"role": "user", "content": "old private turn"}]
    for response in [
        client.get(root + "/pages/1"),
        client.post(root + "/search", json={"term": "current"}),
        client.delete(root),
        chat(client, "follow up", document_id=old, history=history),
        chat(client, "follow up", document_id=None, history=history),
        client.post(
            "/api/upload",
            files={"file": ("wrong.pdf", make_pdf("third"))},
            data={"expected": old},
        ),
    ]:
        assert response.status_code == 409
        assert "current document" not in response.text
    assert not model.calls
    assert "current document" in chat(client, "page 1", document_id=new).json()["answer"]


def test_chat_is_stateless_between_tabs(client: TestClient, model: FakeModel) -> None:
    doc = upload(client, make_pdf("bananas")).json()["document_id"]
    chat(
        client,
        "continue",
        document_id=doc,
        history=[{"role": "user", "content": "tab one only"}],
    )
    assert "tab one only" in model.last_user
    chat(client, "continue", document_id=doc)
    assert "tab one only" not in model.last_user
    upload(client, make_pdf("novel"), "novel")
    assert chat(client, "page 1", "novel", document_id=doc).status_code == 409


def test_library_reader_search_and_deletion(settings: Settings) -> None:
    with client_for(settings, None, FakeEmbeddings()) as client:
        pdf = make_pdf("ORCHARD", "", "an orchard again")
        doc = upload(client, pdf).json()["document"]
        assert doc["byte_count"] == len(pdf)
        assert doc["text_pages"] == 2 and doc["processed_pages"] == 3
        assert doc["warnings"]
        root = "/api/documents/coding/" + doc["document_id"]
        assert client.get(root + "/pages/1").json()["text"] == "ORCHARD"
        assert client.get(root + "/pages/2").json()["text"] == ""
        assert client.get(root + "/pages/4").status_code == 404
        hits = client.post(root + "/search", json={"term": "orchard"}).json()["matches"]
        assert [h["page"] for h in hits] == [1, 3]
        assert client.post(root + "/search", json={"term": " "}).status_code == 422
    with client_for(settings, None, FakeEmbeddings()) as client:
        assert client.get("/api/documents").json()["coding"] == doc
        store = client.app.state.service.store
        with store.lease("coding") as reading:
            assert client.delete(root).status_code == 200
            assert reading.pages[1] == "ORCHARD"
            assert client.get(root + "/pages/1").status_code == 409
        assert not store._client.list_collections()
    with client_for(settings, None, FakeEmbeddings()) as client:
        assert client.get("/api/documents").json()["coding"] is None


def test_progress_and_guard_at_commit(
    client: TestClient, embeddings: FakeEmbeddings, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = upload(client, make_pdf("first")).json()["document_id"]
    started, release = threading.Event(), threading.Event()
    original = embeddings.embed_documents

    def slow(texts: list[str]) -> list[list[float]]:
        started.set()
        assert release.wait(10)
        return original(texts)

    monkeypatch.setattr(embeddings, "embed_documents", slow)
    statuses = []

    def replace_pdf() -> None:
        statuses.append(
            client.post(
                "/api/upload",
                files={"file": ("new.pdf", make_pdf("second"))},
                data={"expected": old},
            ).status_code
        )

    task = threading.Thread(target=replace_pdf)
    task.start()
    try:
        assert started.wait(10)
        assert "Indexing" in client.get("/api/progress/coding").json()["stage"]
        assert client.delete("/api/documents/coding/" + old).status_code == 200
    finally:
        release.set()
        task.join(10)
    assert statuses == [409]
    assert not client.get("/api/progress/coding").json()["stage"]
    assert client.get("/api/documents").json()["coding"] is None


@pytest.mark.parametrize("question", ["why apples?", "Summarize the whole book"])
def test_only_supplied_page_markers_become_citations(
    client: TestClient, model: FakeModel, question: str
) -> None:
    upload(client, make_pdf("apples", ""))
    model.handler = lambda _: "Apples [p. 1] [p. 2] [p. 99]"
    data = chat(client, question).json()
    assert data["cited_pages"] == [1]
    assert data["answer"].count("[unverified page]") == 2


def test_hybrid_exact_match_rescues_missing_vectors() -> None:
    pages = {1: "general discussion", 2: "ID ERR_7039. See paper."}
    semantic = [Chunk(1, pages[1])]
    assert select_chunks(pages, semantic, "Explain ERR_7039", 1)[0].page == 2
    assert select_chunks(pages, semantic, 'Find "See paper"', 1)[0].page == 2
    assert select_chunks(pages, semantic, "ordinary question", 1) == semantic
    assert not matches(pages, ".+")
    assert len(matches(dict.fromkeys(range(1, 1000), "Hello"), "hello")) == 50


def test_truncated_model_output_is_not_success(
    settings: Settings, model: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        model,
        "invoke",
        lambda _: SimpleNamespace(
            content="unfinished", response_metadata={"finish_reason": "MAX_TOKENS"}
        ),
    )
    with pytest.raises(LLMError, match="cut"):
        LLMClient(model, settings).generate("rules", "question")


def test_private_endpoints_and_headers(client: TestClient, settings: Settings) -> None:
    for origin in ("http://[", "https://localhost", "http://localhost/path", "null"):
        assert client.post("/api/chat", headers={"origin": origin}).status_code == 403
    assert client.get("/", headers={"host": "other@localhost"}).status_code == 400
    assert "https:" not in client.get("/").headers["content-security-policy"]
    with client_for(
        replace(settings, data_dir=settings.data_dir / "other", auth_token="x" * 28),
        None,
        FakeEmbeddings(),
    ) as other:
        for url in ("/api/settings", "/api/progress/coding", "/api/documents"):
            assert other.get(url).status_code == 401


def test_pdf_worker_credential_boundary(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, settings: Settings
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "private")
    monkeypatch.setenv("APP_AUTH_TOKEN", "private")
    original = pdf_extract.subprocess.run

    def inspect_env(*args, **kwargs):
        assert not {"GEMINI_API_KEY", "APP_AUTH_TOKEN"} & kwargs["env"].keys()
        return original(*args, **kwargs)

    monkeypatch.setattr(pdf_extract.subprocess, "run", inspect_env)
    file = tmp_path / "sample.pdf"
    file.write_bytes(make_pdf("hello"))
    assert pdf_extract.extract_pages(file, settings) == (1, {1: "hello"})


@pytest.mark.local_ocr
def test_real_image_only_english_scan(tmp_path: Path) -> None:
    settings = Settings.from_env()
    assert settings.tessdata, "Run sh scripts/setup-ocr.sh or set TESSDATA_PREFIX"
    path = tmp_path / "scan.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 200), "The orchard in spring", fontsize=34)
        png = page.get_pixmap().tobytes("png")
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_image(page.rect, stream=png)
        doc.save(path)
    assert pdf_extract.extract_pages(path, replace(settings, tessdata=None))[1][1] == ""
    assert "The orchard in spring" in pdf_extract.extract_pages(path, settings)[1][1]


@pytest.mark.parametrize("part", ["active", "documents"])
def test_swapped_workspace_files_fail_closed(
    client: TestClient, settings: Settings, part: str
) -> None:
    coding = upload(client, make_pdf("my code")).json()["document_id"]
    novel = upload(client, make_pdf("private story"), "novel").json()["document_id"]
    source, target = ("novel", "coding") if part == "active" else (novel, coding)
    folder = settings.data_dir / part
    (folder / f"{target}.json").write_bytes((folder / f"{source}.json").read_bytes())
    response = chat(client, "page 1")
    assert response.status_code == 503 and "private story" not in response.text
    assert "private story" in chat(client, "page 1", "novel").json()["answer"]


def test_single_sample_does_not_cite_omitted_sections(
    settings: Settings, model: FakeModel
) -> None:
    small = replace(
        settings,
        max_global_batches=1,
        global_batch_chars=1000,
        global_batch_chars_ceiling=1000,
    )
    model.handler = lambda _: "See [p. 1] and [p. 3]"
    with client_for(small, model, FakeEmbeddings()) as c:
        upload(c, make_pdf(*[("sample " * 10 + "\n") * 10] * 3))
        data = chat(c, "Summarize the whole document").json()
        assert data["cited_pages"] == [1]
        assert "Coverage note" in data["answer"]
