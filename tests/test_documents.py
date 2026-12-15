from __future__ import annotations

import json
import sys
import threading
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from conftest import (
    FakeEmbeddings,
    FakeModel,
    chat,
    client_for,
    make_pdf,
    upload,
)
from fastapi.testclient import TestClient

from config import Settings
from store import Chunk, DocumentStore


def collections(store: DocumentStore) -> set[str]:
    return {c.name for c in store._client.list_collections()}


def test_replacement_removes_every_trace(
    client: TestClient, model: FakeModel, settings: Settings
) -> None:
    upload(client, make_pdf("zebra alpha", "second old page"))
    upload(client, make_pdf("giraffe beta"), name="new.pdf")

    answer = chat(client, "what about zebra alpha?").json()
    assert "zebra" not in model.last_user.split("<question-")[0]
    assert "giraffe" in model.last_user
    assert answer["sources"] == [1]
    assert "does not exist" in chat(client, "page 2").json()["answer"]

    store = client.app.state.service.store  # type: ignore[attr-defined]
    assert len(collections(store)) == 1
    assert len(list((settings.data_dir / "documents").iterdir())) == 1


def test_modes_are_isolated(client: TestClient) -> None:
    upload(client, make_pdf("code text"), "coding")
    upload(client, make_pdf("story text"), "novel")
    assert "code text" in chat(client, "page 1", "coding").json()["answer"]
    assert "story text" in chat(client, "page 1", "novel").json()["answer"]
    assert chat(client, "page 1", "manga").status_code == 409


def test_failed_upload_keeps_previous_document(
    client: TestClient, embeddings: FakeEmbeddings, settings: Settings
) -> None:
    upload(client, make_pdf("keep me"))
    embeddings.fail = True
    assert upload(client, make_pdf("replacement")).status_code == 500
    assert upload(client, make_pdf("")).status_code == 422
    embeddings.fail = False
    assert "keep me" in chat(client, "page 1").json()["answer"]
    store = client.app.state.service.store  # type: ignore[attr-defined]
    assert len(collections(store)) == 1


def test_failure_at_the_switch_is_rolled_back(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    upload(client, make_pdf("keep me"))
    import store as store_module

    real = store_module._write_json

    def broken(path: Path, value: object) -> None:
        if path.parent.name == "active":
            raise OSError("disk full")
        real(path, value)

    monkeypatch.setattr(store_module, "_write_json", broken)
    assert upload(client, make_pdf("replacement")).status_code == 500
    assert "keep me" in chat(client, "page 1").json()["answer"]
    store = client.app.state.service.store  # type: ignore[attr-defined]
    assert len(collections(store)) == 1


def test_document_survives_restart_and_orphans_are_collected(
    settings: Settings,
) -> None:
    with client_for(settings, FakeModel(), FakeEmbeddings()) as c:
        upload(c, make_pdf("persistent"))
        store = c.app.state.service.store  # type: ignore[attr-defined]
        store._client.create_collection("doc_" + "0" * 32, embedding_function=None)
        store._client.create_collection("book_coding", embedding_function=None)
    with client_for(settings, FakeModel(), FakeEmbeddings()) as c:
        assert "persistent" in chat(c, "page 1").json()["answer"]
        names = collections(c.app.state.service.store)  # type: ignore[attr-defined]
        assert "doc_" + "0" * 32 not in names
        assert "book_coding" in names  # Data from older versions is left alone.


def test_second_process_is_refused(client: TestClient, settings: Settings) -> None:
    with pytest.raises(RuntimeError, match="one worker"):
        DocumentStore(settings.data_dir)


@pytest.mark.parametrize("damage", ["manifest", "pages", "collection"])
def test_corrupted_data_is_reported_and_repairable(
    client: TestClient, settings: Settings, damage: str
) -> None:
    document_id = upload(client, make_pdf("text")).json()["document_id"]
    if damage == "manifest":
        (settings.data_dir / "active" / "coding.json").write_text("{nope")
    elif damage == "pages":
        (settings.data_dir / "documents" / f"{document_id}.json").write_text("[1]")
    else:
        store = client.app.state.service.store  # type: ignore[attr-defined]
        store._client.delete_collection(f"doc_{document_id}")
    response = chat(client, "page 1")
    assert response.status_code == 503
    assert "Upload the document again" in response.json()["error"]
    assert upload(client, make_pdf("fresh")).status_code == 200
    assert "fresh" in chat(client, "page 1").json()["answer"]


def test_replaced_document_survives_until_readers_finish(
    client: TestClient,
) -> None:
    upload(client, make_pdf("old words"))
    store: DocumentStore = client.app.state.service.store  # type: ignore[attr-defined]
    with store.lease("coding") as old:
        assert old is not None
        upload(client, make_pdf("new words"))
        assert "old words" in old.pages[1]
        assert "old words" in old.search(FakeEmbeddings().embed_query("old"), 3)[0].text
        assert len(collections(store)) == 2
    assert len(collections(store)) == 1


def test_concurrent_upload_to_the_same_mode_is_rejected(
    client: TestClient, embeddings: FakeEmbeddings, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, release = threading.Event(), threading.Event()
    real = embeddings.embed_documents

    def slow(texts: list[str]) -> list[list[float]]:
        if any("first" in t for t in texts):
            started.set()
            assert release.wait(20)
        return real(texts)

    monkeypatch.setattr(embeddings, "embed_documents", slow)
    results: list[Any] = []
    thread = threading.Thread(
        target=lambda: results.append(upload(client, make_pdf("first")))
    )
    thread.start()
    assert started.wait(20)
    assert upload(client, make_pdf("second")).status_code == 409
    assert upload(client, make_pdf("other"), "novel").status_code == 200
    assert client.get("/api/health").status_code == 200
    release.set()
    thread.join(20)
    assert results[0].status_code == 200
    assert "first" in chat(client, "page 1").json()["answer"]


def test_queries_during_replacement_are_consistent(settings: Settings) -> None:
    with client_for(settings, FakeModel(), FakeEmbeddings()) as c:
        store: DocumentStore = c.app.state.service.store  # type: ignore[attr-defined]
        embed = FakeEmbeddings().embed_documents

        def put(tag: str) -> None:
            store.replace("coding", "a.pdf", 1, {1: tag}, [Chunk(1, tag)] * 3, embed)

        put("v0")
        errors: list[BaseException] = []
        stop = threading.Event()

        def read() -> None:
            try:
                while not stop.is_set():
                    with store.lease("coding") as document:
                        assert document is not None
                        found = document.search(embed(["v"])[0], 3)
                        assert {f.text for f in found} == {document.pages[1]}
            except BaseException as exc:
                errors.append(exc)

        readers = [threading.Thread(target=read) for _ in range(4)]
        for r in readers:
            r.start()
        for i in range(1, 15):
            put(f"v{i}")
        stop.set()
        for r in readers:
            r.join(20)
        assert not errors
        assert len(collections(store)) == 1
        manifest = json.loads((settings.data_dir / "active/coding.json").read_text())
        assert store._client.get_collection("doc_" + manifest["document_id"])


def test_large_documents_are_added_in_batches(settings: Settings) -> None:
    with client_for(replace(settings), FakeModel(), FakeEmbeddings()) as c:
        store: DocumentStore = c.app.state.service.store  # type: ignore[attr-defined]
        chunks = [Chunk(1, f"chunk {i}") for i in range(6000)]
        store.replace(
            "coding", "a.pdf", 1, {1: "x"}, chunks, FakeEmbeddings().embed_documents
        )
        with store.lease("coding") as document:
            assert document is not None
            assert len(document.search([1.0] * 256, 12)) == 12


def test_replaced_vector_indexes_are_removed_from_disk(
    client: TestClient, settings: Settings
) -> None:
    store: DocumentStore = client.app.state.service.store  # type: ignore[attr-defined]
    embed = FakeEmbeddings().embed_documents
    chunks = [Chunk(1, f"chunk {i}") for i in range(2000)]  # Large enough to flush.

    def index_directories() -> int:
        return sum(p.is_dir() for p in (settings.data_dir / "chroma").iterdir())

    for _ in range(4):
        store.replace("coding", "a.pdf", 1, {1: "x"}, chunks, embed)
    if sys.platform == "win32":
        # Windows cannot delete index files while Chroma still maps them, so they wait
        # for a later sweep (next replacement or start). Only the live one is guaranteed.
        assert 1 <= index_directories() <= 4
    else:
        assert index_directories() == 1


@pytest.mark.parametrize("junk", [b"\xff\xfe\x00junk", b"{nope"])
def test_damaged_manifest_does_not_stop_startup(settings: Settings, junk: bytes) -> None:
    (settings.data_dir / "active").mkdir(parents=True)
    (settings.data_dir / "active" / "novel.json").write_bytes(junk)
    with client_for(settings, FakeModel(), FakeEmbeddings()) as c:
        assert chat(c, "page 1", "novel").status_code == 503
        assert upload(c, make_pdf("fine")).status_code == 200
