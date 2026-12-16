"""Index reuse, cache lifecycle and concurrent search regressions."""

import threading
from dataclasses import replace
from typing import Any

import pytest
from conftest import FakeEmbeddings, FakeModel, chat, client_for, make_pdf, upload
from fastapi.testclient import TestClient

import local_embeddings
import pdf_extract
from config import Settings
from local_embeddings import LazyEmbeddings


def test_repeat_after_restart_skips_extraction_and_embedding(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    pdf = make_pdf("Keep my conversation", "", "Third page")
    with client_for(settings, None, FakeEmbeddings()) as client:
        original = upload(client, pdf).json()
        assert original["reused"] is False
    embeddings = FakeEmbeddings()
    embeddings.fail = True
    with client_for(settings, None, embeddings) as client:
        monkeypatch.setattr(
            pdf_extract, "read_pdf", lambda *a, **kw: pytest.fail("reparsed")
        )
        result = upload(client, pdf).json()
        assert result["reused"] is True
        assert result["document"] == original["document"]
        assert "Third page" in chat(client, "page 3").json()["answer"]
        assert not list((settings.data_dir / "tmp").iterdir())
        stale = client.post(
            "/api/upload", files={"file": ("book.pdf", pdf)}, data={"expected": "empty"}
        )
        assert stale.status_code == 409


def test_reuse_is_scoped_to_file_and_workspace(client: TestClient) -> None:
    pdf = make_pdf("original")
    doc = upload(client, pdf).json()["document_id"]
    novel = upload(client, pdf, "novel").json()
    assert not novel["reused"] and novel["document_id"] != doc
    renamed = upload(client, pdf, name="different.pdf").json()
    assert not renamed["reused"] and renamed["document"]["filename"] == "different.pdf"
    new = upload(client, make_pdf("modified"), name="different.pdf").json()
    assert not new["reused"]
    assert "modified" in chat(client, "page 1").json()["answer"]
    assert "original" in chat(client, "page 1", "novel").json()["answer"]


def test_reuse_respects_current_limits(settings: Settings) -> None:
    pdf = make_pdf("first", "second")
    with client_for(settings, None, FakeEmbeddings()) as c:
        assert upload(c, pdf).status_code == 200
    with client_for(replace(settings, max_pdf_pages=1), None, FakeEmbeddings()) as c:
        assert upload(c, pdf).status_code == 413


def test_protected_document_never_skips_authentication(client: TestClient) -> None:
    pdf = make_pdf("locked", password="unlock")
    files = {"file": ("book.pdf", pdf)}
    good = client.post("/api/upload", files=files, data={"password": "unlock"})
    assert good.status_code == 200
    assert upload(client, pdf).status_code == 422
    assert (
        client.post("/api/upload", files=files, data={"password": "bad"}).status_code == 422
    )


def test_reuse_does_not_repeat_paid_calls(client: TestClient, model: FakeModel) -> None:
    pdf = make_pdf("")
    first = upload(client, pdf, "manga", manga_engine="gemini").json()
    second = upload(client, pdf, "manga", manga_engine="gemini").json()
    assert second["reused"] and first["document_id"] == second["document_id"]
    assert len(model.calls) == 1


@pytest.mark.parametrize("damage", ["pages", "vectors"])
def test_damaged_index_rebuilt_even_on_identical_upload(
    client: TestClient,
    settings: Settings,
    damage: str,
) -> None:
    pdf = make_pdf("hello", "world")
    old = upload(client, pdf).json()["document_id"]
    assert "world" in chat(client, "page 2").json()["answer"]
    store = client.app.state.service.store
    if damage == "pages":
        (settings.data_dir / "documents" / f"{old}.json").write_text("{}")
        assert chat(client, "page 2").status_code == 503
    else:
        store._client.get_collection("doc_" + old).delete(ids=["0"])
    current = upload(client, pdf).json()
    assert not current["reused"] and current["document_id"] != old
    assert "world" in chat(client, "page 2").json()["answer"]
    assert old not in store._pages


def test_readers_cannot_mutate_cached_pages(client: TestClient) -> None:
    doc = upload(client, make_pdf("original")).json()["document_id"]
    store = client.app.state.service.store
    with store.lease("coding") as active:
        active.pages[1] = "edit"
    assert "original" in chat(client, "page 1").json()["answer"]
    client.delete(f"/api/documents/coding/{doc}")
    assert not store._pages


@pytest.mark.real_embeddings
def test_query_can_run_during_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = LazyEmbeddings()
    original = local_embeddings._encode
    started, release = threading.Event(), threading.Event()

    def paused(model: Any, rows: list[list[int]]) -> list[list[float]]:
        if len(rows) > 1:
            started.set()
            assert release.wait(10)
        return original(model, rows)

    monkeypatch.setattr(local_embeddings, "_encode", paused)
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=2) as pool:
        upload_task = pool.submit(engine.embed_documents, ["a", "b"])
        try:
            assert started.wait(30)
            query = pool.submit(engine.embed_query, "what about B?")
            assert len(query.result(timeout=5)) == 384
        finally:
            release.set()
        assert len(upload_task.result()) == 2


@pytest.mark.real_embeddings
def test_dynamic_padding_matches_original_model_and_order() -> None:
    import numpy as np
    from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

    texts = [
        "Short",
        "A much longer sentence about apples. " * 60,
        "αβγ",
        "One\nTwo",
        "東京",
    ]
    texts += [f"Passage {i} " + "word " * (30 - i) for i in range(25)]
    original = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])
    reference = original([t.replace("\n", " ") for t in texts])
    vectors = LazyEmbeddings().embed_documents(texts)
    np.testing.assert_allclose(vectors, reference, atol=1e-5)


def test_index_precision_override() -> None:
    assert Settings.from_env({"FAST_INDEXING": "1"}).fast_indexing
    assert not Settings.from_env({"FAST_INDEXING": "0"}).fast_indexing
    with pytest.raises(ValueError, match="FAST_INDEXING"):
        Settings.from_env({"FAST_INDEXING": "invalid"})


@pytest.mark.real_embeddings
def test_fast_index_retrieval_and_full_precision_query() -> None:
    import numpy as np

    pairs = [
        ("How do submarines dive?", "A submarine sinks by filling its ballast tanks."),
        (
            "How is bread baked?",
            "The baker kneads bread dough before baking it in the oven.",
        ),
        ("What is the capital of Japan?", "Tokyo is the capital city of Japan."),
        ("How do solar panels work?", "Solar panels convert sunlight into electricity."),
        ("How do bees make honey?", "Honeybees make honey from flower nectar."),
        ("Which planet has rings?", "Saturn is a gas giant surrounded by rings of ice."),
        ("Where do whales live?", "Whales swim in the world's oceans."),
        (
            "How do I reset my password?",
            "Click forgot password to get an email reset link.",
        ),
    ]
    texts = [text for _, text in pairs]
    fast = LazyEmbeddings(fast_indexing=True)
    original = LazyEmbeddings()
    vectors = np.asarray(fast.embed_documents(texts))
    assert fast._int8 is not None
    reference = np.asarray(original.embed_documents(texts))
    assert np.min(np.sum(reference * vectors, axis=1)) > 0.95
    for i, (query, _) in enumerate(pairs):
        embedding = fast.embed_query(query)
        np.testing.assert_allclose(embedding, original.embed_query(query), atol=1e-5)
        assert np.argmax(vectors @ embedding) == i


@pytest.mark.real_embeddings
def test_int8_failure_recovers_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fail(_: Any) -> None:
        nonlocal calls
        calls += 1
        raise OSError("unwritable cache")

    monkeypatch.setattr(local_embeddings, "_int8_session", fail)
    engine = LazyEmbeddings(fast_indexing=True)
    rows = ["example"] * 8
    for _ in range(2):
        assert len(engine.embed_documents(rows)) == 8
    assert calls == 1
