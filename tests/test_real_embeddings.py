"""Run with: pytest -m real_embeddings (downloads the model, needs no credentials)."""

from __future__ import annotations

import pytest

from rag_engine import LazyEmbeddings


@pytest.mark.real_embeddings
def test_real_model_ranks_related_text_higher() -> None:
    model = LazyEmbeddings()
    query = model.embed_query("How does a submarine dive?")
    related, unrelated = model.embed_documents(
        ["Submarines sink by flooding ballast tanks.", "Bake the cake for an hour."]
    )
    assert len(query) == 384

    def dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b, strict=True))

    assert dot(query, related) > dot(query, unrelated)


@pytest.mark.real_embeddings
def test_identifier_recall_with_real_vector_candidates() -> None:
    """Measure recall@1 when the only identifier is beyond MiniLM's token window."""
    from retrieval import select_chunks
    from store import Chunk

    model = LazyEmbeddings()
    pages = {
        1: "Look up support ticket numbers and incident IDs here.",
        2: "Abstract " * 300 + "ERR_4158",
        3: "Abstract " * 300 + "ERR_8032",
        4: "Abstract " * 300 + "ERR_5014",
    }
    vectors = model.embed_documents(list(pages.values()))
    semantic_hits = hybrid_hits = 0
    for page in (2, 3, 4):
        question = "Where is support ticket " + pages[page].split()[-1] + "?"
        query = model.embed_query(question)
        scores = [sum(x * y for x, y in zip(v, query, strict=True)) for v in vectors]
        best = 1 + scores.index(max(scores))
        semantic_hits += best == page
        ranked = select_chunks(pages, [Chunk(best, pages[best])], question, 1)
        hybrid_hits += ranked[0].page == page
    assert hybrid_hits == 3
    assert hybrid_hits > semantic_hits
