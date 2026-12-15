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
