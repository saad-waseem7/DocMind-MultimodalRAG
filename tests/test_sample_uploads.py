"""Opt-in smoke tests for the actual PDFs checked out via Git LFS."""

from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FakeEmbeddings, FakeModel, client_for

from config import Settings


@pytest.mark.sample_pdfs
@pytest.mark.parametrize(
    ("mode", "relative_path"),
    [
        ("coding", "Book/DeepLearningBook.pdf"),
        ("novel", "Novel/FrankensteinNovel.pdf"),
        ("manga", "Comic/Bleach.pdf"),
    ],
)
def test_sample_upload(settings: Settings, mode: str, relative_path: str) -> None:
    path = Path(__file__).resolve().parents[1] / relative_path
    model = FakeModel()
    with client_for(replace(settings, max_manga_pages=1), model, FakeEmbeddings()) as c:
        with path.open("rb") as pdf:
            response = c.post(
                "/api/upload",
                files={"file": (path.name, pdf, "application/pdf")},
                data={
                    "book_type": mode,
                    "expected": "empty",
                    "manga_engine": "gemini" if mode == "manga" else "local",
                },
            )
        assert response.status_code == 200, response.text
        doc = response.json()["document"]
        assert doc["filename"] == path.name
        assert doc["byte_count"] == path.stat().st_size
        assert doc["text_pages"] > 0
        assert c.get("/api/documents").json()[mode] == doc
        if mode == "manga":
            assert doc["processed_pages"] == len(model.calls) == 1
        else:
            assert doc["processed_pages"] == doc["page_count"]
            assert not model.calls
