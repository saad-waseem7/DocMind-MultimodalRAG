"""Upload real PDF structures through the API with isolated temporary stores."""

from dataclasses import replace
from pathlib import Path

import pymupdf
import pytest
from conftest import FakeEmbeddings, FakeModel, chat, client_for, make_pdf, upload
from fastapi.testclient import TestClient

import pdf_extract
from config import Settings
from errors import AppError


def scanned_pdf(*, mixed: bool = False, copies: int = 1) -> bytes:
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=280)
        page.insert_text((45, 110), "Orchard harvest", fontsize=38)
        image = page.get_pixmap(dpi=150).tobytes()
    with pymupdf.open() as doc:
        if mixed:
            doc.new_page().insert_text((50, 75), "Introduction")
            doc.new_page()
        for _ in range(copies):
            page = doc.new_page(width=500, height=360)
            page.insert_image(pymupdf.Rect(0, 40, 500, 320), stream=image)
            if mixed:
                page.insert_text((50, 30), "Native heading")
        return doc.tobytes()


@pytest.mark.parametrize(
    ("mode", "engine"),
    [("coding", "local"), ("novel", "local"), ("manga", "local"), ("manga", "gemini")],
)
def test_password_upload(
    mode: str,
    engine: str,
    client: TestClient,
    settings: Settings,
    model: FakeModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "open my file!"
    pdf = make_pdf("Private orchard", password=secret)
    old = upload(client, make_pdf("Existing text"), mode).json()["document_id"]
    model.calls.clear()
    original = pdf_extract.subprocess.run

    def check_worker(args, **kwargs):
        assert secret not in str(args) and secret not in str(kwargs["env"])
        return original(args, **kwargs)

    monkeypatch.setattr(pdf_extract.subprocess, "run", check_worker)

    def attempt(password: str):
        return client.post(
            "/api/upload",
            files={"file": ("A.PDF", pdf, "application/octet-stream")},
            data={
                "book_type": mode,
                "expected": old,
                "password": password,
                "manga_engine": engine,
            },
        )

    for password in ("", "wrong", "a" * 257):
        response = attempt(password)
        assert response.status_code == 422
        assert "password" in response.json()["error"].lower()
        assert client.get("/api/documents").json()[mode]["document_id"] == old
        assert not list((settings.data_dir / "tmp").iterdir())
        assert not model.calls
    result = attempt(secret)
    assert result.status_code == 200, result.text
    assert secret not in result.text
    assert secret not in str(model.calls)
    assert not list((settings.data_dir / "tmp").iterdir())
    for path in settings.data_dir.rglob("*.json"):
        assert secret not in path.read_text()
    if engine == "gemini":
        assert len(model.calls) == 1
    else:
        assert "Private orchard" in chat(client, "page 1", mode).json()["answer"]


def test_scans_without_language_data_preserve_previous(client: TestClient) -> None:
    old = upload(client, make_pdf("original")).json()["document"]
    response = upload(client, scanned_pdf())
    assert response.status_code == 422
    assert "enable local OCR" in response.json()["error"]
    forced = client.post(
        "/api/upload", files={"file": ("scan.pdf", scanned_pdf())}, data={"force_ocr": True}
    )
    assert forced.status_code == 422
    assert client.get("/api/documents").json()["coding"] == old
    partial = upload(client, scanned_pdf(mixed=True)).json()
    assert "Local OCR is off" in partial["message"]
    assert "Native heading" in chat(client, "page 3").json()["answer"]


def test_bom_repaired_xref_and_unicode_filename(client: TestClient) -> None:
    data = b"\xef\xbb\xbf" + make_pdf("A repaired document").split(b"startxref")[0]
    response = upload(client, data, name="résumé 版本.PDF")
    assert response.status_code == 200, response.text
    assert response.json()["document"]["filename"] == "résumé 版本.PDF"
    assert "repaired document" in chat(client, "page 1").json()["answer"]


def test_rotated_multilingual_text(client: TestClient) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((40, 80), "東京大学", fontname="japan")
        page.set_rotation(90)
        result = upload(client, doc.tobytes())
    assert result.status_code == 200
    assert "東京大学" in chat(client, "page 1").json()["answer"]


def test_ocr_configuration(tmp_path: Path) -> None:
    config = {"TESSDATA_PREFIX": str(tmp_path), "OCR_LANGUAGE": "eng+fra"}
    (tmp_path / "eng.traineddata").touch()
    with pytest.raises(ValueError, match="TESSDATA_PREFIX"):
        Settings.from_env(config)
    (tmp_path / "fra.traineddata").touch()
    assert Settings.from_env(config).ocr_language == "eng+fra"
    with pytest.raises(ValueError, match="OCR_LANGUAGE"):
        Settings.from_env({**config, "OCR_LANGUAGE": "../eng"})


@pytest.mark.local_ocr
def test_mixed_scan_search_and_quote(settings: Settings) -> None:
    local = replace(settings, tessdata=Settings.from_env().tessdata)
    assert local.tessdata
    with client_for(local, None, FakeEmbeddings()) as c:
        result = upload(c, scanned_pdf(mixed=True))
        assert result.status_code == 200, result.text
        info = result.json()["document"]
        assert info["text_pages"] == 2 and info["page_count"] == 3
        assert info["extraction"] == "text+ocr"
        root = "/api/documents/coding/" + info["document_id"]
        assert c.get(root + "/pages/2").json()["text"] == ""
        text = c.get(root + "/pages/3").json()["text"]
        assert text.count("Native heading") == 1
        assert "Orchard harvest" in text
        hits = c.post(root + "/search", json={"term": "harvest"}).json()["matches"]
        assert [hit["page"] for hit in hits] == [3]
        assert "Orchard harvest" in chat(c, "page 3").json()["answer"]


@pytest.mark.local_ocr
def test_scan_batch_limits_and_progress(tmp_path: Path) -> None:
    settings = Settings.from_env()
    assert settings.tessdata
    path = tmp_path / "long.pdf"
    path.write_bytes(scanned_pdf(copies=9))
    updates = []
    result = pdf_extract.read_pdf(
        path, settings, progress=lambda i, n: updates.append((i, n))
    )
    assert updates == [(8, 9)]
    assert result.ocr_pages == len(result.pages) == 9
    assert all("Orchard harvest" in text for text in result.pages.values())
    limit = sum(map(len, result.pages.values())) - 1
    with pytest.raises(AppError, match="too much text") as exc:
        pdf_extract.read_pdf(path, replace(settings, max_document_chars=limit))
    assert exc.value.status_code == 413


@pytest.mark.local_ocr
def test_ocr_override_for_hidden_text_layer(tmp_path: Path) -> None:
    settings = Settings.from_env()
    path = tmp_path / "bad-layer.pdf"
    with pymupdf.open(stream=scanned_pdf()) as doc:
        doc[0].insert_text((20, 20), ("wrong " * 10 + "\n") * 8, render_mode=3)
        doc.save(path)
    assert "wrong" in pdf_extract.read_pdf(path, settings).pages[1]
    result = pdf_extract.read_pdf(path, settings, force_ocr=True)
    assert "Orchard harvest" in result.pages[1] and "wrong" not in result.pages[1]


@pytest.mark.local_ocr
def test_scan_rotation_in_either_direction(tmp_path: Path) -> None:
    settings = Settings.from_env()
    path = tmp_path / "turned.pdf"
    with pymupdf.open(stream=scanned_pdf()) as scan, pymupdf.open() as doc:
        doc.insert_pdf(scan)
        doc[0].set_rotation(90)
        # The rotation on the second page is necessary for an upright display.
        page = doc.new_page(width=360, height=500)
        page.show_pdf_page(page.rect, scan, 0, rotate=90)
        page.set_rotation(90)
        doc.save(path)
    before = path.read_bytes()
    result = pdf_extract.read_pdf(path, settings)
    assert result.pages == {1: "Orchard harvest", 2: "Orchard harvest"}
    assert path.read_bytes() == before


def test_form_values_and_compressed_objects(client: TestClient) -> None:
    with pymupdf.open() as doc:
        page = doc.new_page()
        field = pymupdf.Widget()
        field.field_name = "Location"
        field.field_type = pymupdf.PDF_WIDGET_TYPE_TEXT
        field.field_value = "Green Orchard"
        field.rect = pymupdf.Rect(60, 70, 350, 130)
        page.add_widget(field)
        result = upload(client, doc.tobytes(deflate=True, use_objstms=1))
    assert result.status_code == 200
    assert "Green Orchard" in chat(client, "page 1").json()["answer"]


def test_overall_ocr_deadline(settings: Settings, tmp_path: Path) -> None:
    path = tmp_path / "test.pdf"
    path.write_bytes(make_pdf("Readable"))
    with pytest.raises(AppError, match="too long"):
        pdf_extract.read_pdf(
            path, replace(settings, tessdata=tmp_path, ocr_timeout_seconds=0)
        )


def test_ocr_failure_keeps_native_pages(settings: Settings, tmp_path: Path) -> None:
    # No model in this directory. The worker should preserve the selectable heading.
    local = replace(settings, tessdata=tmp_path)
    with client_for(local, None, FakeEmbeddings()) as c:
        result = upload(c, scanned_pdf(mixed=True))
        assert result.status_code == 200, result.text
        assert "could not be read on pages 3" in result.json()["message"]
        assert "Native heading" in chat(c, "page 3").json()["answer"]


def test_default_comic_is_local_and_cache_is_per_engine(
    client: TestClient, model: FakeModel
) -> None:
    pdf = make_pdf("Hello there")
    files = {"file": ("comic.pdf", pdf)}
    first = client.post("/api/upload", files=files, data={"book_type": "manga"}).json()
    assert first["document"]["extraction"] == "text"
    assert upload(client, pdf, "manga", "comic.pdf").json()["reused"]
    assert not model.calls
    remote = upload(client, pdf, "manga", "comic.pdf", manga_engine="gemini").json()
    assert remote["document_id"] != first["document_id"]
    assert len(model.calls) == 1
    again = upload(client, pdf, "manga", "comic.pdf").json()
    assert not again["reused"]
    assert len(model.calls) == 1


@pytest.mark.local_ocr
def test_local_comic_reads_bubble_past_gemini_limit(settings: Settings) -> None:
    local = replace(settings, tessdata=Settings.from_env().tessdata, max_manga_pages=1)
    assert local.tessdata
    with pymupdf.open() as doc:
        page = doc.new_page(width=420, height=500)
        page.draw_oval((45, 75, 365, 230))
        page.insert_text((105, 145), "ORCHARD HARVEST", fontsize=18)
        image = page.get_pixmap(dpi=200).tobytes()
    with pymupdf.open(stream=make_pdf(*[f"Intro {i}" for i in range(16)])) as doc:
        page = doc.new_page(width=420, height=500)
        page.insert_image(page.rect, stream=image)
        pdf = doc.tobytes()
    with client_for(local, None, FakeEmbeddings()) as c:
        result = c.post(
            "/api/upload", files={"file": ("comic.pdf", pdf)}, data={"book_type": "manga"}
        )
        assert result.status_code == 200, result.text
        info = result.json()["document"]
        assert info["processed_pages"] == info["text_pages"] == 17
        assert info["extraction"] == "comic-ocr"
        assert "Intro 8" in chat(c, "page 9", "manga").json()["answer"]
        assert "HARVEST" in chat(c, "page 17", "manga").json()["answer"]
        root = "/api/documents/manga/" + info["document_id"]
        hits = c.post(root + "/search", json={"term": "orchard"}).json()["matches"]
        assert [hit["page"] for hit in hits] == [17]


def test_comic_batch_order_progress_and_character_limit(
    settings: Settings, tmp_path: Path
) -> None:
    path = tmp_path / "comic.pdf"
    pages = [f"Chapter {i}" for i in range(1, 18)]
    path.write_bytes(make_pdf(*pages))
    updates = []
    local = replace(settings, tessdata=tmp_path)
    result = pdf_extract.read_comic(
        path, local, password="", progress=lambda i, n: updates.append((i, n))
    )
    assert list(result.pages.values()) == pages
    assert updates == [(0, 17), (8, 17), (16, 17), (17, 17)]
    with pytest.raises(AppError, match="too much text"):
        pdf_extract.read_comic(
            path,
            replace(local, max_document_chars=100),
            password="",
            progress=lambda i, n: None,
        )
