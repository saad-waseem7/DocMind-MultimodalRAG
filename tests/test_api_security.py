from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from conftest import FakeEmbeddings, FakeModel, chat, client_for, make_pdf, upload
from fastapi.testclient import TestClient

from config import Settings


@pytest.mark.parametrize(
    ("data", "name", "status"),
    [
        (b"plain text", "a.pdf", 415),
        (b"", "a.pdf", 415),
        (make_pdf("x"), "a.exe", 415),
        (b"%PDF-1.7\ngarbage", "a.pdf", 400),
        (make_pdf("secret", password="pw"), "a.pdf", 422),
        (make_pdf(""), "a.pdf", 422),
    ],
)
def test_bad_uploads(client: TestClient, data: bytes, name: str, status: int) -> None:
    response = upload(client, data, name=name)
    assert response.status_code == status, response.text
    assert set(response.json()) == {"error"}
    assert client.get("/api/documents").json()["coding"] is None


def test_lfs_placeholder_explains_recovery_and_allows_retry(
    client: TestClient, settings: Settings
) -> None:
    name = "DeepLearningBook.pdf"
    placeholder = (
        b"version https://git-lfs.github.com/spec/v1\n"
        b"oid sha256:" + b"a" * 64 + b"\nsize 19284030\n"
    )
    assert upload(client, make_pdf("existing book")).status_code == 200
    rejected = upload(client, placeholder, name=name)
    assert rejected.status_code == 415
    assert "git lfs pull" in rejected.json()["error"]
    assert "existing book" in chat(client, "page 1").json()["answer"]
    assert not list((settings.data_dir / "tmp").iterdir())

    retry = upload(client, make_pdf("actual PDF"), name=name)
    assert retry.status_code == 200
    assert "actual PDF" in chat(client, "page 1").json()["answer"]


@pytest.mark.parametrize(
    "name", ["../../escape.pdf", "/etc/cron.d/escape.pdf", "..\\..\\escape.pdf"]
)
def test_malicious_filenames_never_reach_the_filesystem(
    client: TestClient, settings: Settings, tmp_path: Path, name: str
) -> None:
    response = upload(client, make_pdf("hello"), name=name)
    assert response.status_code == 200
    assert client.get("/api/documents").json()["coding"]["filename"] == "escape.pdf"
    assert not list(tmp_path.parent.rglob("escape.pdf"))
    assert not list((settings.data_dir / "tmp").iterdir())


@pytest.mark.parametrize(
    ("limits", "data"),
    [
        ({"max_upload_bytes": 100}, make_pdf("big")),
        ({"max_pdf_pages": 1}, make_pdf("one", "two")),
        ({"max_document_chars": 1000}, make_pdf(*["word " * 15] * 30)),
    ],
)
def test_resource_limits(settings: Settings, limits: dict[str, int], data: bytes) -> None:
    with client_for(replace(settings, **limits), FakeModel(), FakeEmbeddings()) as c:
        assert upload(c, data).status_code == 413


def test_oversized_body_without_content_length(settings: Settings) -> None:
    small = replace(settings, max_json_bytes=200)
    with client_for(small, FakeModel(), FakeEmbeddings()) as c:
        response = c.post(
            "/api/chat",
            content=iter([b'{"message":"', b"a" * 500, b'"}']),
            headers={"content-type": "application/json"},
        )
        assert response.status_code == 413
        assert chat(c, "a" * 500).status_code == 413


@pytest.mark.parametrize(
    "body",
    [
        {"message": ""},
        {"message": "   "},
        {"message": "a" * 4001},
        {"message": 5},
        {"message": "q", "book_type": "../../x"},
        {"message": "q", "book_type": "poetry"},
        {"message": "q", "extra": 1},
        {"message": "q", "history": [{"role": "system", "content": "x"}]},
        {"message": "q", "history": [{"role": "user", "content": "a" * 20001}]},
        {"message": "q", "history": [{"role": "user", "content": "x"}] * 21},
    ],
)
def test_invalid_chat_payloads(client: TestClient, body: dict[str, object]) -> None:
    response = client.post("/api/chat", json=body)
    assert response.status_code == 422
    assert response.json()["error"].startswith("Invalid request.")


def test_invalid_mode_on_upload(client: TestClient) -> None:
    assert upload(client, make_pdf("x"), mode="../chroma").status_code == 422


def test_host_and_origin_checks(client: TestClient) -> None:
    assert client.get("/api/health", headers={"host": "evil.test"}).status_code == 400
    blocked = client.post(
        "/api/upload",
        headers={"origin": "https://evil.test"},
        files={"file": ("a.pdf", make_pdf("x"))},
    )
    assert blocked.status_code == 403
    allowed = client.post(
        "/api/chat", json={"message": "q"}, headers={"origin": "http://localhost"}
    )
    assert allowed.status_code == 409
    preflight = client.options("/api/chat", headers={"origin": "https://evil.test"})
    assert "access-control-allow-origin" not in preflight.headers


def test_remote_clients_need_a_token(settings: Settings) -> None:
    with client_for(settings, FakeModel(), FakeEmbeddings(), "10.0.0.5") as c:
        assert c.get("/api/documents").status_code == 403
        assert c.get("/api/health").status_code == 200


def test_token_authentication(settings: Settings) -> None:
    secured = replace(settings, auth_token="t" * 32)
    with client_for(secured, FakeModel(), FakeEmbeddings(), "10.0.0.5") as c:
        assert c.get("/api/documents").status_code == 401
        wrong = {"authorization": "Bearer " + "x" * 32}
        assert c.get("/api/documents", headers=wrong).status_code == 401
        right = {"authorization": "Bearer " + "t" * 32}
        assert c.get("/api/documents", headers=right).status_code == 200


def test_network_exposure_requires_a_token() -> None:
    with pytest.raises(ValueError, match="APP_AUTH_TOKEN"):
        Settings(host="0.0.0.0").validate_exposure()
    Settings().validate_exposure()
    with pytest.raises(ValueError, match="at least"):
        Settings.from_env({"APP_AUTH_TOKEN": "short"})
    with pytest.raises(ValueError, match="between"):
        Settings.from_env({"LLM_MAX_ATTEMPTS": "0"})
    assert "k3y" not in repr(Settings.from_env({"GEMINI_API_KEY": "k3y"}))


def test_internal_errors_do_not_leak(
    client: TestClient, embeddings: FakeEmbeddings, caplog: pytest.LogCaptureFixture
) -> None:
    embeddings.fail = True
    response = upload(client, make_pdf("x"))
    assert response.status_code == 500
    assert response.json() == {"error": "Internal server error."}
    assert "secret internal detail" not in caplog.text


def test_security_headers_and_static_files(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert "unsafe-inline" not in page.headers["content-security-policy"]
    assert page.headers["cache-control"] == "no-store"
    assert client.get("/docs").status_code == 404
    assert client.get("/../backend/main.py").status_code == 404


def test_static_types_do_not_depend_on_the_system(client: TestClient) -> None:
    assert client.get("/app.js").headers["content-type"].startswith("text/javascript")
    assert client.get("/style.css").headers["content-type"].startswith("text/css")
