"""Run the complete browser flow on loopback, with real embeddings and no Gemini API."""

from __future__ import annotations

import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from conftest import FakeModel, make_pdf

from config import Settings
from main import create_app


@pytest.mark.browser
def test_browser_workspace(settings: Settings, tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node, "Install Node and run npm ci"
    script = Path(__file__).parent / "frontend" / "browser.mjs"
    model = FakeModel()
    model.handler = lambda _: "The orchard blooms in spring. [p. 2]"
    pdf = tmp_path / "orchard.pdf"
    pdf.write_bytes(
        make_pdf("Chapter One\nA walk along the river.", "The orchard blooms in spring.")
    )
    locked = tmp_path / "protected.pdf"
    locked.write_bytes(make_pdf("Readable after unlock", password="sample password"))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        config = uvicorn.Config(
            create_app(settings, model=model), proxy_headers=False, log_level="warning"
        )
        server = uvicorn.Server(config)
        thread = threading.Thread(
            target=server.run, kwargs={"sockets": [listener]}, daemon=True
        )
        thread.start()
        try:
            deadline = time.monotonic() + 20
            while not server.started and thread.is_alive() and time.monotonic() < deadline:
                time.sleep(0.05)
            assert server.started
            subprocess.run(
                [node, str(script), url, str(pdf), str(locked)], timeout=180, check=True
            )
            assert len(model.calls) == 2
            assert "orchard" in str(model.calls[0][-1].content)
            assert "Chapter One" in model.last_user
        finally:
            server.should_exit = True
            thread.join(timeout=15)
        assert not thread.is_alive()
