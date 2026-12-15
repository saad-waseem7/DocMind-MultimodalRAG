"""Fetch every CDN asset referenced by the frontend and verify its integrity hash."""

from __future__ import annotations

import base64
import hashlib
import re
import sys
import urllib.request
from pathlib import Path

INDEX = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
TAG = re.compile(r'"(https://cdn\.jsdelivr\.net/[^"]+)"\s+integrity="sha384-([^"]+)"')


def main() -> int:
    assets = TAG.findall(INDEX.read_text(encoding="utf-8"))
    failures = 0
    for url, expected in assets:
        with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310
            digest = hashlib.sha384(response.read()).digest()
        ok = base64.b64encode(digest).decode() == expected
        failures += not ok
        print("ok  " if ok else "FAIL", url)
    return 1 if failures or not assets else 0


if __name__ == "__main__":
    sys.exit(main())
