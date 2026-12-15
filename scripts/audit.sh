#!/usr/bin/env sh
# pip-audit with a short, reviewed ignore list. Re-check these whenever pins change.
#
# chromadb 1.5.9 (latest release, no fixed version): all four advisories are in the
#   ChromaDB HTTP server and its auth providers. DocMind only uses the in-process
#   PersistentClient and never starts that server. Do not expose a Chroma server.
# orjson 3.13.0 (latest release, pulled in by dependencies, no fixed version on PyPI):
#   memory-safety bugs in dumps()/loads(). DocMind does not call orjson itself; whether a
#   dependency passes attacker-controlled data to it has NOT been verified.
#
# torch is left out: the CPU wheel (x.y.z+cpu) is not on PyPI, so pip-audit cannot check it.
# Its advisories are therefore NOT covered here; keep it current by hand.
set -eu
frozen=$(mktemp)
trap 'rm -f "$frozen"' EXIT
pip freeze --exclude torch > "$frozen"
pip-audit --no-deps --disable-pip -r "$frozen" \
  --ignore-vuln PYSEC-2026-311 \
  --ignore-vuln PYSEC-2026-3813 \
  --ignore-vuln PYSEC-2026-3814 \
  --ignore-vuln PYSEC-2026-3815 \
  --ignore-vuln PYSEC-2026-4403 \
  --ignore-vuln PYSEC-2026-4404 \
  --ignore-vuln PYSEC-2026-4405 \
  --ignore-vuln PYSEC-2026-4406
