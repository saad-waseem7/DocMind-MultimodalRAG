# DocMind

A retrieval-augmented assistant for coding textbooks, novels and manga/comics: page and
line lookups, whole-book summaries, follow-up questions, and dialogue transcription for
image-only manga PDFs.

FastAPI backend, plain JavaScript frontend, embedded ChromaDB, local HuggingFace
embeddings (`all-MiniLM-L6-v2`) and Gemini for generation and manga OCR.

DocMind is a **single-user, single-process** application. By default it only listens on
`127.0.0.1`.

## Architecture

```text
backend/
  main.py         API, request validation, uploads
  security.py     Host, token, origin and body-size checks; response headers
  config.py       Settings from environment variables
  store.py        Document lifecycle (Chroma collections and page files)
  rag_engine.py   Ingestion, retrieval, summaries
  pdf_worker.py   PDF parsing in an isolated subprocess
  pdf_extract.py  Parent side of the worker
  llm.py          Gemini calls: timeouts, retries, safe errors
  prompts.py      Prompt construction for untrusted content
  locate.py       Deterministic page and line lookups
  summarize.py    Bounded batching for whole-book questions
frontend/         Static UI served by the backend
tests/            Python tests and frontend (jsdom) tests
```

### Document lifecycle

Each mode (coding, novel, manga) holds **one active document**. A new upload replaces it.

1. The upload is streamed to a server-named temporary file and validated.
2. Text is extracted (or OCR'd), then written to a new Chroma collection and page file
   under a random document ID.
3. One atomic file rename (`data/active/<mode>.json`) switches both to the new ID.
4. The old document is deleted after in-flight questions using it have finished.

If any step before the switch fails, the previous document stays active. A second upload
to a mode that is still processing gets HTTP 409. Leftovers from a crash are removed at
the next start.

Data lives in `backend/data/`. Documents indexed by earlier versions (`backend/chroma_db/`)
are not read or deleted: **upload them again**, then remove that folder yourself.

Chroma 1.5 does not delete a removed collection's index directory, so DocMind removes
unreferenced ones itself. On Windows, files that Chroma still has open cannot be removed
immediately; they are removed by a later sweep (next upload or restart). Process memory still grew by roughly 10 MB per re-upload of a
4,000-chunk test document; restarting releases it.

## Setup

Tested with Python 3.13.

```bash
python3.13 -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
cd backend
cp .env.example .env          # then set GEMINI_API_KEY
python main.py
```

Open <http://localhost:8000>. The embedding model is downloaded on the first upload.
The page loads its libraries from jsDelivr and fonts from Google Fonts, so the browser
needs internet access.

Without a Gemini key, text PDFs can still be uploaded and pure page or line lookups work.
Manga uploads and other questions return HTTP 503, except that "explain page N" still
returns the quote with a note that no explanation is available.

## Capabilities and limitations

**Page and line lookups.** "What does page 34 line 5 say?" returns the stored text
directly, without calling a model. Requests that ask for more than a quote ("explain page
3 line 4") show the exact quote first, then a model explanation.

- "Page" means the PDF viewer page, not the number printed on the page.
- "Line" means a line of the PDF **text layer**, counted after trimming blank space at the
  start of the page. It can differ from what you see, especially with multiple columns,
  tables, headers or footnotes.
- A "page N" mention counts as a lookup only if the request is just a quote, names a line,
  starts with the page, or follows a word such as "on", "from" or "explain". Otherwise it
  is an ordinary question ("how do I return a page 404?"). This is a heuristic.
- Phrasings such as "pages 3-5" or "the third page" are not recognised as lookups.

**Ordinary questions** use the 12 most similar chunks. The page numbers shown under an
answer are the pages that were retrieved, not proof that the model used each of them.

**Whole-book questions** are detected by wording ("summarize the entire book", "overall
theme"). Other phrasings are treated as ordinary questions. The text is split into at most
25 sections of up to 100,000 characters, so books up to about 2.5 million characters are
read in full. Beyond that, evenly spaced sections are used and the answer says so. Failed
sections are listed. The request fails if half or more fail, if Gemini rejects the key or
model, or after three consecutive rate-limit, timeout or server failures.

**Manga** pages are rendered and transcribed one at a time, up to 60 pages per upload
(a warning says when pages were skipped). OCR quality depends on the model and artwork.
The artwork itself is not indexed. The upload fails, keeping the old volume, if more than
20% of pages fail, if Gemini rejects the key or model, or after three consecutive
rate-limit, timeout or server failures.

**Not supported:** OCR of scanned coding books or novels (only manga mode does OCR),
non-PDF files, encrypted PDFs, several documents per mode, multiple user accounts.

The embedding model is English-oriented; retrieval in other languages has not been tested.

## Limits

| Limit | Default | Variable |
|---|---:|---|
| Upload size | 150 MB | `MAX_UPLOAD_MB` |
| PDF pages | 2000 | `MAX_PDF_PAGES` |
| Extracted characters | 5,000,000 | `MAX_DOCUMENT_CHARS` |
| PDF parse time | 120 s | `PDF_TIMEOUT_SECONDS` |
| Manga pages | 60 | `MAX_MANGA_PAGES` |
| Manga upload time | 900 s | `MANGA_TIMEOUT_SECONDS` |
| Summary time | 600 s | `SUMMARY_TIMEOUT_SECONDS` |
| Question length | 4,000 characters | fixed |
| History | 20 messages of 20,000 characters | fixed |
| History used in prompts | 6 messages | `MAX_HISTORY_TURNS` |
| JSON request size | 2 MB | fixed |

Time limits are checked between steps, so one slow step can overrun them.

## Other configuration

| Variable | Default |
|---|---|
| `GEMINI_API_KEY` or `GOOGLE_API_KEY` | none |
| `GEMINI_MODEL` | `gemini-3.6-flash` |
| `LLM_TIMEOUT_SECONDS` (10 to 600) | 90 |
| `LLM_MAX_ATTEMPTS` | 4 |
| `LLM_MAX_CONCURRENCY` | 4 |
| `LOCAL_RETRIEVER_K` | 12 |
| `GLOBAL_BATCH_CHAR_SIZE` (minimum section size) | 12000 |
| `MAX_GLOBAL_BATCHES` | 25 |
| `GLOBAL_BATCH_DELAY_SECONDS` | 1.0 |
| `MANGA_PAGE_DELAY_SECONDS` | 1.5 |
| `DATA_DIR` | `data` (relative to `backend/`) |
| `HOST`, `PORT` | `127.0.0.1`, `8000` |
| `APP_AUTH_TOKEN`, `ALLOWED_HOSTS`, `ALLOWED_ORIGINS` | none |

`gemini-3.5-flash`, the previous default, is deprecated and Google routes it to
`gemini-3.6-flash`. Check the
[deprecation page](https://ai.google.dev/gemini-api/docs/deprecations) before changing it.

## Security

- **Local by default.** `python main.py` refuses a non-loopback `HOST` without
  `APP_AUTH_TOKEN`. If you start `uvicorn` yourself, API requests from non-loopback
  clients are rejected unless a token is set. Always use `--no-proxy-headers` there.
- **Network deployment** needs all of: `APP_AUTH_TOKEN` (24+ random characters),
  `ALLOWED_HOSTS=your.domain`, and a TLS reverse proxy that preserves the `Host` header.
  Without TLS the token travels in clear text. Add rate limiting at the proxy; DocMind
  has none per client.
- **The token is one shared secret, not user accounts.** Everyone holding it sees and can
  replace the same documents. Run separate instances to isolate users.
- **CORS is not authentication.** The app sends no CORS headers and rejects cross-origin
  writes, which protects a browser user, not the API.
- **Prompt injection** from PDFs is mitigated (document text is delimited with random tags
  and kept out of system instructions; the model has no tools) but cannot be ruled out.
  Treat answers about untrusted files with caution. Images are never rendered in answers;
  links are, so check where they point.
- **PDF parsing** runs in a subprocess with a timeout (and a memory limit on Linux). This
  contains crashes and hangs; it is not a security sandbox.
- **Privacy.** Retrieved text, page images and questions are sent to Google's Gemini API.
  Extracted text is stored unencrypted in the data directory.
-   **Dependencies.** Python runtime and project test tools are pinned in the root
  [`requirements.txt`](requirements.txt). It selects the CPU-only PyTorch wheel, so GPU/CUDA
  packages are not installed. Some advisories have no fixed release; they are listed, with
  reasons, in [`scripts/audit.sh`](scripts/audit.sh). The audit cannot check the CPU `torch`
  wheel; keep it current by hand.

## Tests

From the repository root:

```bash
python -m pip install -r requirements.txt
ruff check . && ruff format --check . && mypy
pytest                        # fake Gemini and embeddings, no credentials
pytest -m real_embeddings     # downloads the real embedding model
sh scripts/audit.sh

npm ci && npm run lint && npm test
python scripts/check_sri.py   # needs access to cdn.jsdelivr.net
```

No test calls the Gemini API. Answer quality, retrieval quality and manga OCR accuracy
have not been measured.
