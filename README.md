# DocMind

A single-user PDF library, reader and question-answering app for textbooks, fiction and comics. FastAPI serves the browser UI and manages three workspaces. Each holds one current PDF. The original upload is temporary. Extracted page text and local Chroma collections persist across restarts.

## Run locally on Ubuntu

Use Python 3.11 or 3.13, Node 22.22.2+ in the 22 series or Node 24.15+, and npm. From the repository root, create the environment once.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
npm ci
test -f backend/.env || cp backend/.env.example backend/.env
chmod 600 backend/.env
```

The npm install step copies the pinned browser assets into `frontend/vendor/`. Repeat it after frontend dependency changes. No Node server runs during use. For English scans, mixed PDFs and comics, install the OCR language data into the active virtual environment. Skip this step if you only need selectable text or already have the system language pack.

```sh
sh scripts/setup-ocr.sh
```

The helper downloads and extracts Ubuntu's English Tesseract data without sudo. DocMind checks the virtual environment and standard Ubuntu Tesseract 5 directories automatically. For other languages, install the corresponding Tesseract data files together and set `TESSDATA_PREFIX` to their directory. Set `OCR_LANGUAGE` to the installed codes, for example `eng+fra` for English and French. This setting applies to local OCR. Text extraction already supports Unicode. Restart after configuration changes. For Gemini answers, explanations, summaries and optional Gemini comic transcription, set `GEMINI_API_KEY` in `backend/.env`. A key from [Google AI Studio](https://aistudio.google.com/apikey) is sufficient for configuration. Model access, quotas and billing depend on your account. Keep this file private.

```sh
. .venv/bin/activate
python backend/main.py
```

Open <http://127.0.0.1:8000>. Use one worker. The first text upload downloads the MiniLM model if needed. Subsequent local reading, search and exact quotes work without a Gemini key. The status indicator reports configuration only. It does not make a billable request or validate the key. An embedding download failure leaves the previous document intact.

MiniLM (all-MiniLM-L6-v2) runs through Chroma’s CPU ONNX Runtime provider. No PyTorch, CUDA, NVIDIA packages or Hugging Face credentials are required. Chroma verifies the initial model archive and caches it under `~/.cache/chroma/onnx_models/`.

## Indexing speed

On Linux CPUs with AVX-VNNI or AVX-512 VNNI, DocMind automatically uses INT8 for larger passage batches. The first such upload converts the existing MiniLM model locally and saves a roughly 56 MiB copy under `~/.cache/docmind/`. This cache contains model weights only. Questions and batches of fewer than eight passages use full precision. Other CPUs default to full precision. Every mode groups similar token lengths to reduce padding. If conversion or INT8 execution fails, DocMind logs a warning and continues in full precision.

Quantization can change the order of closely matched results. To use full precision for future indexing, set `FAST_INDEXING=0` in `backend/.env` and restart. Use `FAST_INDEXING=1` to try INT8 on another CPU. Existing indexes remain readable. Re-upload a document to apply changed processing settings.

Uploading the same file with the same name and settings to its current workspace can reuse the active index, including after a restart. Reuse checks the file digest, workspace, stored pages, index identity and vector count. It keeps the chat in the current tab. Password entry, forced OCR and extraction failures bypass reuse. Files indexed by older releases need one fresh upload to gain this shortcut. No separate archive of past PDFs or deleted indexes is kept for reuse.

During indexing the progress bar counts completed passages. Other workspaces remain available for page lookup, search and questions. Each active document can hold one in-memory copy of its page text for quick reads. Larger page files (over 12 MiB) are read on demand. Changing or deleting the backing file invalidates the cached text.

## Download the sample PDFs

Git stores the three sample PDFs in Git LFS. If a file is only about 130 bytes,
it contains a pointer. To download the actual samples on Ubuntu, run the following
from the repository root before selecting a file in the browser.

```sh
sudo apt install git-lfs  # only if git lfs version is unavailable
git lfs install --local
git lfs pull
git lfs ls-files
```

A `*` next to a file means its contents are available. A `-` means the file is
still a pointer. Ordinary PDFs from your computer do not require Git LFS.

After downloading the samples, run `pytest -q -m sample_pdfs` to test all three
uploads in temporary storage. This uses the real PDF parser, fake embeddings
and one simulated Gemini transcription for the comic.

## Working with PDFs

- Choose a PDF or drop it onto the library. Pick a workspace and confirm any replacement. Check the processed page count in **Manage**. Failed indexing leaves the previous file active. The sample PDFs in this repository require Git LFS to materialize.
- **Textbook** and **Novel** accept general-purpose PDFs. Both index selectable text locally. With OCR enabled, **Automatic** also reads image-only pages, outlined text on otherwise empty pages, and large scans with short headers or footers. It keeps dense text pages intact. Use **OCR every page** if a scan has a broken text layer or important text inside figures. This option is slower and may introduce recognition errors. Neither mode interprets artwork.
- For a protected PDF, enter its opening password in the upload dialog. DocMind passes it to the local PDF worker through a pipe and does not save it. Extracted text and the index persist **without PDF password protection**. Only upload material appropriate for your workspace.
- **Limits and recovery.** The defaults are 150 MiB, 2,000 pages and 5 million extracted characters. Scans run in batches of up to eight OCR pages with a timeout per worker and a total extraction deadline when OCR is enabled. Split files that exceed those limits. The parser can repair some damaged PDFs. For unreadable files, try exporting a fresh searchable PDF. Blank pages retain their page numbers. A document with no readable text cannot be indexed. Review warnings and check critical passages visually, especially for handwriting, tables, sideways scans and multi-column layouts.
- **Manga & comics** uses fast local OCR by default. Install the current `requirements.txt` (including headless OpenCV) and OCR language data for scanned comics. Two isolated workers read batches of eight pages in parallel. DocMind keeps selectable text and filters artwork around dark lettering on light backgrounds before OCR. The normal PDF limits apply. No Gemini key is needed. Check the result against the PDF, especially for stylized letters, light text on dark panels and reading order. The local layout favors right-to-left speech bubbles at similar heights.
- **Gemini dialogue** is an explicit alternative on each comic upload when a key is configured. It sends one page image at a time to Gemini and may incur charges. The default limit is 60 pages. `MAX_MANGA_PAGES`, `MANGA_PAGE_DELAY_SECONDS` and `MANGA_TIMEOUT_SECONDS` apply only to this option. Warnings identify skipped and failed pages. A rejected key or model, more than 20% failed pages or three consecutive provider outages stop processing.
- Use **Read & search** to inspect extracted text, step through pages or search literally. Search returns one snippet per page for up to 50 pages. Page numbers are 1-based PDF viewer positions. Line numbers count extracted lines after trimming outer whitespace. The app does not render the original PDF layout.
- Ask `page 2` or `page 3 line 4` for a local quote. Ask `explain page 3` for a quote and AI explanation. The parser recognizes up to five explicit page references, using English cues. Page ranges and ordinal wording are unreliable.
- General questions combine semantic passages with literal terms and quoted phrases. Follow-ups can use the preceding question. **Cited pages** are model markers checked against supplied page numbers. **Context pages** show the retrieved or quoted pages when there are no checked markers. Neither guarantees factual correctness. Select a page number to verify it.
- **Summarize** covers the available text in page order. Large inputs use multiple Gemini calls, up to 25 sections and a final synthesis by default. Each section holds at most 100,000 characters. If all text cannot fit, the result identifies sampling. Skipped sections, empty pages and shortened notes are reported. At least half of the sections failing stops synthesis. Time budgets are checked between steps. A running call can exceed the total budget.
- Answers appear after the response and citation checks finish. Chat is held in this tab only. The last 20 messages may be sent back to the server. By default six messages of up to 2,000 characters each enter the prompt. **Export chat** saves up to 40 completed exchanges as Markdown. Treat exported content as untrusted text. Clear or reload to discard the conversation.
- **Manage** replaces or deletes the current document. Deleting retires the index and text after active readers finish. Keep your original PDFs. DocMind cannot recover them. Older `backend/chroma_db/` stores are left untouched and require re-upload.

## Configuration and API

Shell environment values take precedence over `backend/.env`. A relative `DATA_DIR` is resolved under `backend/`. Use a dedicated directory. The default is `backend/data/`. The process holds a lock, writes a new document and collection before atomically switching the manifest, and sweeps abandoned artifacts on restart. Chroma may keep files open until restart, particularly on Windows.

| Setting | Default |
|---|---|
| GEMINI_API_KEY or GOOGLE_API_KEY | unset |
| GEMINI_MODEL | gemini-3.6-flash |
| HOST, PORT | 127.0.0.1, 8000 |
| APP_AUTH_TOKEN, ALLOWED_HOSTS, ALLOWED_ORIGINS | unset, loopback hosts always allowed |
| MAX_UPLOAD_MB, MAX_PDF_PAGES, MAX_DOCUMENT_CHARS | 150, 2000, 5000000 |
| FAST_INDEXING | Automatic, override with 0 or 1 |
| OCR_LANGUAGE, OCR_TIMEOUT_SECONDS | eng, 1800 |
| PDF_TIMEOUT_SECONDS, MAX_MANGA_PAGES, MANGA_TIMEOUT_SECONDS | 120, 60, 900 |
| MANGA_PAGE_DELAY_SECONDS | 1.5 |
| LLM_TIMEOUT_SECONDS, LLM_MAX_ATTEMPTS, LLM_MAX_CONCURRENCY | 90, 4, 4 |
| LOCAL_RETRIEVER_K, MAX_HISTORY_TURNS | 12 (at most 24 passages used), 6 |
| GLOBAL_BATCH_CHAR_SIZE, MAX_GLOBAL_BATCHES | 12000 minimum, 25 |
| GLOBAL_BATCH_DELAY_SECONDS, SUMMARY_TIMEOUT_SECONDS | 1, 600 |

Requests use same-origin JSON except multipart uploads. Maximum chat JSON is 2 MiB. A question has at most 4,000 characters. Errors have an `error` string. Modes are `coding`, `novel` and `manga`.

| Route | Purpose |
|---|---|
| GET /api/health | Readiness after startup and whether Gemini is configured |
| GET /api/settings | Safe capabilities and upload limits |
| GET /api/documents | Current IDs, display names, sizes, page counts and warnings |
| POST /api/upload | Multipart file, book_type, optional expected current ID or empty, password, force_ocr (Textbook/Novel) and manga_engine (local by default or gemini for Manga). Returns reused when the active index is retained |
| GET /api/progress/{mode} | Current stage plus done and total counts when available |
| POST /api/chat | message, book_type, document_id and optional history. History requires the ID |
| GET /api/documents/{mode}/{id}/pages/{n} | Extracted page or null for an unprocessed page |
| POST /api/documents/{mode}/{id}/search | Literal term of 1–120 characters |
| DELETE /api/documents/{mode}/{id} | Retire this version only |

Always pass the displayed document ID for queries and the expected ID or `empty` for uploads. Stale versions return 409. Legacy stateless calls without IDs target the current slot. Omitting the upload guard allows unconditional replacement.

## Privacy and deployment

This is a personal, single-process app. Anyone with access to the instance can read or change the same three workspaces. There are no multi-user accounts. Keep the default loopback binding on a trusted computer. For a shared machine, set a random `APP_AUTH_TOKEN` of at least 24 ASCII characters. This token is separate from the Gemini key. The browser holds it in memory. Send it as an Authorization Bearer token to protected routes.

Do not expose Uvicorn or Chroma directly to the internet. Non-loopback binding requires authentication. For a private TLS proxy preserve the Host header, configure `ALLOWED_HOSTS` and `ALLOWED_ORIGINS` for the actual hostname and HTTPS origin, limit requests at the proxy and disable forwarded-header trust in Uvicorn. Use a separate instance and data directory per user. Same-origin browser scripts and styles are served locally. Foreign write origins are blocked unless explicitly allowed. There is no CORS grant.

Questions, recent history, selected passages and summary sections may go to Google. Comic images go to Google only if you select Gemini dialogue. The server stores extracted text and vectors unencrypted. Do not upload secrets. The worker has a timeout and a Linux memory ceiling. It is not a security sandbox. See [engineering review](docs/engineering-review.md) for residual risks and the isolation model.

### Optional local Docker setup

The container listens on its internal network and requires a token. Set `APP_AUTH_TOKEN` in the environment file first, using a random value such as the output of `openssl rand -hex 32`. Use simple unquoted NAME=value lines. The final HOST override is intentional. Keep the published port on localhost.

```sh
docker build -t docmind:local .
docker run --rm --name docmind --env-file backend/.env \
  -e HOST=0.0.0.0 -e PORT=8000 -e DATA_DIR=/home/docmind/data \
  -p 127.0.0.1:8000:8000 -v docmind-home:/home/docmind docmind:local
```

## Verification

```sh
. .venv/bin/activate
python -m pip check
ruff check .
ruff format --check .
mypy
pytest -q
pytest -q -m real_embeddings
pytest -q -m local_ocr
pytest -q -m browser
sh scripts/audit.sh
npm ci
npm run lint
npm test
npm audit
```

The default suite uses generated PDFs, temporary stores, fake embeddings and Gemini responses. A Google SDK request-shape test intercepts generation. The real-embedding tests require the model download. The OCR tests require the optional English data. The browser test requires Google Chrome and npm ci. It uses real CPU embeddings and mocked generation. No tests send a Gemini request. Check the reviewed exceptions in the audit script. Neither the tests nor the audit establish answer quality or provider availability.
