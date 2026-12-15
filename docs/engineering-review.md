# DocMind upgrade review

## Starting point

Pulled main at `1f86925`. The checkout was clean. The three sample files were Git LFS pointers, so testing used generated PDFs. Baseline startup and health succeeded against temporary storage with a key configured. 94 default Python tests, the real MiniLM smoke test and 14 browser-unit tests passed. Nothing contacted Gemini for inference.

The starting app already used per-upload collections, atomic manifests, leases, parser subprocesses and bounded model retries. Existing tests covered failed replacements, concurrency, malformed uploads, basic auth, unsafe Markdown and prompt delimiters. They did not establish cross-tab isolation, end-to-end provider quality, or whether the browser's displayed page numbers were citations.

## Prioritized implementation plan and outcomes

1. **Isolation and data safety.** The client only identified a mode. After another tab replaced a document, unrelated history could accompany a new query. Introduce version checks under the store lock and use them in browser requests. Recheck uploads at the manifest switch. Drop stale answers, drafts and reader results. Test removal during indexing, failure rollback, a held lease and restart. Keep one identity per installation. Tabs are independent conversations with shared access to the three current files.
2. **Grounding.** Retrieved pages were all presented as sources. Keep candidate and cited pages distinct. Validate explicit markers against supplied pages, constrain history, report skipped pages and shortened notes, reject output cut off by token limits. Add literal matches for identifiers that embeddings miss. The real-model test exercises a synthetic truncation case. It cannot establish general answer quality.
3. **PDF processing.** Limit the environment inherited by the parser. Confirm the file is a PDF during parsing. Offer local English scan OCR without a second service or a GPU. Persist processing coverage and warnings. Only dialogue transcription uses the manga workflow.
4. **Workspace.** Replace the static status badge, shared composer and upload sidebar with a library, per-file chat, extracted-text reader, search, summary, export and confirmed replacement/deletion. Serve browser packages locally with integrity tests and a same-origin content policy.
5. **Operations.** Retain one requirements file, reduce CPU runtime dependencies, provide a non-root container recipe, exercise installation and startup, run regression tests and dependency checks. No credentials, uploads, generated vendor files or user data belong in source control.

## Boundaries

A client with access can intentionally supply arbitrary history or read all three slots. Document IDs protect against stale requests, not against a malicious authorized user. A read already in progress may finish on the snapshot it leased. Use a separate data directory, process and credentials per trust boundary.

The API does not execute model output. Text and OCR results remain untrusted. Prompt delimiters, CSP and sanitization reduce risks but cannot prove claims or prevent all misleading answers. The parser is a subprocess with time and Linux memory limits, not a sandbox. Runtime extracts and the embedded index are sensitive. Deletion is logical cleanup, not secure disk erasure.

Run the dependency audit with the reviewed exceptions in `scripts/audit.sh` and separately inspect unsuppressed findings when upgrading. The installed ChromaDB and orjson releases had eight distinct ignored advisory IDs. Embedded use avoids starting the Chroma HTTP service. The extent of indirect orjson exposure is unresolved. Do not treat a green policy check as a clean vulnerability scan.

## Local verification

- The original environment used Python 3.11.16 on Ubuntu. A second Python 3.11 virtual environment installed the updated requirements from scratch, passed pip check and served a generated two-page PDF in Chrome. It returned an exact quote and a search result without invoking Gemini.
- Chroma's ONNX MiniLM and the previous PyTorch encoder produced cosine similarities of approximately 1.0 on four short sample texts. This is a compatibility smoke test. It does not establish equivalence for every document. The project environment decreased from 2,084,852,493 to 843,453,660 apparent bytes immediately after package cleanup, excluding model and package caches.
- In a synthetic test with three IDs beyond MiniLM's input window, the first semantic candidate matched 0 of 3 targets. Adding literal matches recovered 3 of 3. These deliberately difficult examples test a specific failure mode. They do not measure general retrieval accuracy.
- All 111 Python tests passed together, including real CPU embeddings, an English image-only OCR fixture and an end-to-end Chrome workflow. All 17 frontend tests passed. The browser test used a local disposable server and simulated generation. Live Gemini quality, quota and dialogue recognition were not tested.
- Ruff, formatting, strict mypy, ESLint, pip check and npm audit passed. The reviewed Python audit exceptions remain. npm warned that the local Node 22.22.1 patch level is below jsdom's declared minimum. Use the documented Node version for fresh installs.
- Docker's build check passed. A separate build-context export verified that only selected source files and manifests were sent. The complete runtime image and hosted CI were not run locally.
