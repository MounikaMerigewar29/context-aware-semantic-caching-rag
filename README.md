# Context-Aware Semantic Caching for RAG Applications

A RAG-based document question-answering system that reuses answers to
semantically similar questions **only when the document chunks supporting those
answers are still current**.

> **Project status: Stage 3 (document chunking and embeddings) is complete.**
> The application validates an uploaded PDF, extracts its text with pypdf,
> splits each page into overlapping chunks, creates embeddings with Sentence
> Transformers, stores document and chunk metadata in SQLite, and adds the
> chunk vectors to a FAISS index. RAG answer generation, semantic caching,
> Gemini integration, dependency tracking, invalidation, evaluation, and the
> frontend are still planned.

## 1. Problem

In a normal Retrieval-Augmented Generation (RAG) application, each question
goes through retrieval and then an LLM generates an answer. Repeating the same
or a semantically similar question repeats that work and adds latency and API
cost.

A conventional semantic cache stores earlier questions and answers and returns
an answer when a new question is sufficiently similar to a cached one. The
weakness is that similarity says nothing about whether the answer is still
true.

For example, a college policy PDF may state:

- Attendance requirement: **75%**
- Leave policy: **10 days**
- Examination eligibility: **80% attendance**

A student asks about the attendance requirement and the answer "75%" is
cached. The college later changes the attendance requirement to **80%**. If the
cache only compares question similarity, it can keep returning the outdated
"75%" answer, even though the source document has changed.

## 2. Proposed solution

We will add a **context-aware semantic cache** to a RAG pipeline. Here,
"context-aware" means that each cached answer is linked to the specific document
chunks (and their versions) that supported it.

1. The user uploads PDF documents.
2. The application extracts text, splits it into chunks, and stores the chunks
   for retrieval.
3. A user asks a natural-language question.
4. The application embeds the question and searches for a similar cached
   question.
5. Before returning a cached answer, the application checks whether every
   source chunk that the answer depends on is still present and unchanged.
6. If the cached answer is valid, it is returned without retrieval or LLM
   generation.
7. Otherwise, the application retrieves current chunks, asks Gemini for a fresh
   answer, and stores that answer with references to the chunks it used.
8. When a document is updated or deleted, only cache entries that depend on a
   changed or removed chunk are invalidated. Unrelated entries are kept.

In the example above, changing only the attendance section should invalidate
the attendance-related answer while preserving the answers that depend only on
unchanged leave and examination chunks. An answer that uses several chunks
must be invalidated if **any** of its required chunks becomes outdated.

This is an implementation and evaluation of a fine-grained dependency approach;
it is not claimed to be a completely new invention.

## 3. Architecture

### Implemented so far

```text
Stage 1: Client -> FastAPI -> GET /health -> {"status": "ok"}

Stage 2: Client -> POST /documents/upload (multipart PDF)
              -> app/routes/documents.py
                   -> read upload in chunks, enforce 10 MB limit
                   -> app/services/document_service.py
                        -> validate name, media type, size, and PDF signature
                        -> extract text from every page with pypdf
                        -> save PDF as data/uploads/<document_id>.pdf
              <- 201 JSON summary (never the full extracted text)

Stage 3: after a valid PDF is saved (still inside POST /documents/upload)
              -> app/services/indexing_service.py
                   -> app/services/chunking.py
                        -> split each page into <= 800-character chunks
                   -> app/services/embeddings.py
                        -> Sentence Transformers (all-MiniLM-L6-v2), 384 dimensions
                   -> app/database.py
                        -> SQLite tables documents and chunks in data/app.db
                   -> app/services/vector_store.py
                        -> FAISS inner-product index in data/faiss.index
              <- same 201 JSON summary as Stage 2
```

### Question-answering flow (planned)

```text
User interface
    -> FastAPI backend
    -> Embed the question
    -> Search the semantic cache
    -> Validate cached answer's source dependencies and freshness
         |-- valid entry ---> return cached answer
         |
         +-- no valid entry -> retrieve current chunks
                           -> send question + context to Gemini
                           -> save answer and source dependencies
                           -> return the fresh answer
```

### Document update/delete flow (planned)

```text
User updates or deletes a document
    -> detect changed or removed chunks
    -> find cache entries that depend on those chunks
    -> invalidate affected entries
    -> keep unaffected entries
    -> future questions generate fresh answers where needed
```

## 4. Technology stack

| Technology | Role | Status |
| --- | --- | --- |
| Python | Main programming language | In use |
| FastAPI | Backend framework and API endpoints | In use |
| Uvicorn | Server that runs the FastAPI application | In use |
| PyPDF (`pypdf`) | PDF validation and text extraction | In use |
| python-multipart | Parses multipart file uploads for FastAPI | In use |
| pytest + httpx2 | Automated API tests through FastAPI's test client | In use |
| Sentence Transformers (`sentence-transformers`) | Text embeddings for chunks and search queries | In use (Stage 3) |
| FAISS (`faiss-cpu`) | Similarity search over chunk embeddings | In use (Stage 3) |
| SQLite (Python `sqlite3`) | Document and chunk metadata; later cache entries, dependencies, logs | In use (Stage 3: documents and chunks) |
| Gemini API | Answer generation | Planned |
| HTML, CSS, JavaScript | Browser interface | Planned |

Runtime dependencies are `fastapi`, `uvicorn[standard]`, `pypdf`,
`python-multipart`, `sentence-transformers` (which installs PyTorch, NumPy, and
other packages it needs), and `faiss-cpu`. Test-only dependencies are `pytest`
and `httpx2`. The remaining technologies will be added when the stage that
needs them is implemented.

## 5. Current folder structure (Stage 3)

```text
MP2/
├── app/
│   ├── __init__.py                 # Marks app/ as a Python package
│   ├── main.py                     # FastAPI app, router registration, GET /health
│   ├── config.py                   # Shared project and data directory paths
│   ├── database.py                 # SQLite setup and document/chunk queries
│   ├── routes/
│   │   ├── __init__.py             # Marks routes/ as a Python package
│   │   └── documents.py            # POST /documents/upload and upload reading
│   └── services/
│       ├── __init__.py             # Marks services/ as a Python package
│       ├── document_service.py     # PDF validation, extraction, UUID storage, indexing call
│       ├── chunking.py             # Page-aware text splitting and chunk metadata
│       ├── embeddings.py           # Sentence Transformer model wrapper
│       ├── indexing_service.py     # Indexes uploads and searches similar chunks
│       └── vector_store.py         # FAISS index persistence and search
├── tests/
│   ├── __init__.py                 # Marks tests/ as a Python package
│   ├── conftest.py                 # Isolates uploads, SQLite, and FAISS for every test
│   ├── helpers.py                  # Test PDF builder and small helpers
│   ├── test_chunking.py            # Chunk size, overlap, page numbers, hashes
│   ├── test_database.py            # SQLite save, lookup, rollback, cascade delete
│   ├── test_document_upload.py     # Stage 2 API tests for success and error cases
│   ├── test_embeddings_and_similarity.py  # Real model and semantic search tests
│   ├── test_indexing.py            # Upload -> chunks -> SQLite -> FAISS wiring
│   └── test_vector_store.py        # FAISS add, search, persistence, errors
├── .vscode/
│   └── settings.json               # Local VS Code interpreter settings (ignored by Git)
├── .env.example                    # Placeholder configuration names (not loaded yet)
├── .gitignore                      # Keeps secrets, environments, uploads, and databases out of Git
├── pyrightconfig.json              # Points Pylance at .venv and the project root
├── README.md                       # Project documentation
└── requirements.txt                # Runtime and test dependencies
```

At runtime the application creates `data/uploads/`, `data/app.db`, and
`data/faiss.index`. All of `data/` is ignored by Git. The test suite redirects
those three paths to a temporary folder, so running tests never modifies the
real uploads, database, or index. `.venv/`, `__pycache__/`, and
`.pytest_cache/` are local development artifacts and are not part of the
source tree.

## 6. Upload API (Stage 2, extended by Stage 3)

### `POST /documents/upload`

Send a `multipart/form-data` request with one file field named `file`.

Success returns HTTP **201 Created**:

```json
{
  "document_id": "8f14e45f-ea0b-4c5d-9a0e-6d7c8b9a0123",
  "original_filename": "college_policy.pdf",
  "page_count": 3,
  "extracted_character_count": 412,
  "extracted_text_preview": "Attendance requirement: 75 percent. Leave policy: 10 days. ..."
}
```

The example values are illustrative; the actual values depend on the PDF.
`extracted_character_count` is the sum of characters returned by pypdf for each
page (synthetic page separators are not counted). The preview collapses
whitespace and is limited to 300 characters. The complete extracted text is
not returned by the API. Since Stage 3 it is split into chunks stored in
SQLite, and each chunk's embedding is stored in the FAISS index; the response
format itself is unchanged from Stage 2.

### Storage rule

- Every accepted upload gets a new UUID via `uuid.uuid4()`.
- The file is stored as `data/uploads/<document_id>.pdf`, resolved from the
  project root (`C:\MP2\data\uploads\<document_id>.pdf` in this workspace).
- The original filename is cleaned of folder components and used only for the
  `original_filename` response field. It is never used as a filesystem path.
- A file is saved only after validation and text extraction succeed, so
  rejected files are not left in `data/uploads/`.
- The 10 MB limit is checked by the route while it reads the upload in 1 MB
  chunks, and again by the service before extraction.
- After a valid PDF is saved, its text is chunked, embedded, and indexed
  (section 7). If embedding or indexing fails, the request returns `500`, any
  SQLite rows are rolled back, and the saved PDF is removed again, so the
  request leaves no partial document behind.

### Error responses

| Situation | Status | Example `detail` |
| --- | --- | --- |
| No `file` field sent | 422 | FastAPI validation error for the missing field |
| Filename extension is not `.pdf` | 415 | `Only PDF files (.pdf) are accepted.` |
| Explicit non-PDF media type | 415 | `Unsupported file type. Please upload a PDF file.` |
| File is empty | 400 | `The uploaded file is empty.` |
| File is larger than 10 MB | 413 | `The uploaded PDF is too large. The maximum allowed size is 10 MB.` |
| Missing `%PDF-` signature | 400 | `The uploaded file is not a valid PDF.` |
| Password-protected PDF | 400 | `Password-protected PDFs are not supported. Please upload an unlocked PDF.` |
| Corrupted/unreadable PDF | 400 | `The PDF is corrupted or its text could not be extracted.` |
| Server cannot write the file | 500 | `The PDF could not be saved on the server. Please try again.` |
| Chunking, embedding, or storing the text fails | 500 | `The PDF could not be indexed for search. Please try again.` |

A missing or generic (`application/octet-stream`) media type is allowed because
the `.pdf` extension and actual PDF bytes are still checked. PDFs containing
only scanned images are not OCR-processed; pypdf returns no text for them, so
they produce `page_count` with zero extracted characters and an empty preview.
They are still saved and recorded in SQLite, but they produce zero chunks and
add nothing to the FAISS index.

## 7. Stage 3: chunking, embeddings, SQLite, and FAISS

This stage prepares uploaded documents for semantic retrieval. It has no new
HTTP endpoint yet: indexing runs automatically after a PDF passes the Stage 2
validation, and the retrieval function is ready for Stage 4 to call.

### 7.1 Text chunking (`app/services/chunking.py`)

- Each page is split separately, so a chunk never mixes text from two pages
  and its `page_number` (1-based) is exact for source references.
- Whitespace is normalized before splitting. A chunk has at most **800
  characters** (`CHUNK_SIZE`), and consecutive chunks overlap by about **120
  characters** (`CHUNK_OVERLAP`) so a sentence at a boundary is not lost.
- Cuts prefer a sentence end, then a space, and only fall back to a hard cut
  when a "word" is longer than the whole window.
- Every chunk records: `document_id`, `chunk_index` (0-based across the whole
  document), `page_number`, `text`, `character_count`, and `content_hash`
  (SHA-256 of the chunk text). The hash identifies the exact chunk content and
  will be used for change detection in Stage 7.
- A page with no extractable text produces no chunks.

### 7.2 Embeddings (`app/services/embeddings.py`)

- Model: `sentence-transformers/all-MiniLM-L6-v2`, which returns
  **384-dimensional** vectors.
- Chunks and search queries use the same model and are L2-normalized, so the
  cosine similarity of two vectors equals their inner product.
- The model is loaded once on first use. That first use downloads the model
  (about 90 MB) to the local Hugging Face cache and needs an internet
  connection; later runs use the cached copy.

### 7.3 SQLite storage (`app/database.py`, file `data/app.db`)

Two tables are created automatically:

```text
documents
  document_id (primary key), original_filename, stored_filename,
  page_count, character_count, uploaded_at

chunks
  id (primary key, auto-increment), document_id (foreign key -> documents),
  chunk_index, page_number, text, character_count, content_hash
```

One document has many chunks. A unique constraint on
`(document_id, chunk_index)` prevents duplicate chunk positions, and deleting a
document row deletes its chunks through `ON DELETE CASCADE`.

### 7.4 FAISS index (`app/services/vector_store.py`, file `data/faiss.index`)

- The index is `faiss.IndexIDMap(faiss.IndexFlatIP(384))`: inner-product
  search over unit-length vectors, i.e. cosine similarity.
- Each vector is stored under its SQLite chunk `id` (`add_with_ids`), so a
  FAISS search result directly identifies the chunk row to read from SQLite.
- The index file is rewritten through a temporary file and `os.replace`, so an
  interrupted write cannot corrupt the existing index.
- If adding vectors to FAISS fails after the SQLite rows were inserted, the
  document row is deleted (its chunks cascade) and `document_service.py`
  removes the saved PDF, keeping SQLite, FAISS, and `data/uploads/` consistent.
- The index is read from disk for each operation. This keeps the code simple
  and always reflects the current file; for this project's data size the cost
  is negligible.
- Run the server as a single process (the default `python -m uvicorn
  app.main:app`). The lock in `vector_store.py` protects threads inside one
  process; several worker processes writing the same SQLite and FAISS files
  are outside the scope of this stage.

### 7.5 Testing semantic similarity

Automated tests with the real model:

```powershell
python -m pytest tests/test_embeddings_and_similarity.py -v
```

`app/services/indexing_service.search_similar_chunks(query, top_k)` returns the
closest chunks with their text, page number, document ID, original filename,
content hash, and cosine similarity score. After uploading a PDF through
Swagger UI or the command line, you can call it directly from PowerShell:

```powershell
@'
from app.services.indexing_service import search_similar_chunks

results = search_similar_chunks(
    "How many days of medical leave are allowed?", top_k=3
)
for result in results:
    print(
        f"{result['similarity_score']:.3f}  "
        f"{result['original_filename']}  page {result['page_number']}"
    )
    print("   ", result["text"][:120], "...")
'@ | python -
```

Documents uploaded before Stage 3 (PDFs already sitting in `data/uploads/`)
are not imported into SQLite or FAISS automatically; upload them again to
index them.

### 7.6 Planned later modules

Folders and files will be added only when the stage that needs them is
implemented:

```text
app/routes/questions.py        # Stage 4: ask questions
app/services/rag.py            # Stage 4: retrieval and Gemini answer generation
app/services/semantic_cache.py # Stages 5-7: cache lookup, validation, storage
app/services/invalidation.py   # Stage 7: find and invalidate affected cache entries
frontend/                      # Stage 9: index.html, styles.css, app.js
```

The cache tables, document update/delete routes, evaluation scripts, and
frontend are not part of the current stage.

## 8. Setup on Windows

The commands below are for **PowerShell**, run from the project root
(`C:\MP2` in this workspace).

### 8.1 Create and activate a virtual environment

```powershell
cd C:\MP2
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks script activation for the current session, allow it for
that session only and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Command Prompt (cmd.exe) users can run `.venv\Scripts\activate.bat` instead of
the activation line above.

### 8.2 Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Direct dependencies are pinned to versions verified in this workspace
(Python 3.14.7 on Windows):

- FastAPI 0.169.1 and Uvicorn 0.58.0
- pypdf 7.4.2 and python-multipart 0.0.37
- sentence-transformers 6.3.0, faiss-cpu 1.16.1, and numpy 2.6.0 (Stage 3)
- pytest 9.2.0 and httpx2 2.18.2 (tests only)

`sentence-transformers` downloads PyTorch and several supporting packages, so
the install can take several minutes and needs a few gigabytes of disk space.
The first upload or test run also downloads the embedding model (about 90 MB)
into the Hugging Face cache; after that the model is loaded from the local
cache.

### 8.3 Optional: create a local `.env`

The application still does not read `.env` automatically; Stage 3 uses the
same fixed paths and model name as `.env.example`. Creating `.env` is not
required:

```powershell
Copy-Item .env.example .env
```

`.env` is ignored by Git. When a real Gemini key is added later, never commit
or share that file.

### 8.4 Run the application

For normal use, run without the auto-reloader:

```powershell
python -m uvicorn app.main:app
```

Open <http://127.0.0.1:8000/docs> for Swagger UI. Stop the server with
`Ctrl+C`.

If you want automatic reloads while editing Python files, watch only `app/`:

```powershell
python -m uvicorn app.main:app --reload --reload-dir app
```

Restricting the watcher to `app/` prevents test, cache, and data changes from
unnecessarily restarting the server. If a reload is interrupted with
`Ctrl+C`, Python can print a `KeyboardInterrupt` traceback while the reload
worker is starting; that comes from stopping the development reloader. For a
clean run, and for demonstrations or interviews, use the command without
`--reload`.

### 8.5 Run the automated tests

```powershell
python -m pytest -v
```

The semantic similarity tests use the real Sentence Transformer model. If it
is not in the local Hugging Face cache yet, the first run downloads it; allow
a few minutes for that first run.

## 9. Test PDF upload through Swagger UI

1. Start the server with `python -m uvicorn app.main:app`.
2. Open <http://127.0.0.1:8000/docs>.
3. Expand **Documents** and click **POST `/documents/upload`**.
4. Click **Try it out**.
5. Under `file`, click **Choose File** and select a PDF from your computer.
6. Click **Execute**.
7. A successful request shows `201` and a JSON body like the example in
   section 6. The first upload after starting the server also loads PyTorch and
   the embedding model, which can take 10-20 seconds on a laptop CPU; later
   uploads in the same server process are much faster.
8. Check `C:\MP2\data\uploads\` for a file named `<document_id>.pdf`.
9. Check that `C:\MP2\data\app.db` and `C:\MP2\data\faiss.index` now exist.
   The uploaded document's chunks and their embeddings are stored there.

The same request can be sent from PowerShell with `curl.exe` (replace the path
with a real PDF):

```powershell
curl.exe -X POST "http://127.0.0.1:8000/documents/upload" -F "file=@C:\path\to\policy.pdf;type=application/pdf"
```

Do not use plain `curl` in PowerShell; it is an alias for a different command.
Use `curl.exe` as shown.

## 10. Test the health check

With the server running:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected output shows `status` as `ok`. With `curl.exe`:

```powershell
curl.exe http://127.0.0.1:8000/health
```

Expected response:

```json
{"status":"ok"}
```

## 11. Automated tests

`tests/conftest.py` redirects `data/uploads/`, `data/app.db`, and
`data/faiss.index` to a temporary folder for every test, so the real `data/`
folder is never touched. The suite currently has **51 tests** and covers:

- `test_document_upload.py` (Stage 2): `GET /health`; valid multi-page PDF
  extraction, character count, preview, and saved bytes; UUID-based storage and
  cleaned original filenames; non-PDF text, fake PDF content, wrong media type,
  empty, corrupted, password-protected, oversized, and missing file field.
- `test_chunking.py` (Stage 3): normalization, invalid settings, chunk size
  limit, overlap between neighbouring chunks, sentence-boundary cuts, hard-cut
  fallback, page numbers, sequential chunk indexes, and content hashes.
- `test_database.py` (Stage 3): saving and reading documents/chunks, joined
  chunk lookups, duplicate-ID rollback, and cascade deletion.
- `test_vector_store.py` (Stage 3): adding and searching vectors in FAISS,
  ordering by similarity, appending to a saved index, dimension mismatch
  errors, and invalid input handling.
- `test_indexing.py` (Stage 3): the upload route chunks, embeds, and stores a
  PDF in both SQLite and FAISS; long pages produce multiple chunks; blank PDFs
  are recorded without chunks; multiple documents share one index; embedding
  or FAISS failures return `500`, roll back SQLite, and remove the PDF.
- `test_embeddings_and_similarity.py` (Stage 3): the real model produces
  384-dimensional normalized vectors; related sentences score higher than
  unrelated ones; paraphrased policy questions retrieve the correct page from
  a three-page PDF.

## 12. Evaluation plan

After the four system variants exist, they will be compared using actual
experiments:

1. Normal RAG without caching.
2. Exact-match caching.
3. Conventional semantic caching based on similarity.
4. Context-aware semantic caching.

Planned measurements include LLM generation request count, cache hit rate,
response latency, stale-answer rate, unnecessary invalidations, answer
correctness, token usage, and estimated API cost. No performance numbers are
claimed yet because none of these experiments has been run.

## 13. Troubleshooting

### Pylance says `Import "fastapi" could not be resolved`

Pylance is probably using the global Python interpreter instead of the project
virtual environment. This repository includes `pyrightconfig.json` and
`.vscode/settings.json` to point it at `.venv`.

If the warning remains:

1. Press `Ctrl+Shift+P` in VS Code.
2. Run **Python: Select Interpreter**.
3. Choose `C:\MP2\.venv\Scripts\python.exe`.
4. Run **Developer: Reload Window**.

The interpreter shown in the VS Code status bar should include `.venv`.

### `GET /` or `GET /v1/models` returns 404

These are not missing project features:

- `/` has no route; use `/docs` for Swagger UI or `/health` for the health check.
- `/v1/models` belongs to OpenAI-compatible servers and is not part of this
  project. If another local tool requests it, the request is external to this
  application and does not affect `/health` or `/documents/upload`.

### `KeyboardInterrupt` traceback while using `--reload`

The traceback can appear when the auto-reloader is stopped while a new worker
process is still importing modules. Run the server without `--reload` for a
clean demonstration:

```powershell
python -m uvicorn app.main:app
```

If auto-reload is needed during development, watch only the application code:

```powershell
python -m uvicorn app.main:app --reload --reload-dir app
```

### The first upload is slow or returns "The PDF could not be indexed for search"

The first chunk embedding call downloads `sentence-transformers/all-MiniLM-L6-v2`
(about 90 MB) from Hugging Face and loads PyTorch. On a slow connection or
without internet access this step can fail. Check your connection and try the
upload again; the model stays in the local cache after the first successful
download. Failed indexing requests return `500`, remove the saved PDF, and
leave no partial database rows behind.

### `ImportError` or `ModuleNotFoundError` for `faiss` or `sentence_transformers`

Run the install command from section 8.2 using the project's virtual
environment, then confirm that VS Code / Pylance uses
`C:\MP2\.venv\Scripts\python.exe` (see the Pylance section above).
