# Context-Aware Semantic Caching for RAG Applications

A RAG-based document question-answering system that reuses answers to
semantically similar questions **only when the document chunks supporting those
answers are still current**.

> **Project status: Stage 2 (PDF upload and text extraction) is complete.**
> The application can now save an uploaded PDF under a server-generated ID,
> validate it, extract text from every page with pypdf, and return a short
> summary. Embeddings, FAISS, SQLite, RAG, semantic caching, Gemini
> integration, dependency tracking, invalidation, evaluation, and the frontend
> are still planned.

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
| Sentence Transformers | Text embeddings for chunks and questions | Planned |
| FAISS | Similarity search over embeddings | Planned |
| SQLite | Document metadata, chunks, cache entries, dependencies, logs | Planned |
| Gemini API | Answer generation | Planned |
| HTML, CSS, JavaScript | Browser interface | Planned |

Runtime dependencies are `fastapi`, `uvicorn[standard]`, `pypdf`, and
`python-multipart`. Test-only dependencies are `pytest` and `httpx2`. The other
technologies will be added when the stage that needs them is implemented.

## 5. Current folder structure (Stage 2)

```text
MP2/
├── app/
│   ├── __init__.py                 # Marks app/ as a Python package
│   ├── main.py                     # FastAPI app, router registration, GET /health
│   ├── routes/
│   │   ├── __init__.py             # Marks routes/ as a Python package
│   │   └── documents.py            # POST /documents/upload and upload reading
│   └── services/
│       ├── __init__.py             # Marks services/ as a Python package
│       └── document_service.py     # PDF validation, extraction, UUID storage
├── tests/
│   └── test_document_upload.py     # API tests for success and error cases
├── .vscode/
│   └── settings.json               # Local VS Code interpreter settings (ignored by Git)
├── .env.example                    # Placeholder configuration names (not loaded yet)
├── .gitignore                      # Keeps secrets, environments, uploads, and databases out of Git
├── pyrightconfig.json              # Points Pylance at .venv and the project root
├── README.md                       # Project documentation
└── requirements.txt                # Runtime and test dependencies
```

`data/uploads/` is created automatically on the first valid upload and is
ignored by Git. `.venv/`, `__pycache__/`, and `.pytest_cache/` are local
development artifacts and are not part of the source tree.

## 6. Upload API (Stage 2)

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
not returned and is not stored yet; later stages will chunk and persist it.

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

A missing or generic (`application/octet-stream`) media type is allowed because
the `.pdf` extension and actual PDF bytes are still checked. PDFs containing
only scanned images are not OCR-processed; pypdf returns no text for them, so
they produce `page_count` with zero extracted characters and an empty preview.

## 7. Planned folder structure (later stages)

Folders and files will be added only when the stage that needs them is
implemented.

```text
MP2/
├── app/
│   ├── main.py
│   ├── config.py               # Load settings from environment variables
│   ├── database.py             # SQLite connection and table setup
│   ├── schemas.py              # Shared request/response data models
│   ├── routes/
│   │   ├── documents.py        # Existing upload route; later update/delete routes
│   │   └── questions.py        # Ask questions
│   └── services/
│       ├── document_service.py # Existing PDF processing; later chunking support
│       ├── embeddings.py       # Sentence Transformer model wrapper
│       ├── vector_store.py     # FAISS index over current chunks
│       ├── rag.py              # Retrieval and Gemini answer generation
│       ├── semantic_cache.py   # Cache lookup, validation, and storage
│       └── invalidation.py     # Find affected cache entries and invalidate them
├── frontend/
│   ├── index.html
│   ├── styles.css
│   └── app.js
├── data/                       # Created at runtime; excluded from Git
│   ├── uploads/
│   └── app.db
├── .env                        # Local secrets; copy from .env.example
└── requirements.txt
```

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
- pytest 9.2.0 and httpx2 2.18.2 (tests only)

### 8.3 Optional: create a local `.env`

The application does not read `.env` yet, so this step is not required:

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

## 9. Test PDF upload through Swagger UI

1. Start the server with `python -m uvicorn app.main:app`.
2. Open <http://127.0.0.1:8000/docs>.
3. Expand **Documents** and click **POST `/documents/upload`**.
4. Click **Try it out**.
5. Under `file`, click **Choose File** and select a PDF from your computer.
6. Click **Execute**.
7. A successful request shows `201` and a JSON body like the example in
   section 6.
8. Check `C:\MP2\data\uploads\` for a file named `<document_id>.pdf`.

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

`tests/test_document_upload.py` uses FastAPI's test client and redirects uploads
to a temporary directory, so tests do not leave files in `data/uploads/`.
The tests cover:

- Existing `GET /health`.
- Valid multi-page PDF: extraction from every page, character count, preview
  length, and saved bytes.
- UUID-based storage and cleanup of path components in the original filename.
- Non-PDF text file, `.pdf` file with non-PDF content, and wrong media type.
- Empty PDF, corrupted PDF, password-protected PDF, oversized PDF, and missing
  file field.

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
