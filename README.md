# Context-Aware Semantic Caching for RAG Applications

A RAG-based document question-answering system that reuses answers to
semantically similar questions **only when the document chunks supporting those
answers are still current**.

> **Project status: Stage 8 (Evaluation and performance metrics) is complete.**
> The application validates an uploaded PDF, extracts its text with pypdf,
> splits each page into overlapping chunks, creates embeddings with Sentence
> Transformers, stores document and chunk metadata in SQLite, adds the chunk
> vectors to a FAISS index, and answers questions by retrieving relevant chunks
> and sending them to Gemini with source references. Repeated identical
> questions use the exact-match cache, and semantically similar questions use
> the semantic cache (cosine similarity threshold). Cached answers record the
> document chunks they depend on, and a cached answer is returned only when
> those chunks are still unchanged. Documents can be listed, updated, or
> deleted; only cache entries affected by changed or removed chunks are
> invalidated. Duplicate PDF uploads are rejected by content hash. Four cache
> variants (`off`, `exact`, `semantic`, `context_aware`) can be compared with
> the evaluation harness, which writes actual request, correctness, latency,
> token, and invalidation measurements. The frontend is still planned.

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

Stage 4: Client -> POST /questions/ask {"question": "..."}
              -> app/routes/questions.py
                   -> validate question and top_k
              -> app/services/rag.py
                   -> app/services/indexing_service.py
                        -> embed question, search FAISS, read chunk rows from SQLite
                   -> build numbered [Source N] prompt and call Gemini
              <- 200 JSON answer with source references and token usage

Stage 5: before Stage 4 retrieval on POST /questions/ask
              -> app/services/rag.py
                   -> normalize question: trim, lowercase, collapse whitespace
                   -> app/database.py
                        -> look up (normalized_question, top_k) in exact_cache
              <- cache hit: 200 saved answer + sources with cache_hit true
                 (no embedding, no FAISS/SQLite chunk retrieval, no Gemini)
              <- cache miss: continue to Stage 6 (or Stage 4 if no match)

Stage 6: after an exact-cache miss on POST /questions/ask
              -> app/services/rag.py
                   -> embed the question once with all-MiniLM-L6-v2
                   -> app/database.py
                        -> read cached answers for the same top_k,
                           including their saved question_embedding
                   -> compute cosine similarity against cached questions
              <- semantic hit (best score >= SEMANTIC_CACHE_THRESHOLD):
                 200 saved answer + sources, cache_hit true,
                 cache_hit_type "semantic", cache_similarity score
                 (no FAISS chunk retrieval, no Gemini)
              <- miss: reuse the same question embedding for Stage 4 retrieval,
                 generate a fresh answer, save the answer + question embedding
                 in SQLite, return cache_hit false

Stage 7: before every exact or semantic cache hit, and on document changes
              -> app/services/rag.py
                   -> app/database.py
                        -> compare saved cache_dependencies with current
                           chunks and content hashes
              <- dependencies unchanged: return cached answer
              <- stale, missing, or legacy entry: delete that cache entry and
                 produce a fresh answer
              -> app/routes/documents.py
                   -> PUT /documents/{document_id} (replace PDF)
                        -> reuse unchanged chunk rows and FAISS vectors
                        -> remove changed/removed chunks from SQLite + FAISS
                        -> invalidate only cache entries depending on them
                   -> DELETE /documents/{document_id}
                        -> remove document, chunks, file, FAISS vectors, and
                           only cache entries depending on its chunks
              <- JSON summary including invalidated_cache_entries

Stage 8: evaluation harness -> evaluation/run_evaluation.py
              -> isolate temporary uploads, SQLite, and FAISS per variant
              -> run the same upload -> ask -> paraphrase -> update -> delete
                 scenario for CACHE_MODE = off, exact, semantic, context_aware
              -> record generation requests, cache hits, correctness,
                 stale answers, latency, token usage, and invalidations
              <- JSON report plus terminal summary
```

### Context-aware semantic caching flow (Stage 7)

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

Stage 4 implemented the right-hand "no valid entry" branch. Stage 5 added an
exact-match cache, and Stage 6 added a conventional semantic cache that can
reuse answers for paraphrased questions. Stage 7 now connects cached answers
to the specific chunk rows and content hashes that supported them and validates
those dependencies before returning any cached answer.

### Document update/delete flow (Stage 7)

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
| SQLite (Python `sqlite3`) | Document, chunk, cached-answer, question-embedding, and chunk-dependency data; later logs | In use (Stages 3-7: documents, chunks, exact_cache with embeddings, cache_dependencies) |
| python-dotenv | Loads Gemini and cache settings from the local `.env` file | In use (Stages 4, 6, and 8) |
| Google Gen AI SDK (`google-genai`) | Calls the Gemini API for grounded answer generation | In use (Stage 4) |
| Python standard-library evaluation script | Runs the repeatable four-variant benchmark and writes JSON metrics | In use (Stage 8) |
| HTML, CSS, JavaScript | Browser interface | Planned |

Runtime dependencies are `fastapi`, `uvicorn[standard]`, `pypdf`,
`python-multipart`, `sentence-transformers` (which installs PyTorch, NumPy, and
other packages it needs), `faiss-cpu`, `python-dotenv`, and `google-genai`.
Test-only dependencies are `pytest` and `httpx2`. The remaining technologies
will be added when the stage that needs them is implemented.

## 5. Current folder structure (Stage 8)

```text
MP2/
├── app/
│   ├── __init__.py                 # Marks app/ as a Python package
│   ├── main.py                     # FastAPI app, router registration, GET /health
│   ├── config.py                   # Paths plus Gemini, threshold, and CACHE_MODE settings
│   ├── database.py                 # SQLite for documents, chunks, cache, embeddings, dependencies
│   ├── routes/
│   │   ├── __init__.py             # Marks routes/ as a Python package
│   │   ├── documents.py            # POST upload + GET/PUT/DELETE document routes
│   │   └── questions.py            # POST /questions/ask request/response models
│   └── services/
│       ├── __init__.py             # Marks services/ as a Python package
│       ├── document_service.py     # PDF validation, extraction, storage, update/delete
│       ├── chunking.py             # Page-aware text splitting and chunk metadata
│       ├── embeddings.py           # Sentence Transformer model wrapper
│       ├── indexing_service.py     # Indexes searches, updates, and removes chunks
│       ├── vector_store.py         # FAISS add/search/remove/update persistence
│       └── rag.py                  # Mode-aware exact/semantic cache, validation, retrieval, Gemini
├── evaluation/
│   ├── __init__.py                 # Marks evaluation/ as a Python package
│   ├── run_evaluation.py           # Stage 8 four-variant benchmark and JSON report writer
│   ├── results.json                # Measured local-extractive benchmark report
│   └── results-gemini.json         # Measured real Gemini benchmark report
├── tests/
│   ├── __init__.py                 # Marks tests/ as a Python package
│   ├── conftest.py                 # Isolates uploads, SQLite, and FAISS for every test
│   ├── helpers.py                  # Test PDF builder and small helpers
│   ├── test_chunking.py            # Chunk size, overlap, page numbers, hashes
│   ├── test_context_aware_cache.py # Stage 7 dependency validation, update/delete invalidation
│   ├── test_database.py            # SQLite save, lookup, rollback, cascade delete, migrations
│   ├── test_document_upload.py     # Stage 2 API tests for success and error cases
│   ├── test_embeddings_and_similarity.py  # Real model and semantic search tests
│   ├── test_evaluation.py          # Stage 8 cache modes and benchmark harness tests
│   ├── test_exact_cache.py         # Stage 5 exact-match cache hit/miss behavior
│   ├── test_semantic_cache.py      # Stage 6 similarity hits, threshold, fallbacks
│   ├── test_indexing.py            # Upload -> chunks -> SQLite -> FAISS wiring
│   ├── test_rag.py                 # Stage 4 ask endpoint with mocked Gemini
│   └── test_vector_store.py        # FAISS add, search, remove, update, errors
├── .vscode/
│   └── settings.json               # Local VS Code interpreter settings (ignored by Git)
├── .env.example                    # Template configuration; copy to local .env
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

## 6. Upload API (Stage 2, extended by later stages)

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
- Duplicate detection uses the **SHA-256 hash of the PDF bytes**, not the
  filename. Uploading the same PDF again — even renamed — returns `409 Conflict`
  before saving, indexing, or calling the embedding model.
- Documents saved before duplicate detection existed have their hash filled in
  from the stored PDF file the next time an upload is checked, so they also
  block duplicates. Existing duplicate rows from earlier uploads are left
  untouched unless you explicitly delete one with
  `DELETE /documents/{document_id}` (section 11.2).
- The same filename with different PDF content is allowed.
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
| PDF bytes match an already indexed document | 409 | `This PDF has already been uploaded. Duplicate documents are not allowed.` |
| Duplicate check cannot read/query the database | 500 | `The PDF could not be checked for duplicates. Please try again.` |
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
  is used for change detection and cache dependency validation in Stage 7.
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

Stage 3 creates two tables; Stages 5-7 later add the cache tables described in
sections 9-11:

```text
documents
  document_id (primary key), original_filename, stored_filename,
  page_count, character_count, uploaded_at, file_hash (SHA-256 of the PDF bytes)

chunks
  id (primary key, auto-increment), document_id (foreign key -> documents),
  chunk_index, page_number, text, character_count, content_hash
```

One document has many chunks. A unique constraint on
`(document_id, chunk_index)` prevents duplicate chunk positions, and deleting a
document row deletes its chunks through `ON DELETE CASCADE`. Older databases
automatically get the `file_hash` column and a lookup index without losing
existing rows or files.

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
- Stage 7 adds vector removal (`remove_embeddings`) and a combined
  remove/add operation (`update_embeddings`) for document updates and deletes.
  Unchanged chunks keep their existing FAISS vectors.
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

### 7.6 Later modules

Folders and files will be added only when the stage that needs them is
implemented:

```text
frontend/                      # Stage 9: index.html, styles.css, app.js
```

Context-aware cache lookup, dependency validation, and selective invalidation
live in `app/services/rag.py` and `app/database.py`; document update/delete
routes live in `app/routes/documents.py`; the Stage 8 evaluation harness lives
in `evaluation/run_evaluation.py`. The frontend is not part of the current
stage.

## 8. Stage 4: Basic RAG question answering

Stage 4 introduced the question endpoint that retrieves relevant chunks from
the indexed documents and asks Gemini for an answer grounded in those chunks.
Stage 5 adds an exact-match lookup first (section 9), Stage 6 adds a
semantic-similarity lookup next (section 10), and Stage 7 validates each cached
answer's source-chunk dependencies before returning it (section 11). The flow
below describes how a fresh answer is produced on the first ask or a cache
miss/stale entry.

### `POST /questions/ask`

Send a JSON body:

```json
{
  "question": "What does the policy say about facilitation payments?",
  "top_k": 4
}
```

- `question` is required (1-2000 characters after trimming). Blank questions
  are rejected with HTTP 422.
- `top_k` is optional. It defaults to `4` and must be between `1` and `10`. It
  controls how many chunks are retrieved before duplicate content is removed.

Success returns HTTP **200 OK**. Example response (values are illustrative):

```json
{
  "question": "What does the policy say about facilitation payments?",
  "answer": "Facilitation payments are not allowed [Source 2].",
  "sources": [
    {
      "source_number": 1,
      "document_id": "8f14e45f-ea0b-4c5d-9a0e-6d7c8b9a0123",
      "original_filename": "policy.pdf",
      "page_number": 1,
      "chunk_index": 0,
      "similarity_score": 0.545
    }
  ],
  "model": "gemini-3.5-flash-lite",
  "usage": {
    "input_tokens": 455,
    "output_tokens": 169,
    "total_tokens": 624
  },
  "cache_hit": false,
  "cache_hit_type": null,
  "cache_similarity": null
}
```

`cache_hit_type` is `"exact"`, `"semantic"`, or `null` on a miss.
`cache_similarity` is the cosine score for a semantic hit and `null` otherwise.

How a fresh answer is produced (`app/services/rag.py`):

1. The question is trimmed and embedded with the same Sentence Transformer
   model used for chunks.
2. FAISS returns the closest chunk IDs; SQLite supplies their text, filename,
   and page number.
3. Identical chunk content (same SHA-256 hash, for example from uploading the
   same PDF twice) is sent to Gemini only once.
4. Chunks are formatted as numbered excerpts:
   `[Source 1] File: ... | Page: ...`, followed by the question.
5. Gemini is asked to use **only** the provided excerpts, say when they do not
   contain enough information, and cite facts as `[Source N]`. Temperature is
   `0.0` and `max_output_tokens` is `600`.
6. The response lists every chunk sent to Gemini in `sources`, in the same
   `[Source N]` order. An answer may cite only a subset of those sources.
7. When the answer is cached, the SQLite chunk ID and content hash of every
   retrieved source chunk are saved as its dependencies (section 11), so later
   cache hits can check whether those chunks are still unchanged.

If no chunks are indexed, the endpoint returns HTTP 200 with `cache_hit: false`,
`cache_hit_type: null`, `cache_similarity: null`, the fixed answer `I could not
find relevant information in the uploaded documents.`, empty `sources`, and
`null` for `model` and `usage`; Gemini is not called and this message is not
cached.

### Error responses

| Situation | Status | Example `detail` |
| --- | --- | --- |
| Missing, blank, or too long question; `top_k` outside 1-10 | 422 | FastAPI validation error |
| `GEMINI_API_KEY` or `GEMINI_MODEL` missing/placeholder | 503 | `Gemini is not configured. Set GEMINI_API_KEY and GEMINI_MODEL in .env.` |
| Embedding/FAISS/SQLite retrieval fails | 500 | `The uploaded documents could not be searched. Please try again.` |
| Gemini request fails or returns empty text | 502 | `The answer could not be generated right now. Please try again.` |

Gemini errors are logged on the server, but the API key is never printed or
returned in a response.

### Test the question endpoint

1. Make sure `.env` contains your real `GEMINI_API_KEY` and `GEMINI_MODEL`
   (see section 13.3).
2. Start the server with `python -m uvicorn app.main:app`.
3. Upload a PDF through Swagger UI or `curl.exe` (section 14).
4. Call the endpoint from PowerShell:

```powershell
$body = @{
    question = "What does the policy say about facilitation payments?"
    top_k = 4
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
    -Uri "http://127.0.0.1:8000/questions/ask" `
    -ContentType "application/json" `
    -Body $body | ConvertTo-Json -Depth 5
```

Or use Swagger UI at <http://127.0.0.1:8000/docs>: expand **Questions**, click
**POST `/questions/ask`**, click **Try it out**, enter the JSON body, and click
**Execute**.

The first question after starting the server loads the embedding model (about
10-20 seconds). Later new questions in the same process embed the question once,
search FAISS, and call Gemini. Repeated exact questions skip embedding and
retrieval entirely, and similar paraphrases can be answered from the semantic
cache without retrieval or Gemini.

## 9. Stage 5: Exact-match cache

Stage 5 adds a simple cache in front of the Stage 4 RAG flow. It answers a
repeat of the **same normalized question** without embedding, retrieval, or a
Gemini call. Stage 6 adds a semantic-similarity layer after this exact lookup.

### 9.1 How it works

1. The trimmed question is normalized for lookup:
   - trim leading/trailing spaces
   - convert to lowercase
   - collapse repeated internal whitespace
2. The cache key is `(normalized_question, top_k)`. A different `top_k` is a
   different cache entry because it requests a different amount of context.
3. On a cache hit, its saved chunk dependencies are validated first
   (section 11). If they are still current, the saved answer, sources, model,
   and token usage are returned with `"cache_hit": true`,
   `"cache_hit_type": "exact"`, and `"cache_similarity": null`. Embedding and
   retrieval are skipped.
4. On an exact-cache miss or stale entry, Stage 6 checks semantic similarity
   (section 10). If that also misses, the Stage 4 flow runs and the result is
   stored in SQLite with `"cache_hit": false` and `"cache_hit_type": null`.

Normalization and cache decisions live in `app/services/rag.py`; SQLite
lookup/save functions live in `app/database.py`.

### 9.2 SQLite table

`initialize_database()` adds the table automatically to `data/app.db`:

```text
exact_cache
  normalized_question (primary key part), top_k (primary key part),
  question, question_embedding (BLOB, added in Stage 6),
  answer, sources_json, model,
  input_tokens, output_tokens, total_tokens, created_at
```

`sources` is stored as JSON so a cache hit returns the same source references as
the original answer whenever the server restarts. The same table stores entries
for both exact and semantic lookups. Stage 7 adds the `cache_dependencies` table
(section 11.1) that links each cached answer to the current chunk hashes it
relied on.

### 9.3 What is and is not cached

- Cached: answers that came from Gemini after retrieving at least one chunk.
- Not cached: the fixed no-documents message, so uploading a PDF after asking a
  question still allows the same question to search the new document.
- Case and spacing differences hit the exact cache:
  `"What is the policy?"` and `"  WHAT is   the policy?  "` match.
- Punctuation differences and paraphrases miss the **exact** cache. Stage 6
  checks them with semantic similarity; sufficiently similar questions can still
  return a cached answer with `cache_hit_type: "semantic"`.
- Document changes/deletions invalidate affected entries only; Stage 7 checks
  chunk dependencies before a hit and updates/deletes invalidate dependent
  answers (section 11).
- If reading or saving the cache fails, the request logs the error and falls
  back to a fresh Stage 4 answer instead of failing the user's question.

### 9.4 Test the exact cache

1. Upload a PDF and ask a question once in Swagger UI:
   - response has `"cache_hit": false`, `"cache_hit_type": null`
   - Gemini is called
2. Click **Execute** again with the same body:
   - response has `"cache_hit": true`, `"cache_hit_type": "exact"`,
     `"cache_similarity": null`
   - answer, sources, model, and usage match the first response
   - it returns immediately without another Gemini call
3. Change only capitalization or add extra spaces inside the question and
   Execute again: still an exact hit (`"cache_hit_type": "exact"`).
4. Change `top_k` or ask a different question: this misses both caches and Gemini
   is called again.

The cache is stored in `data/app.db`, so it survives a server restart. There is
no cache-clear endpoint yet.

## 10. Stage 6: Conventional semantic cache

Stage 6 adds a similarity-based cache after the exact-match lookup. It can reuse
a cached answer for a paraphrased question when the question embeddings are
close enough. This is a **conventional** semantic cache: it compares questions
only and does not check whether the supporting document chunks changed.

### 10.1 How it works

1. After an exact-cache miss, the cleaned question is embedded once with the
   same Sentence Transformer model used for document chunks.
2. Cached entries with the **same `top_k`** are read from SQLite, including
   their saved `question_embedding` values.
3. Cosine similarity is calculated between the new question embedding and each
   cached question embedding. The best-scoring entry is selected.
4. If the best score is **at or above** `SEMANTIC_CACHE_THRESHOLD`, the cached
   answer, sources, model, and usage are returned with:
   - `"cache_hit": true`
   - `"cache_hit_type": "semantic"`
   - `"cache_similarity": <score>`
   Neither FAISS chunk retrieval nor Gemini is called.
5. If no entry reaches the threshold, the same question embedding is reused for
   Stage 4 retrieval. The fresh answer is returned with `"cache_hit": false`,
   `"cache_hit_type": null`, and `"cache_similarity": null`, and is saved along
   with its question embedding for later exact and semantic lookups.

The threshold is read from the local `.env`:

```env
SEMANTIC_CACHE_THRESHOLD=0.85
```

If it is missing, the default is `0.85`. A higher value is stricter (fewer
semantic hits); a lower value matches more paraphrases but risks returning an
answer to a question that is not really equivalent. Invalid or out-of-range
values log a warning and fall back to `0.85`. Restart the server after changing
it. `.env.example` uses the starting value `0.85`; tune it during evaluation.

### 10.2 SQLite storage and older Stage 5 rows

Stage 6 adds the `question_embedding` BLOB column to the existing `exact_cache`
table. Embeddings are stored as float32 bytes and compared with true cosine
similarity. New fresh answers save their embedding in the same row as the answer,
sources, model, and token usage.

Existing Stage 5 cache rows have no embedding at first. On the next semantic
lookup, the stored question is embedded, saved back into its row, and included
in the comparison. Stage 7 then adds dependency tracking: cache rows created
before Stage 7 have no dependency rows, so they are treated as stale on first
use and regenerated once with dependencies (section 11.1). Existing documents,
chunks, and PDF files are not deleted.

### 10.3 Cache fields in the response

| Field | Fresh answer | Exact hit | Semantic hit |
| --- | --- | --- | --- |
| `cache_hit` | `false` | `true` | `true` |
| `cache_hit_type` | `null` | `"exact"` | `"semantic"` |
| `cache_similarity` | `null` | `null` | cosine score (for example `0.95`) |

The fixed no-documents message is still not cached, and the same `top_k` is
required for a semantic match.

### 10.4 Limitation addressed in Stage 7

A conventional semantic cache compares only question similarity, so a cached
answer could become outdated if a supporting document were later changed or
deleted. Stage 6 intentionally kept that limitation to show the difference
between similarity matching and context awareness. Stage 7 adds chunk
dependency tracking, validation before cache hits, document update/delete
endpoints, and selective invalidation (section 11).

### 10.5 Test the semantic cache

1. Restart the server so it loads the current code. On Stage 7, cache rows
   saved before dependency tracking may be regenerated once on first use.
2. Ask a question once (or reuse a question already cached from Stage 5; its
   embedding is backfilled automatically), for example:
   ```json
   {
     "question": "What does the policy say about facilitation payments?",
     "top_k": 4
   }
   ```
   A fresh answer returns `"cache_hit": false`, `"cache_hit_type": null`; an
   already-cached exact question returns `"cache_hit_type": "exact"`.
3. Ask a paraphrase with the same `top_k`:
   ```json
   {
     "question": "What is the policy on facilitation payments?",
     "top_k": 4
   }
   ```
   Expected: `"cache_hit": true`, `"cache_hit_type": "semantic"`, a
   `cache_similarity` at or above `0.85`, and the previously saved answer and
   sources. Gemini is not called.
4. Ask an unrelated question (for example about library rules): it should miss
   both caches (`"cache_hit": false`) and call Gemini.
5. Change `top_k` for the same paraphrase: it misses because semantic entries are
   matched only within the same `top_k`.
6. If a paraphrase you expect to match does not, lower
   `SEMANTIC_CACHE_THRESHOLD` in `.env`, restart the server, and try again.
   Different embedding models and wording produce different similarity scores.

Semantic hits still embed the incoming question; they skip FAISS retrieval and
Gemini generation. Exact hits skip all three.

## 11. Stage 7: Context-aware semantic cache and invalidation

Stage 7 connects every cached answer to the specific document chunks that
supported it. Before an exact or semantic cached answer is returned, the saved
dependencies are checked against the current chunks. If any supporting chunk
was removed or its content changed, that cache entry is invalidated and a fresh
answer is generated. Document update and delete endpoints perform selective
invalidation at change time as well.

### 11.1 Dependency tracking and validation

`initialize_database()` creates the `cache_dependencies` table in
`data/app.db`:

```text
cache_dependencies
  normalized_question, top_k (composite key with chunk_id)
  chunk_id (foreign key -> chunks.id)
  content_hash (the chunk hash at the time the answer was cached)
```

- When a fresh answer is saved in `exact_cache`, one dependency row is inserted
  for every source chunk sent to Gemini (the same chunks listed in `sources`).
- Before an **exact** cache hit, `app/services/rag.py` checks all dependencies.
- Before a **semantic** cache hit, candidates are checked in similarity order;
  a stale candidate is deleted and the next valid candidate can still be used.
- A cache entry is valid only when it has at least one dependency and every
  dependency still points to a chunk row with the same `content_hash`.
- Invalid or missing dependencies cause the stale cache row to be deleted and
  treated as a cache miss: retrieval and Gemini run, and the fresh answer is
  saved with new dependencies and its question embedding.
- Cache entries created by Stages 5-6 have no dependency rows. They cannot be
  proven fresh, so they are invalidated once on first use and regenerated as
  fresh answers with dependencies. Existing documents, chunks, PDFs, and
  embeddings are not deleted.
- If reading dependencies or checking them fails because of a database error,
  the request logs the error and safely treats the lookup as a miss rather than
  returning an unverified cached answer.

### 11.2 Document endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/documents` | List stored documents with current chunk counts |
| `PUT` | `/documents/{document_id}` | Replace an existing PDF and re-index changed chunks |
| `DELETE` | `/documents/{document_id}` | Delete a document and invalidate dependent cache entries |

`POST /documents/upload` keeps its existing Stage 2 response contract and is
unchanged by Stage 7.

#### `GET /documents`

Returns a JSON list. Example (values are illustrative):

```json
[
  {
    "document_id": "8f14e45f-ea0b-4c5d-9a0e-6d7c8b9a0123",
    "original_filename": "college_policy.pdf",
    "page_count": 3,
    "character_count": 412,
    "uploaded_at": "2026-01-01T10:00:00+00:00",
    "chunk_count": 3
  }
]
```

This makes it easy to copy a `document_id` for the update and delete endpoints.

#### `PUT /documents/{document_id}`

Send a `multipart/form-data` request with one file field named `file`, containing
the replacement PDF. The same PDF validation, extraction, size, and duplicate
rules apply as for upload. A document is allowed to be replaced with its own
current PDF bytes, but PDF bytes belonging to a different document are still
rejected with `409 Conflict`.

Success returns HTTP **200 OK**:

```json
{
  "document_id": "8f14e45f-ea0b-4c5d-9a0e-6d7c8b9a0123",
  "original_filename": "college_policy_v2.pdf",
  "page_count": 3,
  "extracted_character_count": 425,
  "extracted_text_preview": "Attendance requirement: 80 percent. Leave policy: 10 days. ...",
  "chunk_count": 3,
  "reused_chunk_count": 2,
  "replaced_chunk_count": 1,
  "invalidated_cache_entries": 1
}
```

How an update keeps data consistent:

1. The new PDF is validated and extracted before anything is replaced.
2. The new PDF is saved under a new stored filename; the old PDF file stays
   untouched until indexing succeeds.
3. Each new chunk is compared with old chunks by
   `(chunk_index, page_number, content_hash)`.
   - **Unchanged chunks** keep their existing SQLite chunk ID and FAISS vector.
     Cached answers depending on them stay valid.
   - **Changed or removed chunks** are removed from SQLite and FAISS. Any cache
     entry depending on one of those chunks is deleted, and
     `invalidated_cache_entries` reports how many were affected.
   - **New chunks** get new SQLite IDs and new FAISS vectors.
4. The document metadata row is updated (`original_filename`, page count,
   character count, file hash, stored file, upload time).
5. If chunking, embedding, the database update, or the FAISS update fails, the
   SQLite transaction is rolled back, the newly saved PDF file is removed, and
   the old document, old chunks, old PDF file, and cached answers remain
   unchanged. The endpoint returns `500`.

Errors: `404` `Document not found.`; the same `400`/`413`/`415`/`409` messages
as upload; `500` `The PDF could not be indexed for search. Please try again.`
(or a read/storage error message) if the update cannot be completed.

#### `DELETE /documents/{document_id}`

Success returns HTTP **200 OK**:

```json
{
  "document_id": "8f14e45f-ea0b-4c5d-9a0e-6d7c8b9a0123",
  "original_filename": "college_policy.pdf",
  "deleted": true,
  "invalidated_cache_entries": 2
}
```

Deleting a document:

- deletes the document row and its chunks from SQLite,
- deletes only cache entries that depend on any removed chunk (entries using
  other documents remain cached),
- deletes the document's stored PDF from `data/uploads/`, and
- removes its vectors from the FAISS index (best-effort cleanup; if cleanup
  fails, the deleted chunk rows are gone so stale vectors can never be returned
  as sources).

Returns `404` `Document not found.` when the ID does not exist.

### 11.3 How validation and invalidation work together

There are two layers of protection:

1. **Eager invalidation at change time:** `PUT` and `DELETE` detect removed or
   changed chunks and immediately delete only the cache entries that depended
   on them. Unrelated cached answers survive. Unchanged chunks keep their IDs,
   so unaffected entries remain valid.
2. **Lazy validation before every cache hit:** even if a chunk row is changed
   outside the API (for example by a manual database edit), the next exact or
   semantic lookup compares each saved dependency's `content_hash` with the
   current chunk hash. A mismatch invalidates that entry and forces a fresh
   answer.

Cache entries are keyed by normalized question plus `top_k`, so invalidating an
entry does not affect other `top_k` values or other cached questions unless
they also depended on a removed/changed chunk.

### 11.4 Test the context-aware cache

1. Restart the server so it loads the Stage 7 code. On the first start,
   `initialize_database()` creates the `cache_dependencies` table automatically.
   Existing cache rows from Stage 6 have no dependencies, so the first question
   that used one will be a fresh answer (one Gemini call) and will then be
   cached with dependencies.
2. In Swagger UI, use `GET /documents` to see your stored documents and copy a
   `document_id`.
3. Ask a question once (for example `"What does the policy say about
   facilitation payments?"`, `top_k: 4`) and ask it again:
   - first request: `"cache_hit": false`
   - second request: `"cache_hit": true`, `"cache_hit_type": "exact"`
   - a paraphrase above `SEMANTIC_CACHE_THRESHOLD`: `"cache_hit": true`,
     `"cache_hit_type": "semantic"`, `cache_similarity` filled in.
4. Test an update:
   - In Swagger UI, expand **Documents**, click **PUT
     `/documents/{document_id}`**, click **Try it out**, enter the document ID,
     choose a replacement PDF, and click **Execute**.
   - The response reports `chunk_count`, `reused_chunk_count`,
     `replaced_chunk_count`, and `invalidated_cache_entries`.
   - Replacing a document with its exact same PDF (same document ID) returns
     `reused_chunk_count == chunk_count`, `replaced_chunk_count == 0`, and
     `invalidated_cache_entries == 0`; cached answers for that document still
     hit.
   - Replacing it with a PDF that changes one page should keep unchanged chunks
     and invalidate only cache entries that depended on the changed/removed
     chunks. Questions about unchanged chunks still hit; questions about the
     changed chunk miss once, call Gemini, and are cached again with fresh
     dependencies.
5. Test a delete:
   - Use `DELETE /documents/{document_id}` in Swagger UI (or
     `curl.exe -X DELETE "http://127.0.0.1:8000/documents/<document_id>"`).
   - The response shows `deleted: true` and `invalidated_cache_entries`.
   - `GET /documents` no longer lists the document, its PDF is gone from
     `data/uploads/`, and questions that relied on it miss and generate fresh
     answers instead of returning stale cached ones.
6. To verify freshness protection directly, ask a question, change the text of
   one dependent chunk in `data/app.db`, and ask the same or a paraphrased
   question again: the old entry is rejected and regenerated.

There is still no manual cache-clear endpoint; use the document update/delete
endpoints or remove `data/app.db` (which also removes indexed document metadata)
when you intentionally want to reset everything.

### 11.5 Limitations

- Update replaces the whole PDF; there is no partial page-editing endpoint.
- A chunk is considered unchanged only when its chunk index, page number, and
  text hash all match. Reordering pages or moving text to another page is
  treated as a changed chunk for cache purposes, which is the safe choice.
- Only the chunks retrieved for the original answer are recorded as
  dependencies. If Gemini did not cite a particular source, that source is
  still checked because it was part of the grounding context sent to Gemini.
- Like earlier stages, run the server as a single Uvicorn process; the FAISS
  lock protects threads in one process, not multiple worker processes sharing
  the same files.

## 12. Stage 8: Evaluation and performance metrics

Stage 8 adds a `CACHE_MODE` setting and the reproducible benchmark script
`evaluation/run_evaluation.py`. The script runs the same synthetic scenario for
all four system variants and writes actual measurements, including per-request
details, to a JSON report. It never reads or writes the real `data/` folder.

### 12.1 Cache variants

`CACHE_MODE` in `.env` selects the variant; the default and recommended value
for normal use is `context_aware`.

| `CACHE_MODE` | Behavior |
| --- | --- |
| `off` | Normal RAG: no cache lookup and no cache writes. |
| `exact` | Exact normalized question + `top_k` lookup only; no semantic lookup, no dependency tracking, no freshness validation. |
| `semantic` | Exact + cosine-similarity lookup; no dependency tracking, no freshness validation. This matches the conventional Stage 6 baseline. |
| `context_aware` | Exact + semantic lookup with source-chunk dependency validation and selective invalidation (Stages 7-8). |

The `exact` and `semantic` variants intentionally do not save
`cache_dependencies` rows, so they reproduce the conventional caches that can
return stale answers after a document is updated or deleted. The evaluation
script overrides `CACHE_MODE` for each run, so you do not need to edit `.env` to
compare variants. Restart the server after changing `CACHE_MODE` for normal API
use.

### 12.2 Benchmark scenario and measurements

Each variant gets a fresh temporary upload folder, SQLite database, and FAISS
index. The harness uses the FastAPI test client (same routes and validation as
the running app), real PDF extraction, the real Sentence Transformer embedding
model, real SQLite, and real FAISS operations.

The scenario uses a synthetic three-page college policy PDF and 11 requests per
variant:

1. Upload the initial PDF: attendance 75 percent, medical leave 10 days, library
   three books.
2. Ask the attendance question, repeat it exactly, and ask a paraphrase.
3. Ask the leave question and the library question.
4. Update the PDF to change only the attendance page to 80 percent; leave and
   library pages stay byte-for-byte identical.
5. Ask the attendance question and paraphrase again, then the leave and library
   questions.
6. Delete the document, then ask the attendance and leave questions again.

The report records:

- **Generation requests:** fresh answer generations that called the answerer.
- **Cache hits / hit rate:** exact and semantic hits out of all asks.
- **Stale answers / stale answer rate:** answers that still contain an outdated
  fact from the old policy, or a policy fact after the document was deleted.
- **Answer accuracy:** answers matching the current ground truth (updated
  policy, unchanged facts, or the no-documents response).
- **Latency:** mean, median, and p95 per request in milliseconds; optional
  rate-limit sleep added by the harness is excluded.
- **Invalidation counts:** entries invalidated by update/delete, unaffected
  entries preserved after update, unnecessary invalidations (unaffected entries
  lost), and entries remaining after delete.
- **Tokens and cost:** token totals come from the answerer's usage metadata.
  Local mode reports `null` tokens; Gemini mode reports actual token counts.
  Estimated cost is only calculated if you pass optional price flags, so no
  invented pricing is included.

Run the reproducible local benchmark (deterministic extractive answerer, no API
calls or API cost):

```powershell
python evaluation\run_evaluation.py
```

Run against the real Gemini API (uses `GEMINI_API_KEY` and `GEMINI_MODEL` from
`.env`):

```powershell
python evaluation\run_evaluation.py --answerer gemini --min-request-interval 5
```

`--min-request-interval 5` spaces generation calls by at least five seconds,
which keeps the 20-call run under the free-tier limit of 15 requests per
minute. The wait is excluded from reported latency. Optional flags:

```powershell
python evaluation\run_evaluation.py --help
```

By default, the local report is saved to `evaluation/results.json` and the
real-API report is saved to `evaluation/results-gemini.json`; pass `--output`
to choose a different path. Both files in this repository were
generated by the commands above on Windows 11 with Python 3.14.7,
`SEMANTIC_CACHE_THRESHOLD=0.85`, `top_k=1`, and embedding model
`sentence-transformers/all-MiniLM-L6-v2`. Latency values are from one run and
will vary with hardware, network, and API load.

### 12.3 Measured results

Local deterministic answerer (`evaluation/results.json`):

| Variant | Generations | Cache hits (rate) | Stale answers | Accuracy | Mean latency (ms) | Update invalidations | Delete invalidations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | 9 | 0 (0.0%) | 0 | 100.0% | 26.7 | 0 | 0 |
| `exact` | 4 | 7 (63.6%) | 4 | 63.6% | 18.7 | 0 | 0 |
| `semantic` | 3 | 8 (72.7%) | 4 | 63.6% | 26.4 | 0 | 0 |
| `context_aware` | 4 | 5 (45.5%) | 0 | 100.0% | 36.0 | 1 | 3 |

Real Gemini API (`evaluation/results-gemini.json`, model
`gemini-3.5-flash-lite`):

| Variant | Generations | Cache hits (rate) | Stale answers | Accuracy | Mean latency (ms) | Total tokens | Update invalidations | Delete invalidations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `off` | 9 | 0 (0.0%) | 0 | 100.0% | 2358.7 | 1419 | 0 | 0 |
| `exact` | 4 | 7 (63.6%) | 4 | 63.6% | 1408.5 | 625 | 0 | 0 |
| `semantic` | 3 | 8 (72.7%) | 4 | 63.6% | 261.2 | 472 | 0 | 0 |
| `context_aware` | 4 | 5 (45.5%) | 0 | 100.0% | 346.8 | 628 | 1 | 3 |

What these measurements show:

- Caching reduces generation requests: `semantic` uses 3 generations versus 9
  for `off` in this scenario. `context_aware` uses 4 because it regenerates the
  attendance answer after the policy changes.
- The conventional `exact` and `semantic` variants return 4 stale answers
  (36.4% of requests) after the update and delete, lowering accuracy to 63.6%.
- `context_aware` returns 0 stale answers and 100% correct answers. Its cache
  hit rate is lower than `semantic` (45.5% vs 72.7%) because it refuses to serve
  outdated hits; that is the intended tradeoff.
- On the update, `context_aware` invalidates 1 affected entry while preserving
  both unaffected leave/library entries and invalidating 0 unrelated entries.
  On delete, it invalidates all 3 remaining dependent entries and leaves 0
  cached entries behind. The conventional variants cannot invalidate because
  they have no dependency rows.
- `context_aware` uses more tokens than `semantic` in this run (628 vs 472)
  because it performs one additional generation after the document update.
  Cost is left as `null` because no token price was supplied; pass
  `--input-cost-per-million` and `--output-cost-per-million` to compute an
  estimate with your chosen pricing.

### 12.4 Limitations

- The benchmark is a small controlled scenario (one synthetic PDF, one update,
  one delete, 11 asks per variant), not a broad production workload.
- Local mode uses a deterministic extractive answerer, so its latencies measure
  cache/retrieval/embedding overhead without network or Gemini response time.
- Real API latency and token counts vary between runs; the measured values above
  are one actual run, not a fixed guarantee.
- The evaluation does not test concurrent clients or multi-process servers.

## 13. Setup on Windows

The commands below are for **PowerShell**, run from the project root
(`C:\MP2` in this workspace).

### 13.1 Create and activate a virtual environment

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

### 13.2 Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Direct dependencies are pinned to versions verified in this workspace
(Python 3.14.7 on Windows):

- FastAPI 0.169.1 and Uvicorn 0.58.0
- pypdf 7.4.2 and python-multipart 0.0.37
- sentence-transformers 6.3.0, faiss-cpu 1.16.1, and numpy 2.6.0 (Stage 3)
- python-dotenv 1.2.5 and google-genai 3.12.0 (Stage 4)
- pytest 9.2.0 and httpx2 2.18.2 (tests only)

`sentence-transformers` downloads PyTorch and several supporting packages, so
the install can take several minutes and needs a few gigabytes of disk space.
The first upload or test run also downloads the embedding model (about 90 MB)
into the Hugging Face cache; after that the model is loaded from the local
cache.

### 13.3 Create a local `.env` (required for question answering)

Stages 4-8 read the Gemini settings, semantic-cache threshold, and cache mode
from `C:\MP2\.env`. Copy the template and edit it:

```powershell
Copy-Item .env.example .env
notepad .env
```

In `.env`, set your real key and a model available to your account:

```env
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
SEMANTIC_CACHE_THRESHOLD=0.85
CACHE_MODE=context_aware
```

- No quotes or spaces around `=`.
- The application loads `.env` from the project root at startup, so restart
  the server after changing it.
- `.env` is ignored by Git; confirm with `git check-ignore -v .env`. Never
  commit, screenshot, or share it. `.env.example` stays a placeholder template.
- `SEMANTIC_CACHE_THRESHOLD` is optional; if omitted or invalid, it falls back to
  `0.85`.
- `CACHE_MODE` is optional; valid values are `off`, `exact`, `semantic`, and
  `context_aware`. It defaults to `context_aware`. Keep `context_aware` for
  normal use; the evaluation script overrides it per variant.
- The other names in `.env.example` still document fixed constants in code
  (upload folder, database path, index path, embedding model).
- Without a valid key and model, uploads and `/health` still work, but
  `/questions/ask` returns `503`.

### 13.4 Run the application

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

### 13.5 Run the automated tests

```powershell
python -m pytest -v
```

The semantic similarity tests use the real Sentence Transformer model. If it
is not in the local Hugging Face cache yet, the first run downloads it; allow
a few minutes for that first run.

## 14. Test PDF upload through Swagger UI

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

## 15. Test the health check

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

## 16. Automated tests

`tests/conftest.py` redirects `data/uploads/`, `data/app.db`, and
`data/faiss.index` to a temporary folder for every test, so the real `data/`
folder is never touched. The suite currently has **112 tests** and covers:

- `test_document_upload.py` (Stages 2 and 5): `GET /health`; valid multi-page
  PDF extraction, character count, preview, and saved bytes; UUID-based storage
  and cleaned original filenames; non-PDF text, fake PDF content, wrong media
  type, empty, corrupted, password-protected, oversized, and missing file
  field; duplicate PDF rejection (including renamed copies), same-name
  different-content uploads, and hash backfill for older documents.
- `test_chunking.py` (Stage 3): normalization, invalid settings, chunk size
  limit, overlap between neighbouring chunks, sentence-boundary cuts, hard-cut
  fallback, page numbers, sequential chunk indexes, and content hashes.
- `test_database.py` (Stages 3, 5, and 6): saving and reading documents/chunks,
  joined chunk lookups, duplicate-ID rollback, cascade deletion, file-hash
  lookup/backfill, and automatic migrations for `file_hash` and the Stage 6
  `question_embedding` cache column.
- `test_vector_store.py` (Stages 3 and 7): adding and searching vectors in
  FAISS, ordering by similarity, appending to a saved index, removing and
  updating vectors, dimension mismatch errors, and invalid input handling.
- `test_indexing.py` (Stage 3): the upload route chunks, embeds, and stores a
  PDF in both SQLite and FAISS; long pages produce multiple chunks; blank PDFs
  are recorded without chunks; multiple documents share one index; embedding
  or FAISS failures return `500`, roll back SQLite, and remove the PDF.
- `test_embeddings_and_similarity.py` (Stage 3): the real model produces
  384-dimensional normalized vectors; related sentences score higher than
  unrelated ones; paraphrased policy questions retrieve the correct page from
  a three-page PDF.
- `test_rag.py` (Stage 4): `/questions/ask` retrieves chunks, builds the
  numbered prompt, returns the grounded answer, source references, model, cache
  fields, and token usage; respects `top_k`; removes duplicate chunk content;
  handles an empty index without calling Gemini; rejects invalid requests; and
  maps missing Gemini configuration (`503`), Gemini failures (`502`), and
  retrieval failures (`500`) to clear errors. Gemini and the embedder are faked
  here, so these tests need no API key or network access.
- `test_exact_cache.py` (Stages 5 and 6): repeated questions use the exact cache
  without embedding, retrieval, or Gemini; case/whitespace normalization hits
  with `cache_hit_type: "exact"`; punctuation differences move to a semantic hit;
  `top_k` changes miss; the no-documents message is not cached; cache read/write
  failures fall back to a fresh answer; cache entries are saved with sources,
  token usage, and question embeddings.
- `test_semantic_cache.py` (Stage 6): paraphrases hit with
  `cache_hit_type: "semantic"` and a cosine similarity score without retrieval or
  Gemini; unrelated questions miss; the threshold controls hits and is
  inclusive; different `top_k` values do not share semantic matches; older
  cache rows without embeddings are backfilled; semantic lookup failures and
  incompatible embeddings fall back safely; threshold settings parse with a
  safe default.
- `test_context_aware_cache.py` (Stage 7): fresh answers save chunk
  dependencies; exact and semantic hits are rejected when a source chunk hash
  changes; document updates reuse unchanged chunk IDs and invalidate only
  affected cache entries; an answer depending on several chunks is invalidated
  if any one changes; updating with identical content invalidates nothing;
  deletes remove only the target document, file, vectors, and dependent cache
  entries; legacy dependency-less cache rows are regenerated; update/delete
  `404`/duplicate/invalid-file errors are handled; a failed vector update rolls
  back database and cache changes and removes the new PDF file.
- `test_evaluation.py` (Stage 8): `CACHE_MODE` parsing and safe fallback;
  `off` never reads/writes cache; `exact` uses exact hits only and stores no
  dependencies; `semantic` can return stale answers after document updates;
  the full evaluation harness runs all four variants and reports the expected
  request, stale-answer, invalidation, and unaffected-entry preservation counts;
  invalid evaluation options are rejected.

## 17. Troubleshooting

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

### Uploading a PDF returns `409` "This PDF has already been uploaded"

The PDF's exact bytes match a document already indexed in `data/app.db`.
Renaming the file does not bypass this check; upload a different document.
Documents uploaded before duplicate detection existed are hashed automatically
from their stored file. Earlier duplicate uploads already in the database are
not deleted automatically; remove an unwanted one with
`DELETE /documents/{document_id}` if needed.

### The first upload is slow or returns "The PDF could not be indexed for search"

The first chunk embedding call downloads `sentence-transformers/all-MiniLM-L6-v2`
(about 90 MB) from Hugging Face and loads PyTorch. On a slow connection or
without internet access this step can fail. Check your connection and try the
upload again; the model stays in the local cache after the first successful
download. Failed indexing requests return `500`, remove the saved PDF, and
leave no partial database rows behind.

### `POST /questions/ask` returns `503` "Gemini is not configured"

Check that `C:\MP2\.env` exists, contains your real `GEMINI_API_KEY` (not the
`replace_with_...` placeholder), and sets `GEMINI_MODEL` to a model available to
your account. Restart the server after editing `.env`. Do not put the key in
`.env.example` and do not paste it into chat.

### `POST /questions/ask` returns `502` "The answer could not be generated right now"

This means the Gemini request failed or returned no text. Check the server
console for the logged error (the key itself is never logged). Common causes:

- No internet connection or a temporary Gemini service problem.
- An invalid or revoked API key; create a new key in Google AI Studio if needed.
- A model name that is not available to your key; try `gemini-3.5-flash-lite`
  or another model marked Free Tier on the Gemini pricing page.
- Free-tier rate limits reached; wait and try again later. For the Stage 8
  evaluation run, use `--min-request-interval 5` to stay within the 15
  requests/minute free-tier limit.

### `POST /questions/ask` returns `500` "The uploaded documents could not be searched"

Retrieval failed while embedding the question or reading SQLite/FAISS. Confirm
that `data/app.db` and `data/faiss.index` exist and were created by uploads on
this server, then try again. If the files were deleted or replaced, upload the
PDF again to rebuild them.

### A repeated or paraphrased question still shows `"cache_hit": false`

Check `cache_hit_type` and `cache_similarity` too. Exact hits require the same
normalized question and `top_k` (case and extra whitespace are normalized).
Semantic hits require the same `top_k` and a cosine similarity at or above
`SEMANTIC_CACHE_THRESHOLD` (default `0.85`). Different words, a different
`top_k`, or a stricter threshold can miss. Restart the server after changing
`.env`. Also confirm the question was answered from uploaded documents; the
fixed no-documents message is intentionally not cached. If a paraphrase you
expect should match still misses, lower `SEMANTIC_CACHE_THRESHOLD` and retry.

### A cached answer is outdated after changing a document

Stage 7 validates each cached answer against the saved source chunk hashes and
invalidates affected entries on `PUT`/`DELETE`. If you changed the document
through the API, the affected entries should already be gone. Cache rows from
before Stage 7 have no dependencies and are regenerated once on first use. If
you edited `data/app.db` directly, use a `PUT` with the corrected PDF or reset
local runtime data (`data/app.db`, `data/faiss.index`, and `data/uploads/`)
when you intentionally want a clean start. There is no separate cache-clear
endpoint.

### `PUT /documents/{document_id}` returns `404` or `500`

- `404` means the document ID is not in `data/app.db`; check it with
  `GET /documents`.
- `409` on update means the replacement PDF's bytes match a different stored
  document. Replacing a document with its own current PDF bytes is allowed.
- `500` during indexing means chunking, embedding, SQLite, or FAISS failed. The
  update transaction is rolled back, the newly saved file is removed, and the
  old document, PDF file, and cached answers remain unchanged. Check the server
  console for the logged error.

### `ImportError` or `ModuleNotFoundError` for `faiss`, `sentence_transformers`, or `google.genai`

Run the install command from section 13.2 using the project's virtual
environment, then confirm that VS Code / Pylance uses
`C:\MP2\.venv\Scripts\python.exe` (see the Pylance section above).
