# Context-Aware Semantic Caching for RAG Applications

A RAG-based document question-answering system that reuses answers to
semantically similar questions **only when the document chunks supporting those
answers are still current**.

> **Project status: Stage 6 (Conventional semantic cache) is complete.**
> The application validates an uploaded PDF, extracts its text with pypdf,
> splits each page into overlapping chunks, creates embeddings with Sentence
> Transformers, stores document and chunk metadata in SQLite, adds the chunk
> vectors to a FAISS index, and answers questions by retrieving relevant chunks
> and sending them to Gemini with source references. Repeated identical
> questions use the exact-match cache, and semantically similar questions use
> the conventional semantic cache (cosine similarity threshold). Duplicate PDF
> uploads are rejected by content hash. Source dependency tracking,
> invalidation, evaluation, and the frontend are still planned.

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
```

### Context-aware semantic caching flow (Stage 7, planned)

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
exact-match cache, and Stage 6 adds a conventional semantic cache that can
reuse answers for paraphrased questions. Stage 6 does **not** yet check whether
the cached answer's source chunks are still current; source freshness and
selective invalidation are added in Stage 7.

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
| SQLite (Python `sqlite3`) | Document, chunk, and cached-answer data including question embeddings; later dependencies and logs | In use (Stages 3-6: documents, chunks, exact_cache with embeddings) |
| python-dotenv | Loads Gemini settings from the local `.env` file | In use (Stage 4) |
| Google Gen AI SDK (`google-genai`) | Calls the Gemini API for grounded answer generation | In use (Stage 4) |
| HTML, CSS, JavaScript | Browser interface | Planned |

Runtime dependencies are `fastapi`, `uvicorn[standard]`, `pypdf`,
`python-multipart`, `sentence-transformers` (which installs PyTorch, NumPy, and
other packages it needs), `faiss-cpu`, `python-dotenv`, and `google-genai`.
Test-only dependencies are `pytest` and `httpx2`. The remaining technologies
will be added when the stage that needs them is implemented.

## 5. Current folder structure (Stage 6)

```text
MP2/
├── app/
│   ├── __init__.py                 # Marks app/ as a Python package
│   ├── main.py                     # FastAPI app, router registration, GET /health
│   ├── config.py                   # Paths plus Gemini and cache settings from .env
│   ├── database.py                 # SQLite setup for documents, chunks, cache + embeddings
│   ├── routes/
│   │   ├── __init__.py             # Marks routes/ as a Python package
│   │   ├── documents.py            # POST /documents/upload and upload reading
│   │   └── questions.py            # POST /questions/ask request/response models
│   └── services/
│       ├── __init__.py             # Marks services/ as a Python package
│       ├── document_service.py     # PDF validation, extraction, UUID storage, indexing call
│       ├── chunking.py             # Page-aware text splitting and chunk metadata
│       ├── embeddings.py           # Sentence Transformer model wrapper
│       ├── indexing_service.py     # Indexes uploads and searches similar chunks
│       ├── vector_store.py         # FAISS index persistence and search
│       └── rag.py                  # Exact/semantic cache, retrieval, Gemini prompt, sources
├── tests/
│   ├── __init__.py                 # Marks tests/ as a Python package
│   ├── conftest.py                 # Isolates uploads, SQLite, and FAISS for every test
│   ├── helpers.py                  # Test PDF builder and small helpers
│   ├── test_chunking.py            # Chunk size, overlap, page numbers, hashes
│   ├── test_database.py            # SQLite save, lookup, rollback, cascade delete
│   ├── test_document_upload.py     # Stage 2 API tests for success and error cases
│   ├── test_embeddings_and_similarity.py  # Real model and semantic search tests
│   ├── test_exact_cache.py         # Stage 5 exact-match cache hit/miss behavior
│   ├── test_semantic_cache.py      # Stage 6 similarity hits, threshold, fallbacks
│   ├── test_indexing.py            # Upload -> chunks -> SQLite -> FAISS wiring
│   ├── test_rag.py                 # Stage 4 ask endpoint with mocked Gemini
│   └── test_vector_store.py        # FAISS add, search, persistence, errors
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

## 6. Upload API (Stage 2, extended by Stages 3-5)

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
  untouched until the Stage 7 delete feature is added.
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

Stage 3 creates two tables (Stage 5 later adds the cache table described in
section 9):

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
app/services/invalidation.py   # Stage 7: find and invalidate affected cache entries
frontend/                      # Stage 9: index.html, styles.css, app.js
```

Exact and semantic cache lookup live in `app/services/rag.py`; the shared
`exact_cache` table (including question embeddings) lives in `app/database.py`.
Document update/delete routes, dependency/freshness validation, evaluation
scripts, and the frontend are not part of the current stage.

## 8. Stage 4: Basic RAG question answering

Stage 4 introduced the question endpoint that retrieves relevant chunks from
the indexed documents and asks Gemini for an answer grounded in those chunks.
Stage 5 adds an exact-match lookup first (section 9), and Stage 6 adds a
semantic-similarity lookup next (section 10). The flow below describes how a
fresh answer is produced on the first ask or a cache miss.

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
   (see section 11.3).
2. Start the server with `python -m uvicorn app.main:app`.
3. Upload a PDF through Swagger UI or `curl.exe` (section 12).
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
3. On a cache hit, the saved answer, sources, model, and token usage are
   returned with `"cache_hit": true`, `"cache_hit_type": "exact"`, and
   `"cache_similarity": null`. Embedding and retrieval are skipped.
4. On an exact-cache miss, Stage 6 checks semantic similarity (section 10). If
   that also misses, the Stage 4 flow runs and the result is stored in SQLite
   with `"cache_hit": false` and `"cache_hit_type": null`.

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
for both exact and semantic lookups.

### 9.3 What is and is not cached

- Cached: answers that came from Gemini after retrieving at least one chunk.
- Not cached: the fixed no-documents message, so uploading a PDF after asking a
  question still allows the same question to search the new document.
- Case and spacing differences hit the exact cache:
  `"What is the policy?"` and `"  WHAT is   the policy?  "` match.
- Punctuation differences and paraphrases miss the **exact** cache. Stage 6
  checks them with semantic similarity; sufficiently similar questions can still
  return a cached answer with `cache_hit_type: "semantic"`.
- Document changes/deletions do not invalidate entries yet. Invalidation arrives
  in Stage 7.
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
in the comparison. Existing rows, files, and answers are not deleted.

### 10.3 Cache fields in the response

| Field | Fresh answer | Exact hit | Semantic hit |
| --- | --- | --- | --- |
| `cache_hit` | `false` | `true` | `true` |
| `cache_hit_type` | `null` | `"exact"` | `"semantic"` |
| `cache_similarity` | `null` | `null` | cosine score (for example `0.95`) |

The fixed no-documents message is still not cached, and the same `top_k` is
required for a semantic match.

### 10.4 Important limitation

Because this stage compares only question similarity, a cached answer can become
outdated if a supporting document is later changed or deleted; the conventional
cache has no way to know. Document update/delete endpoints and chunk-dependency
validation are not part of Stage 6. Stage 7 will record which chunks supported
each cached answer and invalidate only affected entries when those chunks change.

### 10.5 Test the semantic cache

1. Restart the server so it loads the Stage 6 code.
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

## 11. Setup on Windows

The commands below are for **PowerShell**, run from the project root
(`C:\MP2` in this workspace).

### 11.1 Create and activate a virtual environment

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

### 11.2 Install dependencies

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

### 11.3 Create a local `.env` (required for question answering)

Stages 4 and 6 read the Gemini settings and semantic-cache threshold from
`C:\MP2\.env`. Copy the template and edit it:

```powershell
Copy-Item .env.example .env
notepad .env
```

In `.env`, set your real key and a model available to your account:

```env
GEMINI_API_KEY=your_real_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
SEMANTIC_CACHE_THRESHOLD=0.85
```

- No quotes or spaces around `=`.
- The application loads `.env` from the project root at startup, so restart
  the server after changing it.
- `.env` is ignored by Git; confirm with `git check-ignore -v .env`. Never
  commit, screenshot, or share it. `.env.example` stays a placeholder template.
- `SEMANTIC_CACHE_THRESHOLD` is optional; if omitted or invalid, it falls back to
  `0.85`. The other names in `.env.example` still document fixed constants in
  code (upload folder, database path, index path, embedding model).
- Without a valid key and model, uploads and `/health` still work, but
  `/questions/ask` returns `503`.

### 11.4 Run the application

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

### 11.5 Run the automated tests

```powershell
python -m pytest -v
```

The semantic similarity tests use the real Sentence Transformer model. If it
is not in the local Hugging Face cache yet, the first run downloads it; allow
a few minutes for that first run.

## 12. Test PDF upload through Swagger UI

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

## 13. Test the health check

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

## 14. Automated tests

`tests/conftest.py` redirects `data/uploads/`, `data/app.db`, and
`data/faiss.index` to a temporary folder for every test, so the real `data/`
folder is never touched. The suite currently has **88 tests** and covers:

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

## 15. Evaluation plan

Once Stage 7 adds the context-aware variant and the evaluation switches are in
place, the four system variants will be compared using actual experiments:

1. Normal RAG without caching.
2. Exact-match caching.
3. Conventional semantic caching based on similarity.
4. Context-aware semantic caching.

Planned measurements include LLM generation request count, cache hit rate,
response latency, stale-answer rate, unnecessary invalidations, answer
correctness, token usage, and estimated API cost. No performance numbers are
claimed yet because none of these experiments has been run.

## 16. Troubleshooting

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
from their stored file. Earlier duplicate uploads that are already in the
database are not deleted automatically.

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
- Free-tier rate limits reached; wait and try again later.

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

This is the known limitation of the conventional Stage 6 semantic cache: it
checks question similarity but not whether supporting chunks changed. Document
update/delete endpoints and automatic invalidation are added in Stage 7. Until
then, avoid reusing stale cached entries after changing documents (there is no
cache-clear endpoint yet).

### `ImportError` or `ModuleNotFoundError` for `faiss`, `sentence_transformers`, or `google.genai`

Run the install command from section 11.2 using the project's virtual
environment, then confirm that VS Code / Pylance uses
`C:\MP2\.venv\Scripts\python.exe` (see the Pylance section above).
