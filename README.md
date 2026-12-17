
# Semantic Document Search

A semantic document search project using document extraction, overlapping text chunks,
Sentence Transformers embeddings, Qdrant vector storage and a FastAPI service.

## Architecture

```mermaid
flowchart TD
    A[PDF / DOCX / TXT] --> B[Text Extraction]
    B --> C[Chunking + Metadata]
    C --> D[Sentence Transformers]
    D --> E[Qdrant Vector Database]
    F[Client Query] --> G[FastAPI]
    G --> H[Query Embedding]
    H --> E
    E --> I[Ranked Search Results]
    I --> G
    G --> J[Source, Page, Score, Text]
```

## Project structure

```text
.
├── data/
├── src/
│   ├── pipeline.py
│   └── api.py
├── tests/
│   ├── test_pipeline.py
│   └── test_api.py
├── qdrant_storage/
├── chunks.jsonl
└── README.md
```

## Setup

Create and activate a Python environment, then install the dependencies:

```powershell
python -m venv .venv
.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
```

Set the API key in the terminal before starting the service:

```powershell
$env:SEMANTIC_SEARCH_API_KEY = "replace-with-a-long-random-secret"
```

For local Qdrant storage, set `QDRANT_LOCAL_PATH` to the reused Day 4 `qdrant_storage` folder. The notebook creates a safe `.env.example` template in the Day 5 project. Copy it to `.env` locally and set the actual paths and API key. Never commit `.env`. The embedding model is `sentence-transformers/all-MiniLM-L6-v2`.

Example PowerShell command (use the exact path printed by the notebook setup cell):

```powershell
$env:QDRANT_LOCAL_PATH = "D:\\week 6 day4\\qdrant_storage"
```

## Start the API

Run from the project root:

```powershell
uvicorn src.api:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

## Index a document

Use the `POST /documents` endpoint in `/docs` and upload a PDF, DOCX or TXT file.
The response includes the source filename and number of chunks indexed.

Uploading a file with the same source filename replaces its existing chunks.

## Search API example

Request:

```http
POST /search
X-API-Key: <your-api-key>
Content-Type: application/json
```

```json
{
  "query": "How does the leave policy handle annual leave?",
  "top_k": 5,
  "doc_type": "pdf",
  "source": null,
  "min_score": 0.35
}
```

The response returns ranked chunks with source, page, section, similarity score and text.

## Other endpoints

- `GET /health` — health check.
- `GET /documents` — list indexed source documents (API key required).
- `POST /documents` — upload and index PDF, DOCX or TXT (API key required).
- `DELETE /documents/{source}` — remove all chunks for a source (API key required).
- `POST /search/batch` — search several queries (API key required).

## Retrieval evaluation

The notebook creates 20 evaluation queries with expected source/page labels.
It calculates hit@1, hit@3, hit@5 and mean reciprocal rank (MRR), then compares
the Day 4 chunk configuration with a 300-token / 50-token-overlap configuration.

The measured results are shown below and are also stored in `day5_experiment_comparison.csv`.

### Measured evaluation results

```text
                     configuration  hit@1  hit@3  hit@5   MRR
       Config A — Day 4 chunk size   0.55    0.7   0.75 0.635
Config B — 300 tokens / 50 overlap   0.50    0.7   0.70 0.575
```


### Search latency (20 searches)

- p50: 41.52 ms
- p95: 142.64 ms
 The three weakest queries are stored in
`day5_three_worst_queries.csv`.

## Tests

Run:

```powershell
pytest -q
```

The API tests cover request validation, public health check, API-key protection,
unsupported uploads and empty uploads.

## Limitations

- Scanned PDFs without an OCR text layer may not produce extractable text.
- Search quality depends on document quality, chunk size, metadata and embedding model.
- The local Qdrant storage mode is intended for a single local process at a time.
- The API key is a simple shared-key protection mechanism; production deployment
  should use a managed secret store, HTTPS, access controls and monitoring.
- Evaluation queries are generated from indexed chunks. A manually authored,
  independently reviewed benchmark is recommended for production evaluation.
