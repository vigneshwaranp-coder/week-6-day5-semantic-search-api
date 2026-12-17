
import os
import sys
import secrets
import hashlib
import numpy as np
import tempfile
import uuid
import numpy as np
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Depends, Header, HTTPException, UploadFile, File
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field, field_validator
from qdrant_client import QdrantClient, models
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[1]
load_dotenv(ROOT_DIR / ".env")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.pipeline import extract_text, chunk_text, stable_chunk_id

COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "week6_semantic_documents")
MODEL_NAME = os.getenv(
    "SENTENCE_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2"
)
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt"}


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    doc_type: Optional[str] = None
    source: Optional[str] = None
    min_score: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value):
        if not value.strip():
            raise ValueError("query must not be blank")
        return value.strip()


class BatchSearchRequest(BaseModel):
    queries: list[SearchRequest] = Field(min_length=1, max_length=20)


def require_api_key(x_api_key: Optional[str] = Header(default=None)):
    expected_key = os.getenv("SEMANTIC_SEARCH_API_KEY")
    if not expected_key:
        raise HTTPException(status_code=503, detail="API key is not configured")
    if not x_api_key or not secrets.compare_digest(x_api_key, expected_key):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return True


def make_qdrant_client():
    mode = os.getenv("QDRANT_MODE", "local").lower()
    if mode == "server":
        return QdrantClient(
            url=os.getenv("QDRANT_URL", "http://localhost:6333"),
            api_key=os.getenv("QDRANT_API_KEY") or None
        )
    return QdrantClient(path=os.getenv("QDRANT_LOCAL_PATH", str(ROOT_DIR / "qdrant_storage")))


@asynccontextmanager
async def lifespan(app: FastAPI):
    from sentence_transformers import SentenceTransformer

    app.state.model = SentenceTransformer(MODEL_NAME)
    app.state.qdrant = make_qdrant_client()

    existing = {
        item.name for item in app.state.qdrant.get_collections().collections
    }
    if COLLECTION_NAME not in existing:
        dimension = app.state.model.get_sentence_embedding_dimension()
        app.state.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=dimension,
                distance=models.Distance.COSINE
            ),
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100)
        )
        for field_name in ["doc_type", "source_file", "document_id"]:
            app.state.qdrant.create_payload_index(
                collection_name=COLLECTION_NAME,
                field_name=field_name,
                field_schema=models.PayloadSchemaType.KEYWORD
            )

    yield
    app.state.qdrant.close()


app = FastAPI(
    title="Semantic Document Search API",
    version="1.0.0",
    lifespan=lifespan
)


def create_filter(doc_type=None, source=None):
    conditions = []
    if doc_type:
        conditions.append(models.FieldCondition(
            key="doc_type",
            match=models.MatchValue(value=doc_type)
        ))
    if source:
        conditions.append(models.FieldCondition(
            key="source_file",
            match=models.MatchValue(value=source)
        ))
    return models.Filter(must=conditions) if conditions else None


def run_search(model, qdrant, request: SearchRequest):
    query_vector = model.encode(
        [request.query],
        normalize_embeddings=True,
        convert_to_numpy=True
    )[0].astype(np.float32).tolist()

    response = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=create_filter(request.doc_type, request.source),
        limit=request.top_k,
        with_payload=True,
        score_threshold=request.min_score
    )

    results = []
    for point in response.points:
        payload = point.payload or {}
        results.append({
            "source": payload.get("source_file"),
            "page": payload.get("page"),
            "section": payload.get("section", payload.get("page")),
            "score": float(point.score),
            "text": payload.get("text", "")
        })
    return {"results": results}


@app.get("/health")
async def health():
    return {"status": "ok", "service": "semantic-document-search"}


@app.post("/search", dependencies=[Depends(require_api_key)])
async def search_documents(request: SearchRequest):
    try:
        return await run_in_threadpool(
            run_search, app.state.model, app.state.qdrant, request
        )
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Search storage/model error: {exc}")


@app.post("/search/batch", dependencies=[Depends(require_api_key)])
async def batch_search(request: BatchSearchRequest):
    try:
        output = []
        for item in request.queries:
            result = await run_in_threadpool(
                run_search, app.state.model, app.state.qdrant, item
            )
            output.append({"query": item.query, **result})
        return {"results": output}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Batch search error: {exc}")


@app.get("/documents", dependencies=[Depends(require_api_key)])
async def list_documents():
    try:
        documents = {}
        offset = None
        while True:
            points, offset = app.state.qdrant.scroll(
                collection_name=COLLECTION_NAME,
                limit=256,
                offset=offset,
                with_payload=["source_file", "doc_type", "title"],
                with_vectors=False
            )
            for point in points:
                payload = point.payload or {}
                source = payload.get("source_file")
                if source:
                    documents[source] = {
                        "source": source,
                        "doc_type": payload.get("doc_type"),
                        "title": payload.get("title")
                    }
            if offset is None:
                break
        return {"documents": list(documents.values()), "count": len(documents)}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Document listing failed: {exc}")


def index_uploaded_file(model, qdrant, source, file_bytes, suffix):
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp_file:
        temp_file.write(file_bytes)
        temp_path = Path(temp_file.name)

    try:
        sections = extract_text(temp_path)
    finally:
        temp_path.unlink(missing_ok=True)

    if not sections:
        raise ValueError("No readable text was found in the uploaded file")

    document_id = hashlib.sha256(source.encode("utf-8") + file_bytes).hexdigest()
    new_chunks = []

    for section in sections:
        page_number = section.get("page", 1)
        pieces = chunk_text(section["text"], chunk_size=450, overlap=75)
        for chunk_index, piece in enumerate(pieces):
            chunk_id = stable_chunk_id(
                document_id, page_number, chunk_index, piece["text"]
            )
            new_chunks.append({
                "chunk_id": chunk_id,
                "text": piece["text"],
                "metadata": {
                    "document_id": document_id,
                    "source_file": source,
                    "title": Path(source).stem,
                    "doc_type": suffix.lstrip("."),
                    "page": page_number,
                    "section": page_number,
                    "chunk_index": chunk_index,
                    "start_token": piece["start_token"],
                    "end_token": piece["end_token"]
                }
            })

    if not new_chunks:
        raise ValueError("The uploaded file did not produce any text chunks")

    vectors = model.encode(
        [item["text"] for item in new_chunks],
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False
    )

    # Re-uploading the same source replaces its old chunks.
    qdrant.delete(
        collection_name=COLLECTION_NAME,
        points_selector=models.FilterSelector(
            filter=models.Filter(
                must=[models.FieldCondition(
                    key="source_file",
                    match=models.MatchValue(value=source)
                )]
            )
        ),
        wait=True
    )

    points = []
    for item, vector in zip(new_chunks, vectors):
        payload = {
            **item["metadata"],
            "chunk_id": item["chunk_id"],
            "text": item["text"]
        }
        points.append(models.PointStruct(
            id=str(uuid.uuid5(uuid.NAMESPACE_URL, item["chunk_id"])),
            vector=vector.astype(np.float32).tolist(),
            payload=payload
        ))

    for start in range(0, len(points), 128):
        qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=points[start:start + 128],
            wait=True
        )

    return len(new_chunks)


@app.post("/documents", dependencies=[Depends(require_api_key)])
async def upload_document(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail="Unsupported file type. Upload PDF, DOCX or TXT."
        )

    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    try:
        chunk_count = await run_in_threadpool(
            index_uploaded_file,
            app.state.model,
            app.state.qdrant,
            Path(file.filename).name,
            file_bytes,
            suffix
        )
        return {
            "source": Path(file.filename).name,
            "chunks_indexed": chunk_count,
            "status": "indexed"
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Storage/indexing failure: {exc}")


@app.delete("/documents/{source}", dependencies=[Depends(require_api_key)])
async def delete_document(source: str):
    try:
        result = app.state.qdrant.delete(
            collection_name=COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[models.FieldCondition(
                        key="source_file",
                        match=models.MatchValue(value=source)
                    )]
                )
            ),
            wait=True
        )
        return {"source": source, "status": "deleted", "operation_id": result.operation_id}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Storage deletion failed: {exc}")
