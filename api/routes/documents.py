"""Document management API routes."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse

from api.schemas.document_schema import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    UploadResponse,
)
from src.ingestion.chunker import ChunkingStrategy, get_chunker
from src.ingestion.document_loader import load_document
from src.ingestion.preprocessor import preprocess
from src.utils.exceptions import (
    DocumentLoadError,
    DocumentNotFoundError,
    FileTooLargeError,
    UnsupportedFileTypeError,
    VectorStoreError,
)
from src.utils.helpers import generate_doc_id
from src.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])

ALLOWED_EXTENSIONS: set[str] = {".pdf", ".docx", ".txt"}
MAX_FILE_SIZE_MB: int = 50
_DOCUMENT_REGISTRY: dict[str, dict] = {}  # In-memory doc metadata index


def get_pipeline_components():
    """Dependency: returns (embedder, vector_store) from app state."""
    from api.main import app

    return app.state.embedder, app.state.vector_store, app.state.retriever


@router.post("/upload", response_model=UploadResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
) -> UploadResponse:
    """Upload and ingest a document into the vector store.

    Accepts PDF, DOCX, and TXT files up to 50 MB.

    Args:
        file: Uploaded file object.

    Returns:
        Upload status with generated doc_id and chunk count.
    """
    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"File type '{suffix}' not supported. Allowed: {ALLOWED_EXTENSIONS}",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {MAX_FILE_SIZE_MB} MB size limit.",
        )

    doc_id = generate_doc_id()

    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = tmp.name

        documents = load_document(tmp_path)
    except UnsupportedFileTypeError as exc:
        raise HTTPException(status_code=415, detail=exc.message) from exc
    except FileTooLargeError as exc:
        raise HTTPException(status_code=413, detail=exc.message) from exc
    except DocumentLoadError as exc:
        raise HTTPException(status_code=422, detail=exc.message) from exc
    finally:
        if "tmp_path" in dir() and os.path.exists(tmp_path):
            os.unlink(tmp_path)

    from api.main import app

    embedder = app.state.embedder
    vector_store = app.state.vector_store
    retriever = app.state.retriever

    chunker = get_chunker(ChunkingStrategy.FIXED)
    all_chunks = []
    for doc in documents:
        cleaned = preprocess(doc.content)
        doc.metadata["doc_id"] = doc_id
        chunks = chunker.chunk_document(cleaned, doc.metadata)
        all_chunks.extend(chunks)

    texts = [c.content for c in all_chunks]
    embeddings = embedder.embed_texts(texts)
    vector_store.add_documents(all_chunks, embeddings, session_id=doc_id)

    # Update BM25 index
    retriever.index_corpus(all_chunks)

    # Register metadata for listing
    _DOCUMENT_REGISTRY[doc_id] = {
        "doc_id": doc_id,
        "filename": file.filename,
        "file_type": suffix.lstrip("."),
        "upload_timestamp": documents[0].metadata.get("upload_timestamp", ""),
        "file_size_bytes": len(raw_bytes),
        "total_chunks": len(all_chunks),
    }

    logger.info("Document ingested", doc_id=doc_id, chunks=len(all_chunks))
    return UploadResponse(
        doc_id=doc_id,
        filename=file.filename or "",
        chunks_created=len(all_chunks),
        status="success",
    )


@router.get("/", response_model=DocumentListResponse)
async def list_documents() -> DocumentListResponse:
    """List all ingested documents.

    Returns:
        List of document metadata records.
    """
    docs = [DocumentInfo(**v) for v in _DOCUMENT_REGISTRY.values()]
    return DocumentListResponse(documents=docs, total=len(docs))


@router.delete("/{doc_id}", response_model=DeleteResponse)
async def delete_document(doc_id: str) -> DeleteResponse:
    """Remove a document and all its chunks from the vector store.

    Args:
        doc_id: Document UUID to remove.

    Returns:
        Deletion confirmation with chunk count.
    """
    from api.main import app

    vector_store = app.state.vector_store

    try:
        removed = vector_store.delete_document(doc_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=exc.message) from exc
    except VectorStoreError as exc:
        raise HTTPException(status_code=500, detail="Failed to delete document.") from exc

    _DOCUMENT_REGISTRY.pop(doc_id, None)
    logger.info("Document deleted via API", doc_id=doc_id)
    return DeleteResponse(doc_id=doc_id, chunks_removed=removed, status="deleted")
