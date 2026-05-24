"""Pydantic schemas for document upload and listing endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    """Response returned after a successful document upload."""

    doc_id: str = Field(..., description="Unique document identifier")
    filename: str = Field(..., description="Original filename")
    chunks_created: int = Field(..., ge=0, description="Number of chunks stored")
    status: Literal["success", "partial", "failed"] = Field(
        default="success", description="Ingestion status"
    )


class DocumentInfo(BaseModel):
    """Metadata for a single document in the store."""

    doc_id: str
    filename: str
    file_type: str
    upload_timestamp: str
    file_size_bytes: int
    total_chunks: int


class DocumentListResponse(BaseModel):
    """Response returned when listing all stored documents."""

    documents: list[DocumentInfo]
    total: int


class DeleteResponse(BaseModel):
    """Response returned after deleting a document."""

    doc_id: str
    chunks_removed: int
    status: Literal["deleted"]
