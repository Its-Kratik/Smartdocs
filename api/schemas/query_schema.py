"""Pydantic schemas for the Q&A query endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CitationOut(BaseModel):
    """Serialised citation for API responses."""

    filename: str
    page_number: int
    chunk_index: int
    content_preview: str


class QueryRequest(BaseModel):
    """Request body for the /query endpoint."""

    question: str = Field(
        ...,
        min_length=5,
        max_length=500,
        description="Natural language question",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=10,
        description="Number of chunks to retrieve",
    )
    doc_ids: list[str] | None = Field(
        default=None,
        description="Optional list of document IDs to restrict retrieval",
    )


class QueryResponse(BaseModel):
    """Response body from the /query endpoint."""

    answer: str = Field(..., description="Generated answer text")
    citations: list[CitationOut] = Field(
        default_factory=list,
        description="Source citations for the answer",
    )
    confidence_score: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence in the answer (0–1)"
    )
    is_partial: bool = Field(
        ..., description="True if context only partially answered the query"
    )
    retrieved_chunks: int = Field(..., description="Total chunks retrieved")
    latency_ms: float = Field(..., description="Total pipeline latency in ms")
    is_grounded: bool = Field(
        default=True, description="False if hallucination was detected"
    )
    grounding_issues: list[str] = Field(
        default_factory=list,
        description="Specific ungrounded claims (empty when grounded)",
    )
