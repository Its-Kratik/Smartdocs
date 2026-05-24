"""Shared pytest fixtures for SmartDocs AI tests."""

from __future__ import annotations

import random
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from src.ingestion.chunker import Chunk
from src.retrieval.hybrid_retriever import RetrievedChunk

EMBEDDING_DIM: int = 1024


# ── Embedding helpers ─────────────────────────────────────────────────────────


def random_vector() -> list[float]:
    """Return a random 1024-dimension unit vector."""
    vec = [random.gauss(0, 1) for _ in range(EMBEDDING_DIM)]
    magnitude = sum(x ** 2 for x in vec) ** 0.5
    return [x / magnitude for x in vec]


# ── Fixtures ──────────────────────────────────────────────────────────────────


@pytest.fixture()
def mock_bedrock_client():
    """Mocked boto3 bedrock-runtime client."""
    with patch("boto3.client") as mock_client:
        client_instance = MagicMock()
        mock_client.return_value = client_instance
        yield client_instance


@pytest.fixture()
def mock_embeddings():
    """BedrockEmbeddings that returns random 1024-dim vectors."""
    embedder = MagicMock()
    embedder.embed_texts.side_effect = lambda texts: [random_vector() for _ in texts]
    embedder.embed_query.side_effect = lambda text: random_vector()
    return embedder


@pytest.fixture()
def sample_chunks() -> list[Chunk]:
    """Five realistic document chunks for testing."""
    base_meta = {
        "filename": "policy.pdf",
        "file_type": "pdf",
        "upload_timestamp": "2024-01-15T10:00:00+00:00",
        "file_size_bytes": 12345,
        "page_number": 1,
        "total_pages": 5,
        "doc_id": "test-doc-id-123",
        "total_chunks": 5,
        "chunking_strategy": "fixed",
    }
    contents = [
        "Our refund policy allows customers to return items within 30 days of purchase.",
        "Items must be in original condition with tags attached for a full refund.",
        "Digital products are non-refundable once downloaded or accessed.",
        "Refunds are processed to the original payment method within 5-10 business days.",
        "For questions about refunds, contact support@company.com.",
    ]
    return [
        Chunk(
            content=text,
            metadata={**base_meta, "chunk_index": idx, "chunk_size_chars": len(text)},
            chunk_id=f"chunk-{idx}",
        )
        for idx, text in enumerate(contents)
    ]


@pytest.fixture()
def sample_retrieved_chunks(sample_chunks) -> list[RetrievedChunk]:
    """RetrievedChunk objects built from sample_chunks."""
    return [
        RetrievedChunk(
            content=c.content,
            metadata=c.metadata,
            semantic_score=0.85 - idx * 0.05,
            bm25_score=10.0 - idx,
            rrf_score=0.9 - idx * 0.05,
            chunk_id=c.chunk_id,
        )
        for idx, c in enumerate(sample_chunks)
    ]


@pytest.fixture()
def mock_chroma_store(sample_chunks):
    """In-memory mock ChromaStore."""
    store = MagicMock()
    store.similarity_search.return_value = [
        {
            "id": c.chunk_id,
            "content": c.content,
            "metadata": c.metadata,
            "distance": 0.1,
            "score": 0.9,
        }
        for c in sample_chunks
    ]
    store.get_stats.return_value = {"total_chunks": len(sample_chunks)}
    return store


@pytest.fixture()
def mock_llm():
    """BedrockLLM mock that returns canned responses."""
    llm = MagicMock()
    llm.generate.return_value = (
        "Our refund policy allows returns within 30 days. "
        "[Doc: policy.pdf, Page: 1]"
    )
    return llm


@pytest.fixture()
def test_client():
    """FastAPI TestClient with mocked Bedrock dependencies."""
    with (
        patch("src.embeddings.bedrock_embeddings.boto3.client"),
        patch("src.generation.bedrock_llm.boto3.client"),
        patch("src.vectorstore.chroma_store.chromadb.PersistentClient"),
    ):
        # Lazy import after patches are active
        from api.main import app

        with TestClient(app, raise_server_exceptions=False) as client:
            # Inject mocks into app state
            app.state.embedder = MagicMock()
            app.state.embedder.embed_texts.return_value = [random_vector()]
            app.state.embedder.embed_query.return_value = random_vector()

            app.state.vector_store = MagicMock()
            app.state.vector_store.similarity_search.return_value = []
            app.state.vector_store.get_stats.return_value = {"total_chunks": 0}

            app.state.llm = MagicMock()
            app.state.llm.generate.return_value = "Test answer [Doc: test.pdf, Page: 1]"

            app.state.retriever = MagicMock()
            app.state.retriever.retrieve.return_value = []

            app.state.reranker = MagicMock()
            app.state.reranker.rerank.return_value = []

            app.state.pipeline = MagicMock()

            yield client
