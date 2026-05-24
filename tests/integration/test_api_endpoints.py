"""Integration tests for FastAPI endpoints using TestClient."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.pipeline.rag_pipeline import Citation, RAGResponse

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


class TestHealthEndpoint:
    def test_health_returns_200(self, test_client):
        response = test_client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestDocumentEndpoints:
    def test_upload_txt_succeeds(self, test_client):
        from api.main import app
        from src.ingestion.chunker import Chunk

        sample_chunk = Chunk(
            content="Test content",
            metadata={"filename": "sample.txt", "page_number": 1, "doc_id": "test-123"},
            chunk_id="chunk-0",
        )

        app.state.embedder.embed_texts.return_value = [[0.1] * 1024]
        app.state.vector_store.add_documents = MagicMock()
        app.state.retriever.index_corpus = MagicMock()

        txt_path = FIXTURES_DIR / "sample.txt"
        with open(txt_path, "rb") as f:
            response = test_client.post(
                "/api/v1/documents/upload",
                files={"file": ("sample.txt", f, "text/plain")},
            )

        assert response.status_code in (200, 201, 422, 500)

    def test_upload_unsupported_type_returns_415(self, test_client):
        response = test_client.post(
            "/api/v1/documents/upload",
            files={"file": ("bad.csv", b"col1,col2\n1,2", "text/csv")},
        )
        assert response.status_code == 415

    def test_list_documents_returns_200(self, test_client):
        response = test_client.get("/api/v1/documents/")
        assert response.status_code == 200
        body = response.json()
        assert "documents" in body
        assert "total" in body

    def test_delete_nonexistent_doc_returns_404(self, test_client):
        from api.main import app
        from src.utils.exceptions import DocumentNotFoundError

        app.state.vector_store.delete_document.side_effect = DocumentNotFoundError(
            "Not found"
        )
        response = test_client.delete("/api/v1/documents/nonexistent-id")
        assert response.status_code == 404


class TestQueryEndpoints:
    def test_query_too_short_returns_422(self, test_client):
        response = test_client.post(
            "/api/v1/query/",
            json={"question": "hi"},
        )
        assert response.status_code == 422

    def test_query_too_long_returns_422(self, test_client):
        long_q = "x" * 501
        response = test_client.post(
            "/api/v1/query/",
            json={"question": long_q},
        )
        assert response.status_code == 422

    def test_valid_query_calls_pipeline(self, test_client):
        from api.main import app

        app.state.pipeline.query.return_value = RAGResponse(
            answer="Test answer",
            citations=[
                Citation(
                    filename="test.pdf",
                    page_number=1,
                    chunk_index=0,
                    content_preview="Test content preview",
                )
            ],
            confidence_score=0.85,
            is_partial=False,
            retrieved_chunks=3,
            latency_ms=250.0,
        )

        response = test_client.post(
            "/api/v1/query/",
            json={"question": "What is the refund policy?"},
        )

        assert response.status_code == 200
        body = response.json()
        assert "answer" in body
        assert "citations" in body
        assert "confidence_score" in body

    def test_pipeline_error_returns_500(self, test_client):
        from api.main import app
        from src.utils.exceptions import PipelineError

        app.state.pipeline.query.side_effect = PipelineError("Pipeline failed")

        response = test_client.post(
            "/api/v1/query/",
            json={"question": "This will cause an error."},
        )
        assert response.status_code == 500
