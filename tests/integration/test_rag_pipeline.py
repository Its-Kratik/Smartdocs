"""Integration tests for the RAG pipeline (Bedrock + ChromaDB mocked)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.pipeline.answer_validator import AnswerValidator, ValidationResult
from src.pipeline.rag_pipeline import Citation, RAGPipeline, RAGResponse
from src.retrieval.reranker import Reranker


@pytest.fixture()
def full_pipeline(mock_llm, sample_retrieved_chunks, mock_chroma_store, mock_embeddings):
    """Assemble a RAGPipeline with all dependencies mocked."""
    retriever = MagicMock()
    retriever.retrieve.return_value = sample_retrieved_chunks

    reranker = Reranker()

    validator = MagicMock(spec=AnswerValidator)
    validator.validate.return_value = ValidationResult(
        confidence_score=0.85,
        is_partial=False,
        is_grounded=True,
        grounding_issues=[],
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        reranker=reranker,
        llm=mock_llm,
        validator=validator,
        top_k=5,
        reformulate_queries=False,  # skip reformulation to simplify test
    )
    return pipeline


class TestRAGPipelineQuery:
    def test_returns_rag_response(self, full_pipeline):
        response = full_pipeline.query("What is the refund policy?")
        assert isinstance(response, RAGResponse)

    def test_answer_is_string(self, full_pipeline):
        response = full_pipeline.query("Refund policy?")
        assert isinstance(response.answer, str)
        assert len(response.answer) > 0

    def test_citations_populated(self, full_pipeline):
        response = full_pipeline.query("Refund policy?")
        assert isinstance(response.citations, list)
        for c in response.citations:
            assert isinstance(c, Citation)

    def test_confidence_in_range(self, full_pipeline):
        response = full_pipeline.query("Refund policy?")
        assert 0.0 <= response.confidence_score <= 1.0

    def test_latency_recorded(self, full_pipeline):
        response = full_pipeline.query("Any question?")
        assert response.latency_ms >= 0

    def test_retrieved_chunks_count(self, full_pipeline, sample_retrieved_chunks):
        response = full_pipeline.query("Refund?")
        assert response.retrieved_chunks == len(sample_retrieved_chunks)

    def test_partial_flag_from_validator(self, full_pipeline, mock_llm):
        from src.pipeline.answer_validator import AnswerValidator, ValidationResult

        full_pipeline._validator.validate.return_value = ValidationResult(
            confidence_score=0.4,
            is_partial=True,
            is_grounded=True,
            grounding_issues=[],
        )
        response = full_pipeline.query("Vague question?")
        assert response.is_partial is True

    def test_pipeline_error_is_raised(self, full_pipeline):
        from src.utils.exceptions import PipelineError

        full_pipeline._retriever.retrieve.side_effect = Exception("network down")
        with pytest.raises(PipelineError):
            full_pipeline.query("Test?")
