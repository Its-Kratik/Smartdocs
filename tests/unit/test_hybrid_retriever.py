"""Unit tests for the HybridRetriever."""

from __future__ import annotations

import pytest

from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk


def _make_hit(chunk_id: str, score: float, content: str = "test") -> dict:
    return {
        "id": chunk_id,
        "content": content,
        "metadata": {"filename": "test.pdf", "page_number": 1},
        "score": score,
    }


class TestRRFScoring:
    def test_rrf_score_formula(self):
        """RRF score = weight / (k + rank). Verify math for a simple case."""
        retriever = HybridRetriever(
            vector_store=None,
            embedder=None,
            semantic_weight=0.7,
            rrf_k=60,
            top_k=5,
        )
        semantic_hits = [_make_hit("doc1", 0.9)]
        bm25_hits = [_make_hit("doc1", 5.0)]

        merged = retriever._reciprocal_rank_fusion(semantic_hits, bm25_hits)

        expected_rrf = 0.7 / (60 + 1) + 0.3 / (60 + 1)
        assert len(merged) == 1
        assert abs(merged[0].rrf_score - expected_rrf) < 1e-9

    def test_semantic_only_when_no_bm25_results(self):
        retriever = HybridRetriever(
            vector_store=None,
            embedder=None,
            semantic_weight=0.7,
            rrf_k=60,
            top_k=3,
        )
        semantic_hits = [
            _make_hit("doc1", 0.9),
            _make_hit("doc2", 0.7),
        ]
        merged = retriever._reciprocal_rank_fusion(semantic_hits, [])

        assert len(merged) == 2
        # doc1 ranked first → higher rrf_score
        assert merged[0].chunk_id == "doc1"

    def test_empty_results_return_empty(self):
        retriever = HybridRetriever(
            vector_store=None,
            embedder=None,
            semantic_weight=0.7,
        )
        merged = retriever._reciprocal_rank_fusion([], [])
        assert merged == []

    def test_top_k_limits_output(self, mock_chroma_store, mock_embeddings, sample_chunks):
        retriever = HybridRetriever(
            vector_store=mock_chroma_store,
            embedder=mock_embeddings,
            top_k=2,
        )
        retriever.index_corpus(sample_chunks)
        results = retriever.retrieve("refund policy")
        assert len(results) <= 2

    def test_single_result_handled(self):
        retriever = HybridRetriever(
            vector_store=None,
            embedder=None,
            semantic_weight=0.7,
        )
        semantic_hits = [_make_hit("only", 0.95)]
        merged = retriever._reciprocal_rank_fusion(semantic_hits, [])
        assert len(merged) == 1
        assert merged[0].chunk_id == "only"

    def test_bm25_search_without_index_returns_empty(self):
        retriever = HybridRetriever(
            vector_store=None,
            embedder=None,
        )
        # BM25 not indexed yet
        result = retriever._bm25_search("any query")
        assert result == []

    def test_higher_ranked_item_gets_higher_rrf(self):
        retriever = HybridRetriever(
            vector_store=None,
            embedder=None,
            semantic_weight=0.7,
            rrf_k=60,
        )
        semantic_hits = [
            _make_hit("best", 0.99),
            _make_hit("second", 0.50),
        ]
        merged = retriever._reciprocal_rank_fusion(semantic_hits, [])
        assert merged[0].chunk_id == "best"

    def test_semantic_weight_must_be_in_range(self):
        with pytest.raises(ValueError):
            HybridRetriever(vector_store=None, embedder=None, semantic_weight=0.0)

        with pytest.raises(ValueError):
            HybridRetriever(vector_store=None, embedder=None, semantic_weight=1.0)
