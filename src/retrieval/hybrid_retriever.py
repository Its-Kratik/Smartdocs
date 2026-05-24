"""Hybrid retrieval combining semantic search and BM25 keyword search.

Results from both methods are merged via Reciprocal Rank Fusion (RRF).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rank_bm25 import BM25Okapi

from src.utils.exceptions import RetrievalError
from src.utils.logger import get_logger

logger = get_logger(__name__)

# RRF smoothing constant — standard value from the original paper
_RRF_K: int = 60


@dataclass
class RetrievedChunk:
    """A single chunk returned by the hybrid retriever.

    Attributes:
        content: Chunk text.
        metadata: Chunk metadata dict.
        semantic_score: Cosine similarity from vector search (0–1).
        bm25_score: BM25 relevance score (unnormalised).
        rrf_score: Merged Reciprocal Rank Fusion score.
    """

    content: str
    metadata: dict[str, Any]
    semantic_score: float = 0.0
    bm25_score: float = 0.0
    rrf_score: float = 0.0
    chunk_id: str = field(default="")


class HybridRetriever:
    """Retrieve chunks using a weighted combination of semantic + BM25 search.

    Args:
        vector_store: A ``ChromaStore`` instance for semantic search.
        embedder: A ``BedrockEmbeddings`` instance for query embedding.
        semantic_weight: Weight for semantic component (0–1).
            BM25 weight is ``1 - semantic_weight``.
        rrf_k: Smoothing constant for Reciprocal Rank Fusion.
        top_k: Total chunks to return after fusion.
    """

    def __init__(
        self,
        vector_store: Any,
        embedder: Any,
        semantic_weight: float = 0.7,
        rrf_k: int = _RRF_K,
        top_k: int = 5,
    ) -> None:
        if not (0.0 < semantic_weight < 1.0):
            raise ValueError("semantic_weight must be strictly between 0 and 1.")

        self._vector_store = vector_store
        self._embedder = embedder
        self._semantic_weight = semantic_weight
        self._bm25_weight = 1.0 - semantic_weight
        self._rrf_k = rrf_k
        self._top_k = top_k

        # BM25 index is rebuilt whenever the corpus changes
        self._corpus: list[dict[str, Any]] = []
        self._bm25: BM25Okapi | None = None

    # ── Public API ────────────────────────────────────────────────────────────

    def index_corpus(self, chunks: list[Any]) -> None:
        """Build (or rebuild) the BM25 index from a list of ``Chunk`` objects.

        Args:
            chunks: All document chunks currently in the system.
        """
        self._corpus = [
            {"id": c.chunk_id, "content": c.content, "metadata": c.metadata}
            for c in chunks
        ]
        tokenized = [c["content"].lower().split() for c in self._corpus]
        self._bm25 = BM25Okapi(tokenized)
        logger.info("BM25 index rebuilt", corpus_size=len(self._corpus))

    def retrieve(
        self,
        query: str,
        where: dict[str, Any] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve relevant chunks for *query* using hybrid search.

        Args:
            query: Natural language question.
            where: Optional metadata filter for the vector store.

        Returns:
            Ranked list of ``RetrievedChunk`` objects.

        Raises:
            RetrievalError: If retrieval fails.
        """
        try:
            semantic_hits = self._semantic_search(query, where)
            bm25_hits = self._bm25_search(query)
            merged = self._reciprocal_rank_fusion(semantic_hits, bm25_hits)
        except RetrievalError:
            raise
        except Exception as exc:
            raise RetrievalError(
                f"Hybrid retrieval failed: {exc}",
                details={"query": query, "error": str(exc)},
            ) from exc

        logger.debug(
            "Hybrid retrieval complete",
            query_preview=query[:60],
            results=len(merged),
        )
        return merged[: self._top_k]

    # ── Semantic search ───────────────────────────────────────────────────────

    def _semantic_search(
        self,
        query: str,
        where: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Run vector similarity search.

        Args:
            query: Query text.
            where: Optional metadata filter.

        Returns:
            List of hit dicts from ``ChromaStore.similarity_search``.
        """
        query_vec = self._embedder.embed_query(query)
        # Fetch more than top_k so RRF has candidates from both arms
        hits = self._vector_store.similarity_search(
            query_embedding=query_vec,
            k=min(self._top_k * 4, 20),
            where=where,
        )
        return hits

    # ── BM25 search ───────────────────────────────────────────────────────────

    def _bm25_search(self, query: str) -> list[dict[str, Any]]:
        """Run BM25 keyword search over the in-memory corpus.

        Falls back to an empty list if the BM25 index is not built.

        Args:
            query: Query text.

        Returns:
            Top-k BM25 results as dicts with ``id``, ``content``,
            ``metadata``, ``score`` keys.
        """
        if self._bm25 is None or not self._corpus:
            logger.warning("BM25 index not built; skipping keyword search.")
            return []

        tokens = query.lower().split()
        scores: list[float] = self._bm25.get_scores(tokens).tolist()

        ranked = sorted(
            zip(scores, self._corpus), key=lambda x: x[0], reverse=True
        )

        top_n = min(self._top_k * 4, 20)
        return [
            {
                "id": item["id"],
                "content": item["content"],
                "metadata": item["metadata"],
                "score": score,
            }
            for score, item in ranked[:top_n]
            if score > 0.0
        ]

    # ── Reciprocal Rank Fusion ────────────────────────────────────────────────

    def _reciprocal_rank_fusion(
        self,
        semantic_hits: list[dict[str, Any]],
        bm25_hits: list[dict[str, Any]],
    ) -> list[RetrievedChunk]:
        """Merge two ranked lists using Reciprocal Rank Fusion.

        RRF score formula: sum_over_lists( weight / (k + rank) )

        Args:
            semantic_hits: Results from vector search.
            bm25_hits: Results from BM25 search.

        Returns:
            Merged and sorted list of ``RetrievedChunk`` objects.
        """
        chunk_map: dict[str, RetrievedChunk] = {}

        def _get_or_create(hit: dict[str, Any]) -> RetrievedChunk:
            cid = hit["id"]
            if cid not in chunk_map:
                chunk_map[cid] = RetrievedChunk(
                    content=hit["content"],
                    metadata=hit["metadata"],
                    chunk_id=cid,
                )
            return chunk_map[cid]

        for rank, hit in enumerate(semantic_hits, start=1):
            rc = _get_or_create(hit)
            rc.semantic_score = float(hit.get("score", 0.0))
            rc.rrf_score += self._semantic_weight / (self._rrf_k + rank)

        for rank, hit in enumerate(bm25_hits, start=1):
            rc = _get_or_create(hit)
            rc.bm25_score = float(hit.get("score", 0.0))
            rc.rrf_score += self._bm25_weight / (self._rrf_k + rank)

        return sorted(chunk_map.values(), key=lambda x: x.rrf_score, reverse=True)
