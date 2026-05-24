"""Reranker that applies diversity and recency constraints to retrieved chunks."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from src.retrieval.hybrid_retriever import RetrievedChunk
from src.utils.logger import get_logger

logger = get_logger(__name__)

_MIN_RELEVANCE_THRESHOLD: float = 0.3
_MAX_CHUNKS_PER_SOURCE: int = 4


class Reranker:
    """Rerank retrieved chunks by RRF score, recency, and source diversity.

    Args:
        min_score: Minimum RRF score to retain a chunk.
        max_per_source: Maximum chunks allowed from any single source document.
        recency_weight: Relative weight given to document recency (0–1).
    """

    def __init__(
        self,
        min_score: float = _MIN_RELEVANCE_THRESHOLD,
        max_per_source: int = _MAX_CHUNKS_PER_SOURCE,
        recency_weight: float = 0.05,
    ) -> None:
        self._min_score = min_score
        self._max_per_source = max_per_source
        self._recency_weight = recency_weight

    def rerank(
        self,
        chunks: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Return up to *top_k* high-quality, diverse chunks.

        Processing steps:
        1. Filter chunks below the minimum relevance threshold.
        2. Boost score by a small recency factor.
        3. Apply per-source cap to ensure source diversity.
        4. Return the top-*k* remaining chunks.

        Args:
            chunks: Merged chunks from hybrid retrieval, pre-sorted by RRF score.
            top_k: Maximum number of chunks to return.

        Returns:
            Re-ranked, filtered list of chunks.
        """
        # 1. Threshold filter
        filtered = [c for c in chunks if c.rrf_score >= self._min_score]

        if not filtered:
            logger.warning(
                "All chunks filtered out by relevance threshold",
                threshold=self._min_score,
                input_count=len(chunks),
            )
            # Graceful degradation: return best available chunk
            if chunks:
                filtered = [chunks[0]]
            else:
                return []

        # 2. Recency boost
        boosted = self._apply_recency_boost(filtered)

        # 3. Sort by adjusted score
        boosted.sort(key=lambda c: c.rrf_score, reverse=True)

        # 4. Source diversity cap
        diverse = self._enforce_source_diversity(boosted)

        result = diverse[:top_k]
        logger.debug(
            "Reranking complete",
            input=len(chunks),
            after_threshold=len(filtered),
            after_diversity=len(diverse),
            returned=len(result),
        )
        return result

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _apply_recency_boost(
        self, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Nudge RRF scores upward for recently uploaded documents.

        Documents without a parseable ``upload_timestamp`` receive no boost.

        Args:
            chunks: Chunks to adjust.

        Returns:
            Same list with modified ``rrf_score`` values.
        """
        now = datetime.now(tz=timezone.utc)
        timestamps: list[float] = []

        for chunk in chunks:
            ts_str: str | None = chunk.metadata.get("upload_timestamp")
            if ts_str:
                try:
                    dt = datetime.fromisoformat(ts_str)
                    timestamps.append(dt.timestamp())
                except ValueError:
                    timestamps.append(0.0)
            else:
                timestamps.append(0.0)

        if not timestamps or max(timestamps) == min(timestamps):
            return chunks

        ts_min = min(timestamps)
        ts_range = max(timestamps) - ts_min

        for chunk, ts in zip(chunks, timestamps):
            normalised_recency = (ts - ts_min) / ts_range  # 0–1
            chunk.rrf_score += self._recency_weight * normalised_recency

        return chunks

    def _enforce_source_diversity(
        self, chunks: list[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Cap the number of chunks from any single source document.

        Args:
            chunks: Pre-sorted chunks (highest score first).

        Returns:
            Filtered list respecting ``max_per_source``.
        """
        source_counts: dict[str, int] = {}
        diverse: list[RetrievedChunk] = []

        for chunk in chunks:
            source = chunk.metadata.get("filename", "unknown")
            count = source_counts.get(source, 0)
            if count < self._max_per_source:
                diverse.append(chunk)
                source_counts[source] = count + 1

        return diverse
