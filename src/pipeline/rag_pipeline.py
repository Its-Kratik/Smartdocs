"""RAG pipeline orchestrator.

Connects all subsystems: query reformulation → hybrid retrieval →
reranking → context assembly → answer generation → validation.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from src.generation.bedrock_llm import BedrockLLM
from src.generation.prompt_templates import (
    QUERY_REFORMULATION_PROMPT,
    RAG_SYSTEM_PROMPT,
)
from src.pipeline.answer_validator import AnswerValidator, ValidationResult
from src.retrieval.hybrid_retriever import HybridRetriever, RetrievedChunk
from src.retrieval.reranker import Reranker
from src.utils.exceptions import PipelineError
from src.utils.helpers import estimate_token_count, truncate_text
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Reserve tokens for the system prompt and answer generation
_MAX_CONTEXT_CHARS: int = 60_000


@dataclass
class Citation:
    """A source citation for a retrieved chunk.

    Attributes:
        filename: Source document name.
        page_number: Page where the chunk was found.
        chunk_index: Index of the chunk within the document.
        content_preview: First 200 chars of the chunk for display.
    """

    filename: str
    page_number: int
    chunk_index: int
    content_preview: str


@dataclass
class RAGResponse:
    """Complete response from the RAG pipeline.

    Attributes:
        answer: Generated text answer.
        citations: Source citations for the answer.
        confidence_score: Validation confidence (0.0–1.0).
        is_partial: True if the context only partially answered the query.
        retrieved_chunks: Number of chunks retrieved before reranking.
        latency_ms: Total pipeline latency in milliseconds.
    """

    answer: str
    citations: list[Citation]
    confidence_score: float
    is_partial: bool
    retrieved_chunks: int
    latency_ms: float
    is_grounded: bool = True
    grounding_issues: list[str] = field(default_factory=list)


class RAGPipeline:
    """End-to-end RAG pipeline.

    Args:
        retriever: Configured ``HybridRetriever`` instance.
        reranker: Configured ``Reranker`` instance.
        llm: Configured ``BedrockLLM`` instance.
        validator: Configured ``AnswerValidator`` instance.
        top_k: Maximum chunks to pass to generation.
        reformulate_queries: If True, expand queries before retrieval.
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        reranker: Reranker,
        llm: BedrockLLM,
        validator: AnswerValidator,
        top_k: int = 5,
        reformulate_queries: bool = True,
    ) -> None:
        self._retriever = retriever
        self._reranker = reranker
        self._llm = llm
        self._validator = validator
        self._top_k = top_k
        self._reformulate_queries = reformulate_queries

    # ── Public API ────────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        where: dict[str, Any] | None = None,
    ) -> RAGResponse:
        """Run the full RAG pipeline for a single question.

        Args:
            question: Natural language question from the user.
            where: Optional metadata filter for retrieval.

        Returns:
            Fully populated ``RAGResponse``.

        Raises:
            PipelineError: If an unrecoverable error occurs.
        """
        pipeline_start = time.perf_counter()

        try:
            # Step 1 — Query reformulation
            effective_query = self._maybe_reformulate(question)

            # Step 2 — Hybrid retrieval
            raw_chunks = self._retriever.retrieve(effective_query, where=where)
            retrieved_count = len(raw_chunks)
            logger.info("Retrieval complete", raw_chunks=retrieved_count)

            # Guard — nothing retrieved (no documents uploaded yet)
            if retrieved_count == 0:
                latency_ms = (time.perf_counter() - pipeline_start) * 1000
                return RAGResponse(
                    answer=(
                        "No documents have been uploaded yet, or no relevant "
                        "content was found for your question. Please upload a "
                        "PDF, DOCX, or TXT file using the sidebar first."
                    ),
                    citations=[],
                    confidence_score=0.0,
                    is_partial=True,
                    retrieved_chunks=0,
                    latency_ms=latency_ms,
                    is_grounded=True,
                    grounding_issues=[],
                )

            # Step 3 — Reranking
            ranked_chunks = self._reranker.rerank(raw_chunks, top_k=self._top_k)

            # Guard — all chunks filtered out by reranker
            if not ranked_chunks:
                ranked_chunks = raw_chunks[: self._top_k]

            # Step 4 — Context assembly
            context, used_chunks = self._assemble_context(ranked_chunks)

            # Step 5 — Generate answer
            system_prompt = RAG_SYSTEM_PROMPT.render(
                context=context,
                filename_placeholder="<filename>",
            )
            answer = self._llm.generate(
                system_prompt=system_prompt, user_message=question
            )

            # Step 6 — Validation
            validation: ValidationResult = self._validator.validate(
                question=question, answer=answer, context=context
            )

            # Step 7 — Build citations
            citations = self._build_citations(used_chunks)

        except PipelineError:
            raise
        except Exception as exc:
            raise PipelineError(
                f"RAG pipeline failed: {exc}",
                details={"question": question, "error": str(exc)},
            ) from exc

        latency_ms = (time.perf_counter() - pipeline_start) * 1000
        logger.info(
            "Pipeline complete",
            question_preview=question[:60],
            latency_ms=round(latency_ms, 2),
            confidence=validation.confidence_score,
        )

        return RAGResponse(
            answer=answer,
            citations=citations,
            confidence_score=validation.confidence_score,
            is_partial=validation.is_partial,
            retrieved_chunks=retrieved_count,
            latency_ms=latency_ms,
            is_grounded=validation.is_grounded,
            grounding_issues=validation.grounding_issues,
        )

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _maybe_reformulate(self, question: str) -> str:
        """Expand the query if reformulation is enabled.

        Args:
            question: Original user question.

        Returns:
            Reformulated query string (or original on failure).
        """
        if not self._reformulate_queries:
            return question

        prompt = QUERY_REFORMULATION_PROMPT.render(question=question)
        try:
            reformulated = self._llm.generate(
                system_prompt="", user_message=prompt
            ).strip()
            if reformulated:
                logger.debug(
                    "Query reformulated",
                    original=question[:60],
                    reformulated=reformulated[:60],
                )
                return reformulated
        except Exception as exc:
            logger.warning(
                "Query reformulation failed; using original",
                error=str(exc),
            )
        return question

    def _assemble_context(
        self, chunks: list[RetrievedChunk]
    ) -> tuple[str, list[RetrievedChunk]]:
        """Concatenate chunks into a context string within the character budget.

        Args:
            chunks: Ranked chunks to include.

        Returns:
            Tuple of (context_string, list_of_used_chunks).
        """
        parts: list[str] = []
        used: list[RetrievedChunk] = []
        total_chars = 0

        for chunk in chunks:
            header = (
                f"[Doc: {chunk.metadata.get('filename', 'unknown')}, "
                f"Page: {chunk.metadata.get('page_number', '?')}]\n"
            )
            entry = header + chunk.content + "\n\n"
            entry_chars = len(entry)

            if total_chars + entry_chars > _MAX_CONTEXT_CHARS:
                break

            parts.append(entry)
            used.append(chunk)
            total_chars += entry_chars

        return "".join(parts), used

    @staticmethod
    def _build_citations(chunks: list[RetrievedChunk]) -> list[Citation]:
        """Convert used chunks into ``Citation`` objects.

        Args:
            chunks: Chunks that were included in the context.

        Returns:
            List of ``Citation`` instances.
        """
        return [
            Citation(
                filename=c.metadata.get("filename", "unknown"),
                page_number=int(c.metadata.get("page_number", 0)),
                chunk_index=int(c.metadata.get("chunk_index", 0)),
                content_preview=c.content[:200],
            )
            for c in chunks
        ]
