"""Recursive character-based text chunker.

Implements splitting logic from scratch (not a LangChain wrapper).
Preserves sentence boundaries and carries parent document metadata forward.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.utils.exceptions import InvalidChunkConfigError
from src.utils.helpers import generate_doc_id
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Ordered list of separators tried in sequence (most preferred first)
_DEFAULT_SEPARATORS: list[str] = ["\n\n", "\n", ". ", "? ", "! ", " ", ""]


class ChunkingStrategy(Enum):
    """Enumeration of available chunking strategies."""

    FIXED = "fixed"
    SEMANTIC = "semantic"
    SENTENCE = "sentence"


@dataclass
class Chunk:
    """A single text chunk derived from a parent document.

    Attributes:
        content: The chunk text.
        metadata: Merged parent + chunk-level metadata.
        chunk_id: Unique identifier for this chunk.
    """

    content: str
    metadata: dict[str, Any]
    chunk_id: str = field(default_factory=generate_doc_id)


class RecursiveCharacterChunker:
    """Split text recursively on a hierarchy of separators.

    The algorithm tries the first separator; if the resulting pieces are
    still too large it recurses with the next separator in the list.
    Overlap is achieved by prepending the tail of the previous chunk to
    the next chunk's text before splitting.

    Args:
        chunk_size: Target size in characters (not tokens).
        chunk_overlap: Characters of overlap between consecutive chunks.
            Must be strictly less than *chunk_size*.
        separators: Ordered list of separator strings to try.
        strategy: The ``ChunkingStrategy`` label stored in metadata.
    """

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
        separators: list[str] | None = None,
        strategy: ChunkingStrategy = ChunkingStrategy.FIXED,
    ) -> None:
        if chunk_overlap >= chunk_size:
            raise InvalidChunkConfigError(
                f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})."
            )

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators if separators is not None else _DEFAULT_SEPARATORS
        self.strategy = strategy

    # ── Public API ────────────────────────────────────────────────────────────

    def split_text(self, text: str) -> list[str]:
        """Split *text* into a list of string chunks.

        Args:
            text: Plain text to split.

        Returns:
            List of string chunks respecting *chunk_size* and *chunk_overlap*.
        """
        if not text.strip():
            return []
        return self._split_recursive(text, self.separators)

    def chunk_document(
        self, content: str, metadata: dict[str, Any]
    ) -> list[Chunk]:
        """Split *content* into ``Chunk`` objects with inherited metadata.

        Args:
            content: Text of the parent document.
            metadata: Metadata dict from the parent ``Document``.

        Returns:
            List of ``Chunk`` instances.  Empty list if *content* is blank.
        """
        raw_chunks = self.split_text(content)
        total = len(raw_chunks)

        chunks: list[Chunk] = []
        for idx, text in enumerate(raw_chunks):
            chunk_meta = {
                **metadata,
                "chunk_index": idx,
                "total_chunks": total,
                "chunking_strategy": self.strategy.value,
                "chunk_size_chars": len(text),
            }
            chunks.append(Chunk(content=text, metadata=chunk_meta))

        logger.debug(
            "Document chunked",
            total_chunks=total,
            strategy=self.strategy.value,
        )
        return chunks

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _split_recursive(self, text: str, separators: list[str]) -> list[str]:
        """Recursively split *text* using the first viable separator.

        Args:
            text: Text to split.
            separators: Remaining separators to try.

        Returns:
            Flat list of string chunks.
        """
        final_chunks: list[str] = []

        # Pick the first separator that actually appears in the text
        separator = ""
        remaining_separators: list[str] = []

        for i, sep in enumerate(separators):
            if sep == "" or sep in text:
                separator = sep
                remaining_separators = separators[i + 1 :]
                break

        # Split on the chosen separator
        if separator:
            splits = text.split(separator)
        else:
            splits = list(text)

        current_pieces: list[str] = []
        current_length = 0

        for piece in splits:
            piece_len = len(piece)

            if current_length + piece_len + len(separator) > self.chunk_size:
                # Flush current accumulation
                if current_pieces:
                    merged = separator.join(current_pieces)
                    if len(merged) > self.chunk_size and remaining_separators:
                        # Still too large — recurse with next separator
                        final_chunks.extend(
                            self._split_recursive(merged, remaining_separators)
                        )
                    else:
                        final_chunks.append(merged)

                    # Overlap: keep trailing pieces that fit in chunk_overlap
                    overlap_pieces: list[str] = []
                    overlap_len = 0
                    for p in reversed(current_pieces):
                        p_len = len(p) + len(separator)
                        if overlap_len + p_len > self.chunk_overlap:
                            break
                        overlap_pieces.insert(0, p)
                        overlap_len += p_len
                    current_pieces = overlap_pieces
                    current_length = overlap_len

            current_pieces.append(piece)
            current_length += piece_len + len(separator)

        # Flush remainder
        if current_pieces:
            merged = separator.join(current_pieces)
            if len(merged) > self.chunk_size and remaining_separators:
                final_chunks.extend(
                    self._split_recursive(merged, remaining_separators)
                )
            else:
                final_chunks.append(merged)

        return [c for c in final_chunks if c.strip()]


class SentenceChunker:
    """Split text on sentence boundaries, grouping sentences up to chunk_size.

    Preferred when preserving sentence integrity is more important than
    hitting an exact character count.

    Args:
        chunk_size: Target maximum characters per chunk.
        chunk_overlap: Characters to repeat from the previous chunk.
    """

    _SENTENCE_END_RE: re.Pattern[str] = re.compile(
        r"(?<=[.!?])\s+(?=[A-Z])"
    )

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 50) -> None:
        if chunk_overlap >= chunk_size:
            raise InvalidChunkConfigError(
                f"chunk_overlap ({chunk_overlap}) must be < chunk_size ({chunk_size})."
            )
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split_text(self, text: str) -> list[str]:
        """Split *text* preserving sentence boundaries.

        Args:
            text: Input text.

        Returns:
            List of chunk strings.
        """
        if not text.strip():
            return []

        sentences = self._SENTENCE_END_RE.split(text)
        chunks: list[str] = []
        current: list[str] = []
        current_len = 0

        for sentence in sentences:
            s_len = len(sentence)
            if current_len + s_len > self.chunk_size and current:
                chunks.append(" ".join(current))
                # Overlap: carry last sentence(s)
                overlap: list[str] = []
                overlap_len = 0
                for s in reversed(current):
                    if overlap_len + len(s) > self.chunk_overlap:
                        break
                    overlap.insert(0, s)
                    overlap_len += len(s)
                current = overlap
                current_len = overlap_len

            current.append(sentence)
            current_len += s_len

        if current:
            chunks.append(" ".join(current))

        return [c for c in chunks if c.strip()]

    def chunk_document(
        self, content: str, metadata: dict[str, Any]
    ) -> list[Chunk]:
        """Chunk a document using sentence-boundary splitting.

        Args:
            content: Source text.
            metadata: Parent document metadata.

        Returns:
            List of ``Chunk`` objects.
        """
        raw_chunks = self.split_text(content)
        total = len(raw_chunks)
        return [
            Chunk(
                content=text,
                metadata={
                    **metadata,
                    "chunk_index": idx,
                    "total_chunks": total,
                    "chunking_strategy": ChunkingStrategy.SENTENCE.value,
                    "chunk_size_chars": len(text),
                },
            )
            for idx, text in enumerate(raw_chunks)
        ]


def get_chunker(
    strategy: ChunkingStrategy,
    chunk_size: int = 512,
    chunk_overlap: int = 50,
) -> RecursiveCharacterChunker | SentenceChunker:
    """Factory that returns the appropriate chunker for a given strategy.

    Args:
        strategy: Desired chunking strategy.
        chunk_size: Target chunk size in characters.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        Configured chunker instance.
    """
    if strategy == ChunkingStrategy.SENTENCE:
        return SentenceChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return RecursiveCharacterChunker(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=strategy,
    )
