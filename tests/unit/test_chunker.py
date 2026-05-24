"""Unit tests for the RecursiveCharacterChunker and SentenceChunker."""

from __future__ import annotations

import pytest

from src.ingestion.chunker import (
    ChunkingStrategy,
    RecursiveCharacterChunker,
    SentenceChunker,
    get_chunker,
)
from src.utils.exceptions import InvalidChunkConfigError


# ── RecursiveCharacterChunker ─────────────────────────────────────────────────


class TestRecursiveCharacterChunker:
    def test_chunk_size_respected(self):
        chunker = RecursiveCharacterChunker(chunk_size=100, chunk_overlap=10)
        text = "Hello world. " * 50  # 650 chars
        chunks = chunker.split_text(text)
        assert chunks, "Should produce at least one chunk"
        for chunk in chunks:
            assert len(chunk) <= 200, f"Chunk too long: {len(chunk)}"

    def test_overlap_less_than_chunk_size(self):
        with pytest.raises(InvalidChunkConfigError):
            RecursiveCharacterChunker(chunk_size=100, chunk_overlap=100)

    def test_overlap_greater_than_chunk_size_raises(self):
        with pytest.raises(InvalidChunkConfigError):
            RecursiveCharacterChunker(chunk_size=50, chunk_overlap=60)

    def test_metadata_preserved(self, sample_chunks):
        chunker = RecursiveCharacterChunker(chunk_size=512, chunk_overlap=50)
        parent_meta = {
            "filename": "test.pdf",
            "page_number": 1,
            "doc_id": "abc123",
            "file_type": "pdf",
            "upload_timestamp": "2024-01-01T00:00:00+00:00",
            "file_size_bytes": 1000,
            "total_pages": 1,
        }
        text = "This is a test document. " * 20
        chunks = chunker.chunk_document(text, parent_meta)

        for chunk in chunks:
            assert chunk.metadata["filename"] == "test.pdf"
            assert chunk.metadata["page_number"] == 1
            assert chunk.metadata["doc_id"] == "abc123"
            assert "chunk_index" in chunk.metadata
            assert "total_chunks" in chunk.metadata

    def test_empty_document_returns_empty(self):
        chunker = RecursiveCharacterChunker(chunk_size=512, chunk_overlap=50)
        result = chunker.split_text("   ")
        assert result == []

    def test_empty_document_chunk_returns_empty_list(self):
        chunker = RecursiveCharacterChunker(chunk_size=512, chunk_overlap=50)
        result = chunker.chunk_document("", {})
        assert result == []

    def test_very_long_document(self):
        chunker = RecursiveCharacterChunker(chunk_size=200, chunk_overlap=20)
        text = ("This is sentence number {i}. " * 100).format(i=1)
        chunks = chunker.split_text(text)
        assert len(chunks) > 1, "Long doc should produce multiple chunks"

    def test_chunk_index_sequential(self):
        chunker = RecursiveCharacterChunker(chunk_size=100, chunk_overlap=10)
        text = "Word " * 200
        chunks = chunker.chunk_document(text, {"filename": "f.txt", "page_number": 1})
        indices = [c.metadata["chunk_index"] for c in chunks]
        assert indices == list(range(len(chunks)))

    def test_total_chunks_correct(self):
        chunker = RecursiveCharacterChunker(chunk_size=100, chunk_overlap=10)
        text = "Word " * 200
        chunks = chunker.chunk_document(text, {"filename": "f.txt", "page_number": 1})
        total = chunks[0].metadata["total_chunks"]
        assert total == len(chunks)

    def test_strategy_stored_in_metadata(self):
        chunker = RecursiveCharacterChunker(
            chunk_size=200,
            chunk_overlap=20,
            strategy=ChunkingStrategy.SEMANTIC,
        )
        chunks = chunker.chunk_document("Hello world. " * 30, {})
        for chunk in chunks:
            assert chunk.metadata["chunking_strategy"] == "semantic"


# ── SentenceChunker ───────────────────────────────────────────────────────────


class TestSentenceChunker:
    def test_basic_split(self):
        chunker = SentenceChunker(chunk_size=100, chunk_overlap=10)
        text = "First sentence. Second sentence. Third sentence. Fourth sentence."
        chunks = chunker.split_text(text)
        assert len(chunks) >= 1

    def test_overlap_constraint(self):
        with pytest.raises(InvalidChunkConfigError):
            SentenceChunker(chunk_size=50, chunk_overlap=50)

    def test_empty_input(self):
        chunker = SentenceChunker(chunk_size=200, chunk_overlap=20)
        assert chunker.split_text("") == []
        assert chunker.split_text("   ") == []

    def test_metadata_in_chunk_document(self):
        chunker = SentenceChunker(chunk_size=200, chunk_overlap=20)
        meta = {"filename": "doc.txt"}
        chunks = chunker.chunk_document("Hello world. Goodbye world.", meta)
        for chunk in chunks:
            assert chunk.metadata["filename"] == "doc.txt"
            assert chunk.metadata["chunking_strategy"] == "sentence"


# ── Factory ───────────────────────────────────────────────────────────────────


class TestGetChunker:
    def test_sentence_strategy_returns_sentence_chunker(self):
        chunker = get_chunker(ChunkingStrategy.SENTENCE)
        assert isinstance(chunker, SentenceChunker)

    def test_fixed_returns_recursive_chunker(self):
        chunker = get_chunker(ChunkingStrategy.FIXED)
        assert isinstance(chunker, RecursiveCharacterChunker)

    def test_semantic_returns_recursive_chunker(self):
        chunker = get_chunker(ChunkingStrategy.SEMANTIC)
        assert isinstance(chunker, RecursiveCharacterChunker)
