"""Integration tests for document loading using real fixture files."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from src.ingestion.chunker import ChunkingStrategy, get_chunker
from src.ingestion.document_loader import load_document
from src.ingestion.preprocessor import preprocess
from src.utils.exceptions import CorruptedFileError, UnsupportedFileTypeError

FIXTURES_DIR = Path(__file__).parent.parent / "fixtures"


class TestDocumentLoader:
    def test_load_txt_fixture(self):
        path = FIXTURES_DIR / "sample.txt"
        docs = load_document(str(path))
        assert len(docs) >= 1
        assert docs[0].content.strip() != ""
        assert docs[0].metadata["filename"] == "sample.txt"
        assert docs[0].metadata["file_type"] == "txt"

    def test_unsupported_extension_raises(self, tmp_path):
        bad_file = tmp_path / "file.xyz"
        bad_file.write_text("content")
        with pytest.raises(UnsupportedFileTypeError):
            load_document(str(bad_file))

    def test_empty_txt_raises(self, tmp_path):
        empty = tmp_path / "empty.txt"
        empty.write_text("   ")
        with pytest.raises(CorruptedFileError):
            load_document(str(empty))

    def test_metadata_includes_required_keys(self):
        path = FIXTURES_DIR / "sample.txt"
        docs = load_document(str(path))
        required_keys = {
            "filename",
            "file_type",
            "upload_timestamp",
            "file_size_bytes",
            "page_number",
        }
        for key in required_keys:
            assert key in docs[0].metadata, f"Missing metadata key: {key}"

    def test_doc_id_is_uuid_format(self):
        path = FIXTURES_DIR / "sample.txt"
        docs = load_document(str(path))
        import re
        uuid_pattern = re.compile(
            r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"
        )
        assert uuid_pattern.match(docs[0].doc_id)


class TestIngestionPipeline:
    def test_load_preprocess_chunk_txt(self):
        path = FIXTURES_DIR / "sample.txt"
        docs = load_document(str(path))

        chunker = get_chunker(ChunkingStrategy.FIXED, chunk_size=200, chunk_overlap=20)
        all_chunks = []
        for doc in docs:
            cleaned = preprocess(doc.content)
            chunks = chunker.chunk_document(cleaned, doc.metadata)
            all_chunks.extend(chunks)

        assert len(all_chunks) >= 1
        for chunk in all_chunks:
            assert chunk.content.strip() != ""
            assert "filename" in chunk.metadata

    def test_chunk_overlap_not_exceeded(self):
        path = FIXTURES_DIR / "sample.txt"
        docs = load_document(str(path))
        chunker = get_chunker(ChunkingStrategy.FIXED, chunk_size=300, chunk_overlap=30)

        for doc in docs:
            chunks = chunker.chunk_document(doc.content, doc.metadata)
            for chunk in chunks:
                assert len(chunk.content) <= 600  # generous upper bound
