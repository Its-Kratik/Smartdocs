"""Custom exception hierarchy for SmartDocs AI.

All application exceptions inherit from SmartDocsError so callers
can catch the base type while retaining specific error context.
"""


class SmartDocsError(Exception):
    """Base exception for all SmartDocs AI errors."""

    def __init__(self, message: str, details: dict | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


# ── Ingestion ────────────────────────────────────────────────────────────────


class DocumentLoadError(SmartDocsError):
    """Raised when a document cannot be loaded or parsed."""


class UnsupportedFileTypeError(DocumentLoadError):
    """Raised when an unsupported file extension is uploaded."""


class CorruptedFileError(DocumentLoadError):
    """Raised when a file exists but its contents cannot be read."""


class FileTooLargeError(DocumentLoadError):
    """Raised when an uploaded file exceeds the size limit."""


# ── Chunking ─────────────────────────────────────────────────────────────────


class ChunkingError(SmartDocsError):
    """Raised when document chunking fails."""


class InvalidChunkConfigError(ChunkingError):
    """Raised when chunk_overlap >= chunk_size."""


# ── Embeddings ───────────────────────────────────────────────────────────────


class EmbeddingError(SmartDocsError):
    """Raised when embedding generation fails."""


class EmbeddingRateLimitError(EmbeddingError):
    """Raised when the embedding API returns a rate-limit response."""


class EmbeddingDimensionError(EmbeddingError):
    """Raised when the returned vector has an unexpected dimension."""


# ── Vector Store ─────────────────────────────────────────────────────────────


class VectorStoreError(SmartDocsError):
    """Raised on ChromaDB read/write failures."""


class DocumentNotFoundError(VectorStoreError):
    """Raised when a requested document ID is not in the store."""


# ── Retrieval ────────────────────────────────────────────────────────────────


class RetrievalError(SmartDocsError):
    """Raised when hybrid retrieval fails."""


# ── Generation ───────────────────────────────────────────────────────────────


class GenerationError(SmartDocsError):
    """Raised when the LLM call fails."""


class GenerationTimeoutError(GenerationError):
    """Raised when the LLM call exceeds the configured timeout."""


class ContextWindowExceededError(GenerationError):
    """Raised when the assembled context exceeds the model's limit."""


# ── Pipeline ─────────────────────────────────────────────────────────────────


class PipelineError(SmartDocsError):
    """Raised when the RAG pipeline encounters an unrecoverable error."""


class ValidationError(SmartDocsError):
    """Raised when answer validation fails."""
