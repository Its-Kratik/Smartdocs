"""ChromaDB vector store manager.

Wraps the ChromaDB client with typed methods for adding, searching,
and deleting document chunks.
"""

from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.utils.exceptions import DocumentNotFoundError, VectorStoreError
from src.utils.logger import get_logger

logger = get_logger(__name__)

_GLOBAL_COLLECTION: str = "all_docs"
_DISTANCE_METRIC: str = "cosine"


class ChromaStore:
    """Manages one ChromaDB collection per upload session plus a global collection.

    Args:
        persist_directory: Path on disk for ChromaDB persistent storage.
    """

    def __init__(self, persist_directory: str = "./chroma_db") -> None:
        try:
            self._client = chromadb.Client(
                ChromaSettings(
                    chroma_db_impl="duckdb+parquet",
                    persist_directory=persist_directory,
                    anonymized_telemetry=False,
                )
            )
        except Exception:
            # Newer chromadb API (0.4.x)
            self._client = chromadb.PersistentClient(path=persist_directory)

        self._global_collection = self._get_or_create_collection(_GLOBAL_COLLECTION)
        logger.info("ChromaStore initialised", persist_dir=persist_directory)

    # ── Collection helpers ────────────────────────────────────────────────────

    def _get_or_create_collection(
        self, name: str
    ) -> chromadb.Collection:
        """Return existing collection or create a new one.

        Args:
            name: Collection name.

        Returns:
            ChromaDB collection object.
        """
        return self._client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": _DISTANCE_METRIC},
        )

    # ── Write operations ──────────────────────────────────────────────────────

    def add_documents(
        self,
        chunks: list[Any],
        embeddings: list[list[float]],
        session_id: str | None = None,
    ) -> None:
        """Store document chunks with their embeddings.

        Writes to both the global collection and the session-specific
        collection (if *session_id* is provided).

        Args:
            chunks: List of ``Chunk`` objects to store.
            embeddings: Parallel list of embedding vectors.
            session_id: Optional session identifier for a sub-collection.

        Raises:
            VectorStoreError: On ChromaDB write failure.
        """
        if not chunks:
            return

        ids = [c.chunk_id for c in chunks]
        documents = [c.content for c in chunks]
        metadatas = [c.metadata for c in chunks]

        try:
            self._global_collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            if session_id:
                session_col = self._get_or_create_collection(
                    f"session_{session_id}"
                )
                session_col.add(
                    ids=ids,
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to add documents to ChromaDB: {exc}",
                details={"error": str(exc)},
            ) from exc

        logger.info("Documents stored", count=len(chunks), session=session_id)

    # ── Read operations ───────────────────────────────────────────────────────

    def similarity_search(
        self,
        query_embedding: list[float],
        k: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Return the top-*k* most similar chunks to *query_embedding*.

        Args:
            query_embedding: Query vector (1024 dims).
            k: Number of results to return.
            where: Optional ChromaDB metadata filter dict.

        Returns:
            List of dicts with keys ``id``, ``content``, ``metadata``,
            ``distance``.

        Raises:
            VectorStoreError: On ChromaDB query failure.
        """
        try:
            query_kwargs: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": k,
                "include": ["documents", "metadatas", "distances"],
            }
            if where:
                query_kwargs["where"] = where

            result = self._global_collection.query(**query_kwargs)
        except Exception as exc:
            raise VectorStoreError(
                f"ChromaDB similarity search failed: {exc}",
                details={"error": str(exc)},
            ) from exc

        hits: list[dict[str, Any]] = []
        ids = result["ids"][0]
        docs = result["documents"][0]
        metas = result["metadatas"][0]
        dists = result["distances"][0]

        for doc_id, doc, meta, dist in zip(ids, docs, metas, dists):
            hits.append(
                {
                    "id": doc_id,
                    "content": doc,
                    "metadata": meta,
                    "distance": dist,
                    # Cosine distance → similarity score
                    "score": 1.0 - dist,
                }
            )

        return hits

    # ── Delete operations ─────────────────────────────────────────────────────

    def delete_document(self, doc_id: str) -> int:
        """Remove all chunks belonging to a parent document.

        Chunks are identified by the ``doc_id`` stored in their metadata.

        Args:
            doc_id: Parent document UUID.

        Returns:
            Number of chunks deleted.

        Raises:
            DocumentNotFoundError: If no chunks are found for *doc_id*.
            VectorStoreError: On ChromaDB failure.
        """
        try:
            existing = self._global_collection.get(
                where={"doc_id": doc_id}, include=["metadatas"]
            )
            chunk_ids = existing["ids"]
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to query chunks for doc_id '{doc_id}': {exc}",
                details={"doc_id": doc_id, "error": str(exc)},
            ) from exc

        if not chunk_ids:
            raise DocumentNotFoundError(
                f"No chunks found for doc_id '{doc_id}'.",
                details={"doc_id": doc_id},
            )

        try:
            self._global_collection.delete(ids=chunk_ids)
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete chunks for doc_id '{doc_id}': {exc}",
                details={"doc_id": doc_id, "error": str(exc)},
            ) from exc

        logger.info("Document deleted", doc_id=doc_id, chunks_removed=len(chunk_ids))
        return len(chunk_ids)

    # ── Stats / admin ─────────────────────────────────────────────────────────

    def get_stats(self) -> dict[str, Any]:
        """Return collection-level statistics.

        Returns:
            Dict with ``total_chunks`` and ``collection_name``.
        """
        count = self._global_collection.count()
        return {
            "total_chunks": count,
            "collection_name": _GLOBAL_COLLECTION,
        }

    def clear_all(self, *, confirmed: bool = False) -> None:
        """Wipe the entire vector store.

        Args:
            confirmed: Must be ``True`` to proceed (guard against accidents).

        Raises:
            ValueError: If *confirmed* is not ``True``.
            VectorStoreError: On ChromaDB failure.
        """
        if not confirmed:
            raise ValueError(
                "Pass confirmed=True to clear all data from the vector store."
            )

        try:
            self._client.delete_collection(_GLOBAL_COLLECTION)
            self._global_collection = self._get_or_create_collection(
                _GLOBAL_COLLECTION
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to clear vector store: {exc}",
                details={"error": str(exc)},
            ) from exc

        logger.warning("Vector store cleared — all data deleted.")
