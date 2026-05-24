"""HTTP client for the SmartDocs AI FastAPI backend."""

from __future__ import annotations

import httpx

_BASE_URL: str = "http://localhost:8000/api/v1"
_TIMEOUT: float = 60.0


class APIClient:
    """Thin wrapper around httpx for calling the SmartDocs API.

    Args:
        base_url: Backend base URL.
    """

    def __init__(self, base_url: str = _BASE_URL) -> None:
        self._base_url = base_url.rstrip("/")

    def upload_document(self, file_bytes: bytes, filename: str) -> dict:
        """Upload a document file.

        Args:
            file_bytes: Raw file content.
            filename: Original filename (used to determine type).

        Returns:
            Parsed JSON response dict.

        Raises:
            httpx.HTTPStatusError: On non-2xx responses.
        """
        with httpx.Client(timeout=_TIMEOUT) as client:
            response = client.post(
                f"{self._base_url}/documents/upload",
                files={"file": (filename, file_bytes)},
            )
            response.raise_for_status()
            return response.json()

    def list_documents(self) -> dict:
        """Retrieve the list of uploaded documents."""
        with httpx.Client(timeout=_TIMEOUT) as client:
            response = client.get(f"{self._base_url}/documents/")
            response.raise_for_status()
            return response.json()

    def delete_document(self, doc_id: str) -> dict:
        """Delete a document by ID."""
        with httpx.Client(timeout=_TIMEOUT) as client:
            response = client.delete(f"{self._base_url}/documents/{doc_id}")
            response.raise_for_status()
            return response.json()

    def query(
        self,
        question: str,
        top_k: int = 5,
        doc_ids: list[str] | None = None,
    ) -> dict:
        """Send a Q&A query.

        Args:
            question: Natural language question.
            top_k: Chunks to retrieve.
            doc_ids: Optional document filter list.

        Returns:
            RAGResponse as a dict.
        """
        payload: dict = {"question": question, "top_k": top_k}
        if doc_ids:
            payload["doc_ids"] = doc_ids

        with httpx.Client(timeout=_TIMEOUT) as client:
            response = client.post(f"{self._base_url}/query/", json=payload)
            response.raise_for_status()
            return response.json()

    def health_check(self) -> bool:
        """Return True if the backend is reachable and healthy."""
        try:
            with httpx.Client(timeout=5.0) as client:
                response = client.get("http://localhost:8000/health")
                return response.status_code == 200
        except httpx.RequestError:
            return False
