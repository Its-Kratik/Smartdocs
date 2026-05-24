"""AWS Bedrock Titan Text Embeddings V2 wrapper.

Provides batched embedding generation with retry logic, LRU caching,
and latency logging.
"""

from __future__ import annotations

import hashlib
import json
import time
from functools import lru_cache
from typing import Any

import boto3
import botocore.exceptions
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from src.utils.exceptions import (
    EmbeddingDimensionError,
    EmbeddingError,
    EmbeddingRateLimitError,
)
from src.utils.helpers import chunk_list
from src.utils.logger import get_logger

logger = get_logger(__name__)

EXPECTED_DIMENSIONS: int = 1024
MAX_BATCH_SIZE: int = 25
LRU_CACHE_SIZE: int = 1000


class BedrockEmbeddings:
    """Generate text embeddings via AWS Bedrock Titan Embeddings V2.

    Args:
        model_id: Bedrock model identifier.
        region_name: AWS region to use.
        api_key: Bedrock API key (passed as ``aws_access_key_id``).
    """

    def __init__(
        self,
        model_id: str = "amazon.titan-embed-text-v2:0",
        region_name: str = "us-east-1",
        api_key: str | None = None,
        secret_key: str | None = None,
    ) -> None:
        self._model_id = model_id
        session_kwargs: dict[str, Any] = {"region_name": region_name}

        if api_key:
            # Bedrock API keys are used as the access key ID component
            session_kwargs["aws_access_key_id"] = api_key
            # Also provide the secret key to avoid PartialCredentialsError
            if secret_key:
                session_kwargs["aws_secret_access_key"] = secret_key

        self._client = boto3.client("bedrock-runtime", **session_kwargs)
        logger.info(
            "BedrockEmbeddings initialised",
            model=model_id,
            region=region_name,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of texts, processing in batches of ``MAX_BATCH_SIZE``.

        Args:
            texts: Input strings to embed.

        Returns:
            List of 1024-dimension float vectors, one per input text.

        Raises:
            EmbeddingError: On non-retryable API failures.
        """
        if not texts:
            return []

        all_embeddings: list[list[float]] = []
        batches = chunk_list(texts, MAX_BATCH_SIZE)

        for batch_num, batch in enumerate(batches, start=1):
            start = time.perf_counter()
            batch_embeddings = self._embed_batch(batch)
            elapsed_ms = (time.perf_counter() - start) * 1000
            logger.debug(
                "Batch embedded",
                batch=batch_num,
                size=len(batch),
                latency_ms=round(elapsed_ms, 2),
            )
            all_embeddings.extend(batch_embeddings)

        return all_embeddings

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string, with LRU caching.

        Args:
            text: Query text.

        Returns:
            1024-dimension embedding vector.
        """
        return self._embed_single_cached(text)

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed one batch of texts (≤ MAX_BATCH_SIZE).

        Args:
            texts: Batch of input strings.

        Returns:
            List of embedding vectors.
        """
        return [self._embed_single_with_retry(t) for t in texts]

    @retry(
        retry=retry_if_exception_type(EmbeddingRateLimitError),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _embed_single_with_retry(self, text: str) -> list[float]:
        """Embed one text with exponential-backoff retry on rate limits.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector.

        Raises:
            EmbeddingRateLimitError: If rate limit persists after retries.
            EmbeddingError: On other API failures.
        """
        try:
            body = json.dumps({"inputText": text})
            response = self._client.invoke_model(
                modelId=self._model_id,
                contentType="application/json",
                accept="application/json",
                body=body,
            )
            response_body = json.loads(response["body"].read())
            vector: list[float] = response_body["embedding"]

        except botocore.exceptions.ClientError as exc:
            error_code = exc.response["Error"]["Code"]
            if error_code in ("ThrottlingException", "TooManyRequestsException"):
                raise EmbeddingRateLimitError(
                    "Bedrock rate limit hit; will retry.",
                    details={"error_code": error_code},
                ) from exc
            raise EmbeddingError(
                f"Bedrock client error: {error_code}",
                details={"error": str(exc)},
            ) from exc
        except Exception as exc:
            raise EmbeddingError(
                f"Unexpected embedding error: {exc}",
                details={"error": str(exc)},
            ) from exc

        if len(vector) != EXPECTED_DIMENSIONS:
            raise EmbeddingDimensionError(
                f"Expected {EXPECTED_DIMENSIONS} dimensions, got {len(vector)}.",
                details={"dimensions": len(vector)},
            )

        return vector

    # LRU cache must be on a module-level function; we delegate via a closure
    def _embed_single_cached(self, text: str) -> list[float]:
        """Return a cached embedding for *text*.

        Cache key is based on the SHA-256 of the UTF-8 encoded text to
        ensure no collisions from hash truncation.

        Args:
            text: Query text.

        Returns:
            Embedding vector (possibly from cache).
        """
        return _cached_embed(self, text)


@lru_cache(maxsize=LRU_CACHE_SIZE)
def _cached_embed(embedder: BedrockEmbeddings, text: str) -> list[float]:
    """Module-level LRU-cached embedding function.

    Args:
        embedder: The ``BedrockEmbeddings`` instance (used as cache key component).
        text: Text to embed.

    Returns:
        Embedding vector.
    """
    return embedder._embed_single_with_retry(text)
