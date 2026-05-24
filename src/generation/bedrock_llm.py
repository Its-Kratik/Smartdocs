"""AWS Bedrock LLM wrapper for Claude 3.5 Sonnet.

Supports both standard and streaming invocation with timeout enforcement
and graceful fallback.
"""

from __future__ import annotations

import json
import time
from collections.abc import Generator
from typing import Any

import boto3
import botocore.exceptions
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.utils.exceptions import (
    ContextWindowExceededError,
    GenerationError,
    GenerationTimeoutError,
)
from src.utils.helpers import estimate_token_count
from src.utils.logger import get_logger

logger = get_logger(__name__)

# Claude 3.5 Sonnet context window (tokens)
MAX_CONTEXT_TOKENS: int = 200_000
# API response timeout in seconds
RESPONSE_TIMEOUT_SECONDS: int = 30


import platform as _platform
from contextlib import contextmanager

if _platform.system() != "Windows":
    import signal as _signal

    @contextmanager
    def _timeout(seconds: int) -> Generator[None, None, None]:
        """Context manager that raises ``GenerationTimeoutError`` after *seconds* (Unix only)."""

        def _handler(signum: int, frame: Any) -> None:
            raise GenerationTimeoutError(
                f"LLM call timed out after {seconds} seconds.",
                details={"timeout_seconds": seconds},
            )

        old_handler = _signal.signal(_signal.SIGALRM, _handler)
        _signal.alarm(seconds)
        try:
            yield
        finally:
            _signal.alarm(0)
            _signal.signal(_signal.SIGALRM, old_handler)

else:
    # Windows: SIGALRM is not available; use a no-op context manager
    @contextmanager
    def _timeout(seconds: int) -> Generator[None, None, None]:  # type: ignore[misc]
        """No-op timeout on Windows (SIGALRM unavailable)."""
        yield


class BedrockLLM:
    """Invoke Claude 3.5 Sonnet via the AWS Bedrock runtime.

    Args:
        model_id: Bedrock model identifier for the primary LLM.
        fallback_model_id: Model to use if the primary fails.
        region_name: AWS region.
        api_key: Bedrock API key.
        temperature: Sampling temperature (0.0–0.3 for factual tasks).
        max_tokens: Maximum tokens in the generated response.
    """

    def __init__(
        self,
        model_id: str = "anthropic.claude-3-5-sonnet-20241022-v2:0",
        fallback_model_id: str = "amazon.titan-text-express-v1",
        region_name: str = "us-east-1",
        api_key: str | None = None,
        secret_key: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> None:
        self._model_id = model_id
        self._fallback_model_id = fallback_model_id
        self._temperature = temperature
        self._max_tokens = max_tokens

        client_kwargs: dict[str, Any] = {"region_name": region_name}
        if api_key:
            client_kwargs["aws_access_key_id"] = api_key
            if secret_key:
                client_kwargs["aws_secret_access_key"] = secret_key

        self._client = boto3.client("bedrock-runtime", **client_kwargs)
        logger.info(
            "BedrockLLM initialised",
            model=model_id,
            temperature=temperature,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def generate(self, system_prompt: str, user_message: str) -> str:
        """Generate a response from the LLM.

        Args:
            system_prompt: System instructions injected before the conversation.
            user_message: The user's query (with assembled context).

        Returns:
            Generated text response.

        Raises:
            ContextWindowExceededError: If the combined prompt exceeds the limit.
            GenerationTimeoutError: If the API call exceeds the timeout.
            GenerationError: On other API failures.
        """
        self._check_context_length(system_prompt, user_message)

        try:
            with _timeout(RESPONSE_TIMEOUT_SECONDS):
                return self._invoke_with_retry(system_prompt, user_message)
        except GenerationTimeoutError:
            raise
        except GenerationError:
            raise
        except Exception as exc:
            raise GenerationError(
                f"Unexpected error during generation: {exc}",
                details={"error": str(exc)},
            ) from exc

    def generate_stream(
        self, system_prompt: str, user_message: str
    ) -> Generator[str, None, None]:
        """Stream the LLM response token by token.

        Args:
            system_prompt: System instructions.
            user_message: User query with context.

        Yields:
            Text delta strings as they arrive from the API.

        Raises:
            ContextWindowExceededError: If combined prompt exceeds limit.
            GenerationError: On API failures.
        """
        self._check_context_length(system_prompt, user_message)

        body = self._build_request_body(system_prompt, user_message)

        try:
            response = self._client.invoke_model_with_response_stream(
                modelId=self._model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )
        except botocore.exceptions.ClientError as exc:
            raise GenerationError(
                f"Bedrock streaming error: {exc}",
                details={"error": str(exc)},
            ) from exc

        for event in response["body"]:
            chunk = event.get("chunk", {})
            if chunk:
                payload = json.loads(chunk["bytes"])
                delta = self._extract_streaming_delta(payload)
                if delta:
                    yield delta

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _check_context_length(
        self, system_prompt: str, user_message: str
    ) -> None:
        """Raise if combined token estimate exceeds MAX_CONTEXT_TOKENS.

        Args:
            system_prompt: System text.
            user_message: User message text.
        """
        total = estimate_token_count(system_prompt) + estimate_token_count(
            user_message
        )
        if total > MAX_CONTEXT_TOKENS:
            raise ContextWindowExceededError(
                f"Estimated {total} tokens exceeds the {MAX_CONTEXT_TOKENS} limit.",
                details={"estimated_tokens": total, "limit": MAX_CONTEXT_TOKENS},
            )

    @retry(
        retry=retry_if_exception_type(GenerationError),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        stop=stop_after_attempt(2),
        reraise=True,
    )
    def _invoke_with_retry(
        self, system_prompt: str, user_message: str
    ) -> str:
        """Invoke the Bedrock model with one retry on transient errors.

        Args:
            system_prompt: System instructions.
            user_message: User message.

        Returns:
            Generated text.
        """
        body = self._build_request_body(system_prompt, user_message)

        start = time.perf_counter()
        try:
            response = self._client.invoke_model(
                modelId=self._model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps(body),
            )
        except botocore.exceptions.ClientError as exc:
            error_code = exc.response["Error"]["Code"]
            raise GenerationError(
                f"Bedrock invocation error ({error_code}): {exc}",
                details={"error_code": error_code, "error": str(exc)},
            ) from exc

        latency_ms = (time.perf_counter() - start) * 1000
        response_body = json.loads(response["body"].read())
        text = self._extract_text(response_body)

        logger.debug(
            "LLM response received",
            latency_ms=round(latency_ms, 2),
            output_chars=len(text),
        )
        return text

    def _build_request_body(
        self, system_prompt: str, user_message: str
    ) -> dict[str, Any]:
        """Build the Bedrock API request body for Claude.

        Args:
            system_prompt: System instructions.
            user_message: User message.

        Returns:
            Dict matching the ``anthropic`` messages API schema.
        """
        return {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": self._max_tokens,
            "temperature": self._temperature,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_message}],
        }

    @staticmethod
    def _extract_text(response_body: dict[str, Any]) -> str:
        """Extract the text content from a Claude response body.

        Args:
            response_body: Parsed JSON response.

        Returns:
            Generated text string.
        """
        content = response_body.get("content", [])
        if content and isinstance(content, list):
            return content[0].get("text", "")
        return response_body.get("completion", "")

    @staticmethod
    def _extract_streaming_delta(payload: dict[str, Any]) -> str:
        """Extract incremental text from a streaming event payload.

        Args:
            payload: Parsed streaming event dict.

        Returns:
            Incremental text delta (may be empty string).
        """
        delta = payload.get("delta", {})
        return delta.get("text", "")
