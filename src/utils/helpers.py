"""General-purpose utility functions for SmartDocs AI."""

import hashlib
import time
import uuid
from functools import wraps
from typing import Any, Callable, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

# Approximate characters per token (conservative estimate for English text)
_CHARS_PER_TOKEN: int = 4


def generate_doc_id() -> str:
    """Generate a unique document identifier.

    Returns:
        A UUID4 string.
    """
    return str(uuid.uuid4())


def estimate_token_count(text: str) -> int:
    """Rough estimate of token count for a text string.

    Uses a conservative 4 chars-per-token heuristic. This is intentionally
    an over-estimate to avoid context-window overflows.

    Args:
        text: Input text to estimate.

    Returns:
        Estimated token count.
    """
    return max(1, len(text) // _CHARS_PER_TOKEN)


def truncate_text(text: str, max_tokens: int) -> str:
    """Truncate text to approximately max_tokens tokens.

    Args:
        text: Input text.
        max_tokens: Maximum allowed tokens.

    Returns:
        Possibly truncated text string.
    """
    max_chars = max_tokens * _CHARS_PER_TOKEN
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def sha256_hash(content: bytes) -> str:
    """Compute the SHA-256 hex digest of raw bytes.

    Args:
        content: Bytes to hash.

    Returns:
        Hex digest string.
    """
    return hashlib.sha256(content).hexdigest()


def timeit(func: F) -> F:
    """Decorator that logs execution time of a synchronous function.

    Returns the original return value unchanged; timing goes to the caller
    via the ``_elapsed_ms`` attribute attached to the returned value when
    the return type supports attribute assignment, otherwise it is silently
    dropped.

    Args:
        func: Function to wrap.

    Returns:
        Wrapped function.
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        try:
            object.__setattr__(result, "_elapsed_ms", elapsed_ms)
        except (AttributeError, TypeError):
            pass
        return result

    return wrapper  # type: ignore[return-value]


def clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a float to [lo, hi].

    Args:
        value: Value to clamp.
        lo: Lower bound (inclusive).
        hi: Upper bound (inclusive).

    Returns:
        Clamped value.
    """
    return max(lo, min(hi, value))


def chunk_list(lst: list[Any], size: int) -> list[list[Any]]:
    """Split a list into sub-lists of at most *size* elements.

    Args:
        lst: Input list.
        size: Maximum sub-list length.

    Returns:
        List of sub-lists.
    """
    return [lst[i : i + size] for i in range(0, len(lst), size)]
