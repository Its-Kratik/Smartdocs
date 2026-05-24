"""Local fallback embeddings — TF-IDF + bigram hash vectors, no cloud calls.

Produces stable 1024-dimensional float vectors using:
- Unigram TF-IDF hashing  (captures individual keywords)
- Bigram hashing           (captures two-word phrases like "team performance")
- L2 normalisation
"""

from __future__ import annotations

import hashlib
import math
import re

from src.utils.logger import get_logger

logger = get_logger(__name__)

EXPECTED_DIMENSIONS: int = 1024

STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "for",
    "on", "with", "at", "by", "from", "this", "that", "these", "those",
    "it", "its", "and", "or", "but", "not", "so", "if", "as", "into",
})


class LocalEmbeddings:
    """Generate 1024-dim text embeddings locally via TF-IDF hashing."""

    def __init__(self, **_kwargs) -> None:
        logger.info("LocalEmbeddings initialised (offline mode — no cloud calls)")

    # ── Public API ─────────────────────────────────────────────────────────────

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    # ── Internal ───────────────────────────────────────────────────────────────

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Lowercase word tokens, keeping only alphabetic words ≥ 2 chars."""
        return re.findall(r"\b[a-z]{2,}\b", text.lower())

    def _content_tokens(self, text: str) -> list[str]:
        """Tokens with stopwords removed — more meaningful for similarity."""
        return [t for t in self._tokenize(text) if t not in STOPWORDS]

    @staticmethod
    def _slot(term: str, dim: int) -> int:
        """Hash a term string to a vector dimension."""
        h = hashlib.sha256(term.encode()).digest()
        return int.from_bytes(h[:4], "big") % dim

    @staticmethod
    def _sign(term: str) -> float:
        """Stable sign for a term (+1 or -1)."""
        h = hashlib.sha256(term.encode()).digest()
        return 1.0 if (h[4] & 1) == 0 else -1.0

    def _embed(self, text: str) -> list[float]:
        """Build a 1024-dim TF-IDF + bigram hash vector for *text*."""
        dim = EXPECTED_DIMENSIONS
        vec = [0.0] * dim

        all_tokens = self._tokenize(text)
        content_tokens = [t for t in all_tokens if t not in STOPWORDS]

        if not content_tokens:
            return vec

        total = len(content_tokens)

        # ── Unigram TF-IDF hashing ─────────────────────────────────────────
        tf: dict[str, float] = {}
        for tok in content_tokens:
            tf[tok] = tf.get(tok, 0.0) + 1.0

        for word, freq in tf.items():
            tf_val = freq / total
            idf_proxy = math.log(1.0 + total / freq)
            weight = tf_val * idf_proxy

            slot = self._slot(word, dim)
            sign = self._sign(word)
            vec[slot] += sign * weight

        # ── Bigram hashing (captures phrases like "team performance") ──────
        for i in range(len(content_tokens) - 1):
            bigram = content_tokens[i] + "_" + content_tokens[i + 1]
            weight = 0.6 / total   # lower weight than unigrams
            slot = self._slot(bigram, dim)
            sign = self._sign(bigram)
            vec[slot] += sign * weight

        # ── L2 normalisation ───────────────────────────────────────────────
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]
