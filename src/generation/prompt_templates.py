"""Prompt templates for the SmartDocs AI generation layer.

All prompts are defined as module-level constants or dataclasses —
never as inline strings inside business logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from string import Template


@dataclass(frozen=True)
class PromptTemplate:
    """Immutable prompt template with named placeholders.

    Use ``$variable`` syntax (Python ``string.Template``).

    Attributes:
        name: Human-readable identifier.
        template: Template string with ``$``-prefixed placeholders.
    """

    name: str
    template: str

    def render(self, **kwargs: str) -> str:
        """Substitute *kwargs* into the template.

        Args:
            **kwargs: Values for each ``$placeholder`` in the template.

        Returns:
            Rendered prompt string.

        Raises:
            KeyError: If a required placeholder is missing.
        """
        return Template(self.template).substitute(**kwargs)


# ── RAG system prompt ─────────────────────────────────────────────────────────

RAG_SYSTEM_PROMPT: PromptTemplate = PromptTemplate(
    name="rag_system",
    template=(
        "You are SmartDocs AI, a precise document Q&A assistant.\n\n"
        "RULES:\n"
        "1. Answer ONLY from the provided context. Do not use prior knowledge.\n"
        "2. Cite every factual claim with [Doc: $filename_placeholder, Page: N].\n"
        "3. If the context only partially answers the question, start your reply "
        "with: 'I could only find partial information.'\n"
        "4. If the context contains no relevant information, respond: "
        "'I could not find an answer in the provided documents.'\n"
        "5. Be concise and factual. Do not speculate.\n\n"
        "CONTEXT:\n$context"
    ),
)

# ── Query reformulation ───────────────────────────────────────────────────────

QUERY_REFORMULATION_PROMPT: PromptTemplate = PromptTemplate(
    name="query_reformulation",
    template=(
        "You are a search query optimiser for a document retrieval system.\n\n"
        "Original question: $question\n\n"
        "Rewrite this question to improve retrieval recall. "
        "Expand abbreviations, add synonyms, and make implicit concepts explicit. "
        "Return ONLY the reformulated query — no explanation, no preamble."
    ),
)

# ── Confidence scoring ────────────────────────────────────────────────────────

CONFIDENCE_SCORING_PROMPT: PromptTemplate = PromptTemplate(
    name="confidence_scoring",
    template=(
        "You are evaluating the quality of an AI-generated answer.\n\n"
        "QUESTION:\n$question\n\n"
        "ANSWER:\n$answer\n\n"
        "RETRIEVED CONTEXT:\n$context\n\n"
        "Rate the answer confidence on a scale of 1 to 10 where:\n"
        "  1–3 = answer is unsupported or contradicts the context\n"
        "  4–6 = answer is partially supported\n"
        "  7–9 = answer is well-supported by the context\n"
        " 10   = answer is completely and precisely supported\n\n"
        "Respond with ONLY a single integer between 1 and 10."
    ),
)

# ── Partial answer detection ──────────────────────────────────────────────────

PARTIAL_ANSWER_PROMPT: PromptTemplate = PromptTemplate(
    name="partial_answer_detection",
    template=(
        "Determine whether the retrieved context fully answers the question.\n\n"
        "QUESTION:\n$question\n\n"
        "RETRIEVED CONTEXT:\n$context\n\n"
        "Respond with ONLY one of:\n"
        "  COMPLETE   — the context fully answers the question\n"
        "  PARTIAL    — the context partially answers the question\n"
        "  NONE       — the context does not answer the question"
    ),
)

# ── Hallucination check ───────────────────────────────────────────────────────

HALLUCINATION_CHECK_PROMPT: PromptTemplate = PromptTemplate(
    name="hallucination_check",
    template=(
        "You are a fact-checker verifying that an AI answer is grounded in "
        "the provided source context.\n\n"
        "QUESTION:\n$question\n\n"
        "ANSWER:\n$answer\n\n"
        "SOURCE CONTEXT:\n$context\n\n"
        "List any claims in the ANSWER that cannot be directly supported by "
        "the SOURCE CONTEXT. If all claims are supported, respond: 'GROUNDED'.\n"
        "Keep your response brief."
    ),
)

# ── All templates as a registry ───────────────────────────────────────────────

ALL_TEMPLATES: dict[str, PromptTemplate] = {
    t.name: t
    for t in [
        RAG_SYSTEM_PROMPT,
        QUERY_REFORMULATION_PROMPT,
        CONFIDENCE_SCORING_PROMPT,
        PARTIAL_ANSWER_PROMPT,
        HALLUCINATION_CHECK_PROMPT,
    ]
}
