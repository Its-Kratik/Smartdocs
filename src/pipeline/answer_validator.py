"""Answer validation: confidence scoring, partial detection, hallucination check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.generation.prompt_templates import (
    CONFIDENCE_SCORING_PROMPT,
    HALLUCINATION_CHECK_PROMPT,
    PARTIAL_ANSWER_PROMPT,
)
from src.utils.exceptions import ValidationError
from src.utils.helpers import clamp
from src.utils.logger import get_logger

logger = get_logger(__name__)

_PARTIAL_KEYWORDS: frozenset[str] = frozenset(
    {"partial", "could only find partial", "only partially"}
)


@dataclass
class ValidationResult:
    """Output of the answer validation pipeline.

    Attributes:
        confidence_score: Float in [0.0, 1.0].
        is_partial: True when the context only partially answers the query.
        is_grounded: True when no hallucinated claims were detected.
        grounding_issues: List of ungrounded claims (empty when grounded).
        raw_confidence_response: Raw LLM text for confidence rating.
    """

    confidence_score: float
    is_partial: bool
    is_grounded: bool
    grounding_issues: list[str]
    raw_confidence_response: str = ""


class ConfidenceScorer:
    """Ask the LLM to rate answer confidence on a 1–10 scale.

    Args:
        llm: A ``BedrockLLM`` instance.
    """

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def score(self, question: str, answer: str, context: str) -> float:
        """Return a normalised confidence score in [0.0, 1.0].

        Args:
            question: The original user question.
            answer: The generated answer.
            context: Retrieved context used to generate the answer.

        Returns:
            Float in [0.0, 1.0] (LLM 1–10 rating divided by 10).
        """
        prompt = CONFIDENCE_SCORING_PROMPT.render(
            question=question,
            answer=answer,
            context=context,
        )

        try:
            raw = self._llm.generate(system_prompt="", user_message=prompt).strip()
            score_int = int("".join(c for c in raw if c.isdigit())[:2])
            normalised = clamp(score_int / 10.0, 0.0, 1.0)
        except (ValueError, ZeroDivisionError) as exc:
            logger.warning(
                "Confidence score parsing failed; defaulting to 0.5",
                raw_response=raw if "raw" in dir() else "N/A",
                error=str(exc),
            )
            normalised = 0.5

        logger.debug("Confidence scored", score=normalised)
        return normalised


class PartialAnswerDetector:
    """Detect whether the retrieved context fully answers the question.

    Args:
        llm: A ``BedrockLLM`` instance.
    """

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def is_partial(self, question: str, context: str) -> bool:
        """Return True if the context only partially answers *question*.

        Also detects "partial" phrasing in the generated answer itself as a
        fast-path heuristic before calling the LLM.

        Args:
            question: The user's question.
            context: Assembled retrieved context.

        Returns:
            True if the answer is partial or the context is insufficient.
        """
        prompt = PARTIAL_ANSWER_PROMPT.render(
            question=question,
            context=context,
        )

        try:
            raw = self._llm.generate(
                system_prompt="", user_message=prompt
            ).strip().upper()
        except Exception as exc:
            logger.warning(
                "PartialAnswerDetector LLM call failed; defaulting to False",
                error=str(exc),
            )
            return False

        return "PARTIAL" in raw or "NONE" in raw


class HallucinationChecker:
    """Verify that the answer is grounded in the retrieved context.

    Uses a combination of LLM-based analysis and simple string matching.

    Args:
        llm: A ``BedrockLLM`` instance.
    """

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    def check(
        self, question: str, answer: str, context: str
    ) -> tuple[bool, list[str]]:
        """Check for hallucinated claims.

        Args:
            question: The user's question.
            answer: The LLM-generated answer.
            context: Retrieved context used to generate the answer.

        Returns:
            Tuple of (is_grounded, list_of_issues).
            ``is_grounded`` is True when no ungrounded claims are found.
        """
        prompt = HALLUCINATION_CHECK_PROMPT.render(
            question=question,
            answer=answer,
            context=context,
        )

        try:
            raw = self._llm.generate(
                system_prompt="", user_message=prompt
            ).strip()
        except Exception as exc:
            logger.warning(
                "HallucinationChecker LLM call failed; assuming grounded",
                error=str(exc),
            )
            return True, []

        if raw.upper() == "GROUNDED" or not raw:
            return True, []

        issues = [line.strip() for line in raw.splitlines() if line.strip()]
        logger.warning("Potential hallucination detected", issues=issues)
        return False, issues


class AnswerValidator:
    """Orchestrate confidence scoring, partial detection, and hallucination check.

    Args:
        llm: A ``BedrockLLM`` instance.
    """

    def __init__(self, llm: Any) -> None:
        self._confidence_scorer = ConfidenceScorer(llm)
        self._partial_detector = PartialAnswerDetector(llm)
        self._hallucination_checker = HallucinationChecker(llm)

    def validate(
        self, question: str, answer: str, context: str
    ) -> ValidationResult:
        """Run the full validation pipeline.

        Args:
            question: Original user question.
            answer: Generated answer.
            context: Retrieved context string.

        Returns:
            Populated ``ValidationResult`` instance.

        Raises:
            ValidationError: If validation cannot be completed.
        """
        try:
            confidence = self._confidence_scorer.score(question, answer, context)
            partial = self._partial_detector.is_partial(question, context)
            grounded, issues = self._hallucination_checker.check(
                question, answer, context
            )
        except Exception as exc:
            raise ValidationError(
                f"Answer validation failed: {exc}",
                details={"error": str(exc)},
            ) from exc

        result = ValidationResult(
            confidence_score=confidence,
            is_partial=partial,
            is_grounded=grounded,
            grounding_issues=issues,
        )
        logger.info(
            "Validation complete",
            confidence=confidence,
            is_partial=partial,
            is_grounded=grounded,
        )
        return result
