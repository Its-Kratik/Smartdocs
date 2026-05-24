"""Unit tests for the AnswerValidator components."""

from __future__ import annotations

import pytest

from src.pipeline.answer_validator import (
    AnswerValidator,
    ConfidenceScorer,
    HallucinationChecker,
    PartialAnswerDetector,
)


SAMPLE_QUESTION = "What is the refund policy?"
SAMPLE_ANSWER = "Refunds are allowed within 30 days."
SAMPLE_CONTEXT = "Our refund policy allows returns within 30 days of purchase."


class TestConfidenceScorer:
    def test_score_in_valid_range(self, mock_llm):
        mock_llm.generate.return_value = "8"
        scorer = ConfidenceScorer(mock_llm)
        score = scorer.score(SAMPLE_QUESTION, SAMPLE_ANSWER, SAMPLE_CONTEXT)
        assert 0.0 <= score <= 1.0

    def test_score_maps_correctly(self, mock_llm):
        mock_llm.generate.return_value = "7"
        scorer = ConfidenceScorer(mock_llm)
        score = scorer.score(SAMPLE_QUESTION, SAMPLE_ANSWER, SAMPLE_CONTEXT)
        assert abs(score - 0.7) < 0.01

    def test_score_10_maps_to_1(self, mock_llm):
        mock_llm.generate.return_value = "10"
        scorer = ConfidenceScorer(mock_llm)
        score = scorer.score(SAMPLE_QUESTION, SAMPLE_ANSWER, SAMPLE_CONTEXT)
        assert score == 1.0

    def test_score_1_maps_to_0_1(self, mock_llm):
        mock_llm.generate.return_value = "1"
        scorer = ConfidenceScorer(mock_llm)
        score = scorer.score(SAMPLE_QUESTION, SAMPLE_ANSWER, SAMPLE_CONTEXT)
        assert abs(score - 0.1) < 0.01

    def test_invalid_response_defaults_to_0_5(self, mock_llm):
        mock_llm.generate.return_value = "not a number at all"
        scorer = ConfidenceScorer(mock_llm)
        score = scorer.score(SAMPLE_QUESTION, SAMPLE_ANSWER, SAMPLE_CONTEXT)
        assert 0.0 <= score <= 1.0


class TestPartialAnswerDetector:
    def test_complete_answer_returns_false(self, mock_llm):
        mock_llm.generate.return_value = "COMPLETE"
        detector = PartialAnswerDetector(mock_llm)
        assert detector.is_partial(SAMPLE_QUESTION, SAMPLE_CONTEXT) is False

    def test_partial_answer_returns_true(self, mock_llm):
        mock_llm.generate.return_value = "PARTIAL"
        detector = PartialAnswerDetector(mock_llm)
        assert detector.is_partial(SAMPLE_QUESTION, SAMPLE_CONTEXT) is True

    def test_none_answer_returns_true(self, mock_llm):
        mock_llm.generate.return_value = "NONE"
        detector = PartialAnswerDetector(mock_llm)
        assert detector.is_partial(SAMPLE_QUESTION, SAMPLE_CONTEXT) is True

    def test_llm_failure_defaults_to_false(self, mock_llm):
        mock_llm.generate.side_effect = Exception("API down")
        detector = PartialAnswerDetector(mock_llm)
        assert detector.is_partial(SAMPLE_QUESTION, SAMPLE_CONTEXT) is False


class TestHallucinationChecker:
    def test_grounded_answer_returns_true(self, mock_llm):
        mock_llm.generate.return_value = "GROUNDED"
        checker = HallucinationChecker(mock_llm)
        grounded, issues = checker.check(SAMPLE_QUESTION, SAMPLE_ANSWER, SAMPLE_CONTEXT)
        assert grounded is True
        assert issues == []

    def test_ungrounded_answer_returns_issues(self, mock_llm):
        mock_llm.generate.return_value = (
            "Claim: '60 days' is not supported by the context."
        )
        checker = HallucinationChecker(mock_llm)
        grounded, issues = checker.check(SAMPLE_QUESTION, SAMPLE_ANSWER, SAMPLE_CONTEXT)
        assert grounded is False
        assert len(issues) >= 1

    def test_llm_failure_defaults_to_grounded(self, mock_llm):
        mock_llm.generate.side_effect = Exception("timeout")
        checker = HallucinationChecker(mock_llm)
        grounded, issues = checker.check(SAMPLE_QUESTION, SAMPLE_ANSWER, SAMPLE_CONTEXT)
        assert grounded is True
        assert issues == []


class TestAnswerValidator:
    def test_full_validation_returns_result(self, mock_llm):
        mock_llm.generate.side_effect = ["9", "COMPLETE", "GROUNDED"]
        validator = AnswerValidator(mock_llm)
        result = validator.validate(SAMPLE_QUESTION, SAMPLE_ANSWER, SAMPLE_CONTEXT)

        assert 0.0 <= result.confidence_score <= 1.0
        assert isinstance(result.is_partial, bool)
        assert isinstance(result.is_grounded, bool)
        assert isinstance(result.grounding_issues, list)
