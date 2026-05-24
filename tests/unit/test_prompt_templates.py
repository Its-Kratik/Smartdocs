"""Unit tests for prompt templates."""

from __future__ import annotations

import pytest

from src.generation.prompt_templates import (
    ALL_TEMPLATES,
    CONFIDENCE_SCORING_PROMPT,
    HALLUCINATION_CHECK_PROMPT,
    PARTIAL_ANSWER_PROMPT,
    QUERY_REFORMULATION_PROMPT,
    RAG_SYSTEM_PROMPT,
    PromptTemplate,
)


class TestPromptTemplate:
    def test_render_substitutes_variables(self):
        tmpl = PromptTemplate(name="test", template="Hello $name!")
        result = tmpl.render(name="World")
        assert result == "Hello World!"

    def test_render_raises_on_missing_variable(self):
        tmpl = PromptTemplate(name="test", template="Hello $name!")
        with pytest.raises(KeyError):
            tmpl.render()

    def test_template_is_immutable(self):
        tmpl = PromptTemplate(name="t", template="$x")
        with pytest.raises(Exception):
            tmpl.template = "other"  # type: ignore[misc]


class TestRAGSystemPrompt:
    def test_renders_with_context(self):
        rendered = RAG_SYSTEM_PROMPT.render(
            context="Some documents here.",
            filename_placeholder="test.pdf",
        )
        assert "Some documents here." in rendered
        assert "ONLY from the provided context" in rendered

    def test_contains_citation_format_instruction(self):
        rendered = RAG_SYSTEM_PROMPT.render(
            context="ctx",
            filename_placeholder="<filename>",
        )
        assert "Doc:" in rendered
        assert "Page:" in rendered

    def test_contains_partial_instruction(self):
        rendered = RAG_SYSTEM_PROMPT.render(
            context="ctx",
            filename_placeholder="<filename>",
        )
        assert "partial" in rendered.lower()


class TestQueryReformulationPrompt:
    def test_renders_with_question(self):
        rendered = QUERY_REFORMULATION_PROMPT.render(question="What is refund?")
        assert "What is refund?" in rendered

    def test_instructs_no_preamble(self):
        rendered = QUERY_REFORMULATION_PROMPT.render(question="Q")
        assert "ONLY" in rendered or "only" in rendered


class TestConfidenceScoringPrompt:
    def test_renders_all_variables(self):
        rendered = CONFIDENCE_SCORING_PROMPT.render(
            question="Q",
            answer="A",
            context="C",
        )
        assert "Q" in rendered
        assert "A" in rendered
        assert "C" in rendered

    def test_mentions_scale(self):
        rendered = CONFIDENCE_SCORING_PROMPT.render(question="Q", answer="A", context="C")
        assert "1" in rendered and "10" in rendered


class TestPartialAnswerPrompt:
    def test_renders_with_both_variables(self):
        rendered = PARTIAL_ANSWER_PROMPT.render(question="Q", context="C")
        assert "Q" in rendered
        assert "C" in rendered

    def test_contains_expected_labels(self):
        rendered = PARTIAL_ANSWER_PROMPT.render(question="Q", context="C")
        assert "COMPLETE" in rendered
        assert "PARTIAL" in rendered
        assert "NONE" in rendered


class TestHallucinationCheckPrompt:
    def test_renders_all_variables(self):
        rendered = HALLUCINATION_CHECK_PROMPT.render(
            question="Q", answer="A", context="C"
        )
        assert "Q" in rendered
        assert "A" in rendered
        assert "C" in rendered

    def test_contains_grounded_keyword(self):
        rendered = HALLUCINATION_CHECK_PROMPT.render(
            question="Q", answer="A", context="C"
        )
        assert "GROUNDED" in rendered


class TestAllTemplatesRegistry:
    def test_all_templates_registered(self):
        expected_names = {
            "rag_system",
            "query_reformulation",
            "confidence_scoring",
            "partial_answer_detection",
            "hallucination_check",
        }
        assert expected_names == set(ALL_TEMPLATES.keys())

    def test_registry_values_are_prompt_templates(self):
        for name, tmpl in ALL_TEMPLATES.items():
            assert isinstance(tmpl, PromptTemplate), f"{name} is not a PromptTemplate"
