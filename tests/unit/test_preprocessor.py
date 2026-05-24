"""Unit tests for the text preprocessor."""

from __future__ import annotations

import pytest

from src.ingestion.preprocessor import clean_text, preprocess, remove_headers_footers


class TestCleanText:
    def test_empty_string_returns_empty(self):
        assert clean_text("") == ""

    def test_strips_leading_trailing_whitespace(self):
        assert clean_text("  hello  ") == "hello"

    def test_normalises_unicode_quotes(self):
        result = clean_text("\u201cHello\u201d")
        assert result == '"Hello"'

    def test_removes_control_characters(self):
        text = "Hello\x00World\x01"
        result = clean_text(text)
        assert "\x00" not in result
        assert "\x01" not in result
        assert "HelloWorld" in result

    def test_collapses_multiple_spaces(self):
        result = clean_text("hello   world")
        assert result == "hello world"

    def test_collapses_excess_blank_lines(self):
        text = "line1\n\n\n\n\nline2"
        result = clean_text(text)
        assert "\n\n\n" not in result

    def test_handles_special_characters(self):
        text = "Price: $100 & <tax> 10%"
        result = clean_text(text)
        assert result == text.strip()

    def test_replaces_non_breaking_space(self):
        result = clean_text("hello\u00a0world")
        assert "\u00a0" not in result
        assert "hello world" in result

    def test_replaces_ligatures(self):
        result = clean_text("fi\ufb01nd")
        assert "\ufb01" not in result

    def test_nfc_normalisation(self):
        # Precomposed vs decomposed "é"
        composed = "\u00e9"
        decomposed = "e\u0301"
        assert clean_text(composed) == clean_text(decomposed)


class TestRemoveHeadersFooters:
    def test_removes_page_number_lines(self):
        text = "Real content here.\nPage 3\nMore content."
        result = remove_headers_footers(text)
        assert "Page 3" not in result
        assert "Real content here." in result

    def test_removes_bare_numbers(self):
        text = "Content.\n42\nMore content."
        result = remove_headers_footers(text, min_line_length=5)
        assert "\n42\n" not in result

    def test_keeps_long_lines(self):
        long_line = "This is a long enough line that should not be removed by the filter."
        text = f"Start.\n{long_line}\nEnd."
        result = remove_headers_footers(text)
        assert long_line in result


class TestPreprocess:
    def test_returns_cleaned_text(self):
        raw = "  Hello\x00 World\u00a0\n\n\n\nDone  "
        result = preprocess(raw)
        assert "\x00" not in result
        assert "\u00a0" not in result
        assert result.startswith("Hello")

    def test_empty_input(self):
        assert preprocess("") == ""

    def test_without_header_removal(self):
        text = "Content.\nPage 1\nMore content."
        result = preprocess(text, remove_page_artifacts=False)
        assert "Page 1" in result
