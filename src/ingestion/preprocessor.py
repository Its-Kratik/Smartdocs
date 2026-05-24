"""Text preprocessing and normalization utilities.

Cleans raw extracted text before it is passed to the chunker.
"""

from __future__ import annotations

import re
import unicodedata

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Characters that are non-printable control codes (excluding newline/tab)
_CONTROL_CHAR_RE: re.Pattern[str] = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"
)
# Runs of 3+ blank lines collapsed to two
_EXCESS_BLANK_LINES_RE: re.Pattern[str] = re.compile(r"\n{3,}")
# Multiple spaces collapsed to one
_MULTI_SPACE_RE: re.Pattern[str] = re.compile(r"[ \t]{2,}")
# Ligature / fancy quote normalisation map
_UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\u00a0": " ",  # non-breaking space
}


def clean_text(text: str) -> str:
    """Normalise and clean a raw text string.

    Steps applied (in order):
    1. Unicode normalisation (NFC).
    2. Fancy-quote and ligature replacement.
    3. Removal of non-printable control characters.
    4. Collapse excessive whitespace.
    5. Strip leading / trailing whitespace.

    Args:
        text: Raw text as extracted from a document.

    Returns:
        Cleaned text string. Returns an empty string for empty input.
    """
    if not text:
        return ""

    # 1. NFC normalisation
    text = unicodedata.normalize("NFC", text)

    # 2. Replace known problematic unicode
    for char, replacement in _UNICODE_REPLACEMENTS.items():
        text = text.replace(char, replacement)

    # 3. Remove control characters (keep \n and \t)
    text = _CONTROL_CHAR_RE.sub("", text)

    # 4. Collapse multiple inline spaces and excessive blank lines
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _EXCESS_BLANK_LINES_RE.sub("\n\n", text)

    # 5. Strip
    text = text.strip()

    return text


def remove_headers_footers(text: str, min_line_length: int = 20) -> str:
    """Heuristically remove likely page headers and footers.

    Lines shorter than *min_line_length* that appear to contain only a page
    number, date, or company name are stripped.  This is a best-effort
    heuristic; it will not catch every case.

    Args:
        text: Input text (may contain headers/footers).
        min_line_length: Lines shorter than this (and matching patterns)
            are candidates for removal.

    Returns:
        Text with suspected header/footer lines removed.
    """
    _page_number_re = re.compile(r"^\s*(page\s*)?\d+\s*$", re.IGNORECASE)
    _date_re = re.compile(
        r"^\s*\d{1,2}[\/\-\.]\d{1,2}[\/\-\.]\d{2,4}\s*$"
    )

    lines = text.splitlines()
    cleaned_lines: list[str] = []

    for line in lines:
        stripped = line.strip()
        if len(stripped) < min_line_length and (
            _page_number_re.match(stripped) or _date_re.match(stripped)
        ):
            logger.debug("Removing suspected header/footer line", line=stripped)
            continue
        cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def preprocess(text: str, *, remove_page_artifacts: bool = True) -> str:
    """Full preprocessing pipeline for a single text string.

    Args:
        text: Raw extracted text.
        remove_page_artifacts: If True, also attempt header/footer removal.

    Returns:
        Preprocessed text ready for chunking.
    """
    text = clean_text(text)
    if remove_page_artifacts:
        text = remove_headers_footers(text)
    return text
