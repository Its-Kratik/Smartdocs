"""Document loader supporting PDF, DOCX, and TXT formats.

Each loaded file is converted into a list of ``Document`` dataclass
instances with rich metadata attached.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.exceptions import (
    CorruptedFileError,
    FileTooLargeError,
    UnsupportedFileTypeError,
)
from src.utils.helpers import generate_doc_id
from src.utils.logger import get_logger

logger = get_logger(__name__)

# 50 MB hard limit
MAX_FILE_SIZE_BYTES: int = 50 * 1024 * 1024
SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt"})


@dataclass
class Document:
    """Represents a loaded document or page with its metadata.

    Attributes:
        content: Extracted plain text.
        metadata: Arbitrary key/value pairs (filename, page, etc.).
        doc_id: Unique identifier for this document unit.
    """

    content: str
    metadata: dict[str, Any]
    doc_id: str = field(default_factory=generate_doc_id)


def load_document(file_path: str | Path) -> list[Document]:
    """Load a document from disk and return a list of ``Document`` objects.

    One ``Document`` is produced per page (PDF) or the whole file (DOCX/TXT).

    Args:
        file_path: Absolute or relative path to the file.

    Returns:
        Non-empty list of ``Document`` instances.

    Raises:
        UnsupportedFileTypeError: If the file extension is not supported.
        FileTooLargeError: If the file exceeds ``MAX_FILE_SIZE_BYTES``.
        CorruptedFileError: If the file cannot be parsed.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileTypeError(
            f"Unsupported file type '{ext}'. Allowed: {SUPPORTED_EXTENSIONS}",
            details={"path": str(path), "extension": ext},
        )

    file_size = path.stat().st_size
    if file_size > MAX_FILE_SIZE_BYTES:
        raise FileTooLargeError(
            f"File '{path.name}' is {file_size} bytes, exceeding the "
            f"{MAX_FILE_SIZE_BYTES} byte limit.",
            details={"path": str(path), "size_bytes": file_size},
        )

    upload_ts = datetime.now(tz=timezone.utc).isoformat()
    base_meta: dict[str, Any] = {
        "filename": path.name,
        "file_type": ext.lstrip("."),
        "upload_timestamp": upload_ts,
        "file_size_bytes": file_size,
    }

    logger.info("Loading document", path=str(path), extension=ext, size=file_size)

    if ext == ".pdf":
        docs = _load_pdf(path, base_meta)
    elif ext == ".docx":
        docs = _load_docx(path, base_meta)
    else:
        docs = _load_txt(path, base_meta)

    logger.info(
        "Document loaded successfully",
        filename=path.name,
        pages=len(docs),
    )
    return docs


def _load_pdf(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    """Extract text from a PDF using PyMuPDF.

    Args:
        path: Path to the PDF file.
        base_meta: Shared metadata dict to copy from.

    Returns:
        List of Documents, one per page.

    Raises:
        CorruptedFileError: If the file cannot be opened.
    """
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise CorruptedFileError(
            "PyMuPDF (fitz) is not installed.", details={"path": str(path)}
        ) from exc

    try:
        pdf = fitz.open(str(path))
    except Exception as exc:
        raise CorruptedFileError(
            f"Failed to open PDF '{path.name}': {exc}",
            details={"path": str(path)},
        ) from exc

    documents: list[Document] = []
    total_pages = len(pdf)

    for page_index in range(total_pages):
        try:
            page = pdf.load_page(page_index)
            text = page.get_text("text").strip()
        except Exception as exc:
            logger.warning(
                "Skipping unreadable PDF page",
                page=page_index + 1,
                error=str(exc),
            )
            continue

        if not text:
            continue

        meta = {
            **base_meta,
            "page_number": page_index + 1,
            "total_pages": total_pages,
        }
        documents.append(Document(content=text, metadata=meta))

    pdf.close()

    if not documents:
        raise CorruptedFileError(
            f"No readable text found in PDF '{path.name}'.",
            details={"path": str(path)},
        )

    return documents


def _load_docx(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    """Extract text from a DOCX file using python-docx.

    Args:
        path: Path to the DOCX file.
        base_meta: Shared metadata dict.

    Returns:
        A single-item list with the full document text.

    Raises:
        CorruptedFileError: If the file cannot be parsed.
    """
    try:
        from docx import Document as DocxDocument
    except ImportError as exc:
        raise CorruptedFileError(
            "python-docx is not installed.", details={"path": str(path)}
        ) from exc

    try:
        doc = DocxDocument(str(path))
    except Exception as exc:
        raise CorruptedFileError(
            f"Failed to open DOCX '{path.name}': {exc}",
            details={"path": str(path)},
        ) from exc

    paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)

    if not text:
        raise CorruptedFileError(
            f"No readable text found in DOCX '{path.name}'.",
            details={"path": str(path)},
        )

    meta = {**base_meta, "page_number": 1, "total_pages": 1}
    return [Document(content=text, metadata=meta)]


def _load_txt(path: Path, base_meta: dict[str, Any]) -> list[Document]:
    """Load a plain-text file, auto-detecting encoding.

    Args:
        path: Path to the TXT file.
        base_meta: Shared metadata dict.

    Returns:
        A single-item list with the full file content.

    Raises:
        CorruptedFileError: If the file cannot be decoded.
    """
    try:
        import chardet
    except ImportError:
        chardet = None  # type: ignore[assignment]

    raw_bytes = path.read_bytes()
    encoding = "utf-8"

    if chardet is not None:
        detected = chardet.detect(raw_bytes)
        encoding = detected.get("encoding") or "utf-8"

    try:
        text = raw_bytes.decode(encoding).strip()
    except (UnicodeDecodeError, LookupError):
        try:
            text = raw_bytes.decode("latin-1").strip()
        except Exception as exc:
            raise CorruptedFileError(
                f"Cannot decode '{path.name}' with detected encoding '{encoding}'.",
                details={"path": str(path), "encoding": encoding},
            ) from exc

    if not text:
        raise CorruptedFileError(
            f"Empty file: '{path.name}'.",
            details={"path": str(path)},
        )

    meta = {**base_meta, "page_number": 1, "total_pages": 1}
    return [Document(content=text, metadata=meta)]
