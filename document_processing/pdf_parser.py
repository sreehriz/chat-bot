"""
Document parsing and content hashing for PDF, DOCX, and TXT files.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import List


class UnsupportedFileTypeError(ValueError):
    """Raised when an uploaded file has an unsupported extension."""


class UnreadableDocumentError(ValueError):
    """Raised when a document cannot be parsed or contains no extractable text."""


@dataclass(frozen=True)
class ParsedPage:
    """Extracted text for a single page or logical section."""

    page_number: int
    text: str


@dataclass(frozen=True)
class ParsedDocument:
    """Result of parsing a college document into page-indexed text."""

    file_name: str
    file_type: str
    file_size_bytes: int
    content_hash: str
    total_pages: int
    pages: List[ParsedPage]


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file for duplicate detection."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def parse_document(file_path: str | Path) -> ParsedDocument:
    """
    Extract text and metadata from PDF, DOCX, or TXT files.

    Raises UnreadableDocumentError for corrupted or scanned image-only PDFs.
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")

    ext = path.suffix.lower()
    size_bytes = path.stat().st_size
    content_hash = compute_sha256(path)

    if ext == ".pdf":
        pages, total_pages = _parse_pdf(path)
    elif ext == ".docx":
        pages, total_pages = _parse_docx(path)
    elif ext == ".txt":
        pages, total_pages = _parse_txt(path)
    else:
        raise UnsupportedFileTypeError(f"Unsupported file type: {ext}")

    total_chars = sum(len(p.text.strip()) for p in pages)
    if total_chars < 20:
        if ext == ".pdf":
            raise UnreadableDocumentError(
                "No selectable text was found in this PDF. It appears to be a "
                "scanned or image-only PDF. Please upload a text-based PDF or run OCR first."
            )
        raise UnreadableDocumentError(
            "The uploaded document contains insufficient readable text."
        )

    return ParsedDocument(
        file_name=path.name,
        file_type=ext.lstrip("."),
        file_size_bytes=size_bytes,
        content_hash=content_hash,
        total_pages=total_pages,
        pages=pages,
    )


def _parse_pdf(path: Path) -> tuple[List[ParsedPage], int]:
    import pymupdf as fitz

    pages: List[ParsedPage] = []
    try:
        with fitz.open(path) as doc:
            total_pages = len(doc)
            if total_pages == 0:
                raise UnreadableDocumentError("The PDF has zero pages.")
            for idx, page in enumerate(doc, start=1):
                raw_text = page.get_text("text") or ""
                cleaned = _normalize_whitespace(raw_text)
                if cleaned:
                    pages.append(ParsedPage(page_number=idx, text=cleaned))
        return pages, total_pages
    except UnreadableDocumentError:
        raise
    except Exception as exc:
        raise UnreadableDocumentError(
            f"Could not read PDF '{path.name}': {exc}"
        ) from exc


def _parse_docx(path: Path) -> tuple[List[ParsedPage], int]:
    from docx import Document

    try:
        doc = Document(str(path))
        blocks: list[str] = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if text:
                blocks.append(text)
        for table in doc.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    blocks.append(" | ".join(cells))
        combined = _normalize_whitespace("\n\n".join(blocks))
        pages = [ParsedPage(page_number=1, text=combined)] if combined else []
        return pages, 1
    except Exception as exc:
        raise UnreadableDocumentError(
            f"Could not read DOCX '{path.name}': {exc}"
        ) from exc


def _parse_txt(path: Path) -> tuple[List[ParsedPage], int]:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            raw = path.read_text(encoding=encoding)
            cleaned = _normalize_whitespace(raw)
            pages = [ParsedPage(page_number=1, text=cleaned)] if cleaned else []
            return pages, 1
        except UnicodeDecodeError:
            continue
    raise UnreadableDocumentError(f"Could not decode text file '{path.name}'.")


def _normalize_whitespace(text: str) -> str:
    """Collapse excessive blank lines and trailing spaces while preserving paragraphs."""
    lines = [line.strip() for line in text.splitlines()]
    normalized_lines: list[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                normalized_lines.append("")
        else:
            blank_count = 0
            normalized_lines.append(line)
    return "\n".join(normalized_lines).strip()
