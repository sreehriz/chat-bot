"""
Tests for CampusMate document parsing, chunking, duplicate detection, and ingestion
(Cases 6, 7, 16).
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf as fitz
import pytest
from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot.embeddings import EmbeddingService
from config.settings import Settings
from database.queries import DatabaseRepository
from document_processing.chunking import chunk_pages
from document_processing.ingestion import DocumentIngestionService
from document_processing.pdf_parser import (
    ParsedPage,
    UnreadableDocumentError,
    parse_document,
)


def _create_sample_pdf(path: Path, pages_text: list[str]) -> Path:
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def _create_sample_docx(path: Path, paragraphs: list[str]) -> Path:
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(str(path))
    return path


def test_pdf_parsing_preserves_page_numbers(tmp_path: Path):
    pdf_path = _create_sample_pdf(
        tmp_path / "regulations.pdf",
        [
            "St Joseph Engineering College attendance policy requires 85 percent attendance.",
            "Internal assessment consists of three CIE tests conducted per semester.",
        ],
    )
    parsed = parse_document(pdf_path)
    assert parsed.file_type == "pdf"
    assert parsed.total_pages == 2
    assert len(parsed.pages) == 2
    assert parsed.pages[0].page_number == 1
    assert parsed.pages[1].page_number == 2
    assert "85 percent" in parsed.pages[0].text


def test_scanned_empty_pdf_raises_unreadable_error(tmp_path: Path):
    blank_pdf = _create_sample_pdf(tmp_path / "scanned.pdf", ["", ""])
    with pytest.raises(UnreadableDocumentError, match="scanned or image-only"):
        parse_document(blank_pdf)


def test_docx_and_txt_parsing(tmp_path: Path):
    docx_path = _create_sample_docx(
        tmp_path / "hostel.docx",
        ["Hostel gate closes at 9:30 PM on weekdays for all residents."],
    )
    parsed_docx = parse_document(docx_path)
    assert parsed_docx.file_type == "docx"
    assert "9:30 PM" in parsed_docx.pages[0].text

    txt_path = tmp_path / "library.txt"
    txt_path.write_text(
        "Central Library is open from 8:00 AM to 8:00 PM on working days.",
        encoding="utf-8",
    )
    parsed_txt = parse_document(txt_path)
    assert parsed_txt.file_type == "txt"
    assert "8:00 AM" in parsed_txt.pages[0].text


def test_chunk_pages_with_overlap():
    long_text = " ".join(f"Sentence {i} covers SJEC academic policy." for i in range(60))
    chunks = chunk_pages([ParsedPage(page_number=3, text=long_text)], chunk_size=300, overlap=60)
    assert len(chunks) > 2
    assert all(c.page_number == 3 for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_ingestion_pipeline_handles_upload_and_duplicates(tmp_path: Path):
    pdf_path = _create_sample_pdf(
        tmp_path / "handbook.pdf",
        ["Students must carry their college ID card at all times inside campus."],
    )

    cfg = Settings(
        llm_api_key="test-key",
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
    )
    mock_repo = MagicMock(spec=DatabaseRepository)
    mock_repo.get_document_by_hash.return_value = None
    mock_repo.create_document_with_chunks.return_value = {"id": "doc-123", "title": "Handbook"}

    mock_embedder = MagicMock(spec=EmbeddingService)
    mock_embedder.embed_documents.return_value = [[0.01] * 1536]

    service = DocumentIngestionService(settings=cfg, repo=mock_repo, embedder=mock_embedder)
    result = service.ingest_file(
        "admin-jwt",
        pdf_path,
        title="Student Handbook",
        category="General",
    )
    assert result.success is True
    assert result.document_id == "doc-123"
    assert result.chunk_count == 1

    # Duplicate check
    mock_repo.get_document_by_hash.return_value = {
        "id": "doc-123",
        "title": "Student Handbook",
        "file_name": "handbook.pdf",
    }
    dup_result = service.ingest_file("admin-jwt", pdf_path, title="Duplicate")
    assert dup_result.success is False
    assert dup_result.is_duplicate is True


def test_ingestion_rejects_invalid_extension(tmp_path: Path):
    bad_file = tmp_path / "malware.exe"
    bad_file.write_bytes(b"MZ")
    service = DocumentIngestionService(
        settings=Settings(),
        repo=MagicMock(spec=DatabaseRepository),
        embedder=MagicMock(spec=EmbeddingService),
    )
    res = service.ingest_file("admin-jwt", bad_file)
    assert res.success is False
    assert "unsupported file type" in res.message.lower()
