"""
End-to-end document validation, parsing, chunking, embedding, and Supabase indexing.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from chatbot.embeddings import EmbeddingService
from config.settings import Settings, get_settings
from database.queries import DatabaseRepository
from document_processing.chunking import chunk_pages
from document_processing.pdf_parser import parse_document
from utils.helpers import get_logger
from utils.validation import validate_upload_file

logger = get_logger("campusmate.ingestion")


@dataclass
class IngestionResult:
    """Outcome summary returned to the Admin Dashboard."""

    success: bool
    message: str
    document_id: Optional[str] = None
    title: str = ""
    total_pages: int = 0
    chunk_count: int = 0
    is_duplicate: bool = False


class DocumentIngestionService:
    """Coordinates secure upload validation, text extraction, embedding, and indexing."""

    def __init__(
        self,
        settings: Settings | None = None,
        repo: DatabaseRepository | None = None,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repo or DatabaseRepository(self.settings)
        self.embedder = embedder or EmbeddingService(self.settings)

    def ingest_file(
        self,
        access_token: str,
        file_path: str | Path,
        *,
        title: str = "",
        category: str = "General",
        department: str = "",
        replace_document_id: Optional[str] = None,
    ) -> IngestionResult:
        """
        Validate, parse, chunk, embed, and store a college document in Supabase.
        """
        path = Path(file_path)
        ok, err = validate_upload_file(
            path,
            allowed_extensions=self.settings.allowed_upload_extensions,
            max_size_bytes=self.settings.max_upload_size_bytes,
        )
        if not ok:
            return IngestionResult(success=False, message=err)

        try:
            parsed = parse_document(path)
        except Exception as exc:
            return IngestionResult(success=False, message=str(exc))

        # Check duplicate content hash unless updating the same document record
        existing = self.repo.get_document_by_hash(
            parsed.content_hash, access_token=access_token
        )
        if existing and existing.get("id") != replace_document_id:
            return IngestionResult(
                success=False,
                message=(
                    f"Duplicate document detected: '{existing.get('title')}' "
                    f"({existing.get('file_name')}) already has identical content."
                ),
                document_id=existing.get("id"),
                title=existing.get("title", ""),
                is_duplicate=True,
            )

        chunks = chunk_pages(parsed.pages)
        if not chunks:
            return IngestionResult(
                success=False,
                message="No usable text chunks could be extracted from this document.",
            )

        vectors = self.embedder.embed_documents([c.content for c in chunks])
        chunk_records = [
            {
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "content": chunk.content,
                "token_estimate": chunk.token_estimate,
                "embedding": vector,
                "metadata": {
                    "file_name": parsed.file_name,
                    "page_number": chunk.page_number,
                },
            }
            for chunk, vector in zip(chunks, vectors)
        ]

        doc_title = title.strip() or path.stem.replace("_", " ").replace("-", " ").title()

        if replace_document_id:
            doc_row = self.repo.replace_document_chunks(
                access_token,
                replace_document_id,
                title=doc_title,
                file_name=parsed.file_name,
                file_type=parsed.file_type,
                file_size_bytes=parsed.file_size_bytes,
                content_hash=parsed.content_hash,
                category=category,
                department=department,
                total_pages=parsed.total_pages,
                chunks=chunk_records,
            )
            action_word = "re-indexed"
        else:
            doc_row = self.repo.create_document_with_chunks(
                access_token,
                title=doc_title,
                file_name=parsed.file_name,
                file_type=parsed.file_type,
                file_size_bytes=parsed.file_size_bytes,
                content_hash=parsed.content_hash,
                category=category,
                department=department,
                total_pages=parsed.total_pages,
                chunks=chunk_records,
            )
            action_word = "uploaded and indexed"

        logger.info(
            "Document %s %s (%d pages, %d chunks)",
            doc_title,
            action_word,
            parsed.total_pages,
            len(chunk_records),
        )
        return IngestionResult(
            success=True,
            message=(
                f"Document '{doc_title}' {action_word} successfully "
                f"({parsed.total_pages} page(s), {len(chunk_records)} chunks)."
            ),
            document_id=doc_row.get("id"),
            title=doc_title,
            total_pages=parsed.total_pages,
            chunk_count=len(chunk_records),
        )
