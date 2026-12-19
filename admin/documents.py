"""
Admin document management service and Gradio UI handlers.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import pandas as pd

from authentication.auth import AuthService
from config.settings import Settings, get_settings
from database.queries import DatabaseRepository
from database.supabase_client import AuthorizationError, SupabaseConfigurationError
from document_processing.ingestion import DocumentIngestionService

DOCUMENT_CATEGORIES: Tuple[str, ...] = (
    "General",
    "Academic Regulations",
    "Academic Calendar",
    "Examinations",
    "Admissions",
    "Fees",
    "Hostel",
    "Library",
    "Placements",
    "Departments",
    "Events",
)


class AdminDocumentManager:
    """Backend-authorized document management operations for administrators."""

    def __init__(
        self,
        settings: Settings | None = None,
        auth_service: AuthService | None = None,
        repo: DatabaseRepository | None = None,
        ingestion: DocumentIngestionService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.auth_service = auth_service or AuthService(self.settings)
        self.repo = repo or DatabaseRepository(self.settings)
        self.ingestion = ingestion or DocumentIngestionService(
            settings=self.settings, repo=self.repo
        )

    def upload_document(
        self,
        session_data: Optional[dict],
        file_obj,
        title: str,
        category: str,
        department: str,
        replace_doc_id: str = "",
    ) -> Tuple[str, pd.DataFrame]:
        try:
            admin = self.auth_service.require_admin(session_data)
        except (AuthorizationError, SupabaseConfigurationError) as exc:
            return f"Authorization error: {exc}", self._empty_docs_df()

        if file_obj is None:
            return "Please choose a PDF, DOCX, or TXT file to upload.", self.list_documents_df(session_data)

        file_path = getattr(file_obj, "name", None) or str(file_obj)
        result = self.ingestion.ingest_file(
            admin.access_token,
            file_path,
            title=title,
            category=category or "General",
            department=department or "",
            replace_document_id=replace_doc_id.strip() or None,
        )
        df = self.list_documents_df(session_data)
        prefix = "Success:" if result.success else "Error:"
        return f"{prefix} {result.message}", df

    def list_documents_df(self, session_data: Optional[dict]) -> pd.DataFrame:
        try:
            admin = self.auth_service.require_admin(session_data)
            rows = self.repo.list_documents(
                include_archived=True, access_token=admin.access_token
            )
        except Exception:
            return self._empty_docs_df()

        if not rows:
            return self._empty_docs_df()

        formatted = [
            {
                "ID": r.get("id", ""),
                "Title": r.get("title", ""),
                "File Name": r.get("file_name", ""),
                "Type": str(r.get("file_type", "")).upper(),
                "Category": r.get("category", "General"),
                "Department": r.get("department", "") or "All",
                "Pages": r.get("total_pages", 0),
                "Chunks": r.get("chunk_count", 0),
                "Status": r.get("status", "active"),
                "Updated": str(r.get("updated_at", ""))[:19].replace("T", " "),
            }
            for r in rows
        ]
        return pd.DataFrame(formatted)

    def update_metadata(
        self,
        session_data: Optional[dict],
        document_id: str,
        title: str,
        category: str,
        department: str,
        status: str,
    ) -> Tuple[str, pd.DataFrame]:
        try:
            admin = self.auth_service.require_admin(session_data)
        except (AuthorizationError, SupabaseConfigurationError) as exc:
            return f"Authorization error: {exc}", self._empty_docs_df()

        doc_id = (document_id or "").strip()
        if not doc_id:
            return "Please provide the Document ID to update.", self.list_documents_df(session_data)
        if not (title or "").strip():
            return "Document title cannot be empty.", self.list_documents_df(session_data)

        try:
            self.repo.update_document_metadata(
                admin.access_token,
                doc_id,
                title=title.strip(),
                category=category or "General",
                department=(department or "").strip(),
                status=status if status in {"active", "archived"} else "active",
            )
            return f"Updated document {doc_id}.", self.list_documents_df(session_data)
        except Exception as exc:
            return f"Failed to update document: {exc}", self.list_documents_df(session_data)

    def delete_document(
        self, session_data: Optional[dict], document_id: str
    ) -> Tuple[str, pd.DataFrame]:
        try:
            admin = self.auth_service.require_admin(session_data)
        except (AuthorizationError, SupabaseConfigurationError) as exc:
            return f"Authorization error: {exc}", self._empty_docs_df()

        doc_id = (document_id or "").strip()
        if not doc_id:
            return "Please enter the Document ID to delete.", self.list_documents_df(session_data)

        try:
            self.repo.delete_document(admin.access_token, doc_id)
            return f"Deleted document {doc_id} and its vector chunks.", self.list_documents_df(session_data)
        except Exception as exc:
            return f"Failed to delete document: {exc}", self.list_documents_df(session_data)

    @staticmethod
    def _empty_docs_df() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "ID",
                "Title",
                "File Name",
                "Type",
                "Category",
                "Department",
                "Pages",
                "Chunks",
                "Status",
                "Updated",
            ]
        )
