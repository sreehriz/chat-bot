"""
Admin FAQ management service for CampusMate.
"""

from __future__ import annotations

from typing import Optional, Tuple

import pandas as pd

from authentication.auth import AuthService
from config.settings import Settings, get_settings
from database.queries import DatabaseRepository
from database.supabase_client import AuthorizationError, SupabaseConfigurationError


class AdminFAQManager:
    """Backend-authorized FAQ CRUD operations for administrators."""

    def __init__(
        self,
        settings: Settings | None = None,
        auth_service: AuthService | None = None,
        repo: DatabaseRepository | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.auth_service = auth_service or AuthService(self.settings)
        self.repo = repo or DatabaseRepository(self.settings)

    def list_faqs_df(self, session_data: Optional[dict]) -> pd.DataFrame:
        try:
            admin = self.auth_service.require_admin(session_data)
            rows = self.repo.list_faqs(active_only=False, access_token=admin.access_token)
        except Exception:
            return self._empty_faqs_df()

        if not rows:
            return self._empty_faqs_df()

        formatted = [
            {
                "ID": r.get("id", ""),
                "Question": r.get("question", ""),
                "Answer": r.get("answer", ""),
                "Category": r.get("category", "General"),
                "Department": r.get("department", "") or "All",
                "Active": bool(r.get("is_active", True)),
                "Last Updated": str(r.get("updated_at", ""))[:19].replace("T", " "),
            }
            for r in rows
        ]
        return pd.DataFrame(formatted)

    def create_faq(
        self,
        session_data: Optional[dict],
        question: str,
        answer: str,
        category: str,
        department: str,
        is_active: bool,
    ) -> Tuple[str, pd.DataFrame]:
        try:
            admin = self.auth_service.require_admin(session_data)
        except (AuthorizationError, SupabaseConfigurationError) as exc:
            return f"Authorization error: {exc}", self._empty_faqs_df()

        if not (question or "").strip() or not (answer or "").strip():
            return "Both Question and Answer are required.", self.list_faqs_df(session_data)

        try:
            created = self.repo.create_faq(
                admin.access_token,
                question=question,
                answer=answer,
                category=category or "General",
                department=department or "",
                is_active=bool(is_active),
            )
            return f"Created FAQ ({created.get('id')}).", self.list_faqs_df(session_data)
        except Exception as exc:
            return f"Failed to create FAQ: {exc}", self.list_faqs_df(session_data)

    def update_faq(
        self,
        session_data: Optional[dict],
        faq_id: str,
        question: str,
        answer: str,
        category: str,
        department: str,
        is_active: bool,
    ) -> Tuple[str, pd.DataFrame]:
        try:
            admin = self.auth_service.require_admin(session_data)
        except (AuthorizationError, SupabaseConfigurationError) as exc:
            return f"Authorization error: {exc}", self._empty_faqs_df()

        fid = (faq_id or "").strip()
        if not fid:
            return "Please enter the FAQ ID to update.", self.list_faqs_df(session_data)
        if not (question or "").strip() or not (answer or "").strip():
            return "Both Question and Answer are required.", self.list_faqs_df(session_data)

        try:
            self.repo.update_faq(
                admin.access_token,
                fid,
                question=question,
                answer=answer,
                category=category or "General",
                department=department or "",
                is_active=bool(is_active),
            )
            return f"Updated FAQ {fid}.", self.list_faqs_df(session_data)
        except Exception as exc:
            return f"Failed to update FAQ: {exc}", self.list_faqs_df(session_data)

    def delete_faq(
        self, session_data: Optional[dict], faq_id: str
    ) -> Tuple[str, pd.DataFrame]:
        try:
            admin = self.auth_service.require_admin(session_data)
        except (AuthorizationError, SupabaseConfigurationError) as exc:
            return f"Authorization error: {exc}", self._empty_faqs_df()

        fid = (faq_id or "").strip()
        if not fid:
            return "Please enter the FAQ ID to delete.", self.list_faqs_df(session_data)

        try:
            self.repo.delete_faq(admin.access_token, fid)
            return f"Deleted FAQ {fid}.", self.list_faqs_df(session_data)
        except Exception as exc:
            return f"Failed to delete FAQ: {exc}", self.list_faqs_df(session_data)

    @staticmethod
    def _empty_faqs_df() -> pd.DataFrame:
        return pd.DataFrame(
            columns=[
                "ID",
                "Question",
                "Answer",
                "Category",
                "Department",
                "Active",
                "Last Updated",
            ]
        )
