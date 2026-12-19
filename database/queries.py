"""
Database CRUD and query layer for CampusMate using Supabase PostgreSQL & pgvector.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from supabase import Client

from config.settings import Settings, get_settings
from database.supabase_client import (
    AuthorizationError,
    SupabaseConfigurationError,
    get_anon_client,
    get_authenticated_client,
    get_service_client,
    verify_admin_access,
)
from utils.helpers import get_logger

logger = get_logger("campusmate.queries")


class DatabaseRepository:
    """Encapsulates all Supabase table CRUD, vector RPC, and analytics queries."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def _read_client(self, access_token: Optional[str] = None) -> Client:
        if access_token:
            return get_authenticated_client(access_token, self.settings)
        return get_anon_client(self.settings)

    def _admin_client(self, access_token: str) -> tuple[Client, dict]:
        profile = verify_admin_access(access_token, self.settings)
        # Use user's authenticated JWT so RLS enforces admin policy directly.
        return get_authenticated_client(access_token, self.settings), profile

    # ------------------------------------------------------------------
    # Documents & Chunks
    # ------------------------------------------------------------------
    def get_document_by_hash(
        self, content_hash: str, access_token: Optional[str] = None
    ) -> Optional[dict]:
        client = self._read_client(access_token)
        resp = (
            client.table("documents")
            .select("*")
            .eq("content_hash", content_hash)
            .limit(1)
            .execute()
        )
        rows = resp.data or []
        return rows[0] if rows else None

    def list_documents(
        self,
        include_archived: bool = False,
        access_token: Optional[str] = None,
    ) -> List[dict]:
        client = self._read_client(access_token)
        query = client.table("documents").select("*").order("created_at", desc=True)
        if not include_archived:
            query = query.eq("status", "active")
        return list((query.execute().data) or [])

    def create_document_with_chunks(
        self,
        access_token: str,
        *,
        title: str,
        file_name: str,
        file_type: str,
        file_size_bytes: int,
        content_hash: str,
        category: str,
        department: str,
        total_pages: int,
        chunks: Sequence[dict],
    ) -> dict:
        client, profile = self._admin_client(access_token)
        doc_payload = {
            "title": title,
            "file_name": file_name,
            "file_type": file_type,
            "file_size_bytes": file_size_bytes,
            "content_hash": content_hash,
            "category": category or "General",
            "department": department or "",
            "total_pages": total_pages,
            "chunk_count": len(chunks),
            "status": "active",
            "uploaded_by": profile["id"],
        }
        doc_resp = client.table("documents").insert(doc_payload).execute()
        created_docs = doc_resp.data or []
        if not created_docs:
            raise RuntimeError("Failed to insert document record.")
        doc_row = created_docs[0]
        doc_id = doc_row["id"]

        if chunks:
            chunk_rows = [
                {
                    "document_id": doc_id,
                    "chunk_index": chunk["chunk_index"],
                    "page_number": chunk.get("page_number"),
                    "content": chunk["content"],
                    "token_estimate": chunk.get("token_estimate", 0),
                    "embedding": chunk["embedding"],
                    "metadata": chunk.get("metadata", {}),
                }
                for chunk in chunks
            ]
            # Insert in batches of 50 to stay well under payload limits
            for i in range(0, len(chunk_rows), 50):
                client.table("document_chunks").insert(chunk_rows[i : i + 50]).execute()

        return doc_row

    def replace_document_chunks(
        self,
        access_token: str,
        document_id: str,
        *,
        title: str,
        file_name: str,
        file_type: str,
        file_size_bytes: int,
        content_hash: str,
        category: str,
        department: str,
        total_pages: int,
        chunks: Sequence[dict],
    ) -> dict:
        client, _ = self._admin_client(access_token)
        client.table("document_chunks").delete().eq("document_id", document_id).execute()

        update_payload = {
            "title": title,
            "file_name": file_name,
            "file_type": file_type,
            "file_size_bytes": file_size_bytes,
            "content_hash": content_hash,
            "category": category or "General",
            "department": department or "",
            "total_pages": total_pages,
            "chunk_count": len(chunks),
            "status": "active",
        }
        updated_resp = (
            client.table("documents")
            .update(update_payload)
            .eq("id", document_id)
            .execute()
        )
        rows = updated_resp.data or []
        if not rows:
            raise RuntimeError(f"Document {document_id} not found for update.")

        if chunks:
            chunk_rows = [
                {
                    "document_id": document_id,
                    "chunk_index": chunk["chunk_index"],
                    "page_number": chunk.get("page_number"),
                    "content": chunk["content"],
                    "token_estimate": chunk.get("token_estimate", 0),
                    "embedding": chunk["embedding"],
                    "metadata": chunk.get("metadata", {}),
                }
                for chunk in chunks
            ]
            for i in range(0, len(chunk_rows), 50):
                client.table("document_chunks").insert(chunk_rows[i : i + 50]).execute()

        return rows[0]

    def update_document_metadata(
        self,
        access_token: str,
        document_id: str,
        *,
        title: str,
        category: str,
        department: str,
        status: str,
    ) -> dict:
        client, _ = self._admin_client(access_token)
        resp = (
            client.table("documents")
            .update(
                {
                    "title": title,
                    "category": category,
                    "department": department,
                    "status": status,
                }
            )
            .eq("id", document_id)
            .execute()
        )
        rows = resp.data or []
        if not rows:
            raise RuntimeError(f"Document {document_id} not found.")
        return rows[0]

    def delete_document(self, access_token: str, document_id: str) -> None:
        client, _ = self._admin_client(access_token)
        client.table("documents").delete().eq("id", document_id).execute()

    def match_document_chunks(
        self,
        query_embedding: Sequence[float],
        match_threshold: float = 0.35,
        match_count: int = 5,
        access_token: Optional[str] = None,
    ) -> List[dict]:
        client = self._read_client(access_token)
        resp = client.rpc(
            "match_document_chunks",
            {
                "query_embedding": list(query_embedding),
                "match_threshold": match_threshold,
                "match_count": match_count,
            },
        ).execute()
        return list(resp.data or [])

    # ------------------------------------------------------------------
    # FAQs
    # ------------------------------------------------------------------
    def list_faqs(
        self,
        active_only: bool = True,
        access_token: Optional[str] = None,
    ) -> List[dict]:
        client = self._read_client(access_token)
        query = client.table("faqs").select("*").order("updated_at", desc=True)
        if active_only:
            query = query.eq("is_active", True)
        return list(query.execute().data or [])

    def create_faq(
        self,
        access_token: str,
        *,
        question: str,
        answer: str,
        category: str,
        department: str = "",
        is_active: bool = True,
    ) -> dict:
        client, profile = self._admin_client(access_token)
        resp = (
            client.table("faqs")
            .insert(
                {
                    "question": question.strip(),
                    "answer": answer.strip(),
                    "category": category.strip() or "General",
                    "department": department.strip(),
                    "is_active": is_active,
                    "created_by": profile["id"],
                }
            )
            .execute()
        )
        rows = resp.data or []
        if not rows:
            raise RuntimeError("Failed to create FAQ.")
        return rows[0]

    def update_faq(
        self,
        access_token: str,
        faq_id: str,
        *,
        question: str,
        answer: str,
        category: str,
        department: str = "",
        is_active: bool = True,
    ) -> dict:
        client, _ = self._admin_client(access_token)
        resp = (
            client.table("faqs")
            .update(
                {
                    "question": question.strip(),
                    "answer": answer.strip(),
                    "category": category.strip() or "General",
                    "department": department.strip(),
                    "is_active": is_active,
                }
            )
            .eq("id", faq_id)
            .execute()
        )
        rows = resp.data or []
        if not rows:
            raise RuntimeError(f"FAQ {faq_id} not found.")
        return rows[0]

    def delete_faq(self, access_token: str, faq_id: str) -> None:
        client, _ = self._admin_client(access_token)
        client.table("faqs").delete().eq("id", faq_id).execute()

    # ------------------------------------------------------------------
    # Conversations & Messages
    # ------------------------------------------------------------------
    def create_conversation(
        self, access_token: str, user_id: str, title: str = "New Conversation"
    ) -> dict:
        client = get_authenticated_client(access_token, self.settings)
        resp = (
            client.table("conversations")
            .insert({"user_id": user_id, "title": title[:120]})
            .execute()
        )
        rows = resp.data or []
        if not rows:
            raise RuntimeError("Failed to create conversation.")
        return rows[0]

    def list_conversations(self, access_token: str, user_id: str) -> List[dict]:
        client = get_authenticated_client(access_token, self.settings)
        resp = (
            client.table("conversations")
            .select("*")
            .eq("user_id", user_id)
            .order("updated_at", desc=True)
            .limit(30)
            .execute()
        )
        return list(resp.data or [])

    def get_conversation_messages(
        self, access_token: str, conversation_id: str
    ) -> List[dict]:
        client = get_authenticated_client(access_token, self.settings)
        resp = (
            client.table("messages")
            .select("*")
            .eq("conversation_id", conversation_id)
            .order("created_at", desc=False)
            .execute()
        )
        return list(resp.data or [])

    def add_message(
        self,
        access_token: str,
        *,
        conversation_id: str,
        user_id: str,
        role: str,
        content: str,
        sources: Optional[List[dict]] = None,
        is_answered: bool = True,
    ) -> dict:
        client = get_authenticated_client(access_token, self.settings)
        resp = (
            client.table("messages")
            .insert(
                {
                    "conversation_id": conversation_id,
                    "user_id": user_id,
                    "role": role,
                    "content": content,
                    "sources": sources or [],
                    "is_answered": is_answered,
                }
            )
            .execute()
        )
        # Touch conversation updated_at
        client.table("conversations").update({"title": content[:80]}).eq(
            "id", conversation_id
        ).eq("title", "New Conversation").execute()
        rows = resp.data or []
        if not rows:
            raise RuntimeError("Failed to save message.")
        return rows[0]

    # ------------------------------------------------------------------
    # Query Logs & Feedback
    # ------------------------------------------------------------------
    def log_query(
        self,
        *,
        query_text: str,
        category: str,
        is_answered: bool,
        matched_document_ids: Sequence[str] = (),
        matched_faq_ids: Sequence[str] = (),
        latency_ms: int = 0,
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        access_token: Optional[str] = None,
    ) -> Optional[dict]:
        """Log student query for analytics using user JWT or backend service client."""
        payload = {
            "user_id": user_id,
            "conversation_id": conversation_id,
            "query_text": query_text[:1000],
            "category": category or "General",
            "is_answered": is_answered,
            "matched_document_ids": list(matched_document_ids),
            "matched_faq_ids": list(matched_faq_ids),
            "latency_ms": latency_ms,
        }
        try:
            if access_token and user_id:
                client = get_authenticated_client(access_token, self.settings)
            elif self.settings.is_supabase_admin_configured:
                client = get_service_client(self.settings)
            else:
                return None
            resp = client.table("query_logs").insert(payload).execute()
            rows = resp.data or []
            return rows[0] if rows else None
        except Exception as exc:
            logger.warning("Could not log query analytics: %s", exc)
            return None

    def submit_feedback(
        self,
        *,
        question: str,
        answer: str,
        rating: str,
        comment: str = "",
        user_id: Optional[str] = None,
        conversation_id: Optional[str] = None,
        message_id: Optional[str] = None,
        access_token: Optional[str] = None,
    ) -> dict:
        if rating not in {"helpful", "not_helpful"}:
            raise ValueError("rating must be 'helpful' or 'not_helpful'")
        payload = {
            "message_id": message_id,
            "conversation_id": conversation_id,
            "user_id": user_id,
            "question": question[:1000],
            "answer": answer[:4000],
            "rating": rating,
            "comment": (comment or "").strip()[:1000],
        }
        if access_token and user_id:
            client = get_authenticated_client(access_token, self.settings)
        elif self.settings.is_supabase_admin_configured:
            client = get_service_client(self.settings)
        else:
            raise SupabaseConfigurationError(
                "Sign in or configure SUPABASE_SERVICE_ROLE_KEY to store feedback."
            )
        resp = client.table("feedback").insert(payload).execute()
        rows = resp.data or []
        if not rows:
            raise RuntimeError("Failed to store feedback.")
        return rows[0]

    # ------------------------------------------------------------------
    # Admin Analytics & Monitoring Queries
    # ------------------------------------------------------------------
    def list_query_logs(
        self,
        access_token: str,
        *,
        unanswered_only: bool = False,
        limit: int = 200,
    ) -> List[dict]:
        client, _ = self._admin_client(access_token)
        query = (
            client.table("query_logs")
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
        )
        if unanswered_only:
            query = query.eq("is_answered", False)
        return list(query.execute().data or [])

    def list_feedback(self, access_token: str, limit: int = 200) -> List[dict]:
        client, _ = self._admin_client(access_token)
        resp = (
            client.table("feedback")
            .select("*")
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )
        return list(resp.data or [])

    def count_conversations(self, access_token: str) -> int:
        client, _ = self._admin_client(access_token)
        resp = (
            client.table("conversations")
            .select("id", count="exact")
            .execute()
        )
        if getattr(resp, "count", None) is not None:
            return int(resp.count)
        return len(resp.data or [])
