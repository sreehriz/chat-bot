"""
RAG pipeline connecting retrieval, conversational follow-up resolution, LLM generation,
database message persistence, and query analytics logging.
"""

from __future__ import annotations

from typing import Optional, Sequence

from chatbot.assistant import AssistantResponse, CampusMateAssistant
from chatbot.retriever import KnowledgeRetriever
from config.settings import Settings, get_settings
from database.queries import DatabaseRepository
from utils.helpers import get_logger

logger = get_logger("campusmate.rag")


class CampusMateRAG:
    """Orchestrates retrieval-augmented question answering for CampusMate."""

    def __init__(
        self,
        settings: Settings | None = None,
        repo: DatabaseRepository | None = None,
        retriever: KnowledgeRetriever | None = None,
        assistant: CampusMateAssistant | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repo or DatabaseRepository(self.settings)
        self.retriever = retriever or KnowledgeRetriever(
            settings=self.settings, repo=self.repo
        )
        self.assistant = assistant or CampusMateAssistant(settings=self.settings)

    def answer_question(
        self,
        user_query: str,
        *,
        history: Sequence[dict] | None = None,
        session_key: str = "anonymous",
        user_id: Optional[str] = None,
        access_token: Optional[str] = None,
        conversation_id: Optional[str] = None,
    ) -> AssistantResponse:
        """
        Retrieve relevant context, generate grounded answer, persist history, and log query.
        """
        retrieval_query = self._build_retrieval_query(user_query, history)
        retrieval = self.retriever.retrieve(
            retrieval_query,
            access_token=access_token,
        )

        response = self.assistant.generate_reply(
            user_query=user_query,
            history=history,
            retrieved_chunks=retrieval.chunks,
            retrieved_faqs=retrieval.faqs,
            session_key=session_key,
            require_context=True,
        )

        matched_doc_ids = list(
            dict.fromkeys(
                str(c["document_id"])
                for c in retrieval.chunks
                if c.get("document_id")
            )
        )
        matched_faq_ids = list(
            dict.fromkeys(str(f["id"]) for f in retrieval.faqs if f.get("id"))
        )

        if self.settings.is_supabase_configured and not response.error:
            self.repo.log_query(
                query_text=user_query,
                category=response.category,
                is_answered=response.is_answered,
                matched_document_ids=matched_doc_ids,
                matched_faq_ids=matched_faq_ids,
                latency_ms=response.latency_ms,
                user_id=user_id,
                conversation_id=conversation_id,
                access_token=access_token,
            )

        if (
            self.settings.is_supabase_configured
            and access_token
            and user_id
            and conversation_id
            and response.error not in {"rate_limited"}
        ):
            try:
                self.repo.add_message(
                    access_token,
                    conversation_id=conversation_id,
                    user_id=user_id,
                    role="user",
                    content=user_query.strip(),
                    is_answered=True,
                )
                self.repo.add_message(
                    access_token,
                    conversation_id=conversation_id,
                    user_id=user_id,
                    role="assistant",
                    content=response.answer,
                    sources=[
                        {
                            "source_type": s.source_type,
                            "title": s.title,
                            "page_number": s.page_number,
                            "document_id": s.document_id,
                        }
                        for s in response.sources
                    ],
                    is_answered=response.is_answered,
                )
            except Exception as exc:
                logger.warning("Failed to persist conversation messages: %s", exc)

        return response

    @staticmethod
    def _build_retrieval_query(
        user_query: str, history: Sequence[dict] | None
    ) -> str:
        """
        Enrich short follow-up questions with the last user turn for better retrieval.
        """
        cleaned = user_query.strip()
        if not history or len(cleaned.split()) > 10:
            return cleaned

        from chatbot.prompts import format_conversation_history

        last_user_msg = ""
        for msg in reversed(format_conversation_history(history, max_turns=4)):
            if msg["role"] == "user":
                last_user_msg = msg["content"]
                break

        if not last_user_msg:
            return cleaned
        return f"{last_user_msg} {cleaned}"
