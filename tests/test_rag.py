"""
Tests for CampusMate RAG retrieval, paraphrased queries, FAQ ranking, and citations
(Cases 2, 3, 8, 9).
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot.assistant import CampusMateAssistant, LLMClient
from chatbot.embeddings import EmbeddingService
from chatbot.rag import CampusMateRAG
from chatbot.retriever import KnowledgeRetriever
from config.settings import Settings


def _rag_settings() -> Settings:
    return Settings(
        llm_provider="gemini",
        llm_api_key="test-key",
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
    )


def test_faq_ranking_understands_paraphrased_questions():
    faqs = [
        {
            "id": "faq-1",
            "question": "What is the minimum attendance requirement?",
            "answer": "Students need 85% attendance per subject.",
            "category": "Attendance",
        },
        {
            "id": "faq-2",
            "question": "What are the library timings?",
            "answer": "8:00 AM to 8:00 PM on working days.",
            "category": "Library",
        },
    ]
    matches = KnowledgeRetriever.rank_faqs(
        "How much attendance percentage is mandatory?", faqs
    )
    assert len(matches) >= 1
    assert matches[0]["id"] == "faq-1"


def test_rag_semantic_retrieval_and_source_citations():
    cfg = _rag_settings()

    mock_repo = MagicMock()
    mock_repo.list_faqs.return_value = [
        {
            "id": "faq-lib",
            "question": "What are the library timings?",
            "answer": "Central library operates from 8:00 AM to 8:00 PM.",
            "category": "Library",
        }
    ]
    mock_repo.match_document_chunks.return_value = [
        {
            "id": "chunk-1",
            "document_id": "doc-lib-1",
            "document_title": "SJEC Library Handbook",
            "file_name": "library_handbook.pdf",
            "page_number": 2,
            "content": "The Central Library is open Monday to Saturday from 8:00 AM to 8:00 PM.",
            "similarity": 0.89,
        }
    ]

    mock_embedder = MagicMock(spec=EmbeddingService)
    mock_embedder.embed_query.return_value = [0.1] * 1536

    mock_llm = MagicMock(spec=LLMClient)
    mock_llm.generate_chat_completion.return_value = (
        "The Central Library is open Monday to Saturday from 8:00 AM to 8:00 PM "
        "(SJEC Library Handbook, p. 2)."
    )

    retriever = KnowledgeRetriever(settings=cfg, repo=mock_repo, embedder=mock_embedder)
    assistant = CampusMateAssistant(settings=cfg, llm_client=mock_llm)
    rag = CampusMateRAG(settings=cfg, repo=mock_repo, retriever=retriever, assistant=assistant)

    response = rag.answer_question("When does the library open and close?")
    assert response.is_answered is True
    assert "8:00 AM" in response.answer
    labels = [s.format_label() for s in response.sources]
    assert "SJEC Library Handbook (p. 2)" in labels
    assert "Official FAQ: What are the library timings?" in labels
    mock_repo.log_query.assert_called_once()


def test_rag_enriches_short_followup_retrieval_query():
    query = CampusMateRAG._build_retrieval_query(
        "What if I don't meet it?",
        history=[
            {"role": "user", "content": "What is the attendance requirement?"},
            {"role": "assistant", "content": "85% minimum attendance."},
        ],
    )
    assert "attendance requirement" in query.lower()
    assert "meet it" in query.lower()
