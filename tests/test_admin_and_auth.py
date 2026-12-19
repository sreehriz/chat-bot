"""
Tests for Admin RBAC authorization, FAQ CRUD, Feedback submission, Analytics,
and Database configuration guards (Cases 10, 11, 12, 13, 14).
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from admin.analytics import AdminAnalyticsService
from admin.documents import AdminDocumentManager
from admin.faqs import AdminFAQManager
from authentication.auth import AuthService, UserSession
from config.settings import Settings
from database.queries import DatabaseRepository
from database.supabase_client import AuthorizationError, SupabaseConfigurationError


def test_unauthorized_student_blocked_from_admin_operations():
    cfg = Settings(
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
    )
    mock_auth = MagicMock(spec=AuthService)
    mock_auth.require_admin.side_effect = AuthorizationError(
        "Access denied: administrator privileges are required."
    )

    student_session = {
        "user_id": "stu-1",
        "email": "student@sjec.ac.in",
        "full_name": "Student User",
        "role": "student",
        "department": "CSE",
        "access_token": "student-jwt",
    }

    doc_mgr = AdminDocumentManager(settings=cfg, auth_service=mock_auth)
    msg_doc, _ = doc_mgr.delete_document(student_session, "doc-1")
    assert "authorization error" in msg_doc.lower()

    faq_mgr = AdminFAQManager(settings=cfg, auth_service=mock_auth)
    msg_faq, _ = faq_mgr.create_faq(
        student_session, "Q?", "A.", "General", "CSE", True
    )
    assert "authorization error" in msg_faq.lower()

    analytics = AdminAnalyticsService(settings=cfg, auth_service=mock_auth)
    with pytest.raises(AuthorizationError):
        analytics.load_snapshot(student_session)


def test_faq_creation_and_update_with_verified_admin():
    cfg = Settings(
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
    )
    admin_session = UserSession(
        user_id="admin-1",
        email="admin@sjec.ac.in",
        full_name="Admin",
        role="admin",
        department="",
        access_token="admin-jwt",
    )
    mock_auth = MagicMock(spec=AuthService)
    mock_auth.require_admin.return_value = admin_session

    mock_repo = MagicMock(spec=DatabaseRepository)
    mock_repo.create_faq.return_value = {"id": "faq-99"}
    mock_repo.list_faqs.return_value = [
        {
            "id": "faq-99",
            "question": "Where is the placement cell?",
            "answer": "Academic Block II, Ground Floor.",
            "category": "Placements",
            "department": "All",
            "is_active": True,
            "updated_at": "2026-12-19T10:00:00Z",
        }
    ]

    faq_mgr = AdminFAQManager(settings=cfg, auth_service=mock_auth, repo=mock_repo)
    msg, df = faq_mgr.create_faq(
        admin_session.to_dict(),
        "Where is the placement cell?",
        "Academic Block II, Ground Floor.",
        "Placements",
        "",
        True,
    )
    assert "Created FAQ" in msg
    assert len(df) == 1

    msg_upd, _ = faq_mgr.update_faq(
        admin_session.to_dict(),
        "faq-99",
        "Where is the placement cell?",
        "Academic Block II, First Floor.",
        "Placements",
        "",
        True,
    )
    assert "Updated FAQ" in msg_upd
    mock_repo.update_faq.assert_called_once()


def test_database_connectivity_guard_when_unconfigured():
    cfg = Settings(supabase_url="", supabase_anon_key="", supabase_service_role_key="")
    repo = DatabaseRepository(cfg)
    with pytest.raises(SupabaseConfigurationError):
        repo.list_documents()

    with pytest.raises(SupabaseConfigurationError):
        repo.submit_feedback(
            question="Q",
            answer="A",
            rating="helpful",
        )


def test_feedback_validation_and_analytics_charts():
    snap = AdminAnalyticsService.build_snapshot(
        logs=[
            {
                "query_text": "What is the attendance requirement?",
                "category": "Attendance",
                "is_answered": True,
                "matched_document_ids": ["doc-1"],
                "latency_ms": 450,
                "created_at": "2026-12-19T09:00:00Z",
            },
            {
                "query_text": "Where is swimming pool?",
                "category": "General",
                "is_answered": False,
                "matched_document_ids": [],
                "latency_ms": 120,
                "created_at": "2026-12-19T09:05:00Z",
            },
        ],
        feedback_rows=[
            {
                "rating": "helpful",
                "question": "What is the attendance requirement?",
                "comment": "Clear answer",
                "created_at": "2026-12-19T09:01:00Z",
            }
        ],
        documents=[{"id": "doc-1", "title": "Academic Regulations"}],
        total_conversations=4,
    )
    assert "Total Questions Asked** | 2" in snap.summary_markdown
    assert "Unanswered Questions** | 1" in snap.summary_markdown
    assert len(snap.unanswered_df) == 1
    assert len(snap.top_questions_df) == 2
    assert len(snap.feedback_df) == 1
    assert snap.category_chart is not None
    assert snap.feedback_chart is not None
    assert snap.document_usage_chart is not None
