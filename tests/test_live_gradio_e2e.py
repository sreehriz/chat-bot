"""
Live Gradio HTTP End-to-End tests using gradio_client against the real running app.
Tests both unconfigured safe mode and full RAG + feedback + admin UI roundtrips.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from gradio_client import Client

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from config.settings import Settings


def _extract_text(msg: dict) -> str:
    content = msg.get("content", "")
    if isinstance(content, list):
        return "\n".join(
            part.get("text", str(part)) if isinstance(part, dict) else str(part)
            for part in content
        )
    return str(content)


def test_live_gradio_ui_endpoints_unconfigured():
    cfg = Settings(
        app_host="127.0.0.1",
        app_port=0,
        llm_api_key="",
        supabase_url="",
        supabase_anon_key="",
        supabase_service_role_key="",
    )
    demo, kw = create_app(cfg)
    kw["prevent_thread_lock"] = True
    kw["quiet"] = True
    kw["server_port"] = None
    _, url, _ = demo.launch(**kw)

    try:
        client = Client(url, verbose=False)

        # 1. Empty query rejected cleanly
        empty_res = client.predict(
            user_message="   ",
            history=[],
            api_name="/handle_chat",
        )
        assert "enter a question" in empty_res[2].lower()

        # 2. Normal student question returns safe fallback (no hallucination)
        chat_res = client.predict(
            user_message="What is the attendance requirement?",
            history=[],
            api_name="/handle_chat",
        )
        textbox_val, history_val, notice_val, sources_val, _, _ = chat_res
        assert textbox_val == ""
        assert notice_val == ""
        assert len(history_val) == 2
        assert "What is the attendance requirement?" in _extract_text(history_val[0])
        assert "could not find verified information" in _extract_text(history_val[1]).lower()
        assert "no external document" in sources_val.lower()

        # 3. Round-trip Gradio 6 history back into a follow-up call
        followup_res = client.predict(
            user_message="Tell me about library timings",
            history=history_val,
            api_name="/handle_chat",
        )
        assert len(followup_res[1]) == 4

        # 4. Suggested question button works
        suggested_res = client.predict(
            hist=history_val,
            api_name="/lambda",
        )
        assert len(suggested_res[1]) == 4

        # 5. New Chat resets cleanly to welcome message
        reset_res = client.predict(api_name="/handle_new_chat")
        assert len(reset_res[0]) == 1
        assert "CampusMate" in _extract_text(reset_res[0][0])

        # 6. Student registration validates invalid email / short password
        signup_res = client.predict(
            full_name="Test Student",
            dept="CSE",
            email="invalid-email",
            password="short",
            api_name="/handle_student_signup",
        )
        assert "valid college email" in signup_res.lower()

        # 7. Admin login rejects invalid credentials safely
        admin_res = client.predict(
            email="student@sjec.ac.in",
            password="wrongpassword",
            api_name="/on_admin_login",
        )
        assert "login failed" in admin_res[0].lower()
    finally:
        demo.close()


def test_live_gradio_rag_end_to_end_with_mocked_upstream():
    cfg = Settings(
        app_host="127.0.0.1",
        llm_provider="gemini",
        llm_api_key="test-key",
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-key",
        supabase_service_role_key="service-key",
    )

    with (
        patch("database.queries.DatabaseRepository.list_faqs") as mock_faqs,
        patch("database.queries.DatabaseRepository.match_document_chunks") as mock_match,
        patch("database.queries.DatabaseRepository.log_query") as mock_log,
        patch("database.queries.DatabaseRepository.submit_feedback") as mock_fb,
        patch("chatbot.embeddings.EmbeddingService.embed_query") as mock_emb,
        patch("chatbot.assistant.LLMClient.generate_chat_completion") as mock_llm,
    ):
        mock_faqs.return_value = [
            {
                "id": "faq-1",
                "question": "What is the minimum attendance requirement?",
                "answer": "Minimum 85% attendance is mandatory.",
                "category": "Attendance",
            }
        ]
        mock_match.return_value = [
            {
                "id": "chunk-1",
                "document_id": "doc-reg-1",
                "document_title": "SJEC Academic Regulations",
                "file_name": "regulations.pdf",
                "page_number": 4,
                "content": "Minimum attendance requirement is 85% per course.",
                "similarity": 0.93,
            }
        ]
        mock_emb.return_value = [0.05] * 1536
        mock_llm.return_value = (
            "According to the SJEC Academic Regulations (p. 4), students must "
            "maintain a minimum attendance of 85% in each subject."
        )
        mock_fb.return_value = {"id": "fb-1"}

        demo, kw = create_app(cfg)
        kw["prevent_thread_lock"] = True
        kw["quiet"] = True
        kw["server_port"] = None
        _, url, _ = demo.launch(**kw)

        try:
            client = Client(url, verbose=False)
            res = client.predict(
                user_message="What is the attendance requirement?",
                history=[],
                api_name="/handle_chat",
            )
            textbox_val, history_val, notice_val, sources_val, _, _ = res
            assert textbox_val == ""
            assert notice_val == ""
            assert "85%" in _extract_text(history_val[-1])
            assert "SJEC Academic Regulations (p. 4)" in sources_val
            mock_log.assert_called_once()

            # Submit feedback on the live UI right after getting an answer
            fb_msg, fb_comment = client.predict(
                choice="Helpful",
                comment="Very clear policy reference!",
                api_name="/handle_feedback",
            )
            assert "thank you" in fb_msg.lower()
            assert fb_comment == ""
            mock_fb.assert_called_once()
        finally:
            demo.close()
