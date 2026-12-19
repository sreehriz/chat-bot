"""
Phase 1 smoke and unit tests for CampusMate environment, validation, and Gradio startup.
"""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from config.settings import ASSETS_DIR, Settings, get_settings
from utils.helpers import load_css
from utils.validation import validate_email, validate_upload_file, validate_user_query


def test_settings_defaults_without_secrets():
    settings = get_settings()
    assert settings.app_name == "CampusMate"
    assert "St Joseph Engineering College" in settings.college_name
    assert settings.app_port == 7860
    assert settings.max_upload_size_bytes == settings.max_upload_size_mb * 1024 * 1024


def test_placeholder_detection_for_missing_credentials(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "your_llm_api_key_here")
    monkeypatch.setenv("SUPABASE_URL", "https://your-project-id.supabase.co")
    monkeypatch.setenv("SUPABASE_ANON_KEY", "your_supabase_anon_key_here")
    cfg = Settings()
    assert not cfg.is_llm_configured
    assert not cfg.is_supabase_configured
    assert len(cfg.missing_integrations()) == 2


def test_validate_user_query():
    ok, cleaned, err = validate_user_query("  What is the attendance rule?\x00  ")
    assert ok is True
    assert cleaned == "What is the attendance rule?"
    assert err == ""

    ok_empty, _, err_empty = validate_user_query("   ")
    assert ok_empty is False
    assert "enter a question" in err_empty.lower()

    ok_long, _, err_long = validate_user_query("a" * 2001)
    assert ok_long is False
    assert "too long" in err_long.lower()


def test_validate_email():
    assert validate_email("Admin@SJEC.ac.in") == (True, "admin@sjec.ac.in")
    assert validate_email("not-an-email") == (False, "")


def test_validate_upload_file(tmp_path: Path):
    good_pdf = tmp_path / "handbook.pdf"
    good_pdf.write_bytes(b"%PDF-1.4 sample")
    assert validate_upload_file(good_pdf, (".pdf", ".txt"), 1024) == (True, "")

    bad_ext = tmp_path / "script.exe"
    bad_ext.write_bytes(b"MZ")
    ok_ext, err_ext = validate_upload_file(bad_ext, (".pdf", ".txt"), 1024)
    assert ok_ext is False
    assert "unsupported file type" in err_ext.lower()

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_bytes(b"")
    ok_empty, err_empty = validate_upload_file(empty_txt, (".pdf", ".txt"), 1024)
    assert ok_empty is False
    assert "empty" in err_empty.lower()

    big_txt = tmp_path / "big.txt"
    big_txt.write_bytes(b"x" * 2048)
    ok_size, err_size = validate_upload_file(big_txt, (".pdf", ".txt"), 1024)
    assert ok_size is False
    assert "exceeds" in err_size.lower()


def test_css_and_gradio_app_builds():
    css = load_css(ASSETS_DIR / "styles.css")
    assert ".cm-header" in css

    demo, launch_kwargs = create_app()
    assert isinstance(demo, gr.Blocks)
    assert launch_kwargs["server_port"] == 7860
    assert ".cm-header" in launch_kwargs["css"]
