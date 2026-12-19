"""
Centralized environment-based configuration for CampusMate.

Reads settings from environment variables (and an optional `.env` file in the
project root). Secrets are never hardcoded; missing external credentials are
detected safely via status properties so the application can report setup
requirements without crashing at import time.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Tuple

from dotenv import load_dotenv

BASE_DIR: Path = Path(__file__).resolve().parent.parent
ASSETS_DIR: Path = BASE_DIR / "assets"

# Load `.env` from project root if present without overriding existing process env vars.
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def _parse_csv(raw_value: str) -> Tuple[str, ...]:
    """Split a comma-separated environment value into clean non-empty items."""
    return tuple(item.strip() for item in raw_value.split(",") if item.strip())


def _is_placeholder(value: str) -> bool:
    """Return True if a config value is empty or an unedited `.env.example` placeholder."""
    normalized = value.strip().lower()
    if not normalized:
        return True
    return (
        normalized.startswith("your_")
        or "your-project-id" in normalized
        or normalized.endswith("_here")
    )


@dataclass(frozen=True)
class Settings:
    """Immutable application settings loaded from environment variables."""

    # Application metadata
    app_name: str = field(default_factory=lambda: os.getenv("APP_NAME", "CampusMate"))
    app_tagline: str = field(
        default_factory=lambda: os.getenv("APP_TAGLINE", "Your Smart College Companion")
    )
    college_name: str = field(
        default_factory=lambda: os.getenv(
            "COLLEGE_NAME", "St Joseph Engineering College"
        )
    )
    college_location: str = field(
        default_factory=lambda: os.getenv(
            "COLLEGE_LOCATION", "Vamanjoor, Mangaluru, Karnataka, India"
        )
    )
    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    app_host: str = field(default_factory=lambda: os.getenv("APP_HOST", "127.0.0.1"))
    app_port: int = field(
        default_factory=lambda: int(os.getenv("APP_PORT", "7860"))
    )
    log_level: str = field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))

    # LLM & Embedding configuration
    llm_provider: str = field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    )
    llm_api_key: str = field(default_factory=lambda: os.getenv("LLM_API_KEY", "").strip())
    llm_model: str = field(
        default_factory=lambda: os.getenv("LLM_MODEL", "gemini-2.5-flash").strip()
    )
    embedding_model: str = field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "gemini-embedding-001"
        ).strip()
    )
    embedding_dimension: int = field(
        default_factory=lambda: int(os.getenv("EMBEDDING_DIMENSION", "1536"))
    )
    llm_base_url: str = field(
        default_factory=lambda: os.getenv("LLM_BASE_URL", "").strip()
    )

    # Supabase configuration
    supabase_url: str = field(
        default_factory=lambda: os.getenv("SUPABASE_URL", "").strip()
    )
    supabase_anon_key: str = field(
        default_factory=lambda: os.getenv("SUPABASE_ANON_KEY", "").strip()
    )
    supabase_service_role_key: str = field(
        default_factory=lambda: os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    )

    # Security & Upload limits
    max_upload_size_mb: int = field(
        default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", "10"))
    )
    allowed_upload_extensions: Tuple[str, ...] = field(
        default_factory=lambda: _parse_csv(
            os.getenv("ALLOWED_UPLOAD_EXTENSIONS", ".pdf,.txt,.docx")
        )
    )
    rate_limit_requests_per_minute: int = field(
        default_factory=lambda: int(
            os.getenv("RATE_LIMIT_REQUESTS_PER_MINUTE", "20")
        )
    )
    admin_emails: Tuple[str, ...] = field(
        default_factory=lambda: tuple(
            e.lower() for e in _parse_csv(os.getenv("ADMIN_EMAILS", ""))
        )
    )

    @property
    def is_llm_configured(self) -> bool:
        """Return True when an LLM API key is provided."""
        return not _is_placeholder(self.llm_api_key)

    @property
    def is_supabase_configured(self) -> bool:
        """Return True when Supabase URL and anon key are configured."""
        return (
            not _is_placeholder(self.supabase_url)
            and not _is_placeholder(self.supabase_anon_key)
        )

    @property
    def is_supabase_admin_configured(self) -> bool:
        """Return True when Supabase service-role key is also configured."""
        return self.is_supabase_configured and not _is_placeholder(
            self.supabase_service_role_key
        )

    @property
    def max_upload_size_bytes(self) -> int:
        """Return maximum allowed upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    def missing_integrations(self) -> list[str]:
        """Return human-readable descriptions of unconfigured external services."""
        missing: list[str] = []
        if not self.is_llm_configured:
            missing.append("LLM_API_KEY (for AI chat & embeddings)")
        if not self.is_supabase_configured:
            missing.append("SUPABASE_URL & SUPABASE_ANON_KEY (for database & auth)")
        return missing


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached Settings instance."""
    return Settings()


def reload_settings() -> Settings:
    """Clear settings cache, re-read `.env`, and return a fresh Settings instance."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=True)
    get_settings.cache_clear()
    return get_settings()
