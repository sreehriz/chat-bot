"""
Supabase client factory and backend authorization helpers for CampusMate.

Security rules:
- Never expose `SUPABASE_SERVICE_ROLE_KEY` to frontend state or Gradio components.
- Prefer user-scoped authenticated clients (`postgrest.auth(access_token)`) so
  Supabase Row Level Security (RLS) enforces permissions at the database layer.
"""

from __future__ import annotations

from typing import Optional

from supabase import Client, create_client

from config.settings import Settings, get_settings
from utils.helpers import get_logger

logger = get_logger("campusmate.supabase")


class SupabaseConfigurationError(RuntimeError):
    """Raised when Supabase URL or keys are missing."""


class AuthorizationError(PermissionError):
    """Raised when a user lacks required privileges for a backend operation."""


def get_anon_client(settings: Settings | None = None) -> Client:
    """Create a Supabase client using the public anon key."""
    cfg = settings or get_settings()
    if not cfg.is_supabase_configured:
        raise SupabaseConfigurationError(
            "SUPABASE_URL and SUPABASE_ANON_KEY must be configured in `.env`."
        )
    return create_client(cfg.supabase_url, cfg.supabase_anon_key)


def get_authenticated_client(
    access_token: str,
    settings: Settings | None = None,
) -> Client:
    """
    Create a Supabase client scoped to a signed-in user's JWT so RLS applies.
    """
    if not access_token or not access_token.strip():
        raise AuthorizationError("Authentication required: missing access token.")
    client = get_anon_client(settings)
    client.postgrest.auth(access_token.strip())
    return client


def get_service_client(settings: Settings | None = None) -> Client:
    """
    Create a backend-only Supabase client using the service-role key.

    Use strictly for trusted server-side logging (e.g., anonymous query logs or
    guest feedback) and never expose this client or key to UI/browser layers.
    """
    cfg = settings or get_settings()
    if not cfg.is_supabase_admin_configured:
        raise SupabaseConfigurationError(
            "SUPABASE_SERVICE_ROLE_KEY is required for server-side database operations."
        )
    return create_client(cfg.supabase_url, cfg.supabase_service_role_key)


def verify_admin_access(
    access_token: Optional[str],
    settings: Settings | None = None,
) -> dict:
    """
    Verify on the backend that the provided JWT belongs to an active admin user.

    Checks Supabase Auth `get_user(jwt)` and queries `public.profiles` for
    `role == 'admin'`. Never trusts client-supplied role flags.
    """
    if not access_token or not access_token.strip():
        raise AuthorizationError("Admin login required.")

    cfg = settings or get_settings()
    client = get_authenticated_client(access_token, cfg)

    try:
        user_resp = client.auth.get_user(access_token.strip())
        user = getattr(user_resp, "user", None)
    except Exception as exc:
        logger.warning("Failed to verify JWT via Supabase Auth: %s", exc)
        raise AuthorizationError("Invalid or expired session. Please sign in again.") from exc

    if not user or not getattr(user, "id", None):
        raise AuthorizationError("Invalid or expired session. Please sign in again.")

    profile_resp = (
        client.table("profiles")
        .select("id, email, full_name, role, department")
        .eq("id", str(user.id))
        .limit(1)
        .execute()
    )
    rows = getattr(profile_resp, "data", None) or []
    if not rows:
        raise AuthorizationError("User profile record not found.")

    profile = rows[0]
    if profile.get("role") != "admin":
        raise AuthorizationError(
            "Access denied: administrator privileges are required for this action."
        )
    return profile
