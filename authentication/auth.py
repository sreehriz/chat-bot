"""
Supabase Authentication and Role-Based Access Control (RBAC) for CampusMate.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional, Tuple

from config.settings import Settings, get_settings
from database.supabase_client import (
    AuthorizationError,
    SupabaseConfigurationError,
    get_anon_client,
    get_authenticated_client,
    verify_admin_access,
)
from utils.helpers import get_logger
from utils.validation import validate_email

logger = get_logger("campusmate.auth")


@dataclass
class UserSession:
    """Authenticated user session stored in Gradio server-side state."""

    user_id: str
    email: str
    full_name: str
    role: str  # 'student' or 'admin'
    department: str
    access_token: str
    refresh_token: str = ""

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Optional[dict]) -> Optional["UserSession"]:
        if not data or not isinstance(data, dict):
            return None
        if not data.get("access_token") or not data.get("user_id"):
            return None
        return cls(
            user_id=str(data["user_id"]),
            email=str(data.get("email", "")),
            full_name=str(data.get("full_name", "")),
            role=str(data.get("role", "student")),
            department=str(data.get("department", "")),
            access_token=str(data["access_token"]),
            refresh_token=str(data.get("refresh_token", "")),
        )


class AuthService:
    """Handles student/admin sign-in, student registration, and backend RBAC checks."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def sign_in(
        self, email: str, password: str, *, require_admin: bool = False
    ) -> Tuple[bool, Optional[UserSession], str]:
        """Authenticate an existing user with Supabase Auth."""
        ok_email, norm_email = validate_email(email)
        if not ok_email:
            return False, None, "Please enter a valid email address."
        if not password or len(password) < 6:
            return False, None, "Please enter your password."

        try:
            client = get_anon_client(self.settings)
            auth_resp = client.auth.sign_in_with_password(
                {"email": norm_email, "password": password}
            )
            session = getattr(auth_resp, "session", None)
            user = getattr(auth_resp, "user", None)
            if not session or not user or not getattr(session, "access_token", None):
                return False, None, "Invalid email or password."

            access_token = session.access_token
            refresh_token = getattr(session, "refresh_token", "") or ""
            authed = get_authenticated_client(access_token, self.settings)
            prof_resp = (
                authed.table("profiles")
                .select("id, email, full_name, role, department")
                .eq("id", str(user.id))
                .limit(1)
                .execute()
            )
            rows = prof_resp.data or []
            if not rows:
                return (
                    False,
                    None,
                    "Account profile not found. Ensure the database schema trigger is installed.",
                )

            profile = rows[0]
            role = str(profile.get("role", "student"))
            if require_admin and role != "admin":
                return (
                    False,
                    None,
                    "Access denied: this account does not have administrator privileges.",
                )

            user_session = UserSession(
                user_id=str(profile["id"]),
                email=str(profile.get("email", norm_email)),
                full_name=str(profile.get("full_name", "")),
                role=role,
                department=str(profile.get("department", "")),
                access_token=access_token,
                refresh_token=refresh_token,
            )
            return True, user_session, f"Signed in as {user_session.email} ({role})."
        except SupabaseConfigurationError as exc:
            return False, None, str(exc)
        except Exception as exc:
            logger.warning("Sign-in failed for %s: %s", norm_email, exc)
            return False, None, f"Sign-in failed: {exc}"

    def sign_up_student(
        self,
        email: str,
        password: str,
        full_name: str,
        department: str = "",
    ) -> Tuple[bool, str]:
        """Register a new student account (role is always locked to 'student')."""
        ok_email, norm_email = validate_email(email)
        if not ok_email:
            return False, "Please enter a valid college email address."
        if not password or len(password) < 8:
            return False, "Password must be at least 8 characters long."
        if not full_name or len(full_name.strip()) < 2:
            return False, "Please enter your full name."

        try:
            client = get_anon_client(self.settings)
            resp = client.auth.sign_up(
                {
                    "email": norm_email,
                    "password": password,
                    "options": {
                        "data": {
                            "full_name": full_name.strip(),
                            "department": department.strip(),
                        }
                    },
                }
            )
            user = getattr(resp, "user", None)
            if not user:
                return False, "Registration did not complete. Please try again."
            return (
                True,
                "Student account created! Check your email for verification if "
                "email confirmation is enabled in Supabase, then sign in.",
            )
        except SupabaseConfigurationError as exc:
            return False, str(exc)
        except Exception as exc:
            logger.warning("Student sign-up failed for %s: %s", norm_email, exc)
            return False, f"Sign-up failed: {exc}"

    def sign_out(self, session_data: Optional[dict]) -> str:
        """Sign out the current session."""
        session = UserSession.from_dict(session_data)
        if not session:
            return "Signed out."
        try:
            client = get_authenticated_client(session.access_token, self.settings)
            client.auth.sign_out()
        except Exception:
            pass
        return "Signed out successfully."

    def require_admin(self, session_data: Optional[dict]) -> UserSession:
        """
        Enforce backend administrator authorization for any privileged action.
        """
        session = UserSession.from_dict(session_data)
        if not session:
            raise AuthorizationError("Please sign in with an administrator account.")
        profile = verify_admin_access(session.access_token, self.settings)
        return UserSession(
            user_id=str(profile["id"]),
            email=str(profile.get("email", session.email)),
            full_name=str(profile.get("full_name", session.full_name)),
            role="admin",
            department=str(profile.get("department", session.department)),
            access_token=session.access_token,
            refresh_token=session.refresh_token,
        )
