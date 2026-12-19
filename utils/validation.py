"""
Input validation and security sanitization helpers for CampusMate.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Tuple

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def validate_user_query(
    query: str, max_length: int = 2000
) -> Tuple[bool, str, str]:
    """
    Validate and sanitize a student's chat message.

    Returns (is_valid, cleaned_query, error_message).
    """
    if not isinstance(query, str):
        return False, "", "Please enter a valid text question."

    cleaned = _CONTROL_CHARS_RE.sub("", query).strip()
    if not cleaned:
        return False, "", "Please enter a question before sending."

    if len(cleaned) > max_length:
        return (
            False,
            "",
            f"Your message is too long ({len(cleaned)} characters). "
            f"Please keep questions under {max_length} characters.",
        )

    return True, cleaned, ""


def validate_email(email: str) -> Tuple[bool, str]:
    """Validate an email address format and return (is_valid, normalized_email)."""
    if not isinstance(email, str):
        return False, ""
    normalized = email.strip().lower()
    if not _EMAIL_RE.match(normalized):
        return False, ""
    return True, normalized


def validate_upload_file(
    file_path: str | Path,
    allowed_extensions: Iterable[str],
    max_size_bytes: int,
) -> Tuple[bool, str]:
    """
    Validate an uploaded file's existence, extension, and size.

    Returns (is_valid, error_message).
    """
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        return False, "Uploaded file could not be found on disk."

    ext = path.suffix.lower()
    allowed = {e.lower().strip() for e in allowed_extensions}
    if ext not in allowed:
        allowed_str = ", ".join(sorted(allowed))
        return (
            False,
            f"Unsupported file type '{ext or 'none'}'. Allowed types: {allowed_str}.",
        )

    size_bytes = path.stat().st_size
    if size_bytes <= 0:
        return False, "The uploaded file is empty."

    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        actual_mb = size_bytes / (1024 * 1024)
        return (
            False,
            f"File size ({actual_mb:.2f} MB) exceeds the {max_mb:.0f} MB limit.",
        )

    return True, ""
