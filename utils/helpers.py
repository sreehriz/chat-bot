"""
Shared logging, formatting, and asset-loading helpers for CampusMate.
"""

from __future__ import annotations

import logging
from pathlib import Path


def get_logger(name: str, level: str = "INFO") -> logging.Logger:
    """Create or retrieve a structured logger with a consistent format."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.propagate = False
    return logger


def load_css(css_path: Path) -> str:
    """Load custom CSS from disk if available, returning an empty string otherwise."""
    if css_path.exists() and css_path.is_file():
        return css_path.read_text(encoding="utf-8")
    return ""
