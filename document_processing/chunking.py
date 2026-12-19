"""
Page-aware recursive text chunking for RAG indexing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from document_processing.pdf_parser import ParsedPage


@dataclass(frozen=True)
class TextChunk:
    """A single chunk ready for embedding and vector storage."""

    chunk_index: int
    page_number: int
    content: str
    token_estimate: int


def chunk_pages(
    pages: Sequence[ParsedPage],
    chunk_size: int = 900,
    overlap: int = 150,
) -> List[TextChunk]:
    """
    Split parsed document pages into overlapping chunks while preserving page numbers.
    """
    if chunk_size <= 100:
        raise ValueError("chunk_size must be greater than 100 characters.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")

    chunks: List[TextChunk] = []
    chunk_idx = 0

    for page in pages:
        text = page.text.strip()
        if not text:
            continue

        page_segments = _split_text(text, chunk_size=chunk_size, overlap=overlap)
        for segment in page_segments:
            cleaned = segment.strip()
            if not cleaned:
                continue
            token_est = max(1, len(cleaned) // 4)
            chunks.append(
                TextChunk(
                    chunk_index=chunk_idx,
                    page_number=page.page_number,
                    content=cleaned,
                    token_estimate=token_est,
                )
            )
            chunk_idx += 1

    return chunks


def _split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split text cleanly near paragraph/sentence/word boundaries."""
    if len(text) <= chunk_size:
        return [text]

    segments: List[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on paragraph, sentence, or whitespace
            window_start = start + int(chunk_size * 0.55)
            split_pos = -1
            for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
                candidate = text.rfind(sep, window_start, end)
                if candidate != -1:
                    split_pos = candidate + len(sep)
                    break
            if split_pos > start:
                end = split_pos

        segment = text[start:end].strip()
        if segment:
            segments.append(segment)

        if end >= text_len:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start

    return segments
