"""
Hybrid knowledge retriever combining pgvector semantic search and active FAQ matching.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

from chatbot.embeddings import (
    EmbeddingConfigurationError,
    EmbeddingInvocationError,
    EmbeddingService,
)
from config.settings import Settings, get_settings
from database.queries import DatabaseRepository
from database.supabase_client import SupabaseConfigurationError
from utils.helpers import get_logger

logger = get_logger("campusmate.retriever")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "when", "where",
    "who", "whom", "which", "how", "why", "can", "could", "should", "would",
    "do", "does", "did", "to", "for", "of", "in", "on", "at", "by", "with",
    "about", "tell", "me", "my", "our", "i", "we", "you", "it", "this", "that",
}


@dataclass
class RetrievalResult:
    """Retrieved document chunks and FAQ records for a student query."""

    chunks: List[dict] = field(default_factory=list)
    faqs: List[dict] = field(default_factory=list)
    warning: Optional[str] = None


class KnowledgeRetriever:
    """Retrieves relevant document chunks (pgvector) and active FAQs (Supabase)."""

    def __init__(
        self,
        settings: Settings | None = None,
        repo: DatabaseRepository | None = None,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repo or DatabaseRepository(self.settings)
        self.embedder = embedder or EmbeddingService(self.settings)

    def retrieve(
        self,
        query: str,
        *,
        top_k_chunks: int = 5,
        similarity_threshold: float = 0.35,
        top_k_faqs: int = 3,
        access_token: Optional[str] = None,
    ) -> RetrievalResult:
        """Retrieve relevant document chunks and matching active FAQs."""
        chunks: List[dict] = []
        faqs: List[dict] = []
        warnings: List[str] = []

        if not self.settings.is_supabase_configured:
            return RetrievalResult(
                chunks=[],
                faqs=[],
                warning="Supabase is not configured yet.",
            )

        # 1. Active FAQ matching
        try:
            all_faqs = self.repo.list_faqs(active_only=True, access_token=access_token)
            faqs = self.rank_faqs(query, all_faqs, limit=top_k_faqs)
        except SupabaseConfigurationError as exc:
            warnings.append(str(exc))
        except Exception as exc:
            logger.warning("FAQ retrieval failed: %s", exc)
            warnings.append(f"FAQ lookup error: {exc}")

        # 2. Vector similarity search over document_chunks
        try:
            query_vec = self.embedder.embed_query(query)
            chunks = self.repo.match_document_chunks(
                query_embedding=query_vec,
                match_threshold=similarity_threshold,
                match_count=top_k_chunks,
                access_token=access_token,
            )
        except (EmbeddingConfigurationError, SupabaseConfigurationError) as exc:
            warnings.append(str(exc))
        except EmbeddingInvocationError as exc:
            warnings.append(str(exc))
        except Exception as exc:
            logger.warning("Vector retrieval failed: %s", exc)
            warnings.append(f"Document search error: {exc}")

        return RetrievalResult(
            chunks=chunks,
            faqs=faqs,
            warning="; ".join(warnings) if warnings else None,
        )

    @staticmethod
    def rank_faqs(
        query: str,
        faqs: Sequence[dict],
        limit: int = 3,
        min_score: float = 0.2,
    ) -> List[dict]:
        """Score active FAQs by meaningful keyword overlap with the student's query."""
        q_tokens = _tokenize(query)
        if not q_tokens or not faqs:
            return []

        scored: list[tuple[float, dict]] = []
        q_lower = query.lower().strip()

        for faq in faqs:
            question_text = str(faq.get("question", ""))
            answer_text = str(faq.get("answer", ""))
            category_text = str(faq.get("category", ""))

            fq_tokens = _tokenize(question_text)
            fa_tokens = _tokenize(f"{answer_text} {category_text}")

            if not fq_tokens and not fa_tokens:
                continue

            q_overlap = len(q_tokens & fq_tokens) / max(1, len(q_tokens))
            a_overlap = len(q_tokens & fa_tokens) / max(1, len(q_tokens))
            phrase_bonus = 0.25 if q_lower in question_text.lower() else 0.0
            score = (0.75 * q_overlap) + (0.25 * a_overlap) + phrase_bonus

            if score >= min_score:
                enriched = dict(faq)
                enriched["match_score"] = round(score, 4)
                scored.append((score, enriched))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:limit]]


def _tokenize(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) > 1 and w not in _STOPWORDS}
