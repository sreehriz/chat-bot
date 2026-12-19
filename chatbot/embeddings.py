"""
Vector embedding generation for documents and student queries.
"""

from __future__ import annotations

from typing import List, Sequence

from config.settings import Settings, get_settings
from utils.helpers import get_logger

logger = get_logger("campusmate.embeddings")


class EmbeddingConfigurationError(RuntimeError):
    """Raised when embedding API credentials or settings are missing."""


class EmbeddingInvocationError(RuntimeError):
    """Raised when upstream embedding API fails."""


class EmbeddingService:
    """Generates fixed-dimension dense embeddings via Gemini or OpenAI-compatible APIs."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def embed_query(self, text: str) -> List[float]:
        """Generate a retrieval embedding for a single student query."""
        vectors = self.embed_texts([text], task_type="RETRIEVAL_QUERY")
        return vectors[0]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Generate document-indexing embeddings for a batch of text chunks."""
        return self.embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_texts(
        self,
        texts: Sequence[str],
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> List[List[float]]:
        if not texts:
            return []
        if not self.settings.is_llm_configured:
            raise EmbeddingConfigurationError(
                "LLM_API_KEY is required to generate embeddings."
            )

        provider = self.settings.llm_provider
        if provider == "gemini":
            return self._embed_gemini(texts, task_type)
        if provider in {"openai", "openai_compatible"}:
            return self._embed_openai(texts)
        raise EmbeddingConfigurationError(
            f"Unsupported LLM_PROVIDER '{provider}' for embeddings."
        )

    def _embed_gemini(
        self, texts: Sequence[str], task_type: str
    ) -> List[List[float]]:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.settings.llm_api_key)
            all_vectors: List[List[float]] = []

            # Batch in groups of 20 to respect request size limits
            for i in range(0, len(texts), 20):
                batch = list(texts[i : i + 20])
                config = types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.settings.embedding_dimension,
                )
                resp = client.models.embed_content(
                    model=self.settings.embedding_model,
                    contents=batch,
                    config=config,
                )
                embeddings = getattr(resp, "embeddings", None) or []
                for emb in embeddings:
                    all_vectors.append(list(emb.values))

            if len(all_vectors) != len(texts):
                raise EmbeddingInvocationError(
                    f"Expected {len(texts)} embeddings, received {len(all_vectors)}."
                )
            return all_vectors
        except EmbeddingConfigurationError:
            raise
        except Exception as exc:
            logger.error("Gemini embedding error: %s", exc)
            raise EmbeddingInvocationError(f"Embedding generation failed: {exc}") from exc

    def _embed_openai(self, texts: Sequence[str]) -> List[List[float]]:
        try:
            from openai import OpenAI

            kwargs = {"api_key": self.settings.llm_api_key}
            if self.settings.llm_base_url:
                kwargs["base_url"] = self.settings.llm_base_url
            client = OpenAI(**kwargs)

            all_vectors: List[List[float]] = []
            for i in range(0, len(texts), 50):
                batch = list(texts[i : i + 50])
                resp = client.embeddings.create(
                    model=self.settings.embedding_model,
                    input=batch,
                    dimensions=self.settings.embedding_dimension,
                )
                for item in resp.data:
                    all_vectors.append(list(item.embedding))
            return all_vectors
        except EmbeddingConfigurationError:
            raise
        except Exception as exc:
            logger.error("OpenAI embedding error: %s", exc)
            raise EmbeddingInvocationError(f"Embedding generation failed: {exc}") from exc
