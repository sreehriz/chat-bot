"""
LLM client abstraction and conversational assistant orchestration for CampusMate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, List, Optional, Sequence

from chatbot.prompts import (
    UNAVAILABLE_FALLBACK_MESSAGE,
    build_system_prompt,
    format_conversation_history,
    format_retrieved_context,
)
from config.settings import Settings, get_settings
from utils.helpers import get_logger
from utils.rate_limiter import RateLimiter
from utils.validation import validate_user_query

logger = get_logger("campusmate.assistant")


class LLMConfigurationError(RuntimeError):
    """Raised when the LLM provider or API key is missing/invalid."""


class LLMInvocationError(RuntimeError):
    """Raised when an upstream LLM API request fails."""


@dataclass
class SourceCitation:
    """Structured attribution for a retrieved FAQ or document chunk."""

    source_type: str  # "document" or "faq"
    title: str
    page_number: Optional[int] = None
    document_id: Optional[str] = None
    similarity: Optional[float] = None

    def format_label(self) -> str:
        if self.source_type == "faq":
            return f"Official FAQ: {self.title}"
        page_part = f" (p. {self.page_number})" if self.page_number else ""
        return f"{self.title}{page_part}"


@dataclass
class AssistantResponse:
    """Structured output from CampusMateAssistant.generate_reply."""

    answer: str
    sources: List[SourceCitation] = field(default_factory=list)
    is_answered: bool = True
    error: Optional[str] = None
    latency_ms: int = 0
    category: str = "General"


class LLMClient:
    """Unified wrapper supporting Google Gemini and OpenAI-compatible chat models."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def generate_chat_completion(
        self,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> str:
        """Send a chat completion request to the configured LLM provider."""
        if not self.settings.is_llm_configured:
            raise LLMConfigurationError(
                "LLM_API_KEY is not configured. Please add a valid API key to `.env`."
            )

        provider = self.settings.llm_provider
        if provider == "gemini":
            return self._call_gemini(system_prompt, messages, temperature, max_tokens)
        if provider in {"openai", "openai_compatible"}:
            return self._call_openai(system_prompt, messages, temperature, max_tokens)

        raise LLMConfigurationError(
            f"Unsupported LLM_PROVIDER '{provider}'. Expected 'gemini', 'openai', "
            "or 'openai_compatible'."
        )

    def _call_gemini(
        self,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.settings.llm_api_key)
            contents: list[types.Content] = []
            for msg in messages:
                role = "model" if msg["role"] == "assistant" else "user"
                contents.append(
                    types.Content(
                        role=role,
                        parts=[types.Part.from_text(text=msg["content"])],
                    )
                )

            config = types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
                max_output_tokens=max_tokens,
            )
            response = client.models.generate_content(
                model=self.settings.llm_model,
                contents=contents,
                config=config,
            )
            text = (getattr(response, "text", None) or "").strip()
            if not text:
                raise LLMInvocationError("Gemini returned an empty response.")
            return text
        except LLMConfigurationError:
            raise
        except Exception as exc:
            logger.error("Gemini API error: %s", exc)
            raise LLMInvocationError(f"LLM API request failed: {exc}") from exc

    def _call_openai(
        self,
        system_prompt: str,
        messages: Sequence[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> str:
        try:
            from openai import OpenAI

            client_kwargs: dict[str, Any] = {"api_key": self.settings.llm_api_key}
            if self.settings.llm_base_url:
                client_kwargs["base_url"] = self.settings.llm_base_url

            client = OpenAI(**client_kwargs)
            payload = [{"role": "system", "content": system_prompt}, *messages]
            response = client.chat.completions.create(
                model=self.settings.llm_model,
                messages=payload,  # type: ignore[arg-type]
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = (response.choices[0].message.content or "").strip()
            if not text:
                raise LLMInvocationError("OpenAI API returned an empty response.")
            return text
        except LLMConfigurationError:
            raise
        except Exception as exc:
            logger.error("OpenAI-compatible API error: %s", exc)
            raise LLMInvocationError(f"LLM API request failed: {exc}") from exc


class CampusMateAssistant:
    """High-level conversational assistant combining validation, rate limiting, and LLM."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm_client: LLMClient | None = None,
        rate_limiter: RateLimiter | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_client = llm_client or LLMClient(self.settings)
        self.rate_limiter = rate_limiter or RateLimiter(
            max_requests=self.settings.rate_limit_requests_per_minute,
            window_seconds=60,
        )

    def generate_reply(
        self,
        user_query: str,
        history: Sequence[dict] | None = None,
        retrieved_chunks: Sequence[dict] | None = None,
        retrieved_faqs: Sequence[dict] | None = None,
        session_key: str = "anonymous",
        require_context: bool = True,
    ) -> AssistantResponse:
        """
        Validate input, enforce rate limits, assemble grounded context, and call LLM.
        """
        start_time = time.perf_counter()

        is_valid, cleaned_query, validation_error = validate_user_query(user_query)
        if not is_valid:
            return AssistantResponse(
                answer=validation_error,
                is_answered=False,
                error=validation_error,
            )

        allowed, retry_after = self.rate_limiter.check_and_consume(session_key)
        if not allowed:
            rate_msg = (
                f"You are sending messages too quickly. Please wait {retry_after} "
                "seconds before trying again."
            )
            return AssistantResponse(
                answer=rate_msg,
                is_answered=False,
                error="rate_limited",
            )

        citations = self._build_citations(retrieved_chunks, retrieved_faqs)
        has_context = bool(retrieved_chunks or retrieved_faqs)

        if require_context and not has_context and not self._is_conversational_followup(
            cleaned_query, history
        ):
            elapsed = int((time.perf_counter() - start_time) * 1000)
            return AssistantResponse(
                answer=UNAVAILABLE_FALLBACK_MESSAGE,
                sources=[],
                is_answered=False,
                latency_ms=elapsed,
                category=self._infer_category(cleaned_query),
            )

        system_prompt = build_system_prompt(
            self.settings.college_name,
            self.settings.college_location,
        )
        normalized_history = format_conversation_history(history)
        context_block = format_retrieved_context(retrieved_chunks, retrieved_faqs)
        user_prompt = (
            f"{context_block}\n\n"
            f"Student Question: {cleaned_query}\n\n"
            "Instructions: Answer using ONLY the verified context above (or prior "
            "verified assistant turns in this conversation for follow-up questions). "
            "Include clear source citations where available."
        )
        messages = [*normalized_history, {"role": "user", "content": user_prompt}]

        try:
            answer = self.llm_client.generate_chat_completion(
                system_prompt=system_prompt,
                messages=messages,
            )
            elapsed = int((time.perf_counter() - start_time) * 1000)
            answered_flag = not self._looks_unanswered(answer)
            return AssistantResponse(
                answer=answer,
                sources=citations if answered_flag else [],
                is_answered=answered_flag,
                latency_ms=elapsed,
                category=self._infer_category(cleaned_query),
            )
        except LLMConfigurationError as exc:
            elapsed = int((time.perf_counter() - start_time) * 1000)
            return AssistantResponse(
                answer=(
                    "AI chat is not configured yet because `LLM_API_KEY` is missing. "
                    "Please ask an administrator to configure the API key in `.env`."
                ),
                is_answered=False,
                error=str(exc),
                latency_ms=elapsed,
            )
        except LLMInvocationError as exc:
            elapsed = int((time.perf_counter() - start_time) * 1000)
            return AssistantResponse(
                answer=(
                    "I encountered a temporary issue reaching the AI service. "
                    "Please try again in a moment."
                ),
                is_answered=False,
                error=str(exc),
                latency_ms=elapsed,
            )

    @staticmethod
    def _build_citations(
        chunks: Sequence[dict] | None,
        faqs: Sequence[dict] | None,
    ) -> List[SourceCitation]:
        citations: List[SourceCitation] = []
        seen: set[tuple[str, str, Optional[int]]] = set()

        for faq in faqs or ():
            title = str(faq.get("question", "FAQ")).strip()
            key = ("faq", title, None)
            if key not in seen:
                seen.add(key)
                citations.append(SourceCitation(source_type="faq", title=title))

        for chunk in chunks or ():
            title = str(
                chunk.get("document_title")
                or chunk.get("file_name")
                or "Official Document"
            ).strip()
            page = chunk.get("page_number")
            doc_id = chunk.get("document_id")
            sim = chunk.get("similarity")
            key = ("document", title, page)
            if key not in seen:
                seen.add(key)
                citations.append(
                    SourceCitation(
                        source_type="document",
                        title=title,
                        page_number=page,
                        document_id=str(doc_id) if doc_id else None,
                        similarity=float(sim) if isinstance(sim, (int, float)) else None,
                    )
                )
        return citations

    @staticmethod
    def _is_conversational_followup(
        query: str, history: Sequence[dict] | None
    ) -> bool:
        """Allow short follow-ups if there is prior conversation history."""
        if not history:
            return False
        prior_assistant_turns = [
            m for m in history if str(m.get("role", "")).lower() == "assistant"
        ]
        # More than just the initial welcome message
        if len(prior_assistant_turns) <= 1:
            return False
        q_lower = query.lower()
        followup_markers = (
            "what if",
            "what about",
            "how about",
            "explain",
            "more",
            "it",
            "that",
            "those",
            "they",
            "them",
            "can i",
            "condonation",
            "exception",
        )
        return len(query.split()) <= 12 or any(m in q_lower for m in followup_markers)

    @staticmethod
    def _looks_unanswered(answer: str) -> bool:
        lower = answer.lower()
        markers = (
            "could not find verified information",
            "information is not available",
            "not available in the current knowledge base",
            "no verified documents",
            "unable to find",
            "do not have information",
        )
        return any(m in lower for m in markers)

    @staticmethod
    def _infer_category(query: str) -> str:
        q = query.lower()
        mapping = (
            ("Attendance", ("attendance", "absent", "shortage", "condonation", "leave")),
            ("Examinations", ("exam", "internal", "ia ", "cia", "vtu", "marks", "result", "timetable")),
            ("Fees", ("fee", "fees", "payment", "tuition", "challan", "scholarship")),
            ("Admissions", ("admission", "kcet", "comedk", "apply", "eligibility", "intake")),
            ("Library", ("library", "book", "journal", "reading room", "borrow")),
            ("Hostel", ("hostel", "mess", "room", "warden", "accommodation")),
            ("Placements", ("placement", "internship", "recruit", "package", "company", "career")),
            ("Departments", ("department", "cse", "ise", "ece", "eee", "mech", "civil", "aiml", "faculty", "hod")),
            ("Events", ("event", "fest", "tiara", "club", "nss", "sports", "cultural")),
        )
        for category, keywords in mapping:
            if any(kw in q for kw in keywords):
                return category
        return "General"
