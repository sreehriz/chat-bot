"""
Live integration verification helper for CampusMate.
Run after filling in `.env` and applying `database/schema.sql` to Supabase.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chatbot.assistant import LLMClient
from chatbot.embeddings import EmbeddingService
from config.settings import get_settings
from database.supabase_client import get_anon_client


def main() -> int:
    cfg = get_settings()
    print(f"Checking integrations for {cfg.app_name} ({cfg.college_name})...")

    missing = cfg.missing_integrations()
    if missing:
        print("MISSING CONFIG:", ", ".join(missing))
        return 1

    # 1. Verify Supabase connectivity & schema tables
    try:
        client = get_anon_client(cfg)
        client.table("faqs").select("id").limit(1).execute()
        client.table("documents").select("id").limit(1).execute()
        print("[OK] Supabase connection & public tables reachable.")
    except Exception as exc:
        print(f"[FAIL] Supabase check failed: {exc}")
        return 1

    # 2. Verify LLM chat completion
    try:
        llm = LLMClient(cfg)
        reply = llm.generate_chat_completion(
            system_prompt="Reply with the exact word READY.",
            messages=[{"role": "user", "content": "Status check"}],
            max_tokens=16,
        )
        print(f"[OK] LLM chat response: {reply[:60]}")
    except Exception as exc:
        print(f"[FAIL] LLM chat check failed: {exc}")
        return 1

    # 3. Verify Embeddings
    try:
        embedder = EmbeddingService(cfg)
        vec = embedder.embed_query("attendance policy")
        print(f"[OK] Embedding generated (dimension={len(vec)}).")
    except Exception as exc:
        print(f"[FAIL] Embedding check failed: {exc}")
        return 1

    print("All live integrations verified successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
