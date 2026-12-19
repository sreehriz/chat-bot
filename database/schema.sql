-- ============================================================================
-- CampusMate Database Schema (Supabase PostgreSQL + pgvector)
-- College: St Joseph Engineering College, Vamanjoor, Mangaluru, Karnataka, India
-- ============================================================================

-- 1. Extensions
CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Private Schema & Admin Helper (prevents RLS recursion & public exposure)
CREATE SCHEMA IF NOT EXISTS private;
REVOKE ALL ON SCHEMA private FROM PUBLIC;

-- 3. Profiles Table
CREATE TABLE IF NOT EXISTS public.profiles (
    id UUID PRIMARY KEY REFERENCES auth.users(id) ON DELETE CASCADE,
    email TEXT NOT NULL UNIQUE,
    full_name TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL DEFAULT 'student' CHECK (role IN ('student', 'admin')),
    department TEXT DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_profiles_role ON public.profiles(role);

CREATE OR REPLACE FUNCTION private.is_admin()
RETURNS BOOLEAN
LANGUAGE plpgsql
STABLE
SECURITY DEFINER
SET search_path = ''
AS $$
DECLARE
    uid UUID;
BEGIN
    uid := (SELECT auth.uid());
    IF uid IS NULL THEN
        RETURN FALSE;
    END IF;
    RETURN EXISTS (
        SELECT 1
        FROM public.profiles
        WHERE id = uid AND role = 'admin'
    );
END;
$$;

REVOKE ALL ON FUNCTION private.is_admin() FROM PUBLIC;
GRANT EXECUTE ON FUNCTION private.is_admin() TO authenticated;

-- Updated_at trigger helper
CREATE OR REPLACE FUNCTION public.set_updated_at()
RETURNS TRIGGER
LANGUAGE plpgsql
SET search_path = ''
AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$;

-- Automatically provision a student profile when a user signs up.
-- Role always defaults to 'student'; admin promotion happens server-side or via SQL.
CREATE OR REPLACE FUNCTION public.handle_new_user()
RETURNS TRIGGER
LANGUAGE plpgsql
SECURITY DEFINER
SET search_path = ''
AS $$
BEGIN
    INSERT INTO public.profiles (id, email, full_name, role)
    VALUES (
        NEW.id,
        COALESCE(NEW.email, ''),
        COALESCE(NEW.raw_user_meta_data ->> 'full_name', ''),
        'student'
    )
    ON CONFLICT (id) DO NOTHING;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS on_auth_user_created ON auth.users;
CREATE TRIGGER on_auth_user_created
    AFTER INSERT ON auth.users
    FOR EACH ROW EXECUTE FUNCTION public.handle_new_user();

DROP TRIGGER IF EXISTS trg_profiles_updated_at ON public.profiles;
CREATE TRIGGER trg_profiles_updated_at
    BEFORE UPDATE ON public.profiles
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- 4. Conversations Table
CREATE TABLE IF NOT EXISTS public.conversations (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    title TEXT NOT NULL DEFAULT 'New Conversation',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
    ON public.conversations(user_id, updated_at DESC);

DROP TRIGGER IF EXISTS trg_conversations_updated_at ON public.conversations;
CREATE TRIGGER trg_conversations_updated_at
    BEFORE UPDATE ON public.conversations
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- 5. Messages Table
CREATE TABLE IF NOT EXISTS public.messages (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES public.conversations(id) ON DELETE CASCADE,
    user_id UUID NOT NULL REFERENCES auth.users(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    sources JSONB NOT NULL DEFAULT '[]'::jsonb,
    is_answered BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_messages_conversation_created
    ON public.messages(conversation_id, created_at ASC);
CREATE INDEX IF NOT EXISTS idx_messages_user_id
    ON public.messages(user_id);

-- 6. Documents Table
CREATE TABLE IF NOT EXISTS public.documents (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title TEXT NOT NULL,
    file_name TEXT NOT NULL,
    file_type TEXT NOT NULL,
    file_size_bytes BIGINT NOT NULL CHECK (file_size_bytes > 0),
    content_hash TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL DEFAULT 'General',
    department TEXT DEFAULT '',
    total_pages INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')),
    uploaded_by UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_documents_status_created
    ON public.documents(status, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_documents_category
    ON public.documents(category);

DROP TRIGGER IF EXISTS trg_documents_updated_at ON public.documents;
CREATE TRIGGER trg_documents_updated_at
    BEFORE UPDATE ON public.documents
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- 7. Document Chunks Table (pgvector)
CREATE TABLE IF NOT EXISTS public.document_chunks (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    document_id UUID NOT NULL REFERENCES public.documents(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    page_number INTEGER,
    content TEXT NOT NULL,
    token_estimate INTEGER NOT NULL DEFAULT 0,
    embedding VECTOR(1536) NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_document_chunks_doc_id
    ON public.document_chunks(document_id);

CREATE INDEX IF NOT EXISTS idx_document_chunks_embedding_hnsw
    ON public.document_chunks USING hnsw (embedding vector_cosine_ops);

-- 8. FAQs Table
CREATE TABLE IF NOT EXISTS public.faqs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'General',
    department TEXT DEFAULT '',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_by UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_faqs_active_category
    ON public.faqs(is_active, category);

DROP TRIGGER IF EXISTS trg_faqs_updated_at ON public.faqs;
CREATE TRIGGER trg_faqs_updated_at
    BEFORE UPDATE ON public.faqs
    FOR EACH ROW EXECUTE FUNCTION public.set_updated_at();

-- 9. Feedback Table
CREATE TABLE IF NOT EXISTS public.feedback (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    message_id UUID REFERENCES public.messages(id) ON DELETE SET NULL,
    conversation_id UUID REFERENCES public.conversations(id) ON DELETE SET NULL,
    user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    rating TEXT NOT NULL CHECK (rating IN ('helpful', 'not_helpful')),
    comment TEXT DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_feedback_rating_created
    ON public.feedback(rating, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_feedback_user_id
    ON public.feedback(user_id);

-- 10. Query Logs Table (Analytics & Unanswered Questions)
CREATE TABLE IF NOT EXISTS public.query_logs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id UUID REFERENCES auth.users(id) ON DELETE SET NULL,
    conversation_id UUID REFERENCES public.conversations(id) ON DELETE SET NULL,
    query_text TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'General',
    is_answered BOOLEAN NOT NULL DEFAULT TRUE,
    matched_document_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    matched_faq_ids JSONB NOT NULL DEFAULT '[]'::jsonb,
    latency_ms INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created
    ON public.query_logs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_unanswered
    ON public.query_logs(is_answered, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_query_logs_category
    ON public.query_logs(category);

-- ============================================================================
-- 11. Semantic Search & FAQ RPC Functions (SECURITY INVOKER)
-- ============================================================================

CREATE OR REPLACE FUNCTION public.match_document_chunks(
    query_embedding VECTOR(1536),
    match_threshold FLOAT DEFAULT 0.35,
    match_count INT DEFAULT 5
)
RETURNS TABLE (
    id UUID,
    document_id UUID,
    document_title TEXT,
    file_name TEXT,
    category TEXT,
    chunk_index INTEGER,
    page_number INTEGER,
    content TEXT,
    similarity FLOAT
)
LANGUAGE sql
STABLE
SECURITY INVOKER
SET search_path = ''
AS $$
    SELECT
        dc.id,
        dc.document_id,
        d.title AS document_title,
        d.file_name,
        d.category,
        dc.chunk_index,
        dc.page_number,
        dc.content,
        (1 - (dc.embedding <=> query_embedding))::FLOAT AS similarity
    FROM public.document_chunks dc
    INNER JOIN public.documents d ON d.id = dc.document_id
    WHERE d.status = 'active'
      AND (1 - (dc.embedding <=> query_embedding)) >= match_threshold
    ORDER BY dc.embedding <=> query_embedding
    LIMIT GREATEST(1, LEAST(match_count, 20));
$$;

-- ============================================================================
-- 12. Row Level Security (RLS) Policies
-- ============================================================================

ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.conversations ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.documents ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.document_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.faqs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.feedback ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.query_logs ENABLE ROW LEVEL SECURITY;

-- Profiles Policies
DROP POLICY IF EXISTS "Users can view own profile" ON public.profiles;
CREATE POLICY "Users can view own profile"
    ON public.profiles FOR SELECT
    TO authenticated
    USING ((SELECT auth.uid()) = id OR private.is_admin());

DROP POLICY IF EXISTS "Users can update own profile name/department" ON public.profiles;
CREATE POLICY "Users can update own profile name/department"
    ON public.profiles FOR UPDATE
    TO authenticated
    USING ((SELECT auth.uid()) = id)
    WITH CHECK (
        (SELECT auth.uid()) = id
        AND role = (SELECT p.role FROM public.profiles p WHERE p.id = (SELECT auth.uid()))
    );

-- Conversations Policies
DROP POLICY IF EXISTS "Users manage own conversations" ON public.conversations;
CREATE POLICY "Users manage own conversations"
    ON public.conversations FOR SELECT
    TO authenticated
    USING ((SELECT auth.uid()) = user_id OR private.is_admin());

DROP POLICY IF EXISTS "Users create own conversations" ON public.conversations;
CREATE POLICY "Users create own conversations"
    ON public.conversations FOR INSERT
    TO authenticated
    WITH CHECK ((SELECT auth.uid()) = user_id);

DROP POLICY IF EXISTS "Users update own conversations" ON public.conversations;
CREATE POLICY "Users update own conversations"
    ON public.conversations FOR UPDATE
    TO authenticated
    USING ((SELECT auth.uid()) = user_id)
    WITH CHECK ((SELECT auth.uid()) = user_id);

DROP POLICY IF EXISTS "Users delete own conversations" ON public.conversations;
CREATE POLICY "Users delete own conversations"
    ON public.conversations FOR DELETE
    TO authenticated
    USING ((SELECT auth.uid()) = user_id OR private.is_admin());

-- Messages Policies
DROP POLICY IF EXISTS "Users view own messages" ON public.messages;
CREATE POLICY "Users view own messages"
    ON public.messages FOR SELECT
    TO authenticated
    USING ((SELECT auth.uid()) = user_id OR private.is_admin());

DROP POLICY IF EXISTS "Users insert own messages" ON public.messages;
CREATE POLICY "Users insert own messages"
    ON public.messages FOR INSERT
    TO authenticated
    WITH CHECK (
        (SELECT auth.uid()) = user_id
        AND EXISTS (
            SELECT 1 FROM public.conversations c
            WHERE c.id = conversation_id AND c.user_id = (SELECT auth.uid())
        )
    );

-- Documents Policies (Readable active docs for students/anon; writable ONLY by admins)
DROP POLICY IF EXISTS "Active documents are readable" ON public.documents;
CREATE POLICY "Active documents are readable"
    ON public.documents FOR SELECT
    TO anon, authenticated
    USING (status = 'active' OR private.is_admin());

DROP POLICY IF EXISTS "Admins insert documents" ON public.documents;
CREATE POLICY "Admins insert documents"
    ON public.documents FOR INSERT
    TO authenticated
    WITH CHECK (private.is_admin());

DROP POLICY IF EXISTS "Admins update documents" ON public.documents;
CREATE POLICY "Admins update documents"
    ON public.documents FOR UPDATE
    TO authenticated
    USING (private.is_admin())
    WITH CHECK (private.is_admin());

DROP POLICY IF EXISTS "Admins delete documents" ON public.documents;
CREATE POLICY "Admins delete documents"
    ON public.documents FOR DELETE
    TO authenticated
    USING (private.is_admin());

-- Document Chunks Policies
DROP POLICY IF EXISTS "Active chunks are readable" ON public.document_chunks;
CREATE POLICY "Active chunks are readable"
    ON public.document_chunks FOR SELECT
    TO anon, authenticated
    USING (
        EXISTS (
            SELECT 1 FROM public.documents d
            WHERE d.id = document_id AND (d.status = 'active' OR private.is_admin())
        )
    );

DROP POLICY IF EXISTS "Admins insert chunks" ON public.document_chunks;
CREATE POLICY "Admins insert chunks"
    ON public.document_chunks FOR INSERT
    TO authenticated
    WITH CHECK (private.is_admin());

DROP POLICY IF EXISTS "Admins delete chunks" ON public.document_chunks;
CREATE POLICY "Admins delete chunks"
    ON public.document_chunks FOR DELETE
    TO authenticated
    USING (private.is_admin());

-- FAQs Policies
DROP POLICY IF EXISTS "Active FAQs are readable" ON public.faqs;
CREATE POLICY "Active FAQs are readable"
    ON public.faqs FOR SELECT
    TO anon, authenticated
    USING (is_active = TRUE OR private.is_admin());

DROP POLICY IF EXISTS "Admins insert FAQs" ON public.faqs;
CREATE POLICY "Admins insert FAQs"
    ON public.faqs FOR INSERT
    TO authenticated
    WITH CHECK (private.is_admin());

DROP POLICY IF EXISTS "Admins update FAQs" ON public.faqs;
CREATE POLICY "Admins update FAQs"
    ON public.faqs FOR UPDATE
    TO authenticated
    USING (private.is_admin())
    WITH CHECK (private.is_admin());

DROP POLICY IF EXISTS "Admins delete FAQs" ON public.faqs;
CREATE POLICY "Admins delete FAQs"
    ON public.faqs FOR DELETE
    TO authenticated
    USING (private.is_admin());

-- Feedback Policies
DROP POLICY IF EXISTS "Users read own feedback and admins read all" ON public.feedback;
CREATE POLICY "Users read own feedback and admins read all"
    ON public.feedback FOR SELECT
    TO authenticated
    USING ((SELECT auth.uid()) = user_id OR private.is_admin());

DROP POLICY IF EXISTS "Authenticated users submit own feedback" ON public.feedback;
CREATE POLICY "Authenticated users submit own feedback"
    ON public.feedback FOR INSERT
    TO authenticated
    WITH CHECK ((SELECT auth.uid()) = user_id);

-- Query Logs Policies
DROP POLICY IF EXISTS "Admins read query logs and users read own" ON public.query_logs;
CREATE POLICY "Admins read query logs and users read own"
    ON public.query_logs FOR SELECT
    TO authenticated
    USING ((SELECT auth.uid()) = user_id OR private.is_admin());

DROP POLICY IF EXISTS "Authenticated users insert own query logs" ON public.query_logs;
CREATE POLICY "Authenticated users insert own query logs"
    ON public.query_logs FOR INSERT
    TO authenticated
    WITH CHECK ((SELECT auth.uid()) = user_id);
