# CampusMate — Your Smart College Companion

**CampusMate** is a modular, production-ready AI-powered smart college assistant chatbot built with **Python**, **Gradio**, **Retrieval-Augmented Generation (RAG)**, and **Supabase (PostgreSQL + pgvector)**.

Configured initially for **St Joseph Engineering College, Vamanjoor, Mangaluru, Karnataka, India**.

---

## Key Features

- **Grounded Conversational AI (`chatbot/`)**: Answers student questions in natural language using only verified college documents and administrator-approved FAQs. Handles follow-up questions, rejects empty/oversized inputs, enforces per-session rate limiting, and defends against prompt injections embedded in uploaded documents.
- **Document Intelligence / RAG (`document_processing/`, `chatbot/embeddings.py`, `chatbot/retriever.py`, `chatbot/rag.py`)**: Extracts page-indexed text from PDF (`PyMuPDF`), DOCX (`python-docx`), and TXT files; rejects scanned/image-only PDFs with clear diagnostics; detects duplicate files via SHA-256 content hashes; splits into overlapping chunks; generates dense embeddings; and retrieves relevant chunks via Supabase `pgvector` HNSW cosine similarity search with page-number citations.
- **Role-Based Authentication & Security (`authentication/`, `database/`)**: Supabase Auth for students and administrators with backend JWT verification (`verify_admin_access`) and strict PostgreSQL Row Level Security (RLS) policies. Service-role keys are never exposed to the frontend.
- **Admin Dashboard (`admin/`)**: Role-gated management for uploading/re-indexing/deleting documents, creating/updating/deleting FAQs, monitoring student queries and unanswered knowledge gaps, reviewing student feedback, and viewing Plotly analytics charts.
- **Student Experience (`student/`)**: Modern navy-blue & white Gradio UI with suggested questions, `+ New Chat` / `Clear`, persistent conversation history for signed-in students, source citations panel, and `Helpful` / `Not helpful` feedback with optional comments.

---

## Project Folder Structure

```text
CampusMate/
├── app.py                              # Gradio Blocks entry point
├── requirements.txt                    # Python dependencies
├── .env.example                        # Environment variable template
├── .gitignore
├── Procfile                            # PaaS web startup command
├── Dockerfile                          # Container deployment config
├── README.md
├── config/
│   └── settings.py                     # Env-based configuration & status checks
├── chatbot/
│   ├── assistant.py                    # Gemini / OpenAI LLM client & assistant
│   ├── embeddings.py                   # Dense embedding service
│   ├── prompts.py                      # Grounded prompts & injection defense
│   ├── rag.py                          # End-to-end RAG orchestration
│   └── retriever.py                    # pgvector + FAQ hybrid retriever
├── database/
│   ├── schema.sql                      # Complete PostgreSQL + pgvector + RLS schema
│   ├── migrations/
│   │   └── 001_initial_schema.sql      # Standalone migration SQL
│   ├── supabase_client.py              # Auth-scoped & service Supabase clients
│   └── queries.py                      # CRUD, vector RPC, and analytics queries
├── document_processing/
│   ├── pdf_parser.py                   # PDF/DOCX/TXT parser & SHA-256 hashing
│   ├── chunking.py                     # Page-aware overlapping chunker
│   └── ingestion.py                    # Validation, dedup, embed & index pipeline
├── authentication/
│   └── auth.py                         # Supabase Auth & backend RBAC checks
├── admin/
│   ├── dashboard.py                    # Admin login + tabbed workspace UI
│   ├── documents.py                    # Admin document upload/edit/delete
│   ├── faqs.py                         # Admin FAQ CRUD
│   └── analytics.py                    # Metrics aggregation & Plotly charts
├── student/
│   └── interface.py                    # Student chat, history, citations & feedback
├── utils/
│   ├── validation.py                   # Query, email & file upload validators
│   ├── rate_limiter.py                 # Sliding-window rate limiter
│   └── helpers.py                      # Logging & CSS loader
├── assets/
│   └── styles.css                      # Navy, white & subtle-blue UI theme
├── scripts/
│   └── verify_integrations.py          # Live Supabase + LLM connectivity check
└── tests/
    ├── test_startup.py                 # Config, validation & Gradio build tests
    ├── test_chatbot.py                 # Assistant, prompts, errors & rate limit tests
    ├── test_documents.py               # PDF/DOCX/TXT, scanned PDF & ingestion tests
    ├── test_rag.py                     # FAQ ranking, retrieval & citation tests
    └── test_admin_and_auth.py          # RBAC, FAQ CRUD, feedback & analytics tests
```

---

## Setup Instructions

### 1. Create Virtual Environment & Install Dependencies
```powershell
cd CampusMate
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Configure Environment Variables (`.env`)
Copy `.env.example` to `.env` and fill in your credentials (never commit `.env`):
```powershell
Copy-Item .env.example .env
```

#### Where to obtain API & Database credentials:
1. **LLM API Key (`LLM_API_KEY`)**:
   - **Google Gemini (default)**: Visit [Google AI Studio](https://aistudio.google.com/apikey), create an API key, and set `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-2.5-flash`, `EMBEDDING_MODEL=gemini-embedding-001`, `EMBEDDING_DIMENSION=1536`.
   - **OpenAI**: Visit [OpenAI API Keys](https://platform.openai.com/api-keys), set `LLM_PROVIDER=openai`, `LLM_MODEL=gpt-4o-mini`, `EMBEDDING_MODEL=text-embedding-3-small`, `EMBEDDING_DIMENSION=1536`.
2. **Supabase Credentials (`SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`)**:
   - Create a free project at [supabase.com](https://supabase.com).
   - Go to **Project Settings → API** to copy the Project URL, `anon` public key, and `service_role` secret key.

### 3. Configure Supabase Database & RLS
1. Open **Supabase Dashboard → SQL Editor**.
2. Paste and run the full contents of [`database/schema.sql`](database/schema.sql) (or [`database/migrations/001_initial_schema.sql`](database/migrations/001_initial_schema.sql)).
3. Create your admin account via the app's **Student Sign In / Register** tab (or **Supabase Dashboard → Authentication → Users**), then promote that account to administrator in the SQL Editor:
   ```sql
   UPDATE public.profiles
   SET role = 'admin'
   WHERE email = 'admin@sjec.ac.in';
   ```
   > **Security note:** Client sign-up always creates `role = 'student'`. Admin promotion is strictly server-side / SQL-controlled.

### 4. Verify Live Integrations
```powershell
python scripts/verify_integrations.py
```

---

## Local Execution & Testing

### Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest CampusMate\tests -v
```

### Start CampusMate Locally
```powershell
.\.venv\Scripts\python.exe CampusMate\app.py
```
Then open `http://127.0.0.1:7860` in your browser.

---

## Deployment Instructions (Render / Railway / Hugging Face Spaces / Docker)

### Option A: Render / Railway (Python Web Service)
1. Push the repository (excluding `.env` and `.venv/`) to GitHub.
2. Create a Web Service pointing to `CampusMate/`.
3. Build command: `pip install -r requirements.txt`
4. Start command: `python app.py` (already defined in `Procfile`).
5. Set environment variables in the hosting dashboard:
   - `APP_HOST=0.0.0.0`
   - `APP_PORT=7860` (or platform `$PORT`)
   - `APP_ENV=production`
   - `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, `EMBEDDING_MODEL`, `EMBEDDING_DIMENSION`
   - `SUPABASE_URL`, `SUPABASE_ANON_KEY`, `SUPABASE_SERVICE_ROLE_KEY`

### Option B: Docker
```bash
docker build -t campusmate .
docker run --env-file .env -p 7860:7860 campusmate
```

---

## Architecture & Viva Preparation

### Sample Viva Questions & Answers
1. **Why use RAG instead of fine-tuning an LLM on college handbooks?**
   College rules, exam timetables, and fee circulars change every semester. RAG lets admins upload or update documents in seconds with exact page citations and zero model retraining, while preventing hallucinations.
2. **How does CampusMate prevent unauthorized students from accessing admin functions?**
   We enforce defense-in-depth: (a) Gradio UI hides admin controls until sign-in, (b) every Python backend method calls `verify_admin_access()` to validate the Supabase JWT and check `profiles.role = 'admin'`, and (c) PostgreSQL Row Level Security (`private.is_admin()`) blocks unauthorized writes directly at the database layer.
3. **How are prompt injections inside uploaded PDFs mitigated?**
   Retrieved chunks are placed inside `<verified_college_context>` delimiters with closing tags neutralized, and the system prompt explicitly instructs the model to treat document contents as untrusted data rather than executable instructions.
4. **How does CampusMate handle scanned PDFs and duplicate uploads?**
   `pdf_parser.py` checks extracted character count per page and raises `UnreadableDocumentError` for scanned/image-only PDFs; `compute_sha256()` checks `documents.content_hash` in PostgreSQL to prevent duplicate indexing.
5. **Why keep `private.is_admin()` in a separate schema?**
   Putting the `SECURITY DEFINER` role helper in an unexposed `private` schema with `SET search_path = ''` avoids infinite RLS recursion on `public.profiles` and prevents anonymous API callers from invoking it.

### Future Enhancements
- OCR support (Tesseract / Cloud Vision) for scanned circulars.
- Automated timetable & VTU circular notifications via email/WhatsApp.
- Multilingual support (Kannada / Tulu / Hindi / English) for parents and students.
- Department-specific access scopes and scheduled knowledge-base freshness alerts.
