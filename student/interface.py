"""
Student-facing Gradio chat interface for CampusMate.

Includes RAG-powered Q&A, source references, optional student authentication for
persistent conversation history, suggested questions, and response feedback.
"""

from __future__ import annotations

import uuid
from typing import Dict, List, Optional, Tuple

import gradio as gr

from authentication.auth import AuthService, UserSession
from chatbot.assistant import SourceCitation
from chatbot.rag import CampusMateRAG
from config.settings import Settings
from database.queries import DatabaseRepository

SUGGESTED_QUESTIONS: Tuple[str, ...] = (
    "What is the attendance requirement?",
    "When are the internal examinations?",
    "How can I contact my department?",
    "What are the library timings?",
    "What is the admission procedure?",
    "Tell me about placement opportunities.",
)


def _initial_welcome_messages(settings: Settings) -> List[dict]:
    """Build the initial greeting message shown in a fresh chat session."""
    welcome_text = (
        f"Hello! I am **{settings.app_name}**, {settings.app_tagline} for "
        f"**{settings.college_name}**, {settings.college_location}.\n\n"
        "Ask me anything about college regulations, attendance, exams, fees, "
        "library timings, hostels, departments, admissions, or placements. "
        "All policy answers are grounded strictly in administrator-verified "
        "documents and FAQs."
    )
    return [{"role": "assistant", "content": welcome_text}]


def _build_status_html(settings: Settings) -> str:
    """Render a compact environment readiness indicator without exposing secrets."""
    missing = settings.missing_integrations()
    if not missing:
        return (
            '<div class="cm-status-box cm-status-ok">'
            "<strong>System Online</strong><br/>"
            "LLM &amp; Supabase knowledge base configured."
            "</div>"
        )
    items = "".join(f"<li>{item}</li>" for item in missing)
    return (
        '<div class="cm-status-box cm-status-warn">'
        "<strong>Configuration Required</strong><br/>"
        "Set these in <code>.env</code> for live AI &amp; database features:"
        f"<ul style='margin:6px 0 0 18px;padding:0;'>{items}</ul>"
        "</div>"
    )


def _format_sources_markdown(sources: List[SourceCitation]) -> str:
    """Render source citations cleanly below the chat window."""
    if not sources:
        return "_No external document or FAQ references cited for the last response._"
    lines = ["**Referenced Sources:**"]
    for src in sources:
        lines.append(f"- {src.format_label()}")
    return "\n".join(lines)


def build_student_tab(
    settings: Settings, student_session_state: gr.State
) -> None:
    """Render the full Student Assistant tab inside an active Gradio Blocks context."""
    repo = DatabaseRepository(settings)
    auth_service = AuthService(settings)
    rag_pipeline = CampusMateRAG(settings=settings, repo=repo)

    # Per-browser-tab state
    session_key_state = gr.State(lambda: str(uuid.uuid4()))
    conversation_id_state = gr.State(None)
    conversations_map_state = gr.State({})
    last_qa_state = gr.State({"question": "", "answer": ""})

    with gr.Row(equal_height=False):
        # Left Sidebar: Conversations, Student Auth, System Status
        with gr.Column(scale=1, min_width=280, elem_classes=["cm-card"]):
            gr.HTML('<p class="cm-section-title">Conversations</p>')
            with gr.Row():
                new_chat_btn = gr.Button(
                    "+ New Chat",
                    variant="primary",
                    elem_classes=["cm-primary-btn"],
                )
                clear_chat_btn = gr.Button("Clear", variant="secondary")

            history_dropdown = gr.Dropdown(
                label="Saved Conversations",
                choices=[],
                value=None,
                interactive=True,
                info="Sign in below to save and resume past chats.",
            )
            load_conv_btn = gr.Button("Load Selected Chat", size="sm")

            with gr.Accordion("Student Sign In / Register", open=False):
                student_auth_status = gr.Markdown("_Guest mode (history not saved)_")
                with gr.Tabs():
                    with gr.Tab("Sign In"):
                        stu_email = gr.Textbox(
                            label="College Email",
                            placeholder="student@sjec.ac.in",
                        )
                        stu_pass = gr.Textbox(
                            label="Password", type="password"
                        )
                        stu_signin_btn = gr.Button(
                            "Sign In",
                            variant="primary",
                            elem_classes=["cm-primary-btn"],
                        )
                    with gr.Tab("Register"):
                        reg_name = gr.Textbox(label="Full Name")
                        reg_dept = gr.Textbox(
                            label="Department", placeholder="e.g., CSE"
                        )
                        reg_email = gr.Textbox(
                            label="College Email",
                            placeholder="student@sjec.ac.in",
                        )
                        reg_pass = gr.Textbox(
                            label="Password (min 8 chars)", type="password"
                        )
                        stu_signup_btn = gr.Button("Create Student Account")
                stu_signout_btn = gr.Button(
                    "Sign Out", variant="secondary", size="sm", visible=False
                )

            gr.HTML(
                '<p class="cm-section-title" style="margin-top:16px;">System Status</p>'
            )
            gr.HTML(_build_status_html(settings))

        # Main Chat Workspace
        with gr.Column(scale=3, min_width=440):
            chatbot = gr.Chatbot(
                value=_initial_welcome_messages(settings),
                label=f"{settings.app_name} Assistant",
                show_label=False,
                height=430,
                layout="bubble",
                buttons=["copy", "copy_all"],
                elem_classes=["cm-chatbot"],
            )

            notice_md = gr.Markdown(value="")

            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder=(
                        f"Ask {settings.app_name} about attendance, internal exams, "
                        "library timings, admissions, or placements..."
                    ),
                    show_label=False,
                    scale=5,
                    lines=1,
                    max_lines=4,
                    autofocus=True,
                )
                send_btn = gr.Button(
                    "Send",
                    variant="primary",
                    scale=1,
                    elem_classes=["cm-primary-btn"],
                )

            # Source References Card
            with gr.Accordion("Source References", open=True):
                sources_md = gr.Markdown(
                    "_Ask a question to view verified document and FAQ citations._"
                )

            # Feedback Card (Module F)
            with gr.Accordion("Rate Last Response", open=False):
                with gr.Row():
                    feedback_choice = gr.Radio(
                        choices=["Helpful", "Not helpful"],
                        label="Was this response helpful?",
                        value="Helpful",
                    )
                    feedback_comment = gr.Textbox(
                        label="Optional Comment",
                        placeholder="Tell us what was missing or inaccurate...",
                        lines=1,
                    )
                    submit_feedback_btn = gr.Button(
                        "Submit Feedback",
                        variant="secondary",
                    )
                feedback_status_md = gr.Markdown("")

            # Suggested Questions
            gr.HTML(
                '<p class="cm-section-title" style="margin-top:10px;">'
                "Suggested Questions</p>"
            )
            prompt_buttons: List[gr.Button] = []
            with gr.Row():
                for question in SUGGESTED_QUESTIONS[:3]:
                    prompt_buttons.append(
                        gr.Button(
                            question,
                            size="sm",
                            elem_classes=["cm-prompt-btn"],
                        )
                    )
            with gr.Row():
                for question in SUGGESTED_QUESTIONS[3:]:
                    prompt_buttons.append(
                        gr.Button(
                            question,
                            size="sm",
                            elem_classes=["cm-prompt-btn"],
                        )
                    )

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def _refresh_conversations_dropdown(
        session_dict: Optional[dict],
    ) -> Tuple[gr.update, Dict[str, str]]:
        session = UserSession.from_dict(session_dict)
        if not session or not settings.is_supabase_configured:
            return gr.update(choices=[], value=None), {}
        try:
            convs = repo.list_conversations(session.access_token, session.user_id)
            mapping: Dict[str, str] = {}
            labels: List[str] = []
            for c in convs:
                label = f"{c.get('title', 'Conversation')} ({str(c.get('id', ''))[:8]})"
                mapping[label] = str(c["id"])
                labels.append(label)
            return gr.update(choices=labels, value=labels[0] if labels else None), mapping
        except Exception:
            return gr.update(choices=[], value=None), {}

    def handle_chat(
        user_message: str,
        history: List[dict] | None,
        session_dict: Optional[dict],
        session_key: str,
        conv_id: Optional[str],
        conv_map: Dict[str, str],
    ):
        current_history = list(history or [])
        session = UserSession.from_dict(session_dict)
        active_conv_id = conv_id

        # Ensure a DB conversation exists for signed-in students
        if (
            session
            and not active_conv_id
            and settings.is_supabase_configured
            and (user_message or "").strip()
        ):
            try:
                created = repo.create_conversation(
                    session.access_token,
                    session.user_id,
                    title=user_message.strip()[:80],
                )
                active_conv_id = created.get("id")
            except Exception:
                active_conv_id = None

        response = rag_pipeline.answer_question(
            user_query=user_message,
            history=current_history,
            session_key=session.user_id if session else session_key,
            user_id=session.user_id if session else None,
            access_token=session.access_token if session else None,
            conversation_id=active_conv_id,
        )

        if response.error and not response.answer:
            return (
                user_message,
                current_history,
                f"**Notice:** {response.error}",
                "_No sources available._",
                active_conv_id,
                {"question": "", "answer": ""},
                gr.update(),
                conv_map,
                "",
            )

        # If input failed validation before reaching LLM, display notice without appending empty turn
        if response.error and response.latency_ms == 0 and response.error != "rate_limited":
            return (
                user_message,
                current_history,
                f"**Input Notice:** {response.answer}",
                "_No sources available._",
                active_conv_id,
                {"question": "", "answer": ""},
                gr.update(),
                conv_map,
                "",
            )

        current_history.append({"role": "user", "content": user_message.strip()})
        current_history.append({"role": "assistant", "content": response.answer})
        sources_text = _format_sources_markdown(response.sources)
        dropdown_update, updated_map = _refresh_conversations_dropdown(session_dict)
        return (
            "",
            current_history,
            "",
            sources_text,
            active_conv_id,
            {"question": user_message.strip(), "answer": response.answer},
            dropdown_update,
            updated_map if updated_map else conv_map,
            "",
        )

    def handle_new_chat(session_dict: Optional[dict]):
        dropdown_update, updated_map = _refresh_conversations_dropdown(session_dict)
        return (
            _initial_welcome_messages(settings),
            "",
            "",
            "_Ask a question to view verified document and FAQ citations._",
            None,
            {"question": "", "answer": ""},
            dropdown_update,
            updated_map,
            "",
        )

    def handle_load_conversation(
        selected_label: Optional[str],
        conv_map: Dict[str, str],
        session_dict: Optional[dict],
    ):
        session = UserSession.from_dict(session_dict)
        if not session or not selected_label or selected_label not in conv_map:
            return (
                gr.update(),
                "**Notice:** Select a saved conversation while signed in.",
                None,
            )
        cid = conv_map[selected_label]
        try:
            msgs = repo.get_conversation_messages(session.access_token, cid)
            loaded = [
                {"role": m["role"], "content": m["content"]}
                for m in msgs
                if m.get("role") in {"user", "assistant"}
            ]
            if not loaded:
                loaded = _initial_welcome_messages(settings)
            return loaded, "", cid
        except Exception as exc:
            return gr.update(), f"**Error loading conversation:** {exc}", None

    def handle_student_signin(email: str, password: str):
        ok, user_session, msg = auth_service.sign_in(
            email, password, require_admin=False
        )
        if not ok or not user_session:
            return None, f"**Sign-in failed:** {msg}", gr.update(visible=False), gr.update(), {}
        sdict = user_session.to_dict()
        dropdown_update, mapping = _refresh_conversations_dropdown(sdict)
        return (
            sdict,
            f"Signed in as **{user_session.email}**",
            gr.update(visible=True),
            dropdown_update,
            mapping,
        )

    def handle_student_signup(
        full_name: str, dept: str, email: str, password: str
    ):
        ok, msg = auth_service.sign_up_student(email, password, full_name, dept)
        prefix = "**Success:** " if ok else "**Error:** "
        return f"{prefix}{msg}"

    def handle_student_signout(session_dict: Optional[dict]):
        msg = auth_service.sign_out(session_dict)
        return (
            None,
            f"_{msg} (Guest mode)_",
            gr.update(visible=False),
            gr.update(choices=[], value=None),
            {},
            None,
        )

    def handle_feedback(
        choice: str,
        comment: str,
        last_qa: dict,
        session_dict: Optional[dict],
        conv_id: Optional[str],
    ):
        question = (last_qa or {}).get("question", "").strip()
        answer = (last_qa or {}).get("answer", "").strip()
        if not question or not answer:
            return "**Notice:** Ask a question first before submitting feedback.", comment

        rating = "helpful" if choice == "Helpful" else "not_helpful"
        session = UserSession.from_dict(session_dict)
        try:
            repo.submit_feedback(
                question=question,
                answer=answer,
                rating=rating,
                comment=comment,
                user_id=session.user_id if session else None,
                conversation_id=conv_id,
                access_token=session.access_token if session else None,
            )
            return "Thank you! Your feedback has been recorded.", ""
        except Exception as exc:
            return f"**Feedback notice:** {exc}", comment

    chat_inputs = [
        msg_input,
        chatbot,
        student_session_state,
        session_key_state,
        conversation_id_state,
        conversations_map_state,
    ]
    chat_outputs = [
        msg_input,
        chatbot,
        notice_md,
        sources_md,
        conversation_id_state,
        last_qa_state,
        history_dropdown,
        conversations_map_state,
        feedback_status_md,
    ]

    send_btn.click(fn=handle_chat, inputs=chat_inputs, outputs=chat_outputs)
    msg_input.submit(fn=handle_chat, inputs=chat_inputs, outputs=chat_outputs)

    for btn, question in zip(prompt_buttons, SUGGESTED_QUESTIONS):
        btn.click(
            fn=lambda hist, sdict, skey, cid, cmap, q=question: handle_chat(
                q, hist, sdict, skey, cid, cmap
            ),
            inputs=[
                chatbot,
                student_session_state,
                session_key_state,
                conversation_id_state,
                conversations_map_state,
            ],
            outputs=chat_outputs,
        )

    new_chat_btn.click(
        fn=handle_new_chat,
        inputs=[student_session_state],
        outputs=[
            chatbot,
            msg_input,
            notice_md,
            sources_md,
            conversation_id_state,
            last_qa_state,
            history_dropdown,
            conversations_map_state,
            feedback_status_md,
        ],
    )
    clear_chat_btn.click(
        fn=handle_new_chat,
        inputs=[student_session_state],
        outputs=[
            chatbot,
            msg_input,
            notice_md,
            sources_md,
            conversation_id_state,
            last_qa_state,
            history_dropdown,
            conversations_map_state,
            feedback_status_md,
        ],
    )
    load_conv_btn.click(
        fn=handle_load_conversation,
        inputs=[history_dropdown, conversations_map_state, student_session_state],
        outputs=[chatbot, notice_md, conversation_id_state],
    )

    stu_signin_btn.click(
        fn=handle_student_signin,
        inputs=[stu_email, stu_pass],
        outputs=[
            student_session_state,
            student_auth_status,
            stu_signout_btn,
            history_dropdown,
            conversations_map_state,
        ],
    )
    stu_signup_btn.click(
        fn=handle_student_signup,
        inputs=[reg_name, reg_dept, reg_email, reg_pass],
        outputs=[student_auth_status],
    )
    stu_signout_btn.click(
        fn=handle_student_signout,
        inputs=[student_session_state],
        outputs=[
            student_session_state,
            student_auth_status,
            stu_signout_btn,
            history_dropdown,
            conversations_map_state,
            conversation_id_state,
        ],
    )

    submit_feedback_btn.click(
        fn=handle_feedback,
        inputs=[
            feedback_choice,
            feedback_comment,
            last_qa_state,
            student_session_state,
            conversation_id_state,
        ],
        outputs=[feedback_status_md, feedback_comment],
    )
