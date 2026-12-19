"""
Admin Dashboard UI combining authentication, documents, FAQs, monitoring, and analytics.
"""

from __future__ import annotations

from typing import Optional

import gradio as gr
import pandas as pd

from admin.analytics import AdminAnalyticsService
from admin.documents import AdminDocumentManager, DOCUMENT_CATEGORIES
from admin.faqs import AdminFAQManager
from authentication.auth import AuthService, UserSession
from config.settings import Settings
from database.supabase_client import AuthorizationError, SupabaseConfigurationError


def build_admin_tab(settings: Settings, admin_session_state: gr.State) -> None:
    """Render the role-gated Admin Dashboard inside the active Gradio Blocks context."""
    auth_service = AuthService(settings)
    doc_manager = AdminDocumentManager(settings, auth_service=auth_service)
    faq_manager = AdminFAQManager(settings, auth_service=auth_service)
    analytics_service = AdminAnalyticsService(settings, auth_service=auth_service)

    # Admin Login Panel (visible when not signed in as admin)
    with gr.Column(visible=True, elem_classes=["cm-card"]) as login_panel:
        gr.Markdown(
            "### Administrator Sign-In\n"
            "Sign in with an authorized administrator account (`profiles.role = 'admin'`). "
            "Authorization is enforced on the backend and via Supabase Row Level Security."
        )
        with gr.Row():
            admin_email = gr.Textbox(label="Admin Email", placeholder="admin@sjec.ac.in")
            admin_password = gr.Textbox(
                label="Password", type="password", placeholder="Enter password"
            )
        login_btn = gr.Button(
            "Sign In to Admin Dashboard",
            variant="primary",
            elem_classes=["cm-primary-btn"],
        )
        login_status = gr.Markdown("")

    # Authenticated Admin Workspace (hidden until verified on backend)
    with gr.Column(visible=False) as workspace_panel:
        with gr.Row():
            admin_identity_md = gr.Markdown("**Admin:** Not signed in")
            refresh_all_btn = gr.Button("Refresh Dashboard", size="sm")
            admin_signout_btn = gr.Button("Sign Out", variant="secondary", size="sm")

        with gr.Tabs():
            # 1. Overview & Analytics
            with gr.Tab("Overview & Analytics"):
                analytics_status = gr.Markdown("")
                summary_md = gr.Markdown("Click **Refresh Dashboard** to load metrics.")
                with gr.Row():
                    category_plot = gr.Plot(label="Category Distribution")
                    feedback_plot = gr.Plot(label="Feedback Breakdown")
                doc_usage_plot = gr.Plot(label="Document Citations")
                top_questions_table = gr.Dataframe(
                    label="Most Frequently Asked Questions", interactive=False
                )

            # 2. Document Intelligence Management
            with gr.Tab("Documents (RAG)"):
                gr.Markdown(
                    "Upload official college PDFs, DOCX, or TXT files. Documents are "
                    "validated, parsed by page, chunked, embedded, and stored in Supabase `pgvector`."
                )
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["cm-card"]):
                        doc_file = gr.File(
                            label="Select File (.pdf, .docx, .txt)",
                            file_types=[".pdf", ".docx", ".txt"],
                        )
                        doc_title = gr.Textbox(
                            label="Document Title",
                            placeholder="e.g., SJEC Academic Regulations 2025-26",
                        )
                        doc_category = gr.Dropdown(
                            choices=list(DOCUMENT_CATEGORIES),
                            value="Academic Regulations",
                            label="Category",
                        )
                        doc_dept = gr.Textbox(
                            label="Department (Optional)",
                            placeholder="e.g., CSE / Common",
                        )
                        doc_replace_id = gr.Textbox(
                            label="Replace Existing Document ID (Optional for Re-indexing)",
                            placeholder="Leave blank for new upload",
                        )
                        upload_doc_btn = gr.Button(
                            "Upload & Index Document",
                            variant="primary",
                            elem_classes=["cm-primary-btn"],
                        )
                        doc_action_status = gr.Markdown("")

                    with gr.Column(scale=2):
                        docs_table = gr.Dataframe(
                            label="Indexed College Documents", interactive=False
                        )
                        with gr.Row():
                            edit_doc_id = gr.Textbox(label="Document ID to Edit/Delete")
                            edit_doc_title = gr.Textbox(label="New Title")
                            edit_doc_cat = gr.Dropdown(
                                choices=list(DOCUMENT_CATEGORIES),
                                value="General",
                                label="New Category",
                            )
                            edit_doc_dept = gr.Textbox(label="New Department")
                            edit_doc_status = gr.Dropdown(
                                choices=["active", "archived"],
                                value="active",
                                label="Status",
                            )
                        with gr.Row():
                            update_doc_btn = gr.Button("Update Metadata")
                            delete_doc_btn = gr.Button(
                                "Delete Document", variant="stop"
                            )

            # 3. FAQ Management
            with gr.Tab("FAQ Management"):
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["cm-card"]):
                        faq_id_input = gr.Textbox(
                            label="FAQ ID (Only needed for Update / Delete)",
                            placeholder="Leave empty when creating a new FAQ",
                        )
                        faq_question = gr.Textbox(
                            label="Question",
                            placeholder="What is the minimum attendance requirement?",
                            lines=2,
                        )
                        faq_answer = gr.Textbox(
                            label="Official Answer",
                            placeholder="Enter verified college policy answer...",
                            lines=4,
                        )
                        faq_category = gr.Dropdown(
                            choices=list(DOCUMENT_CATEGORIES),
                            value="General",
                            label="Category",
                        )
                        faq_dept = gr.Textbox(
                            label="Department (Optional)",
                            placeholder="e.g., All / ECE",
                        )
                        faq_active = gr.Checkbox(label="Active", value=True)
                        with gr.Row():
                            create_faq_btn = gr.Button(
                                "Add FAQ",
                                variant="primary",
                                elem_classes=["cm-primary-btn"],
                            )
                            update_faq_btn = gr.Button("Update FAQ")
                            delete_faq_btn = gr.Button("Delete FAQ", variant="stop")
                        faq_action_status = gr.Markdown("")

                    with gr.Column(scale=2):
                        faqs_table = gr.Dataframe(
                            label="College FAQs", interactive=False
                        )

            # 4. Query Monitoring & Unanswered Questions
            with gr.Tab("Student Queries & Unanswered"):
                unanswered_table = gr.Dataframe(
                    label="Unanswered Questions (Knowledge Gaps)", interactive=False
                )
                all_queries_table = gr.Dataframe(
                    label="Recent Student Query Logs", interactive=False
                )

            # 5. Feedback Review
            with gr.Tab("Student Feedback"):
                feedback_table = gr.Dataframe(
                    label="Submitted Response Feedback", interactive=False
                )

    # ------------------------------------------------------------------
    # Event Handlers
    # ------------------------------------------------------------------
    def _load_workspace_data(session_data: Optional[dict]):
        docs_df = doc_manager.list_documents_df(session_data)
        faqs_df = faq_manager.list_faqs_df(session_data)
        try:
            snap = analytics_service.load_snapshot(session_data)
            return (
                "",
                snap.summary_markdown,
                snap.category_chart,
                snap.feedback_chart,
                snap.document_usage_chart,
                snap.top_questions_df,
                docs_df,
                faqs_df,
                snap.unanswered_df,
                snap.query_logs_df,
                snap.feedback_df,
            )
        except (AuthorizationError, SupabaseConfigurationError) as exc:
            empty = pd.DataFrame()
            return (
                f"**Notice:** {exc}",
                "",
                None,
                None,
                None,
                empty,
                docs_df,
                faqs_df,
                empty,
                empty,
                empty,
            )

    def on_admin_login(email: str, password: str):
        ok, user_session, msg = auth_service.sign_in(
            email, password, require_admin=True
        )
        if not ok or not user_session:
            return (
                None,
                gr.update(visible=True),
                gr.update(visible=False),
                f"**Login Failed:** {msg}",
                "**Admin:** Not signed in",
                "",
                "",
                None,
                None,
                None,
                pd.DataFrame(),
                pd.DataFrame(),
                pd.DataFrame(),
                pd.DataFrame(),
                pd.DataFrame(),
                pd.DataFrame(),
            )

        session_dict = user_session.to_dict()
        workspace_vals = _load_workspace_data(session_dict)
        return (
            session_dict,
            gr.update(visible=False),
            gr.update(visible=True),
            "",
            f"**Signed in as:** `{user_session.email}` (Admin)",
            *workspace_vals,
        )

    def on_admin_signout(session_data: Optional[dict]):
        msg = auth_service.sign_out(session_data)
        return (
            None,
            gr.update(visible=True),
            gr.update(visible=False),
            msg,
            "**Admin:** Not signed in",
        )

    workspace_outputs = [
        analytics_status,
        summary_md,
        category_plot,
        feedback_plot,
        doc_usage_plot,
        top_questions_table,
        docs_table,
        faqs_table,
        unanswered_table,
        all_queries_table,
        feedback_table,
    ]

    login_btn.click(
        fn=on_admin_login,
        inputs=[admin_email, admin_password],
        outputs=[
            admin_session_state,
            login_panel,
            workspace_panel,
            login_status,
            admin_identity_md,
            *workspace_outputs,
        ],
    )
    refresh_all_btn.click(
        fn=_load_workspace_data,
        inputs=[admin_session_state],
        outputs=workspace_outputs,
    )
    admin_signout_btn.click(
        fn=on_admin_signout,
        inputs=[admin_session_state],
        outputs=[
            admin_session_state,
            login_panel,
            workspace_panel,
            login_status,
            admin_identity_md,
        ],
    )

    upload_doc_btn.click(
        fn=doc_manager.upload_document,
        inputs=[
            admin_session_state,
            doc_file,
            doc_title,
            doc_category,
            doc_dept,
            doc_replace_id,
        ],
        outputs=[doc_action_status, docs_table],
    )
    update_doc_btn.click(
        fn=doc_manager.update_metadata,
        inputs=[
            admin_session_state,
            edit_doc_id,
            edit_doc_title,
            edit_doc_cat,
            edit_doc_dept,
            edit_doc_status,
        ],
        outputs=[doc_action_status, docs_table],
    )
    delete_doc_btn.click(
        fn=doc_manager.delete_document,
        inputs=[admin_session_state, edit_doc_id],
        outputs=[doc_action_status, docs_table],
    )

    create_faq_btn.click(
        fn=faq_manager.create_faq,
        inputs=[
            admin_session_state,
            faq_question,
            faq_answer,
            faq_category,
            faq_dept,
            faq_active,
        ],
        outputs=[faq_action_status, faqs_table],
    )
    update_faq_btn.click(
        fn=faq_manager.update_faq,
        inputs=[
            admin_session_state,
            faq_id_input,
            faq_question,
            faq_answer,
            faq_category,
            faq_dept,
            faq_active,
        ],
        outputs=[faq_action_status, faqs_table],
    )
    delete_faq_btn.click(
        fn=faq_manager.delete_faq,
        inputs=[admin_session_state, faq_id_input],
        outputs=[faq_action_status, faqs_table],
    )
