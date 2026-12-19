"""
Analytics calculations, Plotly visualizations, and monitoring queries for CampusMate.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import pandas as pd
import plotly.graph_objects as go

from authentication.auth import AuthService
from config.settings import Settings, get_settings
from database.queries import DatabaseRepository


@dataclass
class AnalyticsSnapshot:
    """Aggregated analytics payload for the Admin Dashboard."""

    summary_markdown: str
    category_chart: go.Figure
    feedback_chart: go.Figure
    document_usage_chart: go.Figure
    top_questions_df: pd.DataFrame
    unanswered_df: pd.DataFrame
    query_logs_df: pd.DataFrame
    feedback_df: pd.DataFrame


class AdminAnalyticsService:
    """Aggregates query logs, feedback, and document usage into metrics and charts."""

    def __init__(
        self,
        settings: Settings | None = None,
        auth_service: AuthService | None = None,
        repo: DatabaseRepository | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.auth_service = auth_service or AuthService(self.settings)
        self.repo = repo or DatabaseRepository(self.settings)

    def load_snapshot(self, session_data: Optional[dict]) -> AnalyticsSnapshot:
        """Fetch authorized analytics records from Supabase and build charts."""
        admin = self.auth_service.require_admin(session_data)
        logs = self.repo.list_query_logs(admin.access_token, limit=500)
        feedback_rows = self.repo.list_feedback(admin.access_token, limit=500)
        docs = self.repo.list_documents(
            include_archived=True, access_token=admin.access_token
        )
        total_conversations = self.repo.count_conversations(admin.access_token)

        return self.build_snapshot(
            logs=logs,
            feedback_rows=feedback_rows,
            documents=docs,
            total_conversations=total_conversations,
        )

    @classmethod
    def build_snapshot(
        cls,
        *,
        logs: Sequence[dict],
        feedback_rows: Sequence[dict],
        documents: Sequence[dict],
        total_conversations: int,
    ) -> AnalyticsSnapshot:
        """Pure aggregation helper for analytics metrics, tables, and Plotly charts."""
        total_questions = len(logs)
        answered_count = sum(1 for row in logs if row.get("is_answered", True))
        unanswered_rows = [row for row in logs if not row.get("is_answered", True)]
        unanswered_count = len(unanswered_rows)

        helpful_count = sum(
            1 for f in feedback_rows if f.get("rating") == "helpful"
        )
        not_helpful_count = sum(
            1 for f in feedback_rows if f.get("rating") == "not_helpful"
        )

        avg_latency = (
            int(sum(int(r.get("latency_ms", 0) or 0) for r in logs) / total_questions)
            if total_questions
            else 0
        )

        summary_md = (
            f"| Metric | Value |\n"
            f"|---|---|\n"
            f"| **Total Questions Asked** | {total_questions} |\n"
            f"| **Total Conversations** | {total_conversations} |\n"
            f"| **Answered Questions** | {answered_count} |\n"
            f"| **Unanswered Questions** | {unanswered_count} |\n"
            f"| **Helpful Feedback** | {helpful_count} |\n"
            f"| **Not Helpful Feedback** | {not_helpful_count} |\n"
            f"| **Indexed Documents** | {len(documents)} |\n"
            f"| **Average Response Latency** | {avg_latency} ms |"
        )

        # Category counts
        cat_counter = Counter(
            str(r.get("category") or "General") for r in logs
        )
        category_fig = cls._build_bar_chart(
            labels=list(cat_counter.keys()),
            values=list(cat_counter.values()),
            title="Questions by Category",
            x_title="Category",
            y_title="Queries",
            color="#0f294a",
        )

        # Feedback chart
        feedback_fig = cls._build_bar_chart(
            labels=["Helpful", "Not Helpful"],
            values=[helpful_count, not_helpful_count],
            title="Student Feedback Breakdown",
            x_title="Rating",
            y_title="Responses",
            color=["#059669", "#dc2626"],
        )

        # Document usage counts
        doc_titles: Dict[str, str] = {
            str(d.get("id")): str(d.get("title") or d.get("file_name") or "Document")
            for d in documents
        }
        doc_counter: Counter[str] = Counter()
        for row in logs:
            for doc_id in row.get("matched_document_ids") or []:
                label = doc_titles.get(str(doc_id), str(doc_id)[:8])
                doc_counter[label] += 1

        top_docs = doc_counter.most_common(10)
        doc_fig = cls._build_bar_chart(
            labels=[d[0] for d in top_docs],
            values=[d[1] for d in top_docs],
            title="Top Referenced Documents",
            x_title="Document",
            y_title="Times Cited",
            color="#2563eb",
        )

        # Top frequently asked questions
        q_counter = Counter(
            str(r.get("query_text", "")).strip()
            for r in logs
            if str(r.get("query_text", "")).strip()
        )
        top_q_df = pd.DataFrame(
            [{"Question": q, "Count": c} for q, c in q_counter.most_common(15)],
            columns=["Question", "Count"],
        )

        unanswered_df = pd.DataFrame(
            [
                {
                    "Question": r.get("query_text", ""),
                    "Category": r.get("category", "General"),
                    "Asked At": str(r.get("created_at", ""))[:19].replace("T", " "),
                }
                for r in unanswered_rows
            ],
            columns=["Question", "Category", "Asked At"],
        )

        query_logs_df = pd.DataFrame(
            [
                {
                    "Question": r.get("query_text", ""),
                    "Category": r.get("category", "General"),
                    "Answered": "Yes" if r.get("is_answered", True) else "No",
                    "Latency (ms)": r.get("latency_ms", 0),
                    "Asked At": str(r.get("created_at", ""))[:19].replace("T", " "),
                }
                for r in logs
            ],
            columns=["Question", "Category", "Answered", "Latency (ms)", "Asked At"],
        )

        feedback_df = pd.DataFrame(
            [
                {
                    "Rating": "Helpful" if f.get("rating") == "helpful" else "Not Helpful",
                    "Question": f.get("question", ""),
                    "Comment": f.get("comment", ""),
                    "Submitted At": str(f.get("created_at", ""))[:19].replace("T", " "),
                }
                for f in feedback_rows
            ],
            columns=["Rating", "Question", "Comment", "Submitted At"],
        )

        return AnalyticsSnapshot(
            summary_markdown=summary_md,
            category_chart=category_fig,
            feedback_chart=feedback_fig,
            document_usage_chart=doc_fig,
            top_questions_df=top_q_df,
            unanswered_df=unanswered_df,
            query_logs_df=query_logs_df,
            feedback_df=feedback_df,
        )

    @staticmethod
    def _build_bar_chart(
        *,
        labels: List[str],
        values: List[int],
        title: str,
        x_title: str,
        y_title: str,
        color: str | List[str],
    ) -> go.Figure:
        fig = go.Figure()
        if labels:
            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=values,
                    marker_color=color,
                    text=values,
                    textposition="auto",
                )
            )
        else:
            fig.add_annotation(
                text="No data recorded yet",
                xref="paper",
                yref="paper",
                x=0.5,
                y=0.5,
                showarrow=False,
                font={"size": 14, "color": "#64748b"},
            )
        fig.update_layout(
            title=title,
            xaxis_title=x_title,
            yaxis_title=y_title,
            template="plotly_white",
            height=320,
            margin={"l": 40, "r": 20, "t": 48, "b": 40},
        )
        return fig
