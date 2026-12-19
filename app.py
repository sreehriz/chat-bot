"""
CampusMate — AI-Powered Smart College Assistant Chatbot
Application entry point.
"""

from __future__ import annotations

import gradio as gr

from admin.dashboard import build_admin_tab
from config.settings import ASSETS_DIR, Settings, get_settings
from student.interface import build_student_tab
from utils.helpers import get_logger, load_css

logger = get_logger("campusmate.app")


def _build_header_html(settings: Settings) -> str:
    """Render the top CampusMate branding banner."""
    return (
        '<div class="cm-header">'
        "<div>"
        f'<h1 class="cm-header-title">{settings.app_name} &mdash; {settings.app_tagline}</h1>'
        f'<p class="cm-header-subtitle">{settings.college_name}, {settings.college_location}</p>'
        "</div>"
        f'<span class="cm-header-badge">Env: {settings.app_env.title()}</span>'
        "</div>"
    )


def create_app(settings: Settings | None = None) -> tuple[gr.Blocks, dict]:
    """
    Construct the Gradio Blocks application and launch configuration.

    Returns (blocks_app, launch_kwargs) so callers and tests can inspect or
    launch the app consistently.
    """
    cfg = settings or get_settings()
    custom_css = load_css(ASSETS_DIR / "styles.css")
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="slate",
        neutral_hue="slate",
    )

    with gr.Blocks(title=f"{cfg.app_name} | {cfg.college_name}") as demo:
        student_session_state = gr.State(None)
        admin_session_state = gr.State(None)

        gr.HTML(_build_header_html(cfg))

        with gr.Tabs():
            with gr.Tab("Student Assistant"):
                build_student_tab(cfg, student_session_state)

            with gr.Tab("Admin Dashboard"):
                build_admin_tab(cfg, admin_session_state)

    launch_kwargs = {
        "server_name": cfg.app_host,
        "server_port": cfg.app_port,
        "theme": theme,
        "css": custom_css,
        "footer_links": ["gradio"],
    }
    return demo, launch_kwargs


def main() -> None:
    """Start the CampusMate Gradio web server."""
    cfg = get_settings()
    logger.info(
        "Starting %s (%s) on http://%s:%s",
        cfg.app_name,
        cfg.college_name,
        cfg.app_host,
        cfg.app_port,
    )
    missing = cfg.missing_integrations()
    if missing:
        logger.warning(
            "Unconfigured external integrations: %s",
            ", ".join(missing),
        )

    demo, launch_kwargs = create_app(cfg)
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
