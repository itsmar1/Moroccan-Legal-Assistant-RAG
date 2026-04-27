import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from src.pipeline import MoroccanLegalRAG

from app.styles import apply_styles
from app.components import (
    render_sidebar,
    render_header,
    render_examples,
    render_query_input,
    render_results,
    render_debug,
    render_footer,
)


def main():
    """Main application entry point."""
    # ── Page config ────────────────────────────────────────────────────────────
    st.set_page_config(
        page_title="المساعد القانوني المغربي",
        page_icon="⚖️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # ── Apply custom styles ────────────────────────────────────────────────────
    apply_styles()

    # ── Load pipeline (cached) ────────────────────────────────────────────────
    @st.cache_resource(show_spinner="جاري تحميل النظام...")
    def load_pipeline():
        return MoroccanLegalRAG(llm_backend="groq")

    # ── Render components ─────────────────────────────────────────────────────
    selected_code, selected_label, top_k, show_debug = render_sidebar()
    render_header()
    render_examples()
    query, search_clicked = render_query_input()

    # ── Handle query ──────────────────────────────────────────────────────────
    if search_clicked and query.strip():
        rag = load_pipeline()

        with st.spinner("جاري البحث في النصوص القانونية..."):
            try:
                response = rag.query(
                    question=query,
                    code_slug=selected_code,
                    top_k=top_k,
                )
                st.session_state["last_response"] = response
            except Exception as e:
                st.error(f"حدث خطأ: {e}")
                st.stop()

    # ── Display results ───────────────────────────────────────────────────────
    if "last_response" in st.session_state:
        render_results(st.session_state["last_response"], selected_label)

        if show_debug:
            render_debug(st.session_state["last_response"])

    # ── Footer ────────────────────────────────────────────────────────────────
    render_footer()


if __name__ == "__main__":
    main()