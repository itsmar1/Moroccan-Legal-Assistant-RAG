import streamlit as st
from config import LEGAL_CODES
from pathlib import Path


def render_sidebar():
    """Render the sidebar with search scope and settings."""
    with st.sidebar:
        # Load local flag image
        flag_path = Path(__file__).parent.parent / "static" / "morocco_flag.png"
        if flag_path.exists():
            st.image(str(flag_path), width=80)
        else:
            # Fallback URL
            st.image("https://flagcdn.com/w320/ma.png", width=80)

        st.title("⚖️ المساعد القانوني المغربي")
        st.caption("Moroccan Legal Assistant")
        st.divider()

        st.subheader("🔍 نطاق البحث")
        code_options = {"جميع القوانين": None} | {v: k for k, v in LEGAL_CODES.items()}
        selected_label = st.selectbox(
            "اختر القانون",
            options=list(code_options.keys()),
            index=0,
        )
        selected_code = code_options[selected_label]

        st.divider()

        st.subheader("⚙️ إعدادات")
        top_k = st.slider("عدد المصادر المسترجعة", min_value=5, max_value=20, value=15)
        show_debug = st.checkbox("عرض تفاصيل الاسترجاع", value=False)

        st.divider()

        st.subheader("📊 نتائج التقييم")
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Recall@3", "42%")
            st.metric("Answer Rate", "90%")
        with col2:
            st.metric("Recall@10", "64%")
            st.metric("Latency", "4.7s")

        st.divider()
        st.caption("مبني على: multilingual-e5-large · Qdrant · BM25 · Groq")

        return selected_code, selected_label, top_k, show_debug