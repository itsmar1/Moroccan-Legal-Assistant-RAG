import streamlit as st


def render_header():
    """Render the main header section."""
    st.markdown("""
    <div style='text-align: center; padding: 1rem 0 0.5rem 0;'>
        <h1>⚖️ المساعد القانوني المغربي</h1>
        <p style='color: #666;'> نظام RAG متعدد اللغات، مخصص للإجابة على الأسئلة القانونية استناداً إلى التشريع المغربي</p>
        <p style='color: #888; font-size: 0.85rem;'>Multilingual RAG · Arabic Legal Text · 2,573 Articles · 5 Legal Codes</p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()