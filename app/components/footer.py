import streamlit as st

def render_footer():
    """Render the footer section."""
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #999; font-size: 0.8rem; padding: 1rem 0;'>
        ⚠️ هذا النظام للأغراض البحثية والتعليمية فقط — لا يُعد بديلاً عن الاستشارة القانونية المتخصصة<br>
        <em>For research and educational purposes only — not a substitute for professional legal advice</em><br><br>
        Built with LangChain · Qdrant · multilingual-e5-large · Groq (Llama 3.3 70B)
    </div>
    """, unsafe_allow_html=True)