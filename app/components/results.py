import streamlit as st


def render_citation_card(citation):
    """Render a single citation card."""
    st.markdown(f"""
    <div class="citation-card">
        <div class="citation-header">
            [{citation.relevance_rank}] {citation.article_number} — {citation.code_name}
        </div>
        <div class="citation-excerpt">{citation.excerpt}...</div>
    </div>
    """, unsafe_allow_html=True)


def render_results(response, selected_label):
    """Render the complete results section."""
    st.divider()

    # Answer
    st.subheader("📋 الإجابة")
    st.markdown(
        f'<div class="answer-box">{response.answer}</div>',
        unsafe_allow_html=True,
    )

    # Performance badges
    st.markdown(
        f'<span class="metric-badge">⚡ {len(response.citations)} مصادر</span>'
        f'<span class="metric-badge">🤖 {response.model}</span>'
        f'<span class="metric-badge">📚 {selected_label}</span>',
        unsafe_allow_html=True,
    )

    st.divider()

    # Citations
    st.subheader("📚 المصادر القانونية")
    for citation in response.citations:
        render_citation_card(citation)