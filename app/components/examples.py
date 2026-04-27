import streamlit as st

EXAMPLES = [
    "ما هو الحد الأدنى لسن الزواج في المغرب؟",
    "ما هي عقوبة السرقة في القانون الجنائي المغربي؟",
    "What are the grounds for divorce in Moroccan family law?",
    "ما هو الحد الأقصى لساعات العمل الأسبوعية؟",
    "Quelles sont les conditions de la faillite commerciale au Maroc?",
    "ما هي صلاحيات الملك في الدستور المغربي؟",
]


def render_examples():
    """Render example questions as clickable buttons."""
    st.subheader("💡 أمثلة على الأسئلة")

    cols = st.columns(3)
    for i, example in enumerate(EXAMPLES):
        with cols[i % 3]:
            if st.button(example, key=f"ex_{i}", use_container_width=True):
                st.session_state["query_input"] = example
                st.rerun()