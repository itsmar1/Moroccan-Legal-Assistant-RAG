import streamlit as st

def apply_styles():
    """Apply custom CSS styles for the application."""
    st.markdown("""
    <style>
        /* RTL support for Arabic text */
        .rtl { direction: rtl; text-align: right; font-family: 'Arial', sans-serif; }

        /* Answer box */
        .answer-box {
            background-color: #f0f7ff;
            border-left: 4px solid #1e88e5;
            border-radius: 8px;
            padding: 1.2rem 1.5rem;
            margin: 1rem 0;
            direction: rtl;
            text-align: right;
            font-size: 1.05rem;
            line-height: 1.8;
        }

        /* Citation card */
        .citation-card {
            background-color: #fafafa;
            border: 1px solid #e0e0e0;
            border-radius: 8px;
            padding: 0.9rem 1.2rem;
            margin: 0.5rem 0;
            direction: rtl;
            text-align: right;
        }
        .citation-header {
            font-weight: bold;
            color: #1e88e5;
            font-size: 0.95rem;
            margin-bottom: 0.4rem;
        }
        .citation-excerpt {
            color: #555;
            font-size: 0.88rem;
            line-height: 1.6;
        }

        /* Query examples */
        .example-btn { margin: 0.2rem; }

        /* Metric badges */
        .metric-badge {
            display: inline-block;
            background: #e3f2fd;
            color: #1565c0;
            border-radius: 12px;
            padding: 0.2rem 0.7rem;
            font-size: 0.8rem;
            margin: 0.2rem;
        }

        /* Hide streamlit branding */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
    </style>
    """, unsafe_allow_html=True)