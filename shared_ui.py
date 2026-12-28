"""
shared_ui.py
Shared minimal CSS design system and cached pipeline loader across all 3 pages.
"""
import streamlit as st
from database import init_db
from vision_pipeline import WasteVisionPipeline


@st.cache_resource
def get_pipeline():
    return WasteVisionPipeline()


def setup_shared_state():
    init_db()
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "last_logged_time" not in st.session_state:
        st.session_state.last_logged_time = 0.0
    if "streamed_event_key" not in st.session_state:
        st.session_state.streamed_event_key = None


def inject_minimal_css():
    st.markdown("""
        <style>
            .block-container {
                max-width: 1100px;
                padding-top: 2rem;
                padding-bottom: 2.5rem;
            }
            body, [class*="css"] {
                font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
                color: #0F172A;
            }
            .hero-kicker {
                font-size: 0.78rem;
                font-weight: 600;
                text-transform: uppercase;
                letter-spacing: 0.08em;
                color: #2563EB;
                margin-bottom: 0.55rem;
            }
            .hero-h1 {
                font-size: clamp(1.9rem, 3.6vw, 2.7rem);
                font-weight: 700;
                line-height: 1.15;
                letter-spacing: -0.03em;
                color: #0F172A;
                margin: 0 0 0.85rem 0;
                max-width: 740px;
            }
            .hero-sub {
                font-size: 1.04rem;
                line-height: 1.6;
                color: #475569;
                margin: 0 0 1.5rem 0;
                max-width: 640px;
            }
            .step-card {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 1.2rem;
                height: 100%;
            }
            .step-num {
                font-size: 0.72rem;
                font-weight: 700;
                color: #2563EB;
                letter-spacing: 0.06em;
                margin-bottom: 0.35rem;
            }
            .step-title {
                font-size: 0.98rem;
                font-weight: 600;
                color: #0F172A;
                margin-bottom: 0.35rem;
                display: flex;
                align-items: center;
                gap: 8px;
            }
            .step-desc {
                font-size: 0.86rem;
                line-height: 1.5;
                color: #475569;
                margin: 0;
            }
            @keyframes softFade {
                from { opacity: 0; transform: translateY(4px); }
                to { opacity: 1; transform: translateY(0); }
            }
            .result-card {
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 1.25rem 1.35rem;
                animation: softFade 0.25s ease-out;
                margin-bottom: 0.85rem;
            }
            .badge-ok {
                display: inline-block;
                background: #ECFDF5;
                color: #065F46;
                border: 1px solid #A7F3D0;
                font-size: 0.76rem;
                font-weight: 600;
                padding: 2px 9px;
                border-radius: 999px;
            }
            .badge-warn {
                display: inline-block;
                background: #FFFBEB;
                color: #92400E;
                border: 1px solid #FDE68A;
                font-size: 0.76rem;
                font-weight: 600;
                padding: 2px 9px;
                border-radius: 999px;
            }
            .stat-strip {
                background: #F8FAFC;
                border: 1px solid #E2E8F0;
                border-radius: 10px;
                padding: 1rem 1.25rem;
                margin-top: 1.75rem;
            }
            div[data-testid="stMetric"] {
                background-color: #F8FAFC;
                border: 1px solid #E2E8F0;
                padding: 14px 18px;
                border-radius: 8px;
            }
            div[data-testid="stMetricLabel"] p,
            div[data-testid="stMetricLabel"] {
                color: #475569 !important;
                font-weight: 600 !important;
                font-size: 0.82rem !important;
            }
            div[data-testid="stMetricValue"] div,
            div[data-testid="stMetricValue"] {
                color: #0F172A !important;
                font-weight: 700 !important;
            }
            .footer-bar {
                margin-top: 3rem;
                padding-top: 1.25rem;
                border-top: 1px solid #E2E8F0;
                display: flex;
                flex-wrap: wrap;
                justify-content: space-between;
                gap: 0.75rem;
                font-size: 0.82rem;
                color: #64748B;
            }
            .footer-bar a {
                color: #2563EB;
                text-decoration: none;
                font-weight: 500;
            }
            .footer-bar a:hover {
                text-decoration: underline;
            }
        </style>
    """, unsafe_allow_html=True)