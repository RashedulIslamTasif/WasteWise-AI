"""
app.py
Clean 3-page entrypoint for WasteWise AI using st.navigation(position="top").
Explicit url_path ensures clean switching between Overview, Inspector, and Analytics.
"""
import streamlit as st
from shared_ui import setup_shared_state, inject_minimal_css

st.set_page_config(
    page_title="WasteWise AI | Food Waste Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed",
)

setup_shared_state()
inject_minimal_css()

overview_page = st.Page("views/overview.py", title="Overview", url_path="overview", default=True)
inspector_page = st.Page("views/inspector.py", title="Live Tray Inspector", url_path="inspector")
analytics_page = st.Page("views/analytics.py", title="Analytics & Prevention", url_path="analytics")

pg = st.navigation([overview_page, inspector_page, analytics_page], position="top")
pg.run()

st.markdown(
    '<div class="footer-bar">'
    '<div><strong>WasteWise AI</strong> &middot; International AI Builders Congress 2026 &middot; '
    'PUST Cafeteria Dataset (CC BY 4.0)</div>'
    '<div><a href="https://github.com/RashedulIslamTasif/WasteWise-AI" target="_blank">GitHub Repository &nearr;</a></div>'
    '</div>',
    unsafe_allow_html=True,
)