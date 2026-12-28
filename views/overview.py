"""
views/overview.py
Page 1: Clean Hero, 3-Step Visual Workflow, and Model Transparency Strip.
"""
import streamlit as st
from shared_ui import get_pipeline

with st.container(key="page_overview_root"):
    try:
        pipeline = get_pipeline()
        engine_label = pipeline.model_source
    except Exception:
        engine_label = "Model Initialization Pending"

    st.markdown(
        f'<div style="padding: 1rem 0 1.75rem 0;">'
        f'<div class="hero-kicker">WasteWise AI &middot; {engine_label}</div>'
        f'<h1 class="hero-h1">See the leftover food. Prevent the next wasted meal.</h1>'
        f'<p class="hero-sub">'
        f'WasteWise AI segments plate leftovers from a standard camera feed, measures visual tray coverage '
        f'without expensive scales, and turns daily observations into profitable portion-planning decisions.'
        f'</p></div>',
        unsafe_allow_html=True,
    )

    c_cta1, c_cta2, _ = st.columns([1.2, 1.2, 2.2])
    with c_cta1:
        if st.button("Try Live AI Demo  →", type="primary", use_container_width=True):
            st.switch_page("views/inspector.py")
    with c_cta2:
        if st.button("View Canteen Analytics", use_container_width=True):
            st.switch_page("views/analytics.py")

    st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)
    st.markdown("#### How It Works")
    s1, s2, s3 = st.columns(3, gap="medium")

    with s1:
        st.markdown(
            '<div class="step-card">'
            '<div class="step-num">STEP 01</div>'
            '<div class="step-title">'
            '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z"/>'
            '<circle cx="12" cy="13" r="4"/></svg>'
            'Capture Tray Input</div>'
            '<p class="step-desc">Place a returned plate inside the calibrated camera zone or upload a tray photo.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            '<div class="step-card">'
            '<div class="step-num">STEP 02</div>'
            '<div class="step-title">'
            '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<polygon points="12 2 2 7 12 12 22 7 12 2"/>'
            '<polyline points="2 17 12 22 22 17"/>'
            '<polyline points="2 12 12 17 22 12"/></svg>'
            'YOLO11n-seg Analysis</div>'
            '<p class="step-desc">Polygon masks isolate 16 Bangladeshi canteen food classes locally in real time.</p>'
            '</div>',
            unsafe_allow_html=True,
        )
    with s3:
        st.markdown(
            '<div class="step-card">'
            '<div class="step-num">STEP 03</div>'
            '<div class="step-title">'
            '<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
            '<line x1="18" y1="20" x2="18" y2="10"/>'
            '<line x1="12" y1="20" x2="12" y2="4"/>'
            '<line x1="6" y1="20" x2="6" y2="14"/></svg>'
            'Profit &amp; Prevention Insights</div>'
            '<p class="step-desc">Logged tray ratios estimate wasted BDT value and guide kitchen portion adjustments.</p>'
            '</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        '<div class="stat-strip">'
        '<div style="font-size:0.82rem; font-weight:700; color:#0F172A; margin-bottom:0.45rem;">'
        'Verified Architecture &amp; Privacy Safeguards</div>'
        '<div style="font-size:0.86rem; color:#475569; line-height:1.6;">'
        '&bull; <strong>Fine-Tuned Model:</strong> YOLO11n-seg evaluated on PUST Cafeteria V2 held-out test set '
        '(<strong>92.3% Box mAP50</strong>, <strong>91.0% Mask mAP50</strong>, 16 Bangladeshi dishes).<br>'
        '&bull; <strong>Honest Quantification:</strong> Uses Stage 1 Polygon Area Ratio (%) by default; gram and cost estimates remain clearly marked.<br>'
        '&bull; <strong>Zero-Upload Privacy:</strong> All video frames are processed in local RAM—no facial capture or cloud video storage.'
        '</div></div>',
        unsafe_allow_html=True,
    )