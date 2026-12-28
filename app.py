"""
app.py
Minimal, clean, local-first web dashboard for WasteWise AI.
Follows Section 7 UI Design Principles: light background, neutral palette, zero bloat.
"""
import time
import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from config import PUST_DEFAULT_CLASSES, CONFIDENCE_THRESHOLD
from database import (
    init_db,
    log_waste_event,
    fetch_events,
    seed_labeled_sample_data,
    clear_sample_data,
)
from vision_pipeline import WasteVisionPipeline
from analytics_engine import generate_operational_recommendations

st.set_page_config(
    page_title="WasteWise AI | Live Food Waste Monitoring",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Restrained, high-contrast minimal styling
# Restrained, high-contrast minimal styling (Fixed top padding & explicit text contrast)
st.markdown("""
    <style>
        .block-container { padding-top: 2.8rem; padding-bottom: 1.5rem; }
        div[data-testid="stMetric"] {
            background-color: #F8FAFC;
            border: 1px solid #CBD5E1;
            padding: 14px 18px;
            border-radius: 6px;
        }
        div[data-testid="stMetricLabel"] p,
        div[data-testid="stMetricLabel"] {
            color: #475569 !important;
            font-weight: 600 !important;
        }
        div[data-testid="stMetricValue"] div,
        div[data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-weight: 700 !important;
        }
    </style>
""", unsafe_allow_html=True)

init_db()


@st.cache_resource
def load_pipeline():
    return WasteVisionPipeline()


pipeline = load_pipeline()

# Session state for debouncing and holding the latest captured frame
if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_logged_time" not in st.session_state:
    st.session_state.last_logged_time = 0.0

# --- HEADER ---
st.markdown("### WasteWise AI | Live Food Waste Monitoring")
st.caption(
    f"**Engine:** `{pipeline.model_source}` | **Quantification Mode:** Stage 1 Visual Polygon Area Ratio "
    f"(Stage 2 Mass: {'Validated' if pipeline.is_custom_model else 'Unvalidated Calibration Mode'}) | "
    "**Privacy:** Local RAM Processing Only (Zero Face Capture)"
)

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.markdown("#### Operational Controls")
    input_mode = st.radio(
        "Input Source",
        ["Live Laptop Webcam (OpenCV)", "Browser Camera Snapshot", "Upload Tray Image (Test)"],
        index=0
    )
    conf_slider = st.slider("Detection Confidence Threshold", 0.15, 0.85, CONFIDENCE_THRESHOLD, 0.05)
    enable_stage2 = st.checkbox("Show Stage 2 Unvalidated Mass Estimate (g)", value=False)

    st.markdown("---")
    st.markdown("#### Data Mode (Strict Separation)")
    show_sample = st.checkbox("Include Labeled UI Sample Data", value=False)
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("Load Sample", use_container_width=True):
            seed_labeled_sample_data()
            st.rerun()
    with col_s2:
        if st.button("Clear Sample", use_container_width=True):
            clear_sample_data()
            st.rerun()

# --- MAIN SECTION: CAMERA FEED & EVENT LOGGING ---
col_cam, col_ctrl = st.columns([1.65, 1.0], gap="large")

with col_cam:
    st.markdown("#### 1. Tray-Return Visual Inspection")
    frame_placeholder = st.empty()

    if input_mode == "Live Laptop Webcam (OpenCV)":
        run_live = st.checkbox("Start Live OpenCV Stream (Webcam 0)", value=False)
        if run_live:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Webcam 0 not accessible. Check camera permissions or switch to 'Browser Camera Snapshot'.")
            else:
                while run_live:
                    ret, frame = cap.read()
                    if not ret:
                        st.warning("Failed to read frame from webcam.")
                        break
                    res = pipeline.process_frame(frame, conf_thresh=conf_slider)
                    st.session_state.last_result = res
                    rgb_vis = cv2.cvtColor(res["annotated_frame"], cv2.COLOR_BGR2RGB)
                    frame_placeholder.image(
                        rgb_vis,
                        caption=f"Live Stream | {res['fps']:.1f} FPS ({res['latency_ms']:.1f} ms)",
                        use_container_width=True
                    )
                    time.sleep(0.02)
                cap.release()
        elif st.session_state.last_result is not None:
            rgb_vis = cv2.cvtColor(st.session_state.last_result["annotated_frame"], cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_vis, caption="Last Captured Tray Frame", use_container_width=True)
        else:
            st.info("Check 'Start Live OpenCV Stream' above to start real-time detection, or capture a single tray below.")

    elif input_mode == "Browser Camera Snapshot":
        cam_img = st.camera_input("Capture Tray in Return Zone")
        if cam_img is not None:
            file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
            bgr_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            res = pipeline.process_frame(bgr_frame, conf_thresh=conf_slider)
            st.session_state.last_result = res
            rgb_vis = cv2.cvtColor(res["annotated_frame"], cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_vis, caption="Annotated Tray Capture", use_container_width=True)

    else:
        up_img = st.file_uploader("Upload PUST or Canteen Tray Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
        if up_img is not None:
            file_bytes = np.asarray(bytearray(up_img.read()), dtype=np.uint8)
            bgr_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            res = pipeline.process_frame(bgr_frame, conf_thresh=conf_slider)
            st.session_state.last_result = res
            rgb_vis = cv2.cvtColor(res["annotated_frame"], cv2.COLOR_BGR2RGB)
            frame_placeholder.image(rgb_vis, caption="Annotated Test Image", use_container_width=True)

with col_ctrl:
    st.markdown("#### 2. Current Detection & Event Finalization")
    res = st.session_state.last_result

    if res is None:
        st.caption("No active tray analyzed yet.")
    else:
        st.write(f"**Inference Latency:** `{res['latency_ms']:.1f} ms` (`{res['fps']:.1f} FPS`)")
        st.write(f"**Detected Items in Tray Zone:** `{', '.join(res['detected_classes']) if res['detected_classes'] else 'None'}`")
        st.write(f"**Mean Confidence:** `{res['mean_confidence']:.2f}`")
        st.write(f"**Stage 1 Visual Waste Ratio:** `{res['visual_waste_ratio_pct']:.2f}%` of Tray ROI")

        if enable_stage2 and res["estimated_mass_g"] is not None:
            st.write(
                f"**Stage 2 Unvalidated Mass Proxy:** `~{res['estimated_mass_g']:.1f} g` "
                "*(Requires Scale Calibration)*"
            )

        # Uncertainty-Aware Human-in-the-Loop Verification
        if res["needs_human_review"]:
            st.warning(
                "Low-Confidence Detection (<0.55): Messy or occluded leftovers detected. "
                "Please verify or override the food class before finalizing this tray event."
            )

        default_classes = [c for c in res["detected_classes"] if c in PUST_DEFAULT_CLASSES]
        all_options = sorted(list(set(PUST_DEFAULT_CLASSES + res["detected_classes"])))
        verified_classes = st.multiselect(
            "Human-in-the-Loop Class Verification / Override",
            options=all_options,
            default=res["detected_classes"] if res["detected_classes"] else []
        )

        if st.button("Finalize & Log Single Tray Waste Event", type="primary", use_container_width=True):
            now_ts = time.time()
            # 3-second debounce guard to prevent duplicate logging of the same tray
            if now_ts - st.session_state.last_logged_time < 3.0:
                st.warning("Debounce active: Please wait 3 seconds before logging another tray to avoid duplicate counts.")
            else:
                method_label = (
                    "Stage 1 Polygon Ratio + Stage 2 Unvalidated Density Proxy"
                    if enable_stage2 else "Stage 1: Visual Polygon Area Ratio"
                )
                eid = log_waste_event(
                    detected_classes=verified_classes if verified_classes else ["unclassified_leftover"],
                    mean_confidence=res["mean_confidence"],
                    visual_waste_ratio_pct=res["visual_waste_ratio_pct"],
                    estimated_mass_g=res["estimated_mass_g"] if enable_stage2 else None,
                    estimation_method=method_label,
                    human_verified=(verified_classes != res["detected_classes"]) or res["needs_human_review"],
                    is_sample_data=False
                )
                st.session_state.last_logged_time = now_ts
                st.success(f"Recorded Event `{eid}` to local SQLite database.")

st.markdown("---")

# --- METRICS ROW ---
df_events = fetch_events(include_sample=show_sample)
if show_sample and not df_events.empty and (df_events["is_sample_data"] == 1).any():
    st.warning("DISPLAYING LABELED SAMPLE DATA FOR UI TESTING. Uncheck 'Include Labeled UI Sample Data' in the sidebar during live evaluation.")

m1, m2, m3, m4 = st.columns(4)
total_trays = len(df_events)
avg_visual_ratio = df_events["visual_waste_ratio_pct"].mean() if total_trays > 0 else 0.0
high_waste_trays = int((df_events["visual_waste_ratio_pct"] >= 25.0).sum()) if total_trays > 0 else 0
top_wasted_item = df_events["primary_class"].mode().iloc[0] if total_trays > 0 else "N/A"

m1.metric("Trays Processed", f"{total_trays}")
m2.metric("Mean Visual Waste Ratio", f"{avg_visual_ratio:.1f}%", help="Stage 1: Visible leftover polygon area divided by calibrated Tray ROI area.")
m3.metric("High-Waste Trays (≥25% Area)", f"{high_waste_trays}")
m4.metric("Most Frequent Leftover Class", f"{top_wasted_item}")

# --- ANALYTICS SECTION ---
st.markdown("#### 3. Waste Category Distribution & Session Trends")
if df_events.empty:
    st.info("No finalized tray records to display. Finalize a live tray event or load clearly labeled sample data from the sidebar.")
else:
    c_chart1, c_chart2 = st.columns(2)
    with c_chart1:
        cat_df = (
            df_events.groupby("primary_class", as_index=False)
            .agg(trays=("event_id", "count"), mean_ratio=("visual_waste_ratio_pct", "mean"))
            .sort_values("trays", ascending=False)
        )
        fig_cat = px.bar(
            cat_df,
            x="primary_class",
            y="mean_ratio",
            text="trays",
            labels={"primary_class": "Food Category", "mean_ratio": "Mean Visual Waste Ratio (%)"},
            title="Mean Visual Waste Ratio (%) & Tray Count by Category",
            color_discrete_sequence=["#2563EB"]
        )
        fig_cat.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=320)
        st.plotly_chart(fig_cat, use_container_width=True)

    with c_chart2:
        sess_df = (
            df_events.groupby("meal_session", as_index=False)
            .agg(mean_ratio=("visual_waste_ratio_pct", "mean"), count=("event_id", "count"))
        )
        fig_sess = px.bar(
            sess_df,
            x="meal_session",
            y="mean_ratio",
            text="count",
            labels={"meal_session": "Meal Session", "mean_ratio": "Mean Visual Waste Ratio (%)"},
            title="Waste Intensity by Canteen Session",
            color_discrete_sequence=["#475569"]
        )
        fig_sess.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=320)
        st.plotly_chart(fig_sess, use_container_width=True)

# --- RECOMMENDATIONS & RECENT EVENTS ---
col_rec, col_tbl = st.columns([1.1, 1.3], gap="large")

with col_rec:
    st.markdown("#### 4. Evidence-Based Operational Recommendations")
    recs = generate_operational_recommendations(df_events)
    for idx, r in enumerate(recs, 1):
        with st.container(border=True):
            st.markdown(f"**Advisory #{idx}**")
            st.markdown(f"- **Observed Fact:** {r['fact']}")
            st.markdown(f"- **Statistical Estimate:** {r['estimate']}")
            st.markdown(f"- **Actionable Suggestion:** {r['suggestion']}")

with col_tbl:
    st.markdown("#### 5. Recent Finalized Waste Events (SQLite)")
    if not df_events.empty:
        display_cols = [
            "event_id", "timestamp", "meal_session", "primary_class",
            "visual_waste_ratio_pct", "mean_confidence", "estimation_method", "is_sample_data"
        ]
        st.dataframe(df_events[display_cols].head(12), use_container_width=True, hide_index=True)

st.caption(
    "**Methodological Limitations Disclosure:** Stage 1 Visual Waste Ratio measures 2D surface coverage "
    "within a fixed camera ROI and does not account for food depth or occlusion. It must not be interpreted "
    "as validated gram mass until Stage 2 empirical scale calibration is completed."
)