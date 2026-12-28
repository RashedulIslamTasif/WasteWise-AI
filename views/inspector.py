"""
views/inspector.py
Page 2: Distraction-free Live Tray Inspector with Auto-Capture Steady Tray Lock
(prevents duplicate counts across consecutive frames).
"""
import os
import glob
import time
import html
import cv2
import numpy as np
import streamlit as st

from config import BASE_DIR, PUST_DEFAULT_CLASSES, CONFIDENCE_THRESHOLD
from database import log_waste_event
from shared_ui import get_pipeline


def find_quick_try_samples() -> list:
    samples_dir = os.path.join(BASE_DIR, "samples")
    if not os.path.isdir(samples_dir):
        return []
    found = []
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        found.extend(glob.glob(os.path.join(samples_dir, ext)))
    return sorted(found)[:3]


def stream_ai_summary(res: dict):
    items = res["detected_classes"]
    ratio = res["visual_waste_ratio_pct"]
    conf = res["mean_confidence"]
    if not items:
        text = (
            "No leftover food regions were detected inside the calibrated tray zone at the current "
            "confidence threshold. The plate appears clear or outside the reference boundary."
        )
    else:
        unique_items = ", ".join(sorted(set(items)))
        review_note = (
            "Low visual confidence detected—please verify the food label before logging."
            if res["needs_human_review"]
            else "Detection confidence is within normal operating range."
        )
        text = (
            f"Identified **{len(items)} food region(s)** ({unique_items}) covering "
            f"**{ratio:.1f}%** of the calibrated tray zone (mean confidence **{conf:.2f}**). "
            f"{review_note}"
        )
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.02)


with st.container(key="page_inspector_root"):
    st.markdown("### Live Tray Inspector")
    st.caption("Test the segmentation model with a tray image, quick-try sample, or live laptop webcam.")

    try:
        pipeline = get_pipeline()
        pipeline_error = None
    except Exception:
        pipeline = None
        pipeline_error = "The vision model could not be loaded. Check `models/pust_yolo11n_seg.pt`."

    if pipeline_error:
        st.error(pipeline_error)

    def run_inference_safely(bgr_frame: np.ndarray, conf_thresh: float, source_tag: str):
        if pipeline is None:
            st.error("Model unavailable. Please verify model weights in `models/`.")
            return
        if bgr_frame is None or bgr_frame.size == 0:
            st.warning("Could not decode that image. Please upload a valid JPG or PNG tray photo.")
            return
        try:
            with st.spinner("Segmenting food regions & calculating visual waste ratio..."):
                res = pipeline.process_frame(bgr_frame, conf_thresh=conf_thresh)
                res["source_tag"] = source_tag
                st.session_state.last_result = res
        except Exception:
            st.error("An unexpected error occurred while analyzing this frame. Please try another photo.")

    c_mode, c_opt = st.columns([2.2, 1.0])
    with c_mode:
        input_mode = st.radio(
            "Input Source",
            ["Upload Tray Image", "Browser Snapshot", "Live Webcam (OpenCV)"],
            horizontal=True,
            label_visibility="collapsed",
        )
    with c_opt:
        with st.expander("Detection Settings", expanded=False):
            conf_slider = st.slider("Confidence Threshold", 0.15, 0.85, CONFIDENCE_THRESHOLD, 0.05)
            enable_stage2 = st.checkbox("Show Stage 2 Mass Estimate (g)", value=False)
            auto_capture = st.checkbox(
                "Auto-Log Steady Tray (2s Lock)",
                value=True,
                help="In Live Webcam mode, logs 1 event after a tray stays steady for 2 seconds and waits until the tray is removed.",
            )

    sample_paths = find_quick_try_samples()
    if input_mode == "Upload Tray Image":
        if sample_paths:
            st.caption("Quick-try with verified PUST test images:")
            q_cols = st.columns(len(sample_paths))
            for idx, spath in enumerate(sample_paths):
                with q_cols[idx]:
                    if st.button(f"Try Sample {idx + 1}", key=f"qs_{idx}", use_container_width=True):
                        bgr = cv2.imread(spath)
                        run_inference_safely(bgr, conf_slider, source_tag=f"sample_{idx}_{os.path.basename(spath)}")
        else:
            st.caption("Tip: Add 2–3 `.jpg` images from `pust_test_samples.zip` into `samples/` for 1-click Quick-Try demos.")

    col_cam, col_res = st.columns([1.35, 1.0], gap="large")

    with col_cam:
        frame_placeholder = st.empty()
        stream_status_placeholder = st.empty()

        if input_mode == "Upload Tray Image":
            up_img = st.file_uploader("Upload a plate or tray photo (JPG, PNG)", type=["jpg", "jpeg", "png"])
            if up_img is not None:
                file_bytes = np.asarray(bytearray(up_img.read()), dtype=np.uint8)
                bgr_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                run_inference_safely(bgr_frame, conf_slider, source_tag=f"upload_{up_img.name}_{up_img.size}")

            if st.session_state.last_result is not None:
                rgb_vis = cv2.cvtColor(st.session_state.last_result["annotated_frame"], cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb_vis, caption="Segmented Tray Output", use_container_width=True)
            else:
                st.info("Upload a tray photo above or click a Quick-Try Sample to view segmentation masks.")

        elif input_mode == "Browser Snapshot":
            cam_img = st.camera_input("Align tray inside the frame and capture")
            if cam_img is not None:
                file_bytes = np.asarray(bytearray(cam_img.read()), dtype=np.uint8)
                bgr_frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                run_inference_safely(bgr_frame, conf_slider, source_tag=f"snapshot_{cam_img.size}")

            if st.session_state.last_result is not None:
                rgb_vis = cv2.cvtColor(st.session_state.last_result["annotated_frame"], cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb_vis, caption="Annotated Tray Snapshot", use_container_width=True)

        else:
            run_live = st.checkbox("Start Live Webcam Stream", value=False)
            if run_live:
                if pipeline is None:
                    st.error("Cannot start stream: vision model is not loaded.")
                else:
                    cap = cv2.VideoCapture(0)
                    if not cap.isOpened():
                        st.error("Webcam 0 is unavailable. Check camera permissions or switch to 'Browser Snapshot'.")
                    else:
                        steady_start = None
                        empty_start = None
                        tray_locked = False
                        anchor_ratio = None

                        try:
                            while run_live:
                                ret, frame = cap.read()
                                if not ret:
                                    st.warning("Camera stream ended unexpectedly.")
                                    break
                                res = pipeline.process_frame(frame, conf_thresh=conf_slider)
                                res["source_tag"] = "live_stream"
                                st.session_state.last_result = res

                                # Auto-capture stability logic (2s steady tray, reset on removal)
                                if auto_capture:
                                    ratio = res["visual_waste_ratio_pct"]
                                    has_food = len(res["detected_classes"]) > 0 and ratio >= 2.0
                                    now_t = time.time()

                                    if not tray_locked:
                                        if has_food:
                                            empty_start = None
                                            if steady_start is None or anchor_ratio is None or abs(ratio - anchor_ratio) > 6.0:
                                                steady_start = now_t
                                                anchor_ratio = ratio
                                            else:
                                                elapsed = now_t - steady_start
                                                if elapsed >= 2.0:
                                                    eid = log_waste_event(
                                                        detected_classes=res["detected_classes"],
                                                        mean_confidence=res["mean_confidence"],
                                                        visual_waste_ratio_pct=ratio,
                                                        estimated_mass_g=res["estimated_mass_g"] if res["calibration_validated"] else None,
                                                        estimation_method="Auto-Capture (2s Steady Tray Lock)",
                                                        human_verified=False,
                                                        is_sample_data=False,
                                                    )
                                                    tray_locked = True
                                                    stream_status_placeholder.success(
                                                        f"Auto-Logged `{eid}` ({', '.join(set(res['detected_classes']))}, {ratio:.1f}%). Remove tray to scan next plate."
                                                    )
                                                else:
                                                    stream_status_placeholder.info(
                                                        f"Tray detected—hold steady ({elapsed:.1f}/2.0s) to auto-log..."
                                                    )
                                        else:
                                            steady_start = None
                                            anchor_ratio = None
                                            stream_status_placeholder.caption("Waiting for tray inside calibration zone...")
                                    else:
                                        if not has_food:
                                            if empty_start is None:
                                                empty_start = now_t
                                            elif now_t - empty_start >= 1.0:
                                                tray_locked = False
                                                steady_start = None
                                                anchor_ratio = None
                                                stream_status_placeholder.info("Zone cleared—ready for next tray.")
                                        else:
                                            empty_start = None

                                rgb_vis = cv2.cvtColor(res["annotated_frame"], cv2.COLOR_BGR2RGB)
                                frame_placeholder.image(
                                    rgb_vis,
                                    caption=f"Live Stream | {res['fps']:.1f} FPS ({res['latency_ms']:.1f} ms)",
                                    use_container_width=True,
                                )
                                time.sleep(0.02)
                        finally:
                            cap.release()
            elif st.session_state.last_result is not None:
                rgb_vis = cv2.cvtColor(st.session_state.last_result["annotated_frame"], cv2.COLOR_BGR2RGB)
                frame_placeholder.image(rgb_vis, caption="Last Captured Frame", use_container_width=True)
            else:
                st.info("Enable 'Start Live Webcam Stream' above to run real-time detection.")

    with col_res:
        res = st.session_state.last_result
        if res is None:
            st.markdown(
                '<div class="result-card">'
                '<div style="font-weight:600; color:#0F172A; margin-bottom:0.35rem;">AI Assessment</div>'
                '<p style="font-size:0.88rem; color:#64748B; margin:0;">'
                'Analyze a tray photo or camera frame to view detected food classes, confidence, and visual waste coverage.'
                '</p></div>',
                unsafe_allow_html=True,
            )
        else:
            badge_html = (
                '<span class="badge-warn">Needs Verification (&lt;0.55)</span>'
                if res["needs_human_review"]
                else '<span class="badge-ok">Confident Detection</span>'
            )
            detected_str = ", ".join(sorted(set(res["detected_classes"]))) if res["detected_classes"] else "None"

            mass_li = ""
            if (enable_stage2 or res["calibration_validated"]) and res["estimated_mass_g"] is not None:
                if res["calibration_validated"]:
                    mae_txt = f"±{res['calibration_mae_g']:.1f}g MAE" if res.get("calibration_mae_g") is not None else "Calibrated"
                    mass_li = f"<li><strong>Stage 2 Mass Estimate:</strong> {res['estimated_mass_g']:.1f} g ({mae_txt})</li>"
                else:
                    mass_li = f"<li><strong>Stage 2 Mass Proxy:</strong> ~{res['estimated_mass_g']:.1f} g <em>(Unvalidated)</em></li>"

            card_html = (
                f'<div class="result-card">'
                f'<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:0.75rem;">'
                f'<span style="font-weight:700; font-size:0.98rem;">Tray Assessment</span>{badge_html}</div>'
                f'<ul style="margin:0; padding-left:1.15rem; font-size:0.9rem; line-height:1.75; color:#1E293B;">'
                f'<li><strong>Visual Waste Ratio:</strong> {res["visual_waste_ratio_pct"]:.2f}% of tray zone</li>'
                f'<li><strong>Detected Foods:</strong> {html.escape(detected_str)}</li>'
                f'<li><strong>Mean Confidence:</strong> {res["mean_confidence"]:.2f}</li>'
                f'<li><strong>Processing Speed:</strong> {res["latency_ms"]:.1f} ms ({res["fps"]:.1f} FPS)</li>'
                f'{mass_li}</ul></div>'
            )
            st.markdown(card_html, unsafe_allow_html=True)

            current_key = f"{res.get('source_tag')}_{res['visual_waste_ratio_pct']:.2f}_{len(res['detected_classes'])}"
            if res.get("source_tag") != "live_stream" and st.session_state.streamed_event_key != current_key:
                st.write_stream(stream_ai_summary(res))
                st.session_state.streamed_event_key = current_key

            all_options = sorted(list(set(PUST_DEFAULT_CLASSES + res["detected_classes"])))
            verified_classes = st.multiselect(
                "Human-in-the-Loop Class Verification",
                options=all_options,
                default=res["detected_classes"] if res["detected_classes"] else [],
            )

            if st.button("Finalize & Log Tray Event", type="primary", use_container_width=True):
                now_ts = time.time()
                if now_ts - st.session_state.last_logged_time < 3.0:
                    st.warning("Please wait 3 seconds before logging another tray to avoid duplicate counting.")
                else:
                    method_label = (
                        f"Stage 2 Calibrated Mass (MAE ±{res.get('calibration_mae_g', 0):.1f}g)"
                        if res["calibration_validated"]
                        else ("Stage 1 Polygon Ratio + Stage 2 Unvalidated Proxy" if enable_stage2 else "Stage 1: Visual Polygon Area Ratio")
                    )
                    eid = log_waste_event(
                        detected_classes=verified_classes if verified_classes else ["unclassified_leftover"],
                        mean_confidence=res["mean_confidence"],
                        visual_waste_ratio_pct=res["visual_waste_ratio_pct"],
                        estimated_mass_g=res["estimated_mass_g"] if (enable_stage2 or res["calibration_validated"]) else None,
                        estimation_method=method_label,
                        human_verified=(verified_classes != res["detected_classes"]) or res["needs_human_review"],
                        is_sample_data=False,
                    )
                    st.session_state.last_logged_time = now_ts
                    st.success(f"Saved event `{eid}` to SQLite.")

            if st.button("Open Analytics & Prevention  →", use_container_width=True):
                st.switch_page("views/analytics.py")