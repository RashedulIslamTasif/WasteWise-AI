# WasteWise AI

**See the Waste. Understand the Cause. Prevent the Next Meal.**

WasteWise AI is a local-first, privacy-preserving computer vision decision-support platform for university canteens and institutional kitchens. Built for the **International AI Builders Congress 2026**, it segments leftover plate food in real time using `YOLO11n-seg`, quantifies visual waste coverage without expensive smart scales, and generates profit-oriented portion recommendations.

---

## Core Features (MVP)

1. **Real-Time Leftover Segmentation (`views/inspector.py`)**
   - Supports uploaded plate photos, browser camera snapshots, and live OpenCV laptop webcam streams.
   - Uses a calibrated **Tray Return Calibration Zone (ROI)** and `YOLO11n-seg` polygon masks across **16 Bangladeshi cafeteria food classes**.
   - Includes **Auto-Capture Steady Tray (2s Lock)** with removal reset to prevent counting the same tray repeatedly across video frames.
2. **Honest Two-Stage Quantity Estimation (`vision_pipeline.py`)**
   - **Stage 1 (Default):** Computes **Visual Waste Ratio (%)** = `(Segmented Leftover Polygon Area / Tray ROI Area) × 100`.
   - **Stage 2 (Calibration Workflow):** Reports gram mass estimates **only** after ≥3 physical kitchen-scale calibration pairs are recorded in `data/calibration.json` with computed **MAE (g)**.
3. **Uncertainty-Aware Human-in-the-Loop (HITL)**
   - Automatically flags low-confidence predictions (`mean confidence < 0.55`) for 1-click operator label verification before committing to SQLite.
4. **Canteen Profit & Prevention Analytics (`views/analytics.py`)**
   - Local SQLite storage (`data/wastewise.db`) with strict separation between labeled UI sample records and live tray captures.
   - Editable per-dish costs (`BDT`), meal-session waste trends, a **Single Top-Priority Profit Advisory**, CSV export, and a **Monthly Profit Recovery Simulator**.

---

## Dataset & Verified Model Benchmarks

- **Primary Dataset:** *PUST Cafeteria Food Image Dataset V2* (Mendeley Data DOI: `10.17632/fn6yhzjz83.2`, License: **CC BY 4.0** — Yeasmin et al., 2026).
- **16 Verified Classes:** `chaa`, `chola`, `chop`, `daal`, `egg`, `fish`, `mashed_potato`, `matha`, `meat`, `puri`, `rice`, `ruti`, `salad`, `singara`, `vegetable`, `vegetable_roll`.
- **Dataset Cleaning Finding:** Automated label verification flagged and excluded `304/1512` train and `15/108` test out-of-bounds bounding boxes (`>1.0` normalized coordinates) in `yolo_detect`, whereas `yolo_seg` polygon annotations were 100% clean (`1512` train / `108` valid / `108` test images, `409` test instances).

### Held-Out Test Split Comparison (25 Epochs, `640×640`, Google Colab T4 GPU)

| Model Candidate | Task | Box mAP50 | Box mAP50-95 | Mask mAP50 | Mask mAP50-95 | Weights Size |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `YOLO11n` | Object Detection | 0.8661 | 0.5717 | — | — | 5.5 MB |
| **`YOLO11n-seg` (Selected)** | **Instance Segmentation** | **0.9229** | **0.8160** | **0.9103** | **0.8043** | **6.0 MB** |

- **Local Runtime Latency:** Measured `185.1 ms (5.4 FPS)` on CPU PyTorch (`Intel Core Ultra 7 155H`, 16 GB RAM). Optional OpenVINO IR export (`export_openvino.py`) is included for Intel hardware acceleration.

---

## Project Structure

```text
Wastewise_AI/
├── app.py                   # 3-page entrypoint using st.navigation(position="top")
├── shared_ui.py             # Shared Light-Mode styling and cached model loader
├── config.py                # Paths, ROI, dynamic menu costs (BDT), and calibration JSON helpers
├── database.py              # Local SQLite CRUD & strict live/sample separation
├── vision_pipeline.py       # OpenVINO/PyTorch YOLO11n-seg inference & Stage 1/2 estimator
├── analytics_engine.py      # Cost-weighted waste estimator & #1 priority advisory engine
├── export_openvino.py       # Optional OpenVINO FP16 exporter for Intel CPUs/GPUs
├── train_and_evaluate.py    # Reproducible Colab/local training & benchmark script
├── requirements.txt         # Python dependencies
├── views/
│   ├── overview.py          # Page 1: Hero, 3-step flow & model transparency summary
│   ├── inspector.py         # Page 2: Live Tray Inspector, Auto-Capture & HITL verification
│   └── analytics.py         # Page 3: Profit KPIs, charts, menu cost editor & scale calibration
├── models/                  # Place pust_yolo11n_seg.pt (and OpenVINO folder) here
├── samples/                 # Optional 1-click Quick-Try PUST test images
└── data/                    # Auto-created SQLite DB, menu_costs.json, and calibration.json