"""
vision_pipeline.py
Handles OpenVINO / YOLO11n-seg model loading, live inference, polygon mask area,
and Stage 1 / Stage 2 waste quantity estimation.
"""
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO
from config import (
    CUSTOM_MODEL_PATH,
    OPENVINO_MODEL_DIR,
    DEFAULT_FALLBACK_MODEL,
    TRAY_ROI_NORM,
    CONFIDENCE_THRESHOLD,
    UNCERTAINTY_FLAG_THRESHOLD,
    load_calibration,
)


class WasteVisionPipeline:
    def __init__(self):
        self.is_custom_model = False
        self.model_source = "Pretrained YOLO11n-seg (Fallback)"
        self.model = None

        # Priority 1: OpenVINO exported PUST model (fastest on Intel Core Ultra CPU/Arc)
        if os.path.isdir(OPENVINO_MODEL_DIR):
            try:
                import openvino  # noqa: F401
                self.model = YOLO(OPENVINO_MODEL_DIR, task="segment")
                self.is_custom_model = True
                self.model_source = "Fine-Tuned PUST YOLO11n-seg (OpenVINO)"
            except Exception:
                self.model = None

        # Priority 2: PyTorch fine-tuned PUST weights (.pt)
        if self.model is None and os.path.exists(CUSTOM_MODEL_PATH):
            self.model = YOLO(CUSTOM_MODEL_PATH)
            self.is_custom_model = True
            self.model_source = "Fine-Tuned PUST YOLO11n-seg"

        # Priority 3: Pretrained COCO fallback
        if self.model is None:
            self.model = YOLO(DEFAULT_FALLBACK_MODEL)

        self.class_names = self.model.names

    def process_frame(self, frame: np.ndarray, conf_thresh: float = CONFIDENCE_THRESHOLD) -> dict:
        t0 = time.perf_counter()
        h, w, _ = frame.shape
        annotated = frame.copy()

        rx1 = int(TRAY_ROI_NORM[0] * w)
        ry1 = int(TRAY_ROI_NORM[1] * h)
        rx2 = int(TRAY_ROI_NORM[2] * w)
        ry2 = int(TRAY_ROI_NORM[3] * h)
        roi_area_px = max(1, (rx2 - rx1) * (ry2 - ry1))

        cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (37, 99, 235), 2)
        cv2.putText(
            annotated,
            "TRAY RETURN CALIBRATION ZONE (Place Plate Inside)",
            (rx1 + 8, max(24, ry1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (37, 99, 235),
            2,
        )

        results = self.model.predict(frame, conf=conf_thresh, verbose=False)[0]

        union_mask = np.zeros((h, w), dtype=np.uint8)
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        roi_mask[ry1:ry2, rx1:rx2] = 1

        detected_items = []
        confidences = []

        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes
            masks = results.masks

            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                cls_name = self.class_names.get(cls_id, f"class_{cls_id}")
                bx1, by1, bx2, by2 = map(int, boxes.xyxy[i].tolist())

                cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
                if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                    continue

                detected_items.append(cls_name)
                confidences.append(conf)

                if masks is not None and i < len(masks.xy):
                    poly = np.array(masks.xy[i], dtype=np.int32)
                    if len(poly) >= 3:
                        cv2.fillPoly(union_mask, [poly], 1)
                        color = (16, 185, 129) if conf >= UNCERTAINTY_FLAG_THRESHOLD else (0, 158, 245)
                        overlay = annotated.copy()
                        cv2.fillPoly(overlay, [poly], color)
                        cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0, annotated)
                        cv2.polylines(annotated, [poly], True, color, 2)
                else:
                    cv2.rectangle(union_mask, (bx1, by1), (bx2, by2), 1, -1)
                    cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (16, 185, 129), 2)

                label = f"{cls_name} ({conf:.2f})"
                cv2.putText(
                    annotated,
                    label,
                    (bx1, max(20, by1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (20, 20, 20),
                    2,
                )

        effective_waste_mask = cv2.bitwise_and(union_mask, roi_mask)
        waste_pixels = int(np.sum(effective_waste_mask))
        visual_waste_ratio_pct = min(100.0, (waste_pixels / roi_area_px) * 100.0)

        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        needs_human_review = (len(confidences) > 0) and (mean_conf < UNCERTAINTY_FLAG_THRESHOLD)

        cal = load_calibration()
        estimated_mass_g = None
        if visual_waste_ratio_pct > 0 and detected_items:
            primary_cls = detected_items[0]
            density = cal["densities"].get(primary_cls, cal["densities"].get("default", 2.8))
            estimated_mass_g = visual_waste_ratio_pct * density

        latency_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(1.0, latency_ms)

        return {
            "annotated_frame": annotated,
            "detected_classes": detected_items,
            "mean_confidence": mean_conf,
            "visual_waste_ratio_pct": visual_waste_ratio_pct,
            "estimated_mass_g": estimated_mass_g,
            "calibration_validated": cal["validated"],
            "calibration_mae_g": cal.get("mae_g"),
            "needs_human_review": needs_human_review,
            "latency_ms": latency_ms,
            "fps": fps,
            "model_source": self.model_source,
        }