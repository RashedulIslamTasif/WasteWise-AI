"""
vision_pipeline.py
Handles YOLO11n-seg model loading, live frame inference, polygon mask area calculation,
tray ROI overlay, and Stage 1 / Stage 2 waste quantity estimation.
"""
import os
import time
import cv2
import numpy as np
from ultralytics import YOLO
from config import (
    CUSTOM_MODEL_PATH,
    DEFAULT_FALLBACK_MODEL,
    TRAY_ROI_NORM,
    CONFIDENCE_THRESHOLD,
    UNCERTAINTY_FLAG_THRESHOLD,
    CALIBRATION_VALIDATED,
    EMPIRICAL_DENSITY_GRAMS_PER_PCT,
)


class WasteVisionPipeline:
    def __init__(self):
        self.is_custom_model = os.path.exists(CUSTOM_MODEL_PATH)
        self.model_path = CUSTOM_MODEL_PATH if self.is_custom_model else DEFAULT_FALLBACK_MODEL
        self.model_source = (
            "Fine-Tuned PUST YOLO11n-seg"
            if self.is_custom_model
            else "Pretrained YOLO11n-seg (Fallback)"
        )
        self.model = YOLO(self.model_path)
        self.class_names = self.model.names

    def process_frame(self, frame: np.ndarray, conf_thresh: float = CONFIDENCE_THRESHOLD) -> dict:
        """
        Runs segmentation on a BGR frame, restricts measurement to the fixed Tray ROI,
        and calculates Stage 1 Visual Waste Ratio (%) and optional Stage 2 Mass.
        """
        t0 = time.perf_counter()
        h, w, _ = frame.shape
        annotated = frame.copy()

        # Calculate pixel coordinates of the fixed Tray-Return ROI
        rx1 = int(TRAY_ROI_NORM[0] * w)
        ry1 = int(TRAY_ROI_NORM[1] * h)
        rx2 = int(TRAY_ROI_NORM[2] * w)
        ry2 = int(TRAY_ROI_NORM[3] * h)
        roi_area_px = max(1, (rx2 - rx1) * (ry2 - ry1))

        # Draw Tray-Return Reference Zone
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

        # Run YOLO11 inference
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

                # Check if detection center lies inside the Tray ROI
                cx, cy = (bx1 + bx2) // 2, (by1 + by2) // 2
                if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                    continue

                detected_items.append(cls_name)
                confidences.append(conf)

                # If segmentation masks exist, rasterize polygon for exact pixel area
                if masks is not None and i < len(masks.xy):
                    poly = np.array(masks.xy[i], dtype=np.int32)
                    if len(poly) >= 3:
                        cv2.fillPoly(union_mask, [poly], 1)
                        # Draw translucent green/amber overlay depending on confidence
                        color = (16, 185, 129) if conf >= UNCERTAINTY_FLAG_THRESHOLD else (0, 158, 245)
                        overlay = annotated.copy()
                        cv2.fillPoly(overlay, [poly], color)
                        cv2.addWeighted(overlay, 0.35, annotated, 0.65, 0, annotated)
                        cv2.polylines(annotated, [poly], True, color, 2)
                else:
                    # Fallback to bounding box clipped to ROI if using non-seg model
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

        # Compute exact pixel coverage strictly inside the Tray ROI
        effective_waste_mask = cv2.bitwise_and(union_mask, roi_mask)
        waste_pixels = int(np.sum(effective_waste_mask))
        visual_waste_ratio_pct = min(100.0, (waste_pixels / roi_area_px) * 100.0)

        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        needs_human_review = (len(confidences) > 0) and (mean_conf < UNCERTAINTY_FLAG_THRESHOLD)

        # Stage 2: Mass Estimation (Only reported as validated if calibration flag is True)
        estimated_mass_g = None
        if visual_waste_ratio_pct > 0 and detected_items:
            primary_cls = detected_items[0]
            density = EMPIRICAL_DENSITY_GRAMS_PER_PCT.get(
                primary_cls, EMPIRICAL_DENSITY_GRAMS_PER_PCT["default"]
            )
            estimated_mass_g = visual_waste_ratio_pct * density

        latency_ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(1.0, latency_ms)

        return {
            "annotated_frame": annotated,
            "detected_classes": detected_items,
            "mean_confidence": mean_conf,
            "visual_waste_ratio_pct": visual_waste_ratio_pct,
            "estimated_mass_g": estimated_mass_g,
            "calibration_validated": CALIBRATION_VALIDATED,
            "needs_human_review": needs_human_review,
            "latency_ms": latency_ms,
            "fps": fps,
            "model_source": self.model_source,
        }