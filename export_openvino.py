"""
export_openvino.py
Exports models/pust_yolo11n_seg.pt to OpenVINO IR format for 3x-4x faster local inference
on Intel Core Ultra 7 155H CPU / Arc / NPU.
"""
import os
from ultralytics import YOLO
from config import CUSTOM_MODEL_PATH, MODELS_DIR

if not os.path.exists(CUSTOM_MODEL_PATH):
    raise FileNotFoundError(f"Missing model weights at {CUSTOM_MODEL_PATH}")

print("Exporting YOLO11n-seg to OpenVINO FP16...")
model = YOLO(CUSTOM_MODEL_PATH)
export_path = model.export(format="openvino", half=True, imgsz=640)
print(f"OpenVINO model successfully saved to: {export_path}")
print(f"Expected directory: {os.path.join(MODELS_DIR, 'pust_yolo11n_seg_openvino_model')}")