"""
config.py
Central configuration for WasteWise AI MVP.
Separates verified dataset classes, camera ROI settings, and calibration constants.
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DB_PATH = os.path.join(DATA_DIR, "wastewise.db")

# Model paths: Uses fine-tuned PUST weights if available; gracefully falls back to pretrained yolo11n-seg.pt
CUSTOM_MODEL_PATH = os.path.join(MODELS_DIR, "pust_yolo11n_seg.pt")
DEFAULT_FALLBACK_MODEL = "yolo11n-seg.pt"

# 16 classes from PUST Cafeteria Food Image Dataset (Mendeley DOI: 10.17632/fn6yhzjz83.2)
# Note: When your custom model loads, Ultralytics automatically reads the exact class names embedded in model.names.
PUST_DEFAULT_CLASSES = [
    "rice", "ruti", "paratha", "dal", "bhaji", "bhorta",
    "chicken_curry", "beef_curry", "fish_curry", "egg_curry",
    "singara", "samucha", "vegetable_roll", "chaa", "matha", "sweet"
]

# Tray-Return Region of Interest (ROI) as normalized coordinates (x1, y1, x2, y2)
# Represents the fixed reference plate/tray zone in the center of the camera frame (70% width x 75% height)
TRAY_ROI_NORM = (0.15, 0.125, 0.85, 0.875)

# Uncertainty threshold: predictions below this confidence trigger Human-in-the-Loop verification
CONFIDENCE_THRESHOLD = 0.35
UNCERTAINTY_FLAG_THRESHOLD = 0.55

# Stage 2: Empirical Digital Density Calibration Table (grams per 1% of ROI area at fixed 45cm camera height)
# IMPORTANT: Marked as UNVALIDATED until calibrated with a physical kitchen scale.
CALIBRATION_VALIDATED = False
EMPIRICAL_DENSITY_GRAMS_PER_PCT = {
    "rice": 4.2,
    "ruti": 1.8,
    "singara": 3.5,
    "vegetable_roll": 3.2,
    "default": 2.8
}