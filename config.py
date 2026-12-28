"""
config.py
Central configuration for WasteWise AI MVP.
Includes verified 16 PUST classes and editable baseline menu portion costs (BDT).
"""
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DB_PATH = os.path.join(DATA_DIR, "wastewise.db")

CUSTOM_MODEL_PATH = os.path.join(MODELS_DIR, "pust_yolo11n_seg.pt")
DEFAULT_FALLBACK_MODEL = "yolo11n-seg.pt"

PUST_DEFAULT_CLASSES = [
    "chaa", "chola", "chop", "daal", "egg", "fish",
    "mashed_potato", "matha", "meat", "puri", "rice",
    "ruti", "salad", "singara", "vegetable", "vegetable_roll"
]

TRAY_ROI_NORM = (0.15, 0.125, 0.85, 0.875)
CONFIDENCE_THRESHOLD = 0.35
UNCERTAINTY_FLAG_THRESHOLD = 0.55

CALIBRATION_VALIDATED = False
EMPIRICAL_DENSITY_GRAMS_PER_PCT = {
    "rice": 4.2, "ruti": 1.8, "puri": 2.1, "singara": 3.5,
    "chop": 3.0, "vegetable_roll": 3.2, "daal": 3.8, "fish": 4.0,
    "meat": 4.5, "egg": 3.6, "mashed_potato": 3.9, "salad": 1.5,
    "default": 2.8
}

# Editable baseline ingredient/serving cost per full portion in BDT (Bangladeshi University Canteen estimate)
DEFAULT_PORTION_COST_BDT = {
    "rice": 15.0,
    "ruti": 10.0,
    "puri": 10.0,
    "daal": 10.0,
    "vegetable": 20.0,
    "mashed_potato": 15.0,
    "salad": 8.0,
    "egg": 25.0,
    "fish": 55.0,
    "meat": 75.0,
    "chola": 20.0,
    "chop": 12.0,
    "singara": 10.0,
    "vegetable_roll": 20.0,
    "chaa": 10.0,
    "matha": 20.0,
    "default": 20.0
}