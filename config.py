"""
config.py
Central configuration for WasteWise AI MVP.
"""
import os
import json

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

DB_PATH = os.path.join(DATA_DIR, "wastewise.db")
MENU_COSTS_FILE = os.path.join(DATA_DIR, "menu_costs.json")
CALIBRATION_FILE = os.path.join(DATA_DIR, "calibration.json")

CUSTOM_MODEL_PATH = os.path.join(MODELS_DIR, "pust_yolo11n_seg.pt")
OPENVINO_MODEL_DIR = os.path.join(MODELS_DIR, "pust_yolo11n_seg_openvino_model")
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
    "default": 2.8,
}

DEFAULT_PORTION_COST_BDT = {
    "rice": 15.0, "ruti": 10.0, "puri": 10.0, "daal": 10.0,
    "vegetable": 20.0, "mashed_potato": 15.0, "salad": 8.0, "egg": 25.0,
    "fish": 55.0, "meat": 75.0, "chola": 20.0, "chop": 12.0,
    "singara": 10.0, "vegetable_roll": 20.0, "chaa": 10.0, "matha": 20.0,
    "default": 20.0,
}


def load_menu_costs() -> dict:
    costs = DEFAULT_PORTION_COST_BDT.copy()
    if os.path.exists(MENU_COSTS_FILE):
        try:
            with open(MENU_COSTS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                costs.update({k: float(v) for k, v in saved.items()})
        except Exception:
            pass
    return costs


def save_menu_costs(costs: dict):
    with open(MENU_COSTS_FILE, "w", encoding="utf-8") as f:
        json.dump(costs, f, indent=2)


def load_calibration() -> dict:
    default_state = {
        "validated": False,
        "mae_g": None,
        "n_samples": 0,
        "samples": [],
        "densities": EMPIRICAL_DENSITY_GRAMS_PER_PCT.copy(),
    }
    if os.path.exists(CALIBRATION_FILE):
        try:
            with open(CALIBRATION_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                default_state.update(data)
        except Exception:
            pass
    return default_state


def save_calibration(cal_data: dict):
    with open(CALIBRATION_FILE, "w", encoding="utf-8") as f:
        json.dump(cal_data, f, indent=2)