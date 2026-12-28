"""
database.py
Local SQLite operations for storing finalized tray waste events and sample demo data.
"""
import sqlite3
import json
import uuid
from datetime import datetime, timedelta
import pandas as pd
from config import DB_PATH


def get_connection():
    return sqlite3.connect(DB_PATH, check_same_thread=False)


def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS waste_events (
            event_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            meal_session TEXT NOT NULL,
            detected_classes TEXT NOT NULL,
            primary_class TEXT NOT NULL,
            mean_confidence REAL NOT NULL,
            visual_waste_ratio_pct REAL NOT NULL,
            estimated_mass_g REAL,
            estimation_method TEXT NOT NULL,
            human_verified INTEGER DEFAULT 0,
            is_sample_data INTEGER DEFAULT 0
        )
    """)
    conn.commit()
    conn.close()


def infer_meal_session(dt: datetime) -> str:
    hour = dt.hour
    if 6 <= hour < 11:
        return "Breakfast (06:00-11:00)"
    elif 11 <= hour < 16:
        return "Lunch (11:00-16:00)"
    elif 16 <= hour < 19:
        return "Afternoon Snacks (16:00-19:00)"
    else:
        return "Dinner (19:00+)"


def log_waste_event(
    detected_classes: list,
    mean_confidence: float,
    visual_waste_ratio_pct: float,
    estimated_mass_g: float = None,
    estimation_method: str = "Stage 1: Visual Polygon Area Ratio",
    human_verified: bool = False,
    is_sample_data: bool = False,
    custom_timestamp: datetime = None
) -> str:
    conn = get_connection()
    cursor = conn.cursor()
    event_id = f"TRAY-{uuid.uuid4().hex[:8].upper()}"
    now = custom_timestamp or datetime.now()
    session = infer_meal_session(now)
    primary_class = detected_classes[0] if detected_classes else "no_waste"

    cursor.execute("""
        INSERT INTO waste_events (
            event_id, timestamp, meal_session, detected_classes, primary_class,
            mean_confidence, visual_waste_ratio_pct, estimated_mass_g,
            estimation_method, human_verified, is_sample_data
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        event_id,
        now.strftime("%Y-%m-%d %H:%M:%S"),
        session,
        json.dumps(detected_classes),
        primary_class,
        round(float(mean_confidence), 3),
        round(float(visual_waste_ratio_pct), 2),
        round(float(estimated_mass_g), 1) if estimated_mass_g is not None else None,
        estimation_method,
        1 if human_verified else 0,
        1 if is_sample_data else 0
    ))
    conn.commit()
    conn.close()
    return event_id


def fetch_events(include_sample: bool = False) -> pd.DataFrame:
    conn = get_connection()
    query = "SELECT * FROM waste_events"
    if not include_sample:
        query += " WHERE is_sample_data = 0"
    query += " ORDER BY timestamp DESC"
    df = pd.read_sql_query(query, conn)
    conn.close()
    return df


def clear_sample_data():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM waste_events WHERE is_sample_data = 1")
    conn.commit()
    conn.close()


def seed_labeled_sample_data():
    """Inserts clearly labeled sample records ONLY for UI testing."""
    clear_sample_data()
    base_time = datetime.now()
    sample_records = [
        (["rice", "dal"], 0.84, 28.5, "Lunch (11:00-16:00)", -180),
        (["rice", "chicken_curry"], 0.79, 34.0, "Lunch (11:00-16:00)", -150),
        (["singara", "chaa"], 0.88, 19.2, "Afternoon Snacks (16:00-19:00)", -90),
        (["ruti", "bhaji"], 0.62, 22.4, "Breakfast (06:00-11:00)", -360),
        (["rice", "bhorta"], 0.81, 31.0, "Lunch (11:00-16:00)", -120),
        (["vegetable_roll"], 0.51, 15.8, "Afternoon Snacks (16:00-19:00)", -45),
    ]
    for classes, conf, ratio, _, mins_ago in sample_records:
        log_waste_event(
            detected_classes=classes,
            mean_confidence=conf,
            visual_waste_ratio_pct=ratio,
            estimated_mass_g=None,
            estimation_method="SAMPLE DATA (UI Preview Only)",
            human_verified=True,
            is_sample_data=True,
            custom_timestamp=base_time + timedelta(minutes=mins_ago)
        )