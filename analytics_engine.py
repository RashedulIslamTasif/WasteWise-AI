"""
analytics_engine.py
Transparent rule-based statistical engine that converts recorded SQLite waste events
into verifiable operational recommendations. Never fabricates causes or savings.
"""
import pandas as pd


def generate_operational_recommendations(df: pd.DataFrame) -> list:
    """
    Produces separated Observed Facts, Statistical Estimates, and Actionable Suggestions.
    """
    if df.empty:
        return [{
            "fact": "No live waste events recorded yet.",
            "estimate": "N/A (0 trays analyzed)",
            "suggestion": "Capture at least 3 tray return events using the webcam or upload test images to generate evidence-based recommendations."
        }]

    recommendations = []
    total_trays = len(df)
    avg_ratio = df["visual_waste_ratio_pct"].mean()

    # Rule 1: High-waste food category identification
    cat_stats = (
        df.groupby("primary_class")
        .agg(
            tray_count=("event_id", "count"),
            mean_waste_pct=("visual_waste_ratio_pct", "mean")
        )
        .reset_index()
        .sort_values(by=["tray_count", "mean_waste_pct"], ascending=False)
    )

    if not cat_stats.empty:
        top_cat = cat_stats.iloc[0]
        cat_share = (top_cat["tray_count"] / total_trays) * 100.0
        recommendations.append({
            "fact": f"Primary leftover item '{top_cat['primary_class']}' appeared in {int(top_cat['tray_count'])} of {total_trays} recorded trays ({cat_share:.1f}%).",
            "estimate": f"Mean Visual Waste Coverage for '{top_cat['primary_class']}' is {top_cat['mean_waste_pct']:.1f}% of the reference tray zone.",
            "suggestion": (
                f"Review standard serving scoop/portion size for '{top_cat['primary_class']}'. "
                f"Consider offering a 10-15% smaller default portion with free refills upon request."
            )
        })

    # Rule 2: High-waste meal session pattern
    session_stats = (
        df.groupby("meal_session")
        .agg(
            session_trays=("event_id", "count"),
            session_mean_pct=("visual_waste_ratio_pct", "mean")
        )
        .reset_index()
        .sort_values(by="session_mean_pct", ascending=False)
    )

    if not session_stats.empty:
        peak_session = session_stats.iloc[0]
        recommendations.append({
            "fact": f"Highest leftover intensity recorded during '{peak_session['meal_session']}' across {int(peak_session['session_trays'])} trays.",
            "estimate": f"Session mean visual waste ratio is {peak_session['session_mean_pct']:.1f}% (vs. overall average {avg_ratio:.1f}%).",
            "suggestion": f"Audit batch cooking schedule 30 minutes prior to the end of '{peak_session['meal_session']}' to prevent over-staging."
        })

    # Rule 3: Model uncertainty & domain adaptation check
    low_conf_count = int((df["mean_confidence"] < 0.55).sum())
    if low_conf_count > 0:
        recommendations.append({
            "fact": f"{low_conf_count} of {total_trays} tray events triggered low-confidence flags (<0.55).",
            "estimate": f"Uncertainty rate is {(low_conf_count / total_trays) * 100:.1f}%.",
            "suggestion": "Retrain YOLO11n-seg with additional post-consumption occluded leftover samples from this specific cafeteria lighting setup."
        })

    return recommendations