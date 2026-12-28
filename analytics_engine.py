"""
analytics_engine.py
Converts recorded SQLite waste events into operational & financial insights.
Separates Observed Facts, Area-Weighted Estimates, and Actionable Suggestions.
"""
import pandas as pd
from config import DEFAULT_PORTION_COST_BDT


def add_cost_estimates(df: pd.DataFrame, portion_cost_bdt: dict = None) -> pd.DataFrame:
    """Computes an area-weighted BDT waste proxy per tray based on menu portion costs."""
    if df.empty:
        return df.copy()
    costs = portion_cost_bdt or DEFAULT_PORTION_COST_BDT
    out = df.copy()
    # Area-weighted proxy: assumes 40% tray coverage roughly reflects a full wasted serving reference.
    # Capped at 100% of the item's serving cost; explicitly labeled as an unweighed estimate.
    out["portion_cost_bdt"] = out["primary_class"].map(lambda c: costs.get(c, costs["default"]))
    out["est_waste_bdt"] = (out["visual_waste_ratio_pct"] / 40.0).clip(upper=1.0) * out["portion_cost_bdt"]
    return out


def generate_operational_recommendations(df: pd.DataFrame, portion_cost_bdt: dict = None) -> list:
    if df.empty:
        return [{
            "fact": "No live waste events recorded yet.",
            "estimate": "N/A (0 trays analyzed)",
            "suggestion": "Log at least 3 trays in Live Tray Inspector to unlock profit and portion advisories.",
        }]

    df_cost = add_cost_estimates(df, portion_cost_bdt)
    recommendations = []
    total_trays = len(df_cost)
    avg_ratio = df_cost["visual_waste_ratio_pct"].mean()

    # Rule 1: Highest financial loss item
    cat_stats = (
        df_cost.groupby("primary_class")
        .agg(
            tray_count=("event_id", "count"),
            mean_waste_pct=("visual_waste_ratio_pct", "mean"),
            total_bdt=("est_waste_bdt", "sum"),
        )
        .reset_index()
        .sort_values(by=["total_bdt", "tray_count"], ascending=False)
    )

    if not cat_stats.empty:
        top = cat_stats.iloc[0]
        share = (top["tray_count"] / total_trays) * 100.0
        recommendations.append({
            "fact": f"'{top['primary_class']}' was the primary leftover in {int(top['tray_count'])}/{total_trays} trays ({share:.1f}%).",
            "estimate": f"Mean coverage: {top['mean_waste_pct']:.1f}% | Est. wasted ingredient value: ~৳{top['total_bdt']:.0f} across logged trays.",
            "suggestion": (
                f"Test a 15% smaller default serving for '{top['primary_class']}' (with free half-refill on request) "
                f"to cut avoidable ingredient cost without lowering customer satisfaction."
            ),
        })

    # Rule 2: Peak waste meal session
    sess_stats = (
        df_cost.groupby("meal_session")
        .agg(
            trays=("event_id", "count"),
            mean_pct=("visual_waste_ratio_pct", "mean"),
            bdt_sum=("est_waste_bdt", "sum"),
        )
        .reset_index()
        .sort_values(by="mean_pct", ascending=False)
    )

    if not sess_stats.empty:
        peak = sess_stats.iloc[0]
        recommendations.append({
            "fact": f"Peak leftover intensity occurred in '{peak['meal_session']}' ({int(peak['trays'])} trays).",
            "estimate": f"Session waste ratio: {peak['mean_pct']:.1f}% (vs. overall {avg_ratio:.1f}%) | Est. loss: ~৳{peak['bdt_sum']:.0f}.",
            "suggestion": f"Reduce final batch cooking volume 30 minutes before the end of '{peak['meal_session']}'.",
        })

    # Rule 3: Quality / taste check for persistently high leftovers
    high_ratio_cats = cat_stats[cat_stats["mean_waste_pct"] >= 35.0]
    if not high_ratio_cats.empty:
        item_name = high_ratio_cats.iloc[0]["primary_class"]
        recommendations.append({
            "fact": f"'{item_name}' averaged ≥35% tray leftover coverage when left behind.",
            "estimate": f"Mean leftover area for '{item_name}' is {high_ratio_cats.iloc[0]['mean_waste_pct']:.1f}%.",
            "suggestion": (
                f"Audit recipe consistency, temperature, and seasoning for '{item_name}'—"
                f"high plate leftovers often signal quality dissatisfaction."
            ),
        })

    return recommendations