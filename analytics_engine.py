"""
analytics_engine.py
Selects the single highest-impact operational & financial advisory
from recorded SQLite waste events. Strictly separates facts from estimates.
"""
import pandas as pd
from config import DEFAULT_PORTION_COST_BDT


def add_cost_estimates(df: pd.DataFrame, portion_cost_bdt: dict = None) -> pd.DataFrame:
    """Computes an area-weighted BDT waste proxy per tray based on menu portion costs."""
    if df.empty:
        return df.copy()
    costs = portion_cost_bdt or DEFAULT_PORTION_COST_BDT
    out = df.copy()
    out["portion_cost_bdt"] = out["primary_class"].map(lambda c: costs.get(c, costs["default"]))
    out["est_waste_bdt"] = (out["visual_waste_ratio_pct"] / 40.0).clip(upper=1.0) * out["portion_cost_bdt"]
    return out


def generate_operational_recommendations(df: pd.DataFrame, portion_cost_bdt: dict = None) -> list:
    """Returns a single-item list containing the #1 highest-impact priority advisory."""
    if df.empty:
        return [{
            "title": "Awaiting Tray Observations",
            "fact": "No live waste events recorded yet.",
            "estimate": "N/A (0 trays analyzed)",
            "suggestion": "Log at least 3 trays in Live Tray Inspector to generate your top profit-saving advisory.",
        }]

    df_cost = add_cost_estimates(df, portion_cost_bdt)
    total_trays = len(df_cost)
    total_bdt_all = df_cost["est_waste_bdt"].sum()

    # Find the single highest-cost wasted food item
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
    top = cat_stats.iloc[0]
    top_item = top["primary_class"]
    share_pct = (top["tray_count"] / total_trays) * 100.0
    cost_share_pct = (top["total_bdt"] / max(1e-6, total_bdt_all)) * 100.0

    # Find which meal session has the most leftovers for this specific item
    item_df = df_cost[df_cost["primary_class"] == top_item]
    peak_session = item_df["meal_session"].mode().iloc[0] if not item_df.empty else "Peak Hours"

    if top["mean_waste_pct"] >= 35.0:
        action = (
            f"'{top_item}' shows very high leftover coverage ({top['mean_waste_pct']:.1f}%). "
            f"Audit cooking quality/temperature during {peak_session} AND cut default serving size by 15–20% "
            f"(offer free half-refills on request)."
        )
    else:
        action = (
            f"Switch to a 10–15% smaller default scoop/portion for '{top_item}' during {peak_session} "
            f"(with optional free refill) and trim final batch prep 30 mins before closing."
        )

    return [{
        "title": f"Top Priority: Target '{top_item}' Waste in {peak_session}",
        "fact": (
            f"'{top_item}' was the primary leftover in {int(top['tray_count'])} of {total_trays} trays "
            f"({share_pct:.1f}%), peaking during {peak_session}."
        ),
        "estimate": (
            f"Mean leftover area: {top['mean_waste_pct']:.1f}% | Est. ingredient loss: "
            f"~৳{top['total_bdt']:.0f} ({cost_share_pct:.0f}% of total logged waste cost)."
        ),
        "suggestion": action,
    }]