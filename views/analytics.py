"""
views/analytics.py
Page 3: Single Top-Priority Advisory, Editable Menu Costs (BDT),
Stage 2 Kitchen Scale Calibration Workflow, Trends & CSV Export.
"""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import mean_absolute_error

from config import (
    PUST_DEFAULT_CLASSES,
    load_menu_costs,
    save_menu_costs,
    load_calibration,
    save_calibration,
)
from database import fetch_events, seed_labeled_sample_data, clear_sample_data
from analytics_engine import add_cost_estimates, generate_operational_recommendations

with st.container(key="page_analytics_root"):
    st.markdown("### Canteen Waste Analytics & Profit Prevention")
    st.caption("Track leftover patterns, customize menu prices, calibrate weight measurements, and view your top profit action.")

    menu_costs = load_menu_costs()
    cal_data = load_calibration()

    c_tog, c_btn1, c_btn2, c_btn3 = st.columns([2.0, 0.9, 0.9, 1.1])
    with c_tog:
        show_sample = st.checkbox("Include Labeled UI Sample Data", value=False)
    with c_btn1:
        if st.button("Load Sample", use_container_width=True):
            seed_labeled_sample_data()
            st.rerun()
    with c_btn2:
        if st.button("Clear Sample", use_container_width=True):
            clear_sample_data()
            st.rerun()

    df_raw = fetch_events(include_sample=show_sample)
    df_events = add_cost_estimates(df_raw, menu_costs)

    with c_btn3:
        if not df_events.empty:
            csv_bytes = df_events.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Export CSV",
                data=csv_bytes,
                file_name="wastewise_canteen_report.csv",
                mime="text/csv",
                use_container_width=True,
            )

    if show_sample and not df_events.empty and (df_events["is_sample_data"] == 1).any():
        st.warning("Displaying clearly labeled sample data for UI preview. Uncheck 'Include Labeled UI Sample Data' for live-only metrics.")

    st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    total_trays = len(df_events)
    avg_visual_ratio = df_events["visual_waste_ratio_pct"].mean() if total_trays > 0 else 0.0
    total_est_bdt = df_events["est_waste_bdt"].sum() if total_trays > 0 else 0.0
    top_wasted_item = df_events["primary_class"].mode().iloc[0] if total_trays > 0 else "N/A"

    m1.metric("Trays Processed", f"{total_trays}")
    m2.metric("Mean Visual Waste Ratio", f"{avg_visual_ratio:.1f}%")
    m3.metric(
        "Est. Logged Waste Cost*",
        f"৳{total_est_bdt:.0f}",
        help="Area-weighted estimate based on your configured BDT portion costs.",
    )
    m4.metric("Top Leftover Category", f"{top_wasted_item}")

    if df_events.empty:
        st.info("No finalized tray events found yet. Inspect and save a tray on Live Tray Inspector, or click 'Load Sample' above.")
        if st.button("Go to Live Tray Inspector  →", type="primary"):
            st.switch_page("views/inspector.py")
    else:
        st.markdown("<div style='height:1rem;'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            cat_df = (
                df_events.groupby("primary_class", as_index=False)
                .agg(trays=("event_id", "count"), est_bdt=("est_waste_bdt", "sum"))
                .sort_values("est_bdt", ascending=False)
            )
            fig_cat = px.bar(
                cat_df,
                x="primary_class",
                y="est_bdt",
                text="trays",
                labels={"primary_class": "Food Category", "est_bdt": "Est. Wasted Value (BDT)"},
                title="Estimated Cost Loss (BDT) & Tray Count by Dish",
                color_discrete_sequence=["#2563EB"],
            )
            fig_cat.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=320, margin=dict(t=40, b=20))
            st.plotly_chart(fig_cat, use_container_width=True)

        with c2:
            sess_df = (
                df_events.groupby("meal_session", as_index=False)
                .agg(mean_ratio=("visual_waste_ratio_pct", "mean"), count=("event_id", "count"))
            )
            fig_sess = px.bar(
                sess_df,
                x="meal_session",
                y="mean_ratio",
                text="count",
                labels={"meal_session": "Meal Session", "mean_ratio": "Mean Visual Waste (%)"},
                title="Waste Intensity by Meal Session",
                color_discrete_sequence=["#475569"],
            )
            fig_sess.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=320, margin=dict(t=40, b=20))
            st.plotly_chart(fig_sess, use_container_width=True)

        col_rec, col_tbl = st.columns([1.05, 1.35], gap="large")
        with col_rec:
            st.markdown("##### Top Priority Action for Profit")
            best_rec = generate_operational_recommendations(df_events, menu_costs)[0]
            with st.container(border=True):
                st.markdown(f"**{best_rec['title']}**")
                st.markdown(f"- **Observed Fact:** {best_rec['fact']}")
                st.markdown(f"- **Cost Estimate:** {best_rec['estimate']}")
                st.markdown(f"- **Best Action:** {best_rec['suggestion']}")

        with col_tbl:
            st.markdown("##### Recent Finalized Waste Events (SQLite)")
            display_cols = [
                "event_id", "timestamp", "meal_session", "primary_class",
                "visual_waste_ratio_pct", "est_waste_bdt", "is_sample_data"
            ]
            st.dataframe(df_events[display_cols].head(12), use_container_width=True, hide_index=True)

    st.markdown("---")

    # --- LEVEL 1 UPGRADE: EDITABLE CANTEEN MENU COSTS (BDT) ---
    with st.expander("Customize Canteen Dish Costs (BDT per Full Portion)", expanded=False):
        st.caption("Edit ingredient/serving costs to match your local canteen menu. Charts and advisories update immediately.")
        cost_rows = [{"Food Class": k, "Cost (BDT)": float(menu_costs.get(k, 20.0))} for k in PUST_DEFAULT_CLASSES]
        edited_df = st.data_editor(
            pd.DataFrame(cost_rows),
            hide_index=True,
            use_container_width=True,
            column_config={
                "Food Class": st.column_config.TextColumn(disabled=True),
                "Cost (BDT)": st.column_config.NumberColumn(min_value=1.0, max_value=1000.0, step=1.0),
            },
        )
        if st.button("Save Custom Menu Costs", type="primary"):
            new_costs = menu_costs.copy()
            for _, row in edited_df.iterrows():
                new_costs[row["Food Class"]] = float(row["Cost (BDT)"])
            save_menu_costs(new_costs)
            st.success("Menu costs saved! Refreshing analytics...")
            st.rerun()

    # --- LEVEL 2 UPGRADE: STAGE 2 KITCHEN SCALE CALIBRATION WORKFLOW ---
    status_tag = (
        f"VALIDATED (n={cal_data['n_samples']}, MAE ±{cal_data['mae_g']:.1f}g)"
        if cal_data["validated"] and cal_data["mae_g"] is not None
        else "UNVALIDATED (Needs ≥3 Kitchen Scale Measurements)"
    )
    with st.expander(f"Stage 2 Kitchen Scale Calibration — Status: {status_tag}", expanded=False):
        st.caption(
            "Weigh 3–10 real leftover plates on a digital kitchen scale at a fixed camera height. "
            "Record the food class, visual ratio (%) shown by the Inspector, and true measured weight (g) below."
        )
        cs1, cs2, cs3, cs4 = st.columns([1.2, 1.0, 1.0, 0.9])
        with cs1:
            cal_cls = st.selectbox("Food Class", PUST_DEFAULT_CLASSES)
        with cs2:
            cal_ratio = st.number_input("Visual Waste Ratio (%)", min_value=1.0, max_value=100.0, value=25.0, step=1.0)
        with cs3:
            cal_grams = st.number_input("Measured Scale Weight (g)", min_value=1.0, max_value=2000.0, value=95.0, step=5.0)
        with cs4:
            st.markdown("<div style='height:1.7rem;'></div>", unsafe_allow_html=True)
            if st.button("Add Calibration Pair", use_container_width=True):
                samples = cal_data.get("samples", [])
                samples.append({"food_class": cal_cls, "visual_ratio_pct": float(cal_ratio), "measured_g": float(cal_grams)})

                # Recompute empirical digital densities (grams per 1% visual area) and MAE
                df_cal = pd.DataFrame(samples)
                densities = cal_data["densities"].copy()
                global_density = float(df_cal["measured_g"].sum() / max(1e-6, df_cal["visual_ratio_pct"].sum()))
                densities["default"] = round(global_density, 3)

                for cls_name, grp in df_cal.groupby("food_class"):
                    densities[cls_name] = round(float(grp["measured_g"].sum() / max(1e-6, grp["visual_ratio_pct"].sum())), 3)

                preds = [row["visual_ratio_pct"] * densities.get(row["food_class"], global_density) for _, row in df_cal.iterrows()]
                mae_val = float(mean_absolute_error(df_cal["measured_g"], preds))

                cal_data["samples"] = samples
                cal_data["densities"] = densities
                cal_data["n_samples"] = len(samples)
                cal_data["mae_g"] = round(mae_val, 2)
                cal_data["validated"] = len(samples) >= 3
                save_calibration(cal_data)
                st.success(f"Calibration updated! ({len(samples)} samples, MAE = ±{mae_val:.1f}g)")
                st.rerun()

        if cal_data.get("samples"):
            st.dataframe(pd.DataFrame(cal_data["samples"]), use_container_width=True, hide_index=True)
            if st.button("Reset Calibration Data"):
                cal_data["samples"] = []
                cal_data["n_samples"] = 0
                cal_data["mae_g"] = None
                cal_data["validated"] = False
                save_calibration(cal_data)
                st.rerun()

    # --- MONTHLY PROFIT RECOVERY SIMULATOR ---
    with st.expander("Canteen Profit Recovery Simulator (Business Estimate)", expanded=False):
        st.caption("Adjust your canteen's daily volume to estimate potential monthly savings from portion & batch adjustments.")
        p1, p2, p3, p4 = st.columns(4)
        with p1:
            meals_per_day = st.number_input("Meals Served / Day", min_value=50, max_value=5000, value=500, step=50)
        with p2:
            avg_meal_cost = st.number_input("Avg Ingredient Cost / Meal (৳)", min_value=20, max_value=500, value=60, step=5)
        with p3:
            baseline_waste_pct = st.slider("Est. Baseline Prep/Plate Waste (%)", 5, 30, 12)
        with p4:
            reduction_pct = st.slider("Target Waste Reduction (%)", 5, 40, 15)

        monthly_savings = meals_per_day * 26 * avg_meal_cost * (baseline_waste_pct / 100.0) * (reduction_pct / 100.0)
        st.success(
            f"**Estimated Monthly Gross Profit Recovery:** `৳{monthly_savings:,.0f} / month` "
            f"(~`৳{monthly_savings * 12:,.0f} / year`) across 26 operating days/month. "
            f"*(Formula: Meals × 26 × Cost × Baseline Waste% × Reduction%)*"
        )

    st.caption(
        "**Methodological Limitation:** *Est. Logged Waste Cost* and *Profit Recovery* are area-weighted "
        "estimates derived from configured menu prices and visual ratios. Stage 2 gram output is reported as validated "
        "only after ≥3 physical scale calibration pairs are recorded."
    )