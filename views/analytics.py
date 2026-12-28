"""
views/analytics.py
Page 3: Canteen Profit & Waste Intelligence, Cost Loss Estimates, Trends & CSV Export.
"""
import plotly.express as px
import streamlit as st

from config import DEFAULT_PORTION_COST_BDT
from database import fetch_events, seed_labeled_sample_data, clear_sample_data
from analytics_engine import add_cost_estimates, generate_operational_recommendations

with st.container(key="page_analytics_root"):
    st.markdown("### Canteen Waste Analytics & Profit Prevention")
    st.caption("Track leftover patterns, estimated ingredient cost loss (BDT), and actionable kitchen adjustments.")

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
    df_events = add_cost_estimates(df_raw, DEFAULT_PORTION_COST_BDT)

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
        st.warning(
            "Displaying clearly labeled sample data for UI preview. "
            "Uncheck 'Include Labeled UI Sample Data' for live-only metrics."
        )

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
        help="Area-weighted estimate based on configured BDT portion costs.",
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
                .agg(
                    trays=("event_id", "count"),
                    mean_ratio=("visual_waste_ratio_pct", "mean"),
                    est_bdt=("est_waste_bdt", "sum"),
                )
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
            st.markdown("##### Kitchen Profit & Portion Advisories")
            recs = generate_operational_recommendations(df_events, DEFAULT_PORTION_COST_BDT)
            for idx, r in enumerate(recs, 1):
                with st.container(border=True):
                    st.markdown(f"**Advisory #{idx}**")
                    st.markdown(f"- **Observed:** {r['fact']}")
                    st.markdown(f"- **Estimate:** {r['estimate']}")
                    st.markdown(f"- **Action for Profit:** {r['suggestion']}")

        with col_tbl:
            st.markdown("##### Recent Finalized Waste Events (SQLite)")
            display_cols = [
                "event_id", "timestamp", "meal_session", "primary_class",
                "visual_waste_ratio_pct", "est_waste_bdt", "is_sample_data"
            ]
            st.dataframe(df_events[display_cols].head(12), use_container_width=True, hide_index=True)

    st.markdown("---")
    with st.expander("Canteen Profit Recovery Simulator (Unvalidated Business Estimate)", expanded=True):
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
        "**Methodological Limitation:** *Est. Logged Waste Cost* and *Profit Recovery* are unvalidated area-weighted "
        "estimates derived from configured menu prices and visual polygon ratios, not physical scale weights."
    )