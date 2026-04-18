import pandas as pd
import plotly.express as px
import streamlit as st

from main import run_pipeline
from src.config import BUSINESS_SUMMARY_PATH, CLEAN_DATA_PATH, FORECAST_PATH, METRICS_PATH, RECOMMENDATIONS_PATH
from src.inventory import inventory_policy

st.set_page_config(page_title="Retail Forecast & Inventory Dashboard", layout="wide")


@st.cache_data(show_spinner=False)
def ensure_outputs_exist() -> None:
    required = [CLEAN_DATA_PATH, FORECAST_PATH, RECOMMENDATIONS_PATH, METRICS_PATH, BUSINESS_SUMMARY_PATH]
    if not all(path.exists() for path in required):
        run_pipeline(regenerate_data=False)


@st.cache_data(show_spinner=False)
def load_outputs():
    ensure_outputs_exist()
    clean = pd.read_csv(CLEAN_DATA_PATH, parse_dates=["date"])
    forecast = pd.read_csv(FORECAST_PATH, parse_dates=["date"])
    recommendations = pd.read_csv(RECOMMENDATIONS_PATH)
    metrics = pd.read_csv(METRICS_PATH)
    summary = pd.read_csv(BUSINESS_SUMMARY_PATH)
    return clean, forecast, recommendations, metrics, summary


clean_df, forecast_df, recommendations_df, metrics_df, summary_df = load_outputs()
st.title("Retail Sales Forecasting & Inventory Optimization System")
st.caption("A portfolio-ready Streamlit dashboard for demand forecasting, reorder points, safety stock and EOQ recommendations.")

with st.sidebar:
    st.header("Planner Controls")
    selected_store = st.selectbox("Store", sorted(clean_df["store_id"].unique()))
    selected_item = st.selectbox("Product / SKU", sorted(clean_df.loc[clean_df["store_id"] == selected_store, "item_id"].unique()))
    service_level = st.slider("Target service level", min_value=0.80, max_value=0.99, value=0.95, step=0.01)
    selected_history_default = clean_df[(clean_df["store_id"] == selected_store) & (clean_df["item_id"] == selected_item)].sort_values("date")
    latest_default = selected_history_default.iloc[-1]
    on_hand_override = st.number_input("Current stock on hand", min_value=0.0, value=float(latest_default["stock_on_hand"]), step=10.0)
    lead_time_override = st.number_input("Supplier lead time days", min_value=1, max_value=30, value=int(latest_default["supplier_lead_time_days"]), step=1)
    if st.button("Regenerate simulation and retrain"):
        with st.spinner("Regenerating data, retraining model and refreshing outputs..."):
            run_pipeline(regenerate_data=True)
            st.cache_data.clear()
            st.rerun()

metrics = metrics_df.iloc[0].to_dict()
summary_lookup = dict(zip(summary_df["metric"], summary_df["value"]))
col1, col2, col3, col4 = st.columns(4)
col1.metric("Model MAE", f"{metrics['mae']:.2f} units")
col2.metric("Model RMSE", f"{metrics['rmse']:.2f} units")
col3.metric("R2 Score", f"{metrics['r2_score']:.3f}")
col4.metric("Reorder Alerts", int(summary_lookup.get("Items requiring reorder", 0)))

tab_overview, tab_forecast, tab_inventory, tab_project = st.tabs(["Business Overview", "Forecast Explorer", "Inventory Recommendations", "Project Guide"])

with tab_overview:
    st.subheader("Business Summary")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)
    daily_sales = clean_df.groupby("date", as_index=False)["qty_sold"].sum()
    st.plotly_chart(px.line(daily_sales, x="date", y="qty_sold", title="Historical Daily Sales Trend"), use_container_width=True)
    category_sales = clean_df.groupby("category", as_index=False)["qty_sold"].sum().sort_values("qty_sold", ascending=False)
    st.plotly_chart(px.bar(category_sales, x="category", y="qty_sold", title="Category-wise Sales Volume"), use_container_width=True)

with tab_forecast:
    selected_history = clean_df[(clean_df["store_id"] == selected_store) & (clean_df["item_id"] == selected_item)].sort_values("date")
    selected_forecast = forecast_df[(forecast_df["store_id"] == selected_store) & (forecast_df["item_id"] == selected_item)].sort_values("date")
    latest = selected_history.iloc[-1]
    st.subheader(f"{latest['product_name']} at {latest['store_name']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Category", latest["category"])
    c2.metric("Latest Price", f"INR {latest['price']:.0f}")
    c3.metric("Current Stock", f"{on_hand_override:.0f} units")
    c4.metric("Lead Time", f"{lead_time_override} days")
    history_plot = selected_history.tail(120)[["date", "qty_sold"]].rename(columns={"qty_sold": "units"})
    history_plot["type"] = "Historical sales"
    forecast_plot = selected_forecast[["date", "forecast_qty_sold"]].rename(columns={"forecast_qty_sold": "units"})
    forecast_plot["type"] = "30-day forecast"
    combined_plot = pd.concat([history_plot, forecast_plot], ignore_index=True)
    st.plotly_chart(px.line(combined_plot, x="date", y="units", color="type", title="Historical Sales vs Forecast"), use_container_width=True)
    policy = inventory_policy(selected_forecast["forecast_qty_sold"].to_numpy(), float(metrics["residual_std"]), on_hand_override, int(lead_time_override), float(service_level), float(selected_history.tail(365)["qty_sold"].sum()), float(latest["ordering_cost"]), float(latest["unit_cost"]), float(latest["holding_cost_rate"]))
    p1, p2, p3, p4, p5 = st.columns(5)
    p1.metric("Safety Stock", f"{policy['safety_stock']:.0f}")
    p2.metric("Reorder Point", f"{policy['reorder_point']:.0f}")
    p3.metric("EOQ", f"{policy['eoq']:.0f}")
    p4.metric("Recommended Order", f"{policy['recommended_order_qty']:.0f}")
    p5.metric("Status", policy["risk_status"])
    st.dataframe(selected_forecast, use_container_width=True, hide_index=True)

with tab_inventory:
    st.subheader("Reorder Recommendation Table")
    statuses = sorted(recommendations_df["risk_status"].unique())
    status_filter = st.multiselect("Filter by status", options=statuses, default=statuses)
    filtered = recommendations_df[recommendations_df["risk_status"].isin(status_filter)]
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("Download purchase order recommendations as CSV", filtered.to_csv(index=False).encode("utf-8"), file_name="purchase_order_recommendations.csv", mime="text/csv")
    chart_data = filtered.sort_values("recommended_order_qty", ascending=False).head(15)
    st.plotly_chart(px.bar(chart_data, x="recommended_order_qty", y="product_name", color="risk_status", orientation="h", title="Top Recommended Order Quantities"), use_container_width=True)

with tab_project:
    st.subheader("How this project works")
    st.markdown("""
    **Simple explanation:** This project studies past retail sales, predicts future demand and recommends how much stock to reorder.

    **Technical workflow:** synthetic retail data generation -> quality checks -> stockout-censored demand cleaning -> EDA -> lag/rolling/calendar feature engineering -> hybrid forecasting -> safety stock, reorder point and EOQ calculations -> dashboard and CSV outputs.

    **Selected stack:** Python, Pandas, NumPy, Scikit-learn Random Forest, Croston-style intermittent demand fallback, SciPy inventory formulas, Plotly visualizations and Streamlit.

    **Proof assets to capture:** dataset preview, data quality report, sales trend chart, category chart, actual-vs-predicted chart, forecast chart, reorder alert table, dashboard screenshots and a short screen recording.
    """)
    st.code("""data/raw/retail_sales_simulated.csv
data/processed/retail_sales_cleaned.csv
models/random_forest_forecaster.joblib
outputs/model_metrics.csv
outputs/forecast_30_days.csv
outputs/inventory_recommendations.csv
images/01_sales_trend.png
images/02_category_sales.png
images/03_actual_vs_predicted.png
images/04_forecast_example.png""")
