"""
Sales Forecasting & Demand Intelligence Dashboard
Run with: streamlit run app.py
Reads pre-computed artifacts produced by the analysis notebook (analysis.ipynb)
from the data/ folder, so the app itself stays fast and lightweight.
"""
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Sales Forecasting Dashboard", layout="wide", page_icon="📈")

DATA_DIR = "data"


@st.cache_data
def load_data():
    train = pd.read_csv(f"{DATA_DIR}/train_clean.csv", parse_dates=["Order Date"])
    monthly = pd.read_csv(f"{DATA_DIR}/monthly_sales.csv", parse_dates=["Month"])
    model_comparison = pd.read_csv(f"{DATA_DIR}/model_comparison.csv")
    future_forecast = pd.read_csv(f"{DATA_DIR}/future_forecast_overall.csv", parse_dates=["Month"])
    segment_forecast_full = pd.read_csv(f"{DATA_DIR}/task4_segment_forecast_full.csv", parse_dates=["Month"])
    segment_history = pd.read_csv(f"{DATA_DIR}/task4_segment_history.csv", parse_dates=["Month"])
    segment_summary = pd.read_csv(f"{DATA_DIR}/task4_segment_forecast_summary.csv")
    anomaly_report = pd.read_csv(f"{DATA_DIR}/anomaly_report.csv", parse_dates=["Week"])
    product_clusters = pd.read_csv(f"{DATA_DIR}/product_clusters.csv")
    return (train, monthly, model_comparison, future_forecast, segment_forecast_full,
            segment_history, segment_summary, anomaly_report, product_clusters)


(train, monthly, model_comparison, future_forecast, segment_forecast_full,
 segment_history, segment_summary, anomaly_report, product_clusters) = load_data()

st.sidebar.title("📈 Sales Intelligence")
page = st.sidebar.radio(
    "Navigate",
    ["Sales Overview", "Forecast Explorer", "Anomaly Report", "Product Demand Segments"],
)

# =====================================================================
# PAGE 1 — Sales Overview Dashboard
# =====================================================================
if page == "Sales Overview":
    st.title("Sales Overview Dashboard")
    st.caption("Superstore sales, 2015–2018")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Sales (4 yrs)", f"${train['Sales'].sum():,.0f}")
    col2.metric("Total Orders", f"{train['Order ID'].nunique():,}")
    col3.metric("Avg Order Value", f"${train['Sales'].sum()/train['Order ID'].nunique():,.2f}")

    st.subheader("Total Sales by Year")
    yearly = train.groupby(train["Order Date"].dt.year)["Sales"].sum().reset_index()
    yearly.columns = ["Year", "Sales"]
    fig_year = px.bar(yearly, x="Year", y="Sales", text_auto=".2s", color="Sales", color_continuous_scale="Blues")
    st.plotly_chart(fig_year, use_container_width=True)

    st.subheader("Monthly Sales Trend")
    fig_month = px.line(monthly, x="Month", y="Sales", markers=True)
    st.plotly_chart(fig_month, use_container_width=True)

    st.subheader("Sales by Region & Category")
    c1, c2 = st.columns(2)
    with c1:
        region_filter = st.multiselect("Filter Region", sorted(train["Region"].unique()), default=sorted(train["Region"].unique()))
    with c2:
        category_filter = st.multiselect("Filter Category", sorted(train["Category"].unique()), default=sorted(train["Category"].unique()))

    filtered = train[train["Region"].isin(region_filter) & train["Category"].isin(category_filter)]
    colA, colB = st.columns(2)
    with colA:
        by_region = filtered.groupby("Region")["Sales"].sum().reset_index()
        st.plotly_chart(px.pie(by_region, names="Region", values="Sales", title="Sales by Region"), use_container_width=True)
    with colB:
        by_cat = filtered.groupby("Category")["Sales"].sum().reset_index()
        st.plotly_chart(px.bar(by_cat, x="Category", y="Sales", title="Sales by Category", color="Category"), use_container_width=True)

# =====================================================================
# PAGE 2 — Forecast Explorer
# =====================================================================
elif page == "Forecast Explorer":
    st.title("Forecast Explorer")
    st.caption("Forecasts generated with SARIMA — the best-performing model from Task 3's comparison (lowest RMSE on a 3-month holdout).")

    scope = st.selectbox("Select scope", ["Overall Business"] + sorted(segment_history["Segment"].unique()))
    horizon = st.slider("Forecast horizon (months ahead)", 1, 3, 3)

    if scope == "Overall Business":
        hist = monthly.rename(columns={"Month": "Month", "Sales": "Sales"})
        fc = future_forecast.copy()
        mae_val = model_comparison.loc[model_comparison["Model"] == "SARIMA", "MAE"].values[0]
        rmse_val = model_comparison.loc[model_comparison["Model"] == "SARIMA", "RMSE"].values[0]
    else:
        hist = segment_history[segment_history["Segment"] == scope][["Month", "Sales"]]
        fc = segment_forecast_full[segment_forecast_full["Segment"] == scope][["Month", "Forecast"]]
        seg_row = segment_summary[segment_summary["Segment"] == scope].iloc[0]
        mae_val, rmse_val = seg_row["MAE"], seg_row["RMSE"]

    fc = fc.head(horizon)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist["Month"], y=hist["Sales"], mode="lines+markers", name="Historical Sales", line=dict(color="#4C72B0")))
    if "Forecast" in fc.columns:
        fig.add_trace(go.Scatter(x=fc["Month"], y=fc["Forecast"], mode="lines+markers", name="Forecast", line=dict(color="#C44E52", dash="dash")))
        if "Lower_95" in fc.columns:
            fig.add_trace(go.Scatter(x=fc["Month"], y=fc["Upper_95"], mode="lines", line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(x=fc["Month"], y=fc["Lower_95"], mode="lines", line=dict(width=0), fill="tonexty",
                                      fillcolor="rgba(196,78,82,0.2)", name="95% Confidence Interval"))
    fig.update_layout(title=f"{scope}: Historical Sales & {horizon}-Month Forecast", xaxis_title="Month", yaxis_title="Sales ($)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Model Accuracy (validated on last 3 known months)")
    m1, m2 = st.columns(2)
    m1.metric("MAE", f"${mae_val:,.2f}")
    m2.metric("RMSE", f"${rmse_val:,.2f}")

    with st.expander("See all-model comparison (Task 3)"):
        st.dataframe(model_comparison, use_container_width=True)

# =====================================================================
# PAGE 3 — Anomaly Report
# =====================================================================
elif page == "Anomaly Report":
    st.title("Anomaly Report")
    st.caption("Weekly sales anomalies detected via Isolation Forest and Z-score methods")

    weekly = train.set_index("Order Date").resample("W")["Sales"].sum().reset_index()
    weekly.columns = ["Week", "Sales"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=weekly["Week"], y=weekly["Sales"], mode="lines", name="Weekly Sales", line=dict(color="#4C72B0")))
    iso_anoms = anomaly_report[anomaly_report["iso_anomaly"]]
    z_anoms = anomaly_report[anomaly_report["zscore_anomaly"]]
    fig.add_trace(go.Scatter(x=iso_anoms["Week"], y=iso_anoms["Sales"], mode="markers", name="Isolation Forest",
                              marker=dict(color="red", symbol="x", size=11)))
    fig.add_trace(go.Scatter(x=z_anoms["Week"], y=z_anoms["Sales"], mode="markers", name="Z-Score",
                              marker=dict(color="orange", symbol="circle-open", size=13)))
    fig.update_layout(title="Weekly Sales with Detected Anomalies", xaxis_title="Week", yaxis_title="Sales ($)")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Detected Anomaly Weeks")
    method_filter = st.radio("Show anomalies from:", ["Both methods", "Isolation Forest only", "Z-score only"], horizontal=True)
    if method_filter == "Isolation Forest only":
        show_df = anomaly_report[anomaly_report["iso_anomaly"]]
    elif method_filter == "Z-score only":
        show_df = anomaly_report[anomaly_report["zscore_anomaly"]]
    else:
        show_df = anomaly_report
    st.dataframe(
        show_df[["Week", "Sales", "iso_anomaly", "zscore_anomaly", "likely_explanation"]].sort_values("Week"),
        use_container_width=True,
    )

# =====================================================================
# PAGE 4 — Product Demand Segments
# =====================================================================
elif page == "Product Demand Segments":
    st.title("Product Demand Segments")
    st.caption("K-Means clustering of product sub-categories by demand behavior")

    fig = px.scatter(
        product_clusters, x="PC1", y="PC2", color="ClusterLabel", text="Sub-Category",
        hover_data=["TotalSales", "GrowthRate", "Volatility", "AvgOrderValue"],
        title="Product Sub-Categories by Demand Cluster (PCA Projection)",
    )
    fig.update_traces(textposition="top center", marker=dict(size=14))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sub-Category → Cluster Mapping")
    st.dataframe(
        product_clusters[["Sub-Category", "ClusterLabel", "TotalSales", "GrowthRate", "Volatility", "AvgOrderValue"]]
        .sort_values(["ClusterLabel", "TotalSales"], ascending=[True, False]),
        use_container_width=True,
    )

    st.subheader("Recommended Stocking Strategy per Cluster")
    strategies = {
        "High Volume, Stable Demand": "Maintain steady safety stock; simple reorder-point replenishment; low forecasting risk.",
        "Low Volume, High Volatility": "Keep lean stock, order more frequently in smaller batches; avoid large advance purchases.",
        "Growing Demand": "Increase safety stock ahead of trend; renegotiate supplier terms for scale; monitor weekly.",
        "Declining Demand": "Reduce future orders, run promotions to clear existing stock, avoid overcommitting capital.",
    }
    for label, strat in strategies.items():
        if label in product_clusters["ClusterLabel"].values:
            st.markdown(f"**{label}**: {strat}")

st.sidebar.markdown("---")
st.sidebar.caption("Built for the End-to-End Sales Forecasting & Demand Intelligence internship project.")
