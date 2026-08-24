"""
Streamlit Model Benchmark Comparison Component.
"""

from typing import Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_model_comparison(metrics_df: Optional[pd.DataFrame] = None):
    """
    Renders benchmark performance metrics comparing Naive, ARIMA, XGBoost,
    Causal LSTM, TFT, and the Ridge Stacking Ensemble across horizons.
    """
    st.subheader("📊 Experimental Model Benchmark & Horizon Comparison")
    st.markdown(
        "Quantitative comparison across all 5 evaluation metrics: **MAE, RMSE, MAPE, sMAPE, and R²** "
        "evaluated on the untouched chronological out-of-sample test split."
    )

    if metrics_df is None or metrics_df.empty:
        st.info("No benchmark results file loaded. Model training pipeline will populate real experimental tables.")
        return

    # Filter by metric
    col1, col2 = st.columns([2, 2])
    with col1:
        metric_choice = st.selectbox(
            "Select Evaluation Metric to Visualize:",
            ["MAE", "RMSE", "sMAPE", "MAPE", "R2"],
            index=0,
        )
    with col2:
        model_selection = st.multiselect(
            "Filter Models:",
            options=list(metrics_df["Model"].unique()),
            default=list(metrics_df["Model"].unique()),
        )

    filtered_df = metrics_df[metrics_df["Model"].isin(model_selection)]

    # Multi-Horizon Bar / Line Chart
    fig = px.line(
        filtered_df,
        x="Horizon",
        y=metric_choice,
        color="Model",
        markers=True,
        title=f"Horizon-Wise {metric_choice} Progression across Forecasting Models",
        labels={"Horizon": "Forecast Horizon (Hours)", metric_choice: f"Test {metric_choice}"},
        template="plotly_white",
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)

    # Full Benchmark Data Table
    st.markdown("#### 📋 Comprehensive Test Evaluation Benchmark Table")
    st.dataframe(filtered_df, use_container_width=True)
