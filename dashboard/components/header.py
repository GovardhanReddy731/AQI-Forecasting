"""
Streamlit Header Component.
"""

import streamlit as st
import pandas as pd


def render_header(station_name: str = "Bengaluru Central CAAQMS - CPCB"):
    """Renders the top application hero banner and status bar."""
    st.markdown(
        """
        <div style="background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); padding: 20px 25px; border-radius: 12px; color: white; margin-bottom: 20px;">
            <h1 style="margin: 0; font-size: 26px; font-weight: 700;">
                🌬️ An Explainable Ensemble AI Framework for AQI Forecasting
            </h1>
            <p style="margin: 6px 0 0 0; font-size: 14px; opacity: 0.9;">
                Multi-Horizon CPCB AQI Forecasting • Anomaly Detection • SHAP & LIME Interpretability • Health Risk Governance
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns([3, 2, 2, 2])
    with col1:
        st.markdown(f"📍 **Station:** `{station_name}`")
    with col2:
        st.markdown("🎯 **Target:** `Operational Hourly AQI`")
    with col3:
        st.markdown("🕒 **Timezone:** `Asia/Kolkata (IST)`")
    with col4:
        st.markdown("🟢 **System Status:** `Operational`")

    st.markdown("---")
