"""
Streamlit Anomaly Detection and Contextual Classification Component.
"""

from typing import Any, Dict, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_anomaly_view(anomaly_data: Dict[str, Any]):
    """
    Renders Isolation Forest anomaly detection metrics and 3-tier contextual classification.
    """
    st.subheader("🛡️ Anomaly Detection & Multi-Signal Categorization")
    st.markdown(
        "Detects abnormal atmospheric surges and distinguishes genuine pollution episodes from sensor faults."
    )

    is_anomaly = anomaly_data.get("is_statistical_anomaly", False)
    classification = anomaly_data.get("classification", "normal")
    confidence = anomaly_data.get("confidence", "High")
    reasons = anomaly_data.get("contributing_reasons", [])

    # Classification Badge
    badge_colors = {
        "likely sensor/data-quality anomaly": "#FF7E00",
        "likely atmospheric pollution event": "#FF0000",
        "uncertain anomaly": "#708090",
        "normal": "#00E400",
    }
    color = badge_colors.get(classification, "#808080")

    col1, col2, col3 = st.columns([3, 2, 2])
    with col1:
        st.markdown(
            f"""
            <div style="background-color: {color}22; border-left: 6px solid {color}; padding: 14px 18px; border-radius: 8px;">
                <h4 style="margin: 0; color: {color};">Observation Status: {classification.upper()}</h4>
                <p style="margin: 4px 0 0 0; font-size: 13px; color: #333;">Confidence Assessment: <strong>{confidence}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col2:
        st.metric("Statistical Outlier Flag", "ANOMALOUS" if is_anomaly else "NORMAL")
    with col3:
        st.metric("Isolation Forest Score", f"{anomaly_data.get('anomaly_score', 0.25):.3f}")

    st.markdown("<br>", unsafe_allow_html=True)

    # Contributing Evidence Breakdown
    st.markdown("#### 🔬 Physical Multi-Signal Diagnostic Evidence")
    for r in reasons:
        st.markdown(f"- {r}")

    # Educational Taxonomy Card
    st.markdown("---")
    st.markdown("##### 📌 Standardized 3-Tier Anomaly Taxonomy Definitions")
    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown(
            """
            **⚠️ Sensor / Data-Quality Anomaly**
            - Unphysical single-hour spikes ($>200 \\mu g/m^3$)
            - Stuck values / flatline over 6+ hours
            - $PM_{2.5} > PM_{10}$ physical contradiction
            """
        )
    with t2:
        st.markdown(
            """
            **🏭 Atmospheric Pollution Event**
            - Simultaneous co-elevation of $NO_2, CO, PM$
            - Smooth multi-hour accumulation
            - Low wind speed / atmospheric stagnation
            """
        )
    with t3:
        st.markdown(
            """
            **❓ Uncertain Anomaly**
            - Mixed or ambiguous meteorological signals
            - Borderline statistical outlier requiring operator inspection
            """
        )
