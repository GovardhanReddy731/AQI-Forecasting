"""
Streamlit CPCB Health Risk & Public Health Advisories Component.
"""

from typing import Any, Dict
import plotly.graph_objects as go
import streamlit as st

from src.health.advisories import get_health_advisory
from src.health.risk_classifier import CPCB_CATEGORIES, classify_aqi_category, get_category_color


def render_health_advisory(aqi_value: float):
    """
    Renders the CPCB gauge chart and generalized public health guidance cards.
    """
    st.subheader("🏥 CPCB Health Risk Classification & Public Advisories")

    adv_payload = get_health_advisory(aqi_value)
    cat_name = adv_payload["category"]
    color = get_category_color(cat_name)
    adv = adv_payload["advisory"]

    col1, col2 = st.columns([2, 3])

    with col1:
        # CPCB Gauge Meter
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=aqi_value,
                domain={"x": [0, 1], "y": [0, 1]},
                title={"text": f"<b>CPCB AQI: {cat_name.upper()}</b>", "font": {"size": 20, "color": color}},
                gauge={
                    "axis": {"range": [0, 500], "tickwidth": 1, "tickcolor": "darkblue"},
                    "bar": {"color": color, "thickness": 0.3},
                    "bgcolor": "white",
                    "borderwidth": 2,
                    "bordercolor": "gray",
                    "steps": [
                        {"range": [0, 50], "color": "rgba(0, 228, 0, 0.4)"},
                        {"range": [51, 100], "color": "rgba(146, 208, 80, 0.4)"},
                        {"range": [101, 200], "color": "rgba(255, 255, 0, 0.4)"},
                        {"range": [201, 300], "color": "rgba(255, 126, 0, 0.4)"},
                        {"range": [301, 400], "color": "rgba(255, 0, 0, 0.4)"},
                        {"range": [401, 500], "color": "rgba(126, 0, 35, 0.4)"},
                    ],
                },
            )
        )
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown(
            f"""
            <div style="background-color: {color}15; border-left: 5px solid {color}; padding: 15px 20px; border-radius: 8px;">
                <h3 style="margin: 0; color: {color};">{cat_name} (AQI {adv.get('aqi_range', '')})</h3>
                <p style="margin: 6px 0 0 0; font-size: 14px; color: #222;">
                    {adv['general_population']['summary']}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)

        c_a, c_b = st.columns(2)
        with c_a:
            st.markdown("##### 👥 General Population Guidance")
            st.markdown(f"- **Outdoor Activity:** {adv['general_population']['outdoor_activity']}")
            st.markdown(f"- **Ventilation:** {adv['general_population']['ventilation']}")
            st.markdown(f"- **Mask Advice:** {adv['general_population']['mask_recommendation']}")

        with c_b:
            st.markdown("##### 🫁 Potentially Sensitive Groups")
            st.markdown(f"- **Summary:** {adv['sensitive_groups']['summary']}")
            st.markdown(f"- **Activity Level:** {adv['sensitive_groups']['outdoor_activity']}")
            st.markdown(f"- **Precautions:** {adv['sensitive_groups']['precautions']}")

    st.markdown("---")
    st.info(f"⚠️ **Medical Disclaimer:** {adv_payload['disclaimer']}")
