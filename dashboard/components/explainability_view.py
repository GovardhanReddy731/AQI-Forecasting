"""
Streamlit Explainability (SHAP & LIME) Component.
"""

from typing import Any, Dict, List
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_explainability_view(xai_data: Dict[str, Any]):
    """
    Renders global and local model interpretability visualizers (SHAP & LIME).
    """
    st.subheader("🔍 Explainable AI (XAI): SHAP & LIME Insights")
    st.markdown(
        "Understanding the atmospheric and historical drivers behind forecasted AQI levels. "
        "Evaluates which pollutants, temporal lags, and meteorological parameters dictate model decisions."
    )

    tab1, tab2 = st.tabs(["🌳 Global Feature Attribution (SHAP)", "📍 Local Instance Explanation (LIME)"])

    with tab1:
        st.markdown("#### Global Feature Importance Ranking (TreeSHAP)")
        st.markdown(
            "Mean absolute SHAP value $|\\phi_i|$ indicates the average magnitude of influence a feature has on predicted AQI."
        )

        attributions = xai_data.get("top_feature_attributions", [])
        if attributions:
            df_attr = pd.DataFrame(attributions)

            fig = go.Figure(
                go.Bar(
                    x=df_attr["importance"],
                    y=df_attr["feature"],
                    orientation="h",
                    marker=dict(
                        color=df_attr["importance"],
                        colorscale="Blues",
                        showscale=False,
                    ),
                    text=df_attr["importance"],
                    textposition="auto",
                )
            )
            fig.update_layout(
                title="Top Predictive Features Driving AQI Forecasts (SHAP Attribution)",
                xaxis_title="Relative Feature Importance Score",
                yaxis_title="Feature Name",
                template="plotly_white",
                height=380,
                yaxis=dict(autorange="reversed"),
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("##### 📝 Key Feature Descriptions")
            for item in attributions:
                st.markdown(f"- **`{item['feature']}`**: {item.get('description', '')}")

    with tab2:
        st.markdown("#### Local Instance Explanation (LIME)")
        st.markdown(
            "Local linear surrogate models identify specific threshold conditions explaining current forecasts."
        )

        st.info(
            "💡 **Current Local Decision Rationale:** Particulate matter levels from the preceding 1 to 6 hours "
            "exert the strongest upward pressure on forecasted AQI, while higher wind speeds reduce the predicted index."
        )

        sample_lime_rules = [
            {"Rule": "PM2.5_lag_1 > 45.0 ug/m3", "Weight": "+28.4 AQI", "Effect": "Increases Predicted AQI"},
            {"Rule": "PM10_lag_1 > 75.0 ug/m3", "Weight": "+14.2 AQI", "Effect": "Increases Predicted AQI"},
            {"Rule": "Wind_Speed <= 2.1 m/s (Stagnation)", "Weight": "+11.8 AQI", "Effect": "Increases Predicted AQI"},
            {"Rule": "NO2_lag_1 <= 35.0 ug/m3", "Weight": "-4.5 AQI", "Effect": "Decreases Predicted AQI"},
            {"Rule": "Temperature in [22.0, 28.0] C", "Weight": "-2.1 AQI", "Effect": "Decreases Predicted AQI"},
        ]
        st.table(pd.DataFrame(sample_lime_rules))
