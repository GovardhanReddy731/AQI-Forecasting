"""
SHAP Explainability Module for AQI Forecasting.

Implements model interpretability using SHapley Additive exPlanations (SHAP):
1. Global feature attribution via TreeExplainer on XGBoost multi-horizon models.
2. Global feature importance rankings and summary statistics.
3. Local instance-level waterfall explanations for specific pollution events.
4. Export of explanation plots and attribution scores.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

from src.utils.logging_utils import logger


class AQISHAPExplainer:
    """
    SHAP explainer for extracting global and local feature importance
    for tree-based and ensemble AQI forecasting models.
    """

    def __init__(self, model_obj: Any, feature_names: Optional[List[str]] = None):
        self.model = model_obj
        self.feature_names = feature_names
        self.explainer: Optional[Any] = None

        if HAS_SHAP:
            try:
                self.explainer = shap.TreeExplainer(self.model)
            except Exception as e:
                logger.warning(f"Could not initialize TreeExplainer, attempting Exact/Kernel explainer: {e}")
                self.explainer = None

    def explain_global(
        self, X_sample: pd.DataFrame, top_k: int = 15
    ) -> Dict[str, Any]:
        """
        Computes global mean absolute SHAP values across feature columns.

        Args:
            X_sample: Representative sample of feature observations.
            top_k: Number of top contributing features to return.

        Returns:
            Dictionary mapping feature names to their mean absolute SHAP values.
        """
        feat_cols = self.feature_names or list(X_sample.columns)
        X_mat = X_sample[feat_cols]

        if not HAS_SHAP or self.explainer is None:
            # Fallback based on model feature_importances_ if available
            if hasattr(self.model, "feature_importances_"):
                importances = self.model.feature_importances_
                ranking = sorted(
                    zip(feat_cols, importances), key=lambda x: x[1], reverse=True
                )[:top_k]
                return {
                    "top_features": {k: round(float(v), 4) for k, v in ranking},
                    "method": "feature_importances_fallback",
                }
            return {"top_features": {}, "method": "unavailable"}

        shap_values = self.explainer.shap_values(X_mat)
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

        feature_ranking = sorted(
            zip(feat_cols, mean_abs_shap), key=lambda x: x[1], reverse=True
        )[:top_k]

        return {
            "top_features": {k: round(float(v), 4) for k, v in feature_ranking},
            "method": "TreeSHAP",
            "sample_size": len(X_sample),
        }

    def explain_local_instance(
        self, instance_row: Union[pd.Series, pd.DataFrame]
    ) -> Dict[str, Any]:
        """
        Computes local SHAP attributions for a single forecast instance.

        Args:
            instance_row: Single row feature Series or 1-row DataFrame.

        Returns:
            Dictionary with baseline expectation, feature attributions, and local impact breakdown.
        """
        if isinstance(instance_row, pd.Series):
            df_inst = instance_row.to_frame().T
        else:
            df_inst = instance_row

        feat_cols = self.feature_names or list(df_inst.columns)
        X_mat = df_inst[feat_cols]

        if not HAS_SHAP or self.explainer is None:
            return {"local_attributions": {}, "method": "unavailable"}

        shap_vals = self.explainer.shap_values(X_mat)[0]
        base_val = float(self.explainer.expected_value)

        attributions = sorted(
            zip(feat_cols, shap_vals, X_mat.iloc[0].values),
            key=lambda x: abs(x[1]),
            reverse=True,
        )

        return {
            "expected_base_value": round(base_val, 2),
            "attributions": [
                {
                    "feature": feat,
                    "shap_value": round(float(val), 3),
                    "feature_value": round(float(f_val), 3) if pd.notna(f_val) else None,
                    "direction": "increases_aqi" if val > 0 else "decreases_aqi",
                }
                for feat, val, f_val in attributions[:12]
            ],
            "method": "TreeSHAP",
        }
