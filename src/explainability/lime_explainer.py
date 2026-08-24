"""
LIME Explainability Module for AQI Forecasting.

Implements Local Interpretable Model-agnostic Explanations (LIME) for AQI forecasts:
1. Fits local sparse linear surrogate models around individual forecast instances.
2. Explains key drivers behind sudden pollution surges or drops.
3. Provides human-readable rule thresholds and feature importance weights.
"""

from typing import Any, Callable, Dict, List, Optional, Union
import numpy as np
import pandas as pd

try:
    from lime.lime_tabular import LimeTabularExplainer
    HAS_LIME = True
except ImportError:
    HAS_LIME = False

from src.utils.logging_utils import logger


class AQILIMEExplainer:
    """
    LIME explainer for generating localized tabular explanations for AQI forecasts.
    """

    def __init__(
        self,
        training_data: pd.DataFrame,
        feature_names: Optional[List[str]] = None,
        mode: str = "regression",
        random_state: int = 42,
    ):
        self.feature_names = feature_names or list(training_data.columns)
        self.explainer: Optional[Any] = None

        if HAS_LIME:
            try:
                self.explainer = LimeTabularExplainer(
                    training_data=training_data[self.feature_names].values,
                    feature_names=self.feature_names,
                    mode=mode,
                    random_state=random_state,
                    verbose=False,
                )
            except Exception as e:
                logger.warning(f"Could not initialize LIME explainer: {e}")
                self.explainer = None

    def explain_instance(
        self,
        instance_row: Union[pd.Series, np.ndarray],
        predict_fn: Callable[[np.ndarray], np.ndarray],
        num_features: int = 10,
    ) -> Dict[str, Any]:
        """
        Explains an individual forecast instance.

        Args:
            instance_row: Series or 1D array of input features at timestamp t.
            predict_fn: Black-box prediction function mapping 2D numpy feature array to 1D predictions.
            num_features: Number of top localized features to return.

        Returns:
            Dictionary containing local feature rules, weights, and intercept.
        """
        if isinstance(instance_row, pd.Series):
            x_inst = instance_row[self.feature_names].values
        else:
            x_inst = np.asarray(instance_row)

        if not HAS_LIME or self.explainer is None:
            return {"local_rules": [], "method": "unavailable"}

        try:
            exp = self.explainer.explain_instance(
                data_row=x_inst,
                predict_fn=predict_fn,
                num_features=num_features,
            )

            as_list = exp.as_list()
            return {
                "intercept": round(float(exp.intercept[0] if hasattr(exp, "intercept") and isinstance(exp.intercept, (list, np.ndarray)) else 0.0), 3),
                "local_rules": [
                    {
                        "rule": rule_str,
                        "weight": round(float(weight), 3),
                        "effect": "increases_forecast_aqi" if weight > 0 else "decreases_forecast_aqi",
                    }
                    for rule_str, weight in as_list
                ],
                "score_r2": round(float(exp.score) if hasattr(exp, "score") else 1.0, 3),
                "method": "LIME",
            }
        except Exception as e:
            logger.error(f"LIME explanation failed: {e}")
            return {"local_rules": [], "error": str(e)}
