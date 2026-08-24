"""
Leakage-Safe Ridge Stacking Ensemble Module.

Implements the stacking meta-learner for multi-horizon AQI forecasting:
1. Meta-Feature Matrix: Predictions from base models (ARIMA, XGBoost, Causal LSTM, TFT).
2. Leakage Prevention: Meta-learner is trained strictly on out-of-fold / validation predictions.
3. Regularized Ridge Regression: Solves L2-regularized linear blending per horizon h.
4. Physical Stability: Clamps output to non-negative physical AQI range.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.utils.logging_utils import logger


class RidgeStackingEnsemble:
    """
    Leakage-Safe Ridge Stacking Meta-Learner for multi-horizon AQI forecasting.
    Fits horizon-specific Ridge regressors on out-of-fold base model predictions.
    """

    def __init__(
        self,
        horizons: Optional[List[int]] = None,
        alpha: float = 1.0,
        fit_intercept: bool = True,
        positive: bool = False,
    ):
        self.horizons = horizons or [1, 3, 6, 12, 24, 48, 72, 168]
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.positive = positive

        self.meta_models_: Dict[int, Ridge] = {}
        self.base_model_names_: List[str] = []

    def fit_single_horizon(
        self,
        base_preds_df: pd.DataFrame,
        y_true: pd.Series,
        horizon: int = 1,
    ) -> "RidgeStackingEnsemble":
        """
        Fits Ridge meta-learner for a single horizon h using validation/OOF base predictions.

        Args:
            base_preds_df: DataFrame where each column is a base model's prediction for horizon h.
            y_true: True observed future AQI at horizon h.
            horizon: Forecast horizon step h.
        """
        self.base_model_names_ = list(base_preds_df.columns)
        logger.info(
            f"Fitting Ridge stacking meta-learner for horizon h={horizon} "
            f"using base models: {self.base_model_names_}"
        )

        meta_reg = Ridge(
            alpha=self.alpha,
            fit_intercept=self.fit_intercept,
            positive=self.positive,
        )

        valid_mask = ~base_preds_df.isna().any(axis=1) & ~y_true.isna()
        X_meta = base_preds_df[valid_mask].values
        y_meta = y_true[valid_mask].values

        meta_reg.fit(X_meta, y_meta)
        self.meta_models_[horizon] = meta_reg

        # Log learned blending weights
        weights_dict = {
            name: round(float(w), 4)
            for name, w in zip(self.base_model_names_, meta_reg.coef_)
        }
        logger.info(
            f"Horizon h={horizon} meta-weights: {weights_dict} | Intercept: {meta_reg.intercept_:.3f}"
        )
        return self

    def fit_all_horizons(
        self,
        oof_predictions: Dict[int, pd.DataFrame],
        y_true_dict: Dict[int, pd.Series],
    ) -> "RidgeStackingEnsemble":
        """
        Fits meta-models across all horizons.

        Args:
            oof_predictions: Dict mapping horizon h -> DataFrame of base model predictions.
            y_true_dict: Dict mapping horizon h -> true target series.
        """
        for h in self.horizons:
            if h in oof_predictions and h in y_true_dict:
                self.fit_single_horizon(oof_predictions[h], y_true_dict[h], horizon=h)
            else:
                logger.warning(f"OOF predictions or ground truth missing for horizon h={h}; skipped.")

        return self

    def predict_horizon(
        self, base_preds_df: pd.DataFrame, horizon: int
    ) -> np.ndarray:
        """
        Predicts ensemble AQI forecast at horizon h given base model predictions.

        Args:
            base_preds_df: DataFrame with base model prediction columns.
            horizon: Horizon step in hours.

        Returns:
            np.ndarray of final ensemble point forecasts.
        """
        if horizon not in self.meta_models_:
            # Fallback to simple average across base predictions if meta-model not fitted
            return np.maximum(0.0, base_preds_df.mean(axis=1).values)

        meta_model = self.meta_models_[horizon]
        X_meta = base_preds_df[self.base_model_names_].values
        preds = meta_model.predict(X_meta)
        return np.maximum(0.0, preds)

    def predict_all_horizons(
        self, base_preds_dict: Dict[int, pd.DataFrame]
    ) -> Dict[int, np.ndarray]:
        """
        Generates final ensemble forecasts across all horizons.

        Args:
            base_preds_dict: Dict mapping horizon h -> DataFrame of base model test predictions.

        Returns:
            Dict mapping horizon h -> ensemble prediction array.
        """
        return {
            h: self.predict_horizon(base_preds_dict[h], h)
            for h in self.horizons
            if h in base_preds_dict
        }

    def save_models(self, save_dir: Union[str, Path] = "models/ensemble/") -> None:
        """Serializes Ridge meta-models and configuration to disk."""
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.meta_models_, path / "ridge_meta_models.joblib")
        joblib.dump(self.base_model_names_, path / "base_model_names.joblib")
        logger.info(f"Saved Ridge stacking meta-models to {save_dir}")

    def load_models(self, load_dir: Union[str, Path] = "models/ensemble/") -> "RidgeStackingEnsemble":
        """Loads serialized Ridge meta-models from disk."""
        path = Path(load_dir)
        m_path = path / "ridge_meta_models.joblib"
        names_path = path / "base_model_names.joblib"

        if m_path.exists():
            self.meta_models_ = joblib.load(m_path)
        if names_path.exists():
            self.base_model_names_ = joblib.load(names_path)

        logger.info(f"Loaded {len(self.meta_models_)} Ridge meta-models from {load_dir}")
        return self
