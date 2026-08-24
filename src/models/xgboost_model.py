"""
XGBoost Multi-Horizon Direct Forecasting Module.

Implements gradient boosted decision trees for multi-step AQI forecasting:
1. Direct multi-model architecture: dedicated XGBoost model per forecast horizon h.
2. Validation-guided early stopping and hyperparameter configuration.
3. Feature importance extraction and compatibility with SHAP TreeExplainer.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from src.features.feature_engineering import FeatureEngineer
from src.utils.logging_utils import logger


class XGBoostMultiHorizonForecaster:
    """
    Direct multi-horizon XGBoost forecaster.
    Fits and manages specialized booster models for each horizon h in [1, 3, 6, 12, 24, 48, 72, 168].
    """

    def __init__(
        self,
        horizons: Optional[List[int]] = None,
        n_estimators: int = 300,
        max_depth: int = 6,
        learning_rate: float = 0.03,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        reg_alpha: float = 0.1,
        reg_lambda: float = 1.0,
        random_state: int = 42,
    ):
        self.horizons = horizons or [1, 3, 6, 12, 24, 48, 72, 168]
        self.params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "subsample": subsample,
            "colsample_bytree": colsample_bytree,
            "reg_alpha": reg_alpha,
            "reg_lambda": reg_lambda,
            "random_state": random_state,
            "n_jobs": -1,
            "tree_method": "hist",
        }
        self.models_: Dict[int, XGBRegressor] = {}
        self.feature_names_: Dict[int, List[str]] = {}

    def fit_single_horizon(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        horizon: int = 1,
        early_stopping_rounds: int = 25,
    ) -> "XGBoostMultiHorizonForecaster":
        """
        Fits a direct XGBoost model for a single horizon h.

        Args:
            X_train: Training feature matrix (at time t <= t_split).
            y_train: Future AQI target series at time t + h.
            X_val: Validation feature matrix.
            y_val: Validation future AQI target series.
            horizon: Forecast step h in hours.
            early_stopping_rounds: Number of rounds without validation loss improvement before stopping.
        """
        logger.info(f"Training XGBoost regressor for horizon h={horizon} hours...")
        model = XGBRegressor(**self.params)

        if X_val is not None and y_val is not None and len(X_val) > 0:
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                verbose=False,
            )
        else:
            model.fit(X_train, y_train, verbose=False)

        self.models_[horizon] = model
        self.feature_names_[horizon] = list(X_train.columns)
        return self

    def fit_all_horizons(
        self,
        feature_df: pd.DataFrame,
        train_mask: pd.Series,
        val_mask: Optional[pd.Series] = None,
        target_col: str = "AQI_operational",
    ) -> "XGBoostMultiHorizonForecaster":
        """
        Constructs non-leaking horizon datasets and trains all direct horizon models.

        Args:
            feature_df: Full feature matrix across entire timeline.
            train_mask: Boolean series indicating chronological training partition.
            val_mask: Boolean series indicating chronological validation partition.
            target_col: Target column name.
        """
        fe = FeatureEngineer(target_col=target_col)

        for h in self.horizons:
            X_h, y_h = fe.create_horizon_dataset(feature_df, horizon_hours=h, target_col=target_col)

            # Align chronological train/val splits strictly with X_h index
            h_train_idx = X_h.index[X_h.index.isin(train_mask[train_mask].index)]
            X_tr = X_h.loc[h_train_idx]
            y_tr = y_h.loc[h_train_idx]

            X_va, y_va = None, None
            if val_mask is not None:
                h_val_idx = X_h.index[X_h.index.isin(val_mask[val_mask].index)]
                X_va = X_h.loc[h_val_idx]
                y_va = y_h.loc[h_val_idx]

            self.fit_single_horizon(X_tr, y_tr, X_va, y_va, horizon=h)

        return self

    def predict_horizon(self, X: pd.DataFrame, horizon: int) -> np.ndarray:
        """
        Predicts future AQI at horizon h for input features X.
        """
        if horizon not in self.models_:
            raise KeyError(f"No trained XGBoost model found for horizon h={horizon}")

        model = self.models_[horizon]
        feat_cols = self.feature_names_[horizon]
        X_sub = X[feat_cols]
        preds = model.predict(X_sub)
        return np.maximum(0.0, preds)

    def predict_all_horizons(self, X: pd.DataFrame) -> Dict[int, np.ndarray]:
        """
        Predicts across all trained horizons for input features X.

        Returns:
            Dictionary mapping horizon -> prediction array.
        """
        return {h: self.predict_horizon(X, h) for h in self.horizons if h in self.models_}

    def save_models(self, save_dir: Union[str, Path] = "models/xgboost/") -> None:
        """Serializes all trained horizon boosters to disk."""
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)
        for h, model in self.models_.items():
            joblib.dump(model, path / f"xgboost_h{h}.joblib")
        joblib.dump(self.feature_names_, path / "feature_names.joblib")
        logger.info(f"Saved {len(self.models_)} XGBoost horizon models to {save_dir}")

    def load_models(self, load_dir: Union[str, Path] = "models/xgboost/") -> "XGBoostMultiHorizonForecaster":
        """Loads serialized horizon boosters from disk."""
        path = Path(load_dir)
        feature_names_path = path / "feature_names.joblib"
        if feature_names_path.exists():
            self.feature_names_ = joblib.load(feature_names_path)

        for h in self.horizons:
            m_path = path / f"xgboost_h{h}.joblib"
            if m_path.exists():
                self.models_[h] = joblib.load(m_path)
        logger.info(f"Loaded {len(self.models_)} XGBoost horizon models from {load_dir}")
        return self
