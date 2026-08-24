"""
Isolation Forest Anomaly Detection Module.

Implements primary multivariate anomaly detection on observed air quality data:
1. Operates on observed multi-pollutant concentrations (PM2.5, PM10, NO2, SO2, CO, O3, NH3) and AQI.
2. Unsupervised isolation trees identify statistical multi-dimensional outliers.
3. Computes continuous anomaly scores and binary outlier indicators.
4. Provides optional secondary diagnostic evaluation of forecasting residuals.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from src.utils.logging_utils import logger


class AirQualityAnomalyDetector:
    """
    Multivariate Isolation Forest anomaly detector for observed ambient air quality time series.
    """

    def __init__(
        self,
        contamination: float = 0.03,
        n_estimators: int = 150,
        random_state: int = 42,
        feature_cols: Optional[List[str]] = None,
    ):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.feature_cols = feature_cols or [
            "PM2.5",
            "PM10",
            "NO2",
            "SO2",
            "CO",
            "O3",
            "NH3",
            "AQI_operational",
            "PM_ratio",
        ]

        self.model: Optional[IsolationForest] = None
        self.fitted_features_: List[str] = []

    def fit(self, df: pd.DataFrame) -> "AirQualityAnomalyDetector":
        """
        Fits the Isolation Forest on observed multidimensional air quality features.

        Args:
            df: Cleaned/preprocessed DataFrame containing pollutant columns.
        """
        # Filter available feature columns
        self.fitted_features_ = [c for c in self.feature_cols if c in df.columns]
        if not self.fitted_features_:
            # Fallback to numeric columns
            self.fitted_features_ = list(df.select_dtypes(include=[np.number]).columns)

        logger.info(f"Fitting Isolation Forest on {len(self.fitted_features_)} observed features: {self.fitted_features_}")

        X = df[self.fitted_features_].ffill().bfill().values

        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model.fit(X)
        return self

    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Runs anomaly detection on observed data.

        Returns:
            DataFrame with columns:
            - 'is_statistical_anomaly' (bool: True if anomaly, False if normal)
            - 'anomaly_score' (float: lower score indicates higher abnormality)
        """
        if self.model is None:
            raise RuntimeError("Anomaly detector must be fitted before running detection.")

        X = df[self.fitted_features_].ffill().bfill().values

        raw_preds = self.model.predict(X) # -1 for anomaly, +1 for inlier
        scores = self.model.decision_function(X) # lower = more anomalous

        res_df = pd.DataFrame(index=df.index)
        res_df["is_statistical_anomaly"] = raw_preds == -1
        res_df["anomaly_score"] = np.round(scores, 4)
        return res_df

    def score_forecast_residuals(
        self, y_true: np.ndarray, y_pred: np.ndarray, threshold_std: float = 3.0
    ) -> pd.DataFrame:
        """
        Optional secondary diagnostic analyzing model prediction residual outliers.
        """
        residuals = np.abs(y_true - y_pred)
        mean_res = np.nanmean(residuals)
        std_res = np.nanstd(residuals)
        threshold = mean_res + threshold_std * std_res

        is_residual_anomaly = residuals > threshold
        return pd.DataFrame(
            {
                "residual": np.round(residuals, 2),
                "is_residual_anomaly": is_residual_anomaly,
                "residual_zscore": np.round((residuals - mean_res) / (std_res + 1e-6), 2),
            }
        )

    def save_model(self, save_path: Union[str, Path] = "models/anomaly/isolation_forest.joblib") -> None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": self.model, "features": self.fitted_features_}, path)
        logger.info(f"Saved Isolation Forest model to {save_path}")

    def load_model(self, load_path: Union[str, Path] = "models/anomaly/isolation_forest.joblib") -> "AirQualityAnomalyDetector":
        path = Path(load_path)
        if path.exists():
            payload = joblib.load(path)
            self.model = payload["model"]
            self.fitted_features_ = payload["features"]
            logger.info(f"Loaded Isolation Forest model from {load_path}")
        return self
