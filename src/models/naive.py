"""
Naive Persistence and Seasonal Baselines Module.

Provides benchmark forecasting baselines:
1. Simple Persistence Baseline: y_hat(t+h) = y(t)
2. Seasonal Persistence Baseline: y_hat(t+h) = y(t + h - 24) (24-hour diurnal cycle)
"""

from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd


class NaivePersistenceForecaster:
    """
    Simple persistence forecasting baseline.
    Predicts the last observed AQI value at time t for all future horizons: y_hat(t+h) = y(t).
    """

    def __init__(self, target_col: str = "AQI_operational"):
        self.target_col = target_col
        self.last_observed_: Optional[float] = None

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "NaivePersistenceForecaster":
        """Fits the baseline by recording the target series."""
        if y is not None:
            self.last_observed_ = float(y.dropna().iloc[-1])
        elif self.target_col in X.columns:
            self.last_observed_ = float(X[self.target_col].dropna().iloc[-1])
        return self

    def predict(self, X: pd.DataFrame, horizon: int = 1) -> np.ndarray:
        """
        Predicts future AQI using the anchor value at timestamp t for each sample in X.

        Args:
            X: Feature matrix containing the target at lag 0 (or target_col).
            horizon: Forecast step (unused in pure persistence, returns y_t).

        Returns:
            np.ndarray of predictions.
        """
        if self.target_col in X.columns:
            return X[self.target_col].values
        elif f"{self.target_col}_lag_1" in X.columns:
            # Fallback to lag 1 if lag 0 is unmerged
            return X[f"{self.target_col}_lag_1"].values
        elif self.last_observed_ is not None:
            return np.full(len(X), self.last_observed_)
        else:
            raise ValueError("No target column or anchor value available for persistence baseline.")


class SeasonalNaiveForecaster:
    """
    Seasonal persistence baseline utilizing the 24-hour diurnal atmospheric cycle.
    For horizon h: y_hat(t+h) = y(t + h - 24) when h < 24, else y(t - (24 - (h % 24))).
    """

    def __init__(self, season_length: int = 24, target_col: str = "AQI_operational"):
        self.season_length = season_length
        self.target_col = target_col

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "SeasonalNaiveForecaster":
        return self

    def predict(self, X: pd.DataFrame, horizon: int = 1) -> np.ndarray:
        """
        Predicts using the 24-hour seasonal diurnal anchor.

        Args:
            X: Feature matrix with historical lag columns.
            horizon: Forecast horizon in hours.

        Returns:
            np.ndarray of seasonal predictions.
        """
        effective_lag = (24 - (horizon % 24)) % 24
        if effective_lag == 0:
            effective_lag = 24

        lag_col = f"{self.target_col}_lag_{effective_lag}"
        if lag_col in X.columns:
            return X[lag_col].values
        elif f"{self.target_col}_lag_24" in X.columns:
            return X[f"{self.target_col}_lag_24"].values
        elif self.target_col in X.columns:
            return X[self.target_col].values
        else:
            raise ValueError(f"Required seasonal lag column '{lag_col}' not found in features.")
