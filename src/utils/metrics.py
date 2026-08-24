"""
Evaluation Metrics Module
Provides standardized regression metrics for multi-horizon AQI forecasting
and multi-class classification metrics for derived CPCB health risk categorization.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error (MAE)."""
    return float(mean_absolute_error(y_true, y_pred))


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error (RMSE)."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """
    Mean Absolute Percentage Error (MAPE) expressed as percentage (0-100%).
    Handles zero division via epsilon smoothing.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    denom = np.where(np.abs(y_t) < eps, eps, np.abs(y_t))
    return float(np.mean(np.abs((y_t - y_p) / denom)) * 100.0)


def calculate_smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """
    Symmetric Mean Absolute Percentage Error (sMAPE) expressed as percentage (0-100%).
    Formula: 100% * mean( 2 * |y - y_hat| / (|y| + |y_hat| + eps) )
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    denom = np.abs(y_t) + np.abs(y_p) + eps
    return float(np.mean(2.0 * np.abs(y_t - y_p) / denom) * 100.0)


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coefficient of Determination (R^2 Score)."""
    return float(r2_score(y_true, y_pred))


def evaluate_regression_metrics(
    y_true: Union[np.ndarray, pd.Series, List[float]],
    y_pred: Union[np.ndarray, pd.Series, List[float]],
) -> Dict[str, float]:
    """
    Computes all standard regression metrics for AQI continuous forecasting:
    MAE, RMSE, MAPE, sMAPE, and R2.

    Args:
        y_true: Ground truth observed AQI values.
        y_pred: Predicted AQI values from model.

    Returns:
        Dictionary containing all 5 calculated regression metrics.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    # Filter out NaNs if present in either series
    valid_mask = ~np.isnan(y_t) & ~np.isnan(y_p)
    if not np.any(valid_mask):
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "sMAPE": np.nan, "R2": np.nan}

    y_t_clean = y_t[valid_mask]
    y_p_clean = y_p[valid_mask]

    return {
        "MAE": round(calculate_mae(y_t_clean, y_p_clean), 4),
        "RMSE": round(calculate_rmse(y_t_clean, y_p_clean), 4),
        "MAPE": round(calculate_mape(y_t_clean, y_p_clean), 4),
        "sMAPE": round(calculate_smape(y_t_clean, y_p_clean), 4),
        "R2": round(calculate_r2(y_t_clean, y_p_clean), 4),
    }


def evaluate_classification_metrics(
    y_true_cat: Union[np.ndarray, pd.Series, List[str]],
    y_pred_cat: Union[np.ndarray, pd.Series, List[str]],
    labels: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Evaluates derived multi-class health-risk classification metrics:
    Accuracy, Macro Precision, Macro Recall, Macro F1, and Confusion Matrix.

    Note: These metrics evaluate categorical health risk classification and are
    strictly separate from continuous regression forecasting accuracy.

    Args:
        y_true_cat: Ground truth CPCB health risk categories.
        y_pred_cat: Predicted health risk categories mapped from predicted AQI.
        labels: Optional ordered category labels list.

    Returns:
        Dictionary of classification metrics and confusion matrix array.
    """
    if labels is None:
        labels = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]

    y_t = [str(x) for x in y_true_cat]
    y_p = [str(x) for x in y_pred_cat]

    acc = accuracy_score(y_t, y_p)
    prec = precision_score(y_t, y_p, labels=labels, average="macro", zero_division=0)
    rec = recall_score(y_t, y_p, labels=labels, average="macro", zero_division=0)
    f1 = f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0)
    cm = confusion_matrix(y_t, y_p, labels=labels)

    return {
        "Accuracy": round(float(acc), 4),
        "Macro_Precision": round(float(prec), 4),
        "Macro_Recall": round(float(rec), 4),
        "Macro_F1": round(float(f1), 4),
        "Confusion_Matrix": cm.tolist(),
        "Labels": labels,
    }
