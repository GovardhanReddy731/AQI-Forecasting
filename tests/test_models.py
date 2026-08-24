"""
Unit Tests for Forecasting Models and Stacking Ensemble.
"""

import numpy as np
import pandas as pd
import pytest

from src.models.arima import ARIMAForecaster
from src.models.ensemble import RidgeStackingEnsemble
from src.models.naive import NaivePersistenceForecaster, SeasonalNaiveForecaster
from src.models.xgboost_model import XGBoostMultiHorizonForecaster


class TestForecastingModels:
    """Tests Naive, ARIMA, XGBoost, and Ridge Stacking input/output dimensions and forecast generation."""

    def setup_method(self):
        self.horizons = [1, 3, 6, 24]
        dates = pd.date_range("2023-01-01 00:00", periods=120, freq="h")
        self.df = pd.DataFrame(
            {
                "AQI_operational": np.sin(np.linspace(0, 10, 120)) * 30 + 80,
                "AQI_operational_lag_1": np.roll(np.sin(np.linspace(0, 10, 120)) * 30 + 80, 1),
                "AQI_operational_lag_24": np.roll(np.sin(np.linspace(0, 10, 120)) * 30 + 80, 24),
                "PM2.5": np.random.uniform(25, 75, 120),
                "PM10": np.random.uniform(50, 140, 120),
                "NO2": np.random.uniform(15, 45, 120),
                "hour_sin": np.sin(2 * np.pi * dates.hour / 24.0),
                "hour_cos": np.cos(2 * np.pi * dates.hour / 24.0),
            },
            index=dates,
        )

    def test_naive_persistence_baseline(self):
        naive = NaivePersistenceForecaster(target_col="AQI_operational")
        naive.fit(self.df)
        preds = naive.predict(self.df, horizon=6)

        assert len(preds) == len(self.df)
        assert not np.isnan(preds).any()
        assert preds[-1] == self.df["AQI_operational"].iloc[-1]

    def test_seasonal_naive_baseline(self):
        s_naive = SeasonalNaiveForecaster(season_length=24, target_col="AQI_operational")
        s_naive.fit(self.df)
        preds = s_naive.predict(self.df, horizon=24)

        assert len(preds) == len(self.df)
        assert not np.isnan(preds).any()

    def test_arima_recursive_forecasting(self):
        arima = ARIMAForecaster(order=(1, 1, 0))
        arima.fit(self.df["AQI_operational"])
        preds = arima.forecast_recursive(steps=24)

        assert len(preds) == 24
        assert not np.isnan(preds).any()
        # Non-negative AQI
        assert (preds >= 0.0).all()

    def test_xgboost_multi_horizon(self):
        xgb = XGBoostMultiHorizonForecaster(horizons=[1, 3], n_estimators=10, max_depth=3)
        X_tr = self.df[["AQI_operational_lag_1", "PM2.5", "PM10", "hour_sin", "hour_cos"]].iloc[:90]
        y_tr_h1 = self.df["AQI_operational"].iloc[1:91].values

        X_tr_h3 = self.df[["AQI_operational_lag_1", "PM2.5", "PM10", "hour_sin", "hour_cos"]].iloc[:87]
        y_tr_h3 = self.df["AQI_operational"].iloc[3:90].values

        xgb.fit_single_horizon(X_tr, pd.Series(y_tr_h1), horizon=1)
        xgb.fit_single_horizon(X_tr_h3, pd.Series(y_tr_h3), horizon=3)

        preds_h1 = xgb.predict_horizon(X_tr, horizon=1)
        preds_h3 = xgb.predict_horizon(X_tr_h3, horizon=3)

        assert len(preds_h1) == len(X_tr)
        assert len(preds_h3) == len(X_tr_h3)
        assert not np.isnan(preds_h1).any()
        assert (preds_h1 >= 0.0).all()

    def test_ridge_stacking_ensemble(self):
        ensemble = RidgeStackingEnsemble(horizons=[1, 3], alpha=1.0)
        base_preds_h1 = pd.DataFrame(
            {
                "ARIMA": np.random.uniform(70, 90, 80),
                "XGBoost": np.random.uniform(72, 88, 80),
                "LSTM": np.random.uniform(71, 89, 80),
            }
        )
        y_true_h1 = pd.Series(np.random.uniform(70, 90, 80))

        ensemble.fit_single_horizon(base_preds_h1, y_true_h1, horizon=1)
        ens_preds = ensemble.predict_horizon(base_preds_h1, horizon=1)

        assert len(ens_preds) == 80
        assert not np.isnan(ens_preds).any()
        assert (ens_preds >= 0.0).all()
