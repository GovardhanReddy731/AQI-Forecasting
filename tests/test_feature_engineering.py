"""
Unit Tests for Feature Engineering and Strict Temporal Non-Leakage.
"""

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engineering import FeatureEngineer


class TestFeatureEngineeringPipeline:
    """Tests lag creation, backward rolling statistics, cyclical encodings, and non-leakage invariant."""

    def setup_method(self):
        self.fe = FeatureEngineer(
            lags=[1, 2, 3, 24],
            rolling_windows=[6, 24],
            rolling_stats=["mean", "std"],
            target_col="AQI_operational",
        )

        # Create dummy hourly time series
        dates = pd.date_range("2023-01-01 00:00", periods=100, freq="h")
        self.sample_df = pd.DataFrame(
            {
                "AQI_operational": np.linspace(50, 150, 100),
                "PM2.5": np.linspace(30, 90, 100),
                "PM10": np.linspace(60, 180, 100),
                "NO2": np.full(100, 40.0),
                "SO2": np.full(100, 15.0),
                "CO": np.full(100, 1.0),
                "O3": np.full(100, 35.0),
                "WS": np.full(100, 2.5),
                "Temperature": np.full(100, 25.0),
            },
            index=dates,
        )

    def test_strict_temporal_non_leakage_in_lags(self):
        feat_df = self.fe.add_lag_features(self.sample_df, columns_to_lag=["AQI_operational"])

        # Row at timestamp t should contain lag_1 equal to target at t-1
        t_idx = 10
        val_t_minus_1 = self.sample_df["AQI_operational"].iloc[t_idx - 1]
        assert feat_df["AQI_operational_lag_1"].iloc[t_idx] == val_t_minus_1

        # lag_24 at row t should match value at t-24
        t_idx_24 = 30
        val_t_minus_24 = self.sample_df["AQI_operational"].iloc[t_idx_24 - 24]
        assert feat_df["AQI_operational_lag_24"].iloc[t_idx_24] == val_t_minus_24

    def test_strict_backward_rolling_statistics(self):
        feat_df = self.fe.add_rolling_features(self.sample_df, columns_to_roll=["AQI_operational"])

        # 6-hour rolling mean at index 10 should match mean of slice [5:11] (indices 5, 6, 7, 8, 9, 10)
        expected_mean_6 = self.sample_df["AQI_operational"].iloc[5:11].mean()
        actual_mean_6 = feat_df["AQI_operational_roll_mean_6"].iloc[10]
        assert np.isclose(actual_mean_6, expected_mean_6)

    def test_cyclical_time_encodings(self):
        feat_df = self.fe.add_cyclical_time_features(self.sample_df)

        assert "hour_sin" in feat_df.columns
        assert "hour_cos" in feat_df.columns
        assert "dow_sin" in feat_df.columns
        assert "is_weekend" in feat_df.columns

        # Verify values lie within [-1, 1]
        assert feat_df["hour_sin"].between(-1.0, 1.0).all()
        assert feat_df["hour_cos"].between(-1.0, 1.0).all()

    def test_multi_horizon_dataset_alignment(self):
        feat_matrix = self.fe.build_full_feature_matrix(self.sample_df)

        # Test horizon h=6
        X_h6, y_h6 = self.fe.create_horizon_dataset(feat_matrix, horizon_hours=6)

        assert len(X_h6) == len(y_h6)
        assert y_h6.name == "AQI_operational_h6"

        # Check alignment: Target for row t must equal target at timestamp t + 6
        first_ts = X_h6.index[0]
        expected_future_ts = first_ts + pd.Timedelta(hours=6)
        expected_target_val = self.sample_df.loc[expected_future_ts, "AQI_operational"]

        assert np.isclose(y_h6.iloc[0], expected_target_val)
