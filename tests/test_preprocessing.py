"""
Unit Tests for Data Preprocessing and Spike Preservation Module.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import Preprocessor


class TestPreprocessingPipeline:
    """Tests column standardization, hourly alignment, gap interpolation, and spike preservation."""

    def setup_method(self):
        self.preprocessor = Preprocessor(max_interpolation_gap_hours=3)

    def test_column_name_standardization(self):
        raw_df = pd.DataFrame(
            columns=["from_date", "PM2.5", "pm10", "no2_ug_m3", "Temp", "Relative_Humidity", "WS", "WD"]
        )
        std_df = self.preprocessor.standardize_column_names(raw_df)
        assert "PM2.5" in std_df.columns
        assert "PM10" in std_df.columns
        assert "Temperature" in std_df.columns
        assert "RH" in std_df.columns

    def test_hourly_alignment_and_duplicates(self):
        # Create non-uniform timestamps with duplicate
        dates = pd.to_datetime(
            [
                "2023-01-01 00:00:00",
                "2023-01-01 00:00:00", # duplicate
                "2023-01-01 01:00:00",
                "2023-01-01 03:00:00", # missing 02:00
            ]
        )
        df = pd.DataFrame({"PM2.5": [50.0, 60.0, 70.0, 90.0]}, index=dates)
        aligned_df = self.preprocessor.align_to_hourly_grid(df)

        assert len(aligned_df) == 4 # 00:00, 01:00, 02:00, 03:00
        assert aligned_df.index.freqstr in ["h", "H"]
        assert aligned_df.loc["2023-01-01 00:00:00", "PM2.5"] == 55.0 # Average of duplicates
        assert np.isnan(aligned_df.loc["2023-01-01 02:00:00", "PM2.5"])

    def test_spike_preservation_and_physical_clamping(self):
        dates = pd.date_range("2023-01-01 00:00", periods=4, freq="h")
        df = pd.DataFrame(
            {
                "PM2.5": [-10.0, 80.0, 450.0, 1800.0], # -10 is invalid noise, 450 is genuine spike, 1800 exceeds physical limit
            },
            index=dates,
        )
        clamped_df = self.preprocessor.clamp_physical_bounds(df)

        # -10 clamped to 0.0
        assert clamped_df["PM2.5"].iloc[0] == 0.0
        # Genuine severe spike of 450 preserved
        assert clamped_df["PM2.5"].iloc[2] == 450.0
        # Extreme glitch > 1000 clamped to 1000
        assert clamped_df["PM2.5"].iloc[3] == 1000.0

    def test_controlled_gap_interpolation(self):
        dates = pd.date_range("2023-01-01 00:00", periods=7, freq="h")
        # 1-hour gap at idx 1 (should interpolate); 4-hour gap at idx 3..6 (should limit to 3)
        df = pd.DataFrame(
            {"PM2.5": [10.0, np.nan, 20.0, np.nan, np.nan, np.nan, np.nan]},
            index=dates,
        )
        imputed_df = self.preprocessor.impute_short_gaps(df)

        # Short 1-hour gap successfully interpolated linearly
        assert imputed_df["PM2.5"].iloc[1] == 15.0
        # Gap exceeding limit retains NaNs in later positions
        assert np.isnan(imputed_df["PM2.5"].iloc[6])

    def test_wind_vector_transformations(self):
        dates = pd.date_range("2023-01-01 00:00", periods=2, freq="h")
        df = pd.DataFrame(
            {
                "WS": [10.0, 10.0],
                "WD": [90.0, 0.0], # 90 deg = East wind, 0 deg = North wind
            },
            index=dates,
        )
        wind_df = self.preprocessor.add_wind_components(df)

        assert "Wind_U" in wind_df.columns
        assert "Wind_V" in wind_df.columns
        # For 90 degrees: U = -10 * sin(pi/2) = -10.0, V = 0.0
        assert np.isclose(wind_df["Wind_U"].iloc[0], -10.0)
        assert np.isclose(wind_df["Wind_V"].iloc[0], 0.0)
