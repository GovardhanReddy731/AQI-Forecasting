"""
Unit Tests for Official CPCB AQI Calculation and Operational Target Formulation.
Tests breakpoint interpolation, multi-pollutant validity rules, prominent pollutant selection,
and health risk classification against official CPCB standards.
"""

import numpy as np
import pandas as pd
import pytest

from src.health.aqi_calculator import (
    calculate_cpcb_aqi_from_sub_indices,
    calculate_sub_index,
    compute_official_cpcb_aqi_series,
    compute_operational_hourly_aqi,
)
from src.health.risk_classifier import classify_aqi_category, get_category_color


class TestCPCBSubIndexCalculation:
    """Tests official CPCB piecewise-linear sub-index calculation across criteria pollutants."""

    def test_pm25_sub_indices(self):
        # Good category [0, 30] -> [0, 50]
        assert calculate_sub_index("PM2.5", 0.0) == 0.0
        assert calculate_sub_index("PM2.5", 15.0) == 25.0
        assert calculate_sub_index("PM2.5", 30.0) == 50.0

        # Satisfactory category [30.1, 60.0] -> [51, 100]
        assert calculate_sub_index("PM2.5", 60.0) == 100.0

        # Severe category [250.1, 500.0] -> [401, 500]
        assert calculate_sub_index("PM2.5", 500.0) == 500.0
        # Exceeding upper bound
        assert calculate_sub_index("PM2.5", 600.0) == 500.0

    def test_pm10_sub_indices(self):
        # Good category [0, 50] -> [0, 50]
        assert calculate_sub_index("PM10", 25.0) == 25.0
        assert calculate_sub_index("PM10", 50.0) == 50.0

        # Satisfactory [50.1, 100] -> [51, 100]
        assert calculate_sub_index("PM10", 100.0) == 100.0

    def test_co_sub_indices(self):
        # CO in mg/m3: Good [0, 1.0] -> [0, 50]
        assert calculate_sub_index("CO", 0.5) == 25.0
        assert calculate_sub_index("CO", 1.0) == 50.0
        # Satisfactory [1.01, 2.0] -> [51, 100]
        assert calculate_sub_index("CO", 2.0) == 100.0

    def test_no2_so2_nh3_sub_indices(self):
        # NO2: Good [0, 40] -> [0, 50]
        assert calculate_sub_index("NO2", 20.0) == 25.0
        assert calculate_sub_index("NO2", 40.0) == 50.0

        # SO2: Good [0, 40] -> [0, 50]
        assert calculate_sub_index("SO2", 20.0) == 25.0
        assert calculate_sub_index("SO2", 40.0) == 50.0

        # NH3: Good [0, 200] -> [0, 50]
        assert calculate_sub_index("NH3", 100.0) == 25.0
        assert calculate_sub_index("NH3", 200.0) == 50.0

    def test_invalid_negative_concentration(self):
        assert calculate_sub_index("PM2.5", -5.0) is None
        assert calculate_sub_index("PM2.5", np.nan) is None


class TestCPCBValidityAndAggregation:
    """Tests CPCB multi-pollutant minimum validity criteria and prominent pollutant selection."""

    def test_valid_cpcb_calculation(self):
        # 3 pollutants including PM2.5 -> Valid
        sub_indices = {
            "PM2.5": 140.0,
            "NO2": 65.0,
            "SO2": 45.0,
        }
        aqi, prominent, is_valid = calculate_cpcb_aqi_from_sub_indices(sub_indices)
        assert is_valid is True
        assert aqi == 140.0
        assert prominent == "PM2.5"

    def test_invalid_insufficient_pollutants(self):
        # Only 2 pollutants -> Fails minimum 3 criteria
        sub_indices = {
            "PM2.5": 120.0,
            "NO2": 55.0,
        }
        aqi, prominent, is_valid = calculate_cpcb_aqi_from_sub_indices(sub_indices)
        assert is_valid is False
        assert aqi == 120.0

    def test_invalid_no_particulate_matter(self):
        # 3 gaseous pollutants but NO PM2.5 or PM10 -> Fails mandatory PM criterion
        sub_indices = {
            "NO2": 85.0,
            "SO2": 40.0,
            "CO": 60.0,
        }
        aqi, prominent, is_valid = calculate_cpcb_aqi_from_sub_indices(sub_indices)
        assert is_valid is False


class TestHealthRiskClassification:
    """Tests mapping of continuous AQI to official CPCB health categories and colors."""

    @pytest.mark.parametrize(
        "aqi,expected_cat,expected_color",
        [
            (25.0, "Good", "#00E400"),
            (50.0, "Good", "#00E400"),
            (75.0, "Satisfactory", "#92D050"),
            (100.0, "Satisfactory", "#92D050"),
            (150.0, "Moderate", "#FFFF00"),
            (200.0, "Moderate", "#FFFF00"),
            (250.0, "Poor", "#FF7E00"),
            (300.0, "Poor", "#FF7E00"),
            (350.0, "Very Poor", "#FF0000"),
            (400.0, "Very Poor", "#FF0000"),
            (450.0, "Severe", "#7E0023"),
            (600.0, "Severe", "#7E0023"),
            (np.nan, "Unknown", "#808080"),
        ],
    )
    def test_category_and_color_mapping(self, aqi, expected_cat, expected_color):
        assert classify_aqi_category(aqi) == expected_cat
        assert get_category_color(expected_cat) == expected_color


class TestOperationalHourlyAQITarget:
    """Tests generation of operational continuous hourly AQI target."""

    def test_operational_hourly_aqi_series(self):
        dates = pd.date_range("2023-01-01 00:00", periods=5, freq="h")
        df = pd.DataFrame(
            {
                "PM2.5": [15.0, 45.0, 90.0, 150.0, 300.0],
                "PM10": [25.0, 60.0, 110.0, 200.0, 380.0],
                "NO2": [20.0, 35.0, 50.0, 80.0, 120.0],
                "SO2": [10.0, 15.0, 20.0, 30.0, 40.0],
                "CO": [0.5, 0.8, 1.2, 2.5, 5.0],
                "O3": [20.0, 30.0, 40.0, 60.0, 80.0],
            },
            index=dates,
        )

        op_aqi = compute_operational_hourly_aqi(df)
        assert len(op_aqi) == 5
        assert not op_aqi.isna().any()
        # Row 0: PM2.5=15->25, PM10=25->25, NO2=20->25, SO2=10->12.5, CO=0.5->25, O3=20->20 -> Max=25.0
        assert op_aqi.iloc[0] == 25.0
        # Verify monotonic increase matching pollutant surge
        assert op_aqi.iloc[4] > op_aqi.iloc[0]
