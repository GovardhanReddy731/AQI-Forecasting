"""
Unit Tests for Empirical Station Selection and Ranking.
"""

import numpy as np
import pandas as pd
import pytest

from src.data.station_selector import StationEvaluator


class TestStationSelector:
    """Tests station quality audit indicators, missingness analysis, and ranking leaderboard."""

    def setup_method(self):
        self.evaluator = StationEvaluator()

        dates = pd.date_range("2023-01-01 00:00", periods=50, freq="h")

        # Station A: High quality, complete criteria pollutants + weather
        self.station_a_df = pd.DataFrame(
            {
                "PM2.5": np.random.uniform(20, 80, 50),
                "PM10": np.random.uniform(40, 140, 50),
                "NO2": np.random.uniform(15, 60, 50),
                "SO2": np.random.uniform(5, 25, 50),
                "CO": np.random.uniform(0.5, 2.0, 50),
                "O3": np.random.uniform(10, 40, 50),
                "NH3": np.random.uniform(20, 90, 50),
                "Temperature": np.random.uniform(20, 30, 50),
                "RH": np.random.uniform(50, 80, 50),
                "WS": np.random.uniform(1.0, 4.0, 50),
                "WD": np.random.uniform(0, 360, 50),
            },
            index=dates,
        )

        # Station B: Poor quality, missing PM10, NH3, and 60% missing PM2.5
        pm25_sparse = np.random.uniform(20, 80, 50)
        pm25_sparse[:30] = np.nan
        self.station_b_df = pd.DataFrame(
            {
                "PM2.5": pm25_sparse,
                "NO2": np.random.uniform(15, 60, 50),
                "SO2": np.random.uniform(5, 25, 50),
            },
            index=dates,
        )

    def test_station_evaluation_metrics(self):
        report_a = self.evaluator.evaluate_station_data("Station_A_High_Quality", self.station_a_df)

        assert report_a["has_pm25"] is True
        assert report_a["has_pm10"] is True
        assert report_a["has_nh3"] is True
        assert report_a["valid_pollutants_count"] >= 6
        assert report_a["weather_parameters_count"] == 4
        assert report_a["composite_quality_score"] > 80.0

    def test_station_ranking_leaderboard(self):
        datasets = {
            "Station_A": self.station_a_df,
            "Station_B": self.station_b_df,
        }
        leaderboard, best_station = self.evaluator.rank_stations(datasets)

        assert len(leaderboard) == 2
        # Station A must be ranked #1
        assert leaderboard.iloc[0]["Station"] == "Station_A"
        assert best_station["station_name"] == "Station_A"
        assert leaderboard.iloc[0]["Composite_Score"] > leaderboard.iloc[1]["Composite_Score"]
