"""
Unit Tests for Primary Anomaly Detection and 3-Tier Contextual Classification.
"""

import numpy as np
import pandas as pd
import pytest

from src.anomaly.anomaly_classifier import MultiSignalAnomalyClassifier
from src.anomaly.isolation_forest import AirQualityAnomalyDetector


class TestAnomalyDetectionPipeline:
    """Tests Isolation Forest outlier detection and secondary 3-tier contextual taxonomy classification."""

    def setup_method(self):
        self.detector = AirQualityAnomalyDetector(contamination=0.05, n_estimators=50)
        self.classifier = MultiSignalAnomalyClassifier()

        dates = pd.date_range("2023-01-01 00:00", periods=100, freq="h")
        self.normal_df = pd.DataFrame(
            {
                "PM2.5": np.random.uniform(30, 70, 100),
                "PM10": np.random.uniform(60, 130, 100),
                "NO2": np.random.uniform(20, 50, 100),
                "SO2": np.random.uniform(10, 25, 100),
                "CO": np.random.uniform(0.5, 1.5, 100),
                "O3": np.random.uniform(20, 45, 100),
                "NH3": np.random.uniform(40, 80, 100),
                "AQI_operational": np.random.uniform(60, 120, 100),
                "PM_ratio": np.random.uniform(0.4, 0.6, 100),
                "WS": np.random.uniform(1.5, 3.5, 100),
            },
            index=dates,
        )

    def test_isolation_forest_fitting_and_detection(self):
        self.detector.fit(self.normal_df)
        res = self.detector.detect_anomalies(self.normal_df)

        assert "is_statistical_anomaly" in res.columns
        assert "anomaly_score" in res.columns
        assert len(res) == 100
        # Check that outlier flags are boolean
        assert res["is_statistical_anomaly"].dtype == bool

    def test_sensor_fault_classification(self):
        # Case 1: PM2.5 strictly exceeds PM10 beyond tolerance (optical sensor fault)
        anomalous_row = pd.Series(
            {
                "PM2.5": 250.0,
                "PM10": 100.0, # PM2.5 > PM10 contradiction
                "NO2": 30.0,
                "CO": 0.8,
                "WS": 2.0,
            }
        )
        recent_win = pd.DataFrame({"PM2.5": [50.0, 52.0, 250.0]})

        res = self.classifier.classify_anomaly_point(anomalous_row, recent_win)
        assert res["classification"] == "likely sensor/data-quality anomaly"
        assert len(res["sensor_fault_reasons"]) >= 1

    def test_atmospheric_pollution_event_classification(self):
        # Case 2: Genuine pollution episode with multi-pollutant co-elevation & calm wind
        pollution_row = pd.Series(
            {
                "PM2.5": 180.0,
                "PM10": 320.0, # Consistent particulate ratio 0.56
                "NO2": 95.0,   # Elevated combustion marker
                "CO": 2.8,    # Elevated CO
                "WS": 0.8,    # Atmospheric stagnation
            }
        )
        recent_win = pd.DataFrame({"PM2.5": [120.0, 150.0, 180.0]})

        res = self.classifier.classify_anomaly_point(pollution_row, recent_win)
        assert res["classification"] == "likely atmospheric pollution event"
        assert len(res["pollution_event_reasons"]) >= 2
