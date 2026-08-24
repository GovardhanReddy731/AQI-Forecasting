"""
Secondary Multi-Signal Anomaly Classifier Module.

Takes anomalous observations flagged by Isolation Forest and contextualizes them across:
1. Physical Pollutant Coherence: PM2.5 <= PM10, PM ratio plausibility, co-pollutant surges.
2. Temporal Rate-of-Change: Single-step unphysical spikes vs. multi-hour continuous build-ups.
3. Sensor Health & Stagnation: Zero-variance flatline detection.
4. Meteorological Context: Stagnation vs. high-ventilation conditions.

Outputs the standardized 3-tier taxonomy:
- 'likely sensor/data-quality anomaly'
- 'likely atmospheric pollution event'
- 'uncertain anomaly'
"""

from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd


class MultiSignalAnomalyClassifier:
    """
    Contextual rule engine for classifying flagged anomalous observations.
    """

    def __init__(
        self,
        pm_ratio_min: float = 0.10,
        pm_ratio_max: float = 0.98,
        single_step_pm25_spike: float = 200.0,
        stuck_flatline_hours: int = 6,
        stagnation_wind_speed: float = 1.5,
        ventilation_wind_speed: float = 6.0,
    ):
        self.pm_ratio_min = pm_ratio_min
        self.pm_ratio_max = pm_ratio_max
        self.single_step_spike = single_step_pm25_spike
        self.stuck_hours = stuck_flatline_hours
        self.stagnation_ws = stagnation_wind_speed
        self.ventilation_ws = ventilation_wind_speed

    def classify_anomaly_point(
        self,
        current_row: pd.Series,
        recent_window: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Classifies an individual flagged anomaly timestamp.

        Args:
            current_row: Series containing pollutant and weather measurements at timestamp t.
            recent_window: DataFrame of recent observations (e.g. past 12 hours leading to t).

        Returns:
            Dictionary with classification label, confidence, and contributing physical reasons.
        """
        sensor_fault_signals = []
        pollution_event_signals = []

        pm25 = current_row.get("PM2.5", np.nan)
        pm10 = current_row.get("PM10", np.nan)
        no2 = current_row.get("NO2", np.nan)
        co = current_row.get("CO", np.nan)
        ws = current_row.get("WS", np.nan)

        # 1. Check PM physical consistency
        if pd.notna(pm25) and pd.notna(pm10):
            if pm25 > (pm10 * 1.08) and pm10 > 5.0:
                sensor_fault_signals.append("PM2.5 strictly exceeds PM10 beyond tolerance (sensor calibration drift)")
            elif pm10 > 30.0 and (pm25 / pm10) < 0.05:
                sensor_fault_signals.append("Extremely low PM2.5/PM10 ratio (< 0.05) indicates optical particle counter error")
            elif self.pm_ratio_min <= (pm25 / pm10) <= self.pm_ratio_max:
                pollution_event_signals.append("Physically consistent PM2.5/PM10 particulate ratio")

        # 2. Check Temporal Rate of Change (Spike / Step-Jump)
        if len(recent_window) >= 2 and pd.notna(pm25):
            prev_pm25 = recent_window["PM2.5"].iloc[-2] if "PM2.5" in recent_window.columns else np.nan
            if pd.notna(prev_pm25):
                step_diff = abs(pm25 - prev_pm25)
                if step_diff > self.single_step_spike:
                    # Check if it persists or immediately collapses
                    sensor_fault_signals.append(f"Unphysical single-hour PM2.5 step jump of {step_diff:.1f} ug/m3")
                elif step_diff < 50.0 and pm25 > 150.0:
                    pollution_event_signals.append("Sustained, continuous elevated particulate concentration")

        # 3. Check for Sensor Flatline / Stuck Values
        if len(recent_window) >= self.stuck_hours and "PM2.5" in recent_window.columns:
            recent_pm25 = recent_window["PM2.5"].tail(self.stuck_hours)
            if recent_pm25.nunique() == 1 and recent_pm25.iloc[0] > 0:
                sensor_fault_signals.append(f"Sensor flatline: identical value repeated for {self.stuck_hours} consecutive hours")

        # 4. Check Multi-Pollutant Co-Elevation (Combustion signature)
        combustion_markers = 0
        if pd.notna(no2) and no2 > 60.0:
            combustion_markers += 1
        if pd.notna(co) and co > 1.5:
            combustion_markers += 1
        if pd.notna(pm25) and pm25 > 80.0:
            combustion_markers += 1

        if combustion_markers >= 2:
            pollution_event_signals.append(f"Multi-pollutant co-elevation detected ({combustion_markers} concurrent criteria pollutants elevated)")

        # 5. Meteorological Context
        if pd.notna(ws):
            if ws < self.stagnation_ws:
                pollution_event_signals.append(f"Calm atmospheric stagnation (Wind Speed: {ws:.1f} m/s) supports genuine pollutant accumulation")
            elif ws > self.ventilation_ws and pd.notna(pm25) and pm25 > 200.0:
                sensor_fault_signals.append(f"High wind speed ({ws:.1f} m/s) with extreme PM surge is physically anomalous")

        # Decision synthesis
        if len(sensor_fault_signals) > len(pollution_event_signals) and len(sensor_fault_signals) >= 1:
            classification = "likely sensor/data-quality anomaly"
            confidence = "High" if len(sensor_fault_signals) >= 2 else "Medium"
        elif len(pollution_event_signals) > len(sensor_fault_signals) and len(pollution_event_signals) >= 2:
            classification = "likely atmospheric pollution event"
            confidence = "High" if len(pollution_event_signals) >= 3 else "Medium"
        else:
            classification = "uncertain anomaly"
            confidence = "Low"

        return {
            "classification": classification,
            "confidence": confidence,
            "sensor_fault_reasons": sensor_fault_signals,
            "pollution_event_reasons": pollution_event_signals,
        }

    def classify_all_anomalies(
        self, df: pd.DataFrame, is_anomaly_series: pd.Series, lookback_window: int = 12
    ) -> pd.DataFrame:
        """
        Classifies all timestamps flagged as statistical anomalies.

        Args:
            df: Input DataFrame with pollutant and weather columns.
            is_anomaly_series: Boolean Series indicating flagged anomalies.

        Returns:
            DataFrame with classification labels and explanation summaries.
        """
        results = []
        for i, (ts, row) in enumerate(df.iterrows()):
            if is_anomaly_series.get(ts, False):
                win_start = max(0, i - lookback_window + 1)
                sub_window = df.iloc[win_start : i + 1]
                res = self.classify_anomaly_point(row, sub_window)
                results.append(
                    {
                        "timestamp": ts,
                        "classification": res["classification"],
                        "confidence": res["confidence"],
                        "reasons": "; ".join(res["sensor_fault_reasons"] + res["pollution_event_reasons"]),
                    }
                )
            else:
                results.append(
                    {
                        "timestamp": ts,
                        "classification": "normal",
                        "confidence": "High",
                        "reasons": "No anomaly detected",
                    }
                )

        res_df = pd.DataFrame(results).set_index("timestamp")
        return res_df
