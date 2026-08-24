"""
Data Validation and Physical Integrity Module.

Performs physical sanity checks, timestamp regularity validation,
and criteria pollutant consistency checks for ambient air quality datasets.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


# Physical plausibility limits for ambient air quality monitoring in Indian urban stations
PHYSICAL_BOUNDS = {
    "PM2.5": (0.0, 1000.0),      # ug/m3
    "PM10": (0.0, 1500.0),       # ug/m3
    "NO2": (0.0, 1000.0),        # ug/m3
    "SO2": (0.0, 1500.0),        # ug/m3
    "CO": (0.0, 50.0),           # mg/m3
    "O3": (0.0, 1000.0),         # ug/m3
    "NH3": (0.0, 2000.0),        # ug/m3
    "Pb": (0.0, 20.0),           # ug/m3
    "Temperature": (-10.0, 55.0), # Celsius
    "RH": (0.0, 100.0),          # Percentage %
    "WS": (0.0, 40.0),           # m/s
    "WD": (0.0, 360.0),          # Degrees
}


class DataValidator:
    """Validates raw and preprocessed air quality time-series datasets."""

    def __init__(self, bounds: Optional[Dict[str, Tuple[float, float]]] = None):
        self.bounds = bounds or PHYSICAL_BOUNDS

    def validate_timestamps(self, df: pd.DataFrame, expected_freq: str = "h") -> Dict[str, Any]:
        """
        Validates timestamp index ordering, uniqueness, and temporal regularity.

        Args:
            df: DataFrame with DatetimeIndex.
            expected_freq: Expected time frequency (default 'h' for hourly).

        Returns:
            Dictionary with temporal integrity metrics.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("DataFrame must have a pandas DatetimeIndex.")

        is_monotonic = df.index.is_monotonic_increasing
        has_duplicates = df.index.has_duplicates
        duplicate_count = int(df.index.duplicated().sum())

        # Check for gaps in index
        full_range = pd.date_range(start=df.index.min(), end=df.index.max(), freq=expected_freq)
        missing_timestamps_count = len(full_range) - len(df.index.unique())

        return {
            "is_monotonic_increasing": bool(is_monotonic),
            "has_duplicate_timestamps": bool(has_duplicates),
            "duplicate_count": duplicate_count,
            "start_time": str(df.index.min()),
            "end_time": str(df.index.max()),
            "total_records": len(df),
            "expected_hourly_slots": len(full_range),
            "missing_hourly_slots": missing_timestamps_count,
            "temporal_completeness_pct": round(len(df.index.unique()) / len(full_range) * 100.0, 2)
            if len(full_range) > 0
            else 0.0,
        }

    def validate_physical_bounds(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """
        Checks for values falling outside known physical instrument bounds.

        Args:
            df: Air quality measurements DataFrame.

        Returns:
            Dictionary mapping each variable to its boundary violation counts.
        """
        report = {}
        for col in df.columns:
            # Match standard pollutant key
            norm_col = col.replace(".", "")
            match_key = None
            for k in self.bounds:
                if k.replace(".", "").lower() == norm_col.lower():
                    match_key = k
                    break

            if match_key:
                min_b, max_b = self.bounds[match_key]
                s = pd.to_numeric(df[col], errors="coerce")
                negatives = int((s < min_b).sum())
                exceedances = int((s > max_b).sum())
                valid_count = int(s.notna().sum())

                report[col] = {
                    "standard_variable": match_key,
                    "min_bound": min_b,
                    "max_bound": max_b,
                    "negative_count": negatives,
                    "extreme_exceedance_count": exceedances,
                    "valid_count": valid_count,
                    "missing_count": int(s.isna().sum()),
                    "missing_pct": round(float(s.isna().mean() * 100.0), 2),
                }

        return report

    def validate_pm_consistency(
        self, df: pd.DataFrame, pm25_col: str = "PM2.5", pm10_col: str = "PM10"
    ) -> Dict[str, Any]:
        """
        Validates the physical constraint that PM2.5 concentration must not exceed PM10 concentration
        within atmospheric measurement tolerances (PM2.5 is a subset of PM10).

        Args:
            df: DataFrame containing PM2.5 and PM10 columns.

        Returns:
            Dictionary with PM ratio consistency statistics.
        """
        if pm25_col not in df.columns or pm10_col not in df.columns:
            return {"error": "PM2.5 or PM10 column not present in DataFrame"}

        pm25 = pd.to_numeric(df[pm25_col], errors="coerce")
        pm10 = pd.to_numeric(df[pm10_col], errors="coerce")

        both_valid = pm25.notna() & pm10.notna() & (pm10 > 0)
        valid_pairs_count = int(both_valid.sum())

        if valid_pairs_count == 0:
            return {"valid_pairs": 0, "violations": 0, "violation_pct": 0.0}

        # Allow 5% measurement tolerance for sensor noise
        violations = (pm25[both_valid] > (pm10[both_valid] * 1.05)).sum()
        ratios = (pm25[both_valid] / pm10[both_valid]).clip(0, 2.0)

        return {
            "valid_simultaneous_hours": valid_pairs_count,
            "pm25_exceeds_pm10_violations": int(violations),
            "violation_pct": round(float(violations / valid_pairs_count * 100.0), 2),
            "mean_pm25_to_pm10_ratio": round(float(ratios.mean()), 3),
            "median_pm25_to_pm10_ratio": round(float(ratios.median()), 3),
        }

    def generate_full_validation_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Runs all validation suites and compiles a comprehensive quality report."""
        return {
            "timestamps": self.validate_timestamps(df),
            "physical_bounds": self.validate_physical_bounds(df),
            "pm_consistency": self.validate_pm_consistency(df),
        }
