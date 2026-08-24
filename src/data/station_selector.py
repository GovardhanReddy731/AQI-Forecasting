"""
Empirical Station Selector Module.

Audits candidate CAAQMS monitoring stations in Bengaluru based on:
1. Temporal coverage and span length.
2. Missingness rates per pollutant and overall.
3. Criteria pollutant availability (PM2.5, PM10, NO2, SO2, CO, O3, NH3, Pb).
4. Meteorological parameter presence (Temperature, RH, WS, WD).
5. Continuity of unbroken valid observation sequences.

Ranks candidates and selects the station with the best documented data quality.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


CRITERIA_POLLUTANTS = ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "NH3", "Pb"]
METEOROLOGICAL_PARAMS = ["Temperature", "RH", "WS", "WD"]


class StationEvaluator:
    """Evaluates and ranks candidate continuous ambient air quality monitoring stations."""

    def __init__(self, criteria_pollutants: Optional[List[str]] = None):
        self.criteria_pollutants = criteria_pollutants or CRITERIA_POLLUTANTS

    def evaluate_station_data(self, station_name: str, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Profiles a single station's dataset across data quality dimensions.

        Args:
            station_name: Human-readable name or code of the monitoring station.
            df: DataFrame with DatetimeIndex and pollutant/weather columns.

        Returns:
            Dictionary of empirical quality indicators and scores.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError(f"Station '{station_name}' DataFrame must have a DatetimeIndex.")

        start_time = df.index.min()
        end_time = df.index.max()
        full_hourly_range = pd.date_range(start=start_time, end=end_time, freq="h")
        expected_hours = len(full_hourly_range)
        actual_records = len(df)

        temporal_coverage_pct = (
            round((actual_records / expected_hours) * 100.0, 2) if expected_hours > 0 else 0.0
        )

        import re

        # Normalize column names for matching (strip parenthetical units)
        col_map = {}
        for c in df.columns:
            clean_name = re.sub(r"\(.*?\)", "", str(c)).strip().upper().replace(".", "").replace(" ", "_")
            col_map[clean_name] = c

        # Check pollutant presence and missingness
        pollutant_metrics = {}
        valid_pollutants_count = 0
        has_pm25 = False
        has_pm10 = False
        has_nh3 = False
        has_pb = False

        pollutant_aliases = {
            "PM2.5": ["PM25", "PM2_5"],
            "PM10": ["PM10"],
            "NO2": ["NO2"],
            "SO2": ["SO2"],
            "CO": ["CO"],
            "O3": ["O3", "OZONE"],
            "NH3": ["NH3"],
            "Pb": ["PB", "LEAD"],
        }

        for p in self.criteria_pollutants:
            aliases = pollutant_aliases.get(p, [p.upper().replace(".", "")])
            matched_col = None
            for a in aliases:
                if a in col_map:
                    matched_col = col_map[a]
                    break

            if matched_col is not None:
                s = pd.to_numeric(df[matched_col], errors="coerce")
                missing_pct = round(float(s.isna().mean() * 100.0), 2)
                pollutant_metrics[p] = {
                    "available": True,
                    "column_name": matched_col,
                    "missing_pct": missing_pct,
                    "valid_records": int(s.notna().sum()),
                }
                if missing_pct < 40.0:
                    valid_pollutants_count += 1
                if p in ["PM2.5", "PM25"]:
                    has_pm25 = True
                elif p == "PM10":
                    has_pm10 = True
                elif p == "NH3":
                    has_nh3 = True
                elif p == "Pb":
                    has_pb = True
            else:
                pollutant_metrics[p] = {
                    "available": False,
                    "column_name": None,
                    "missing_pct": 100.0,
                    "valid_records": 0,
                }

        # Check weather features
        weather_metrics = {}
        weather_available_count = 0
        weather_aliases = {
            "Temperature": ["TEMPERATURE", "TEMP", "AT", "AMBIENT_TEMPERATURE"],
            "RH": ["RH", "RELATIVE_HUMIDITY", "HUMIDITY"],
            "WS": ["WS", "WIND_SPEED", "WINDSPEED"],
            "WD": ["WD", "WIND_DIRECTION", "WINDDIRECTION"],
        }

        for w in METEOROLOGICAL_PARAMS:
            aliases = weather_aliases.get(w, [w.upper()])
            matched_col = None
            for a in aliases:
                if a in col_map:
                    matched_col = col_map[a]
                    break

            if matched_col is not None:
                s = pd.to_numeric(df[matched_col], errors="coerce")
                weather_metrics[w] = {
                    "available": True,
                    "column_name": matched_col,
                    "missing_pct": round(float(s.isna().mean() * 100.0), 2),
                }
                weather_available_count += 1
            else:
                weather_metrics[w] = {"available": False, "column_name": None, "missing_pct": 100.0}

        # Compute longest consecutive sequence where CPCB minimum criteria are met
        # (at least 3 pollutants including PM2.5 or PM10)
        valid_p_series = []
        has_pm_series = pd.Series(False, index=df.index)

        for p, meta in pollutant_metrics.items():
            if meta["available"]:
                s = pd.to_numeric(df[meta["column_name"]], errors="coerce")
                is_valid = s.notna() & (s >= 0)
                valid_p_series.append(is_valid.astype(int))
                if p in ["PM2.5", "PM10", "PM25"]:
                    has_pm_series = has_pm_series | is_valid

        if valid_p_series:
            total_valid_p = sum(valid_p_series)
            cpcb_valid_flags = (total_valid_p >= 3) & has_pm_series
            # Vectorized longest consecutive True block
            block_ids = (~cpcb_valid_flags).cumsum()[cpcb_valid_flags]
            longest_valid_block = int(block_ids.value_counts().max()) if len(block_ids) > 0 else 0
        else:
            longest_valid_block = 0

        # Mean missingness across all available columns
        all_numeric_missing = [
            df[c].isna().mean() * 100.0 for c in df.select_dtypes(include=[np.number]).columns
        ]
        mean_overall_missing = (
            round(float(np.mean(all_numeric_missing)), 2) if all_numeric_missing else 100.0
        )

        # Composite Quality Score Calculation (0 to 100)
        # Weights: Temporal completeness (25%), Criteria Pollutant coverage (35%),
        # Low Missingness (25%), Weather availability (15%)
        pollutant_score = (valid_pollutants_count / len(self.criteria_pollutants)) * 100.0
        weather_score = (weather_available_count / len(METEOROLOGICAL_PARAMS)) * 100.0
        completeness_score = max(0.0, 100.0 - mean_overall_missing)
        temporal_score = min(100.0, temporal_coverage_pct)

        composite_score = round(
            0.35 * pollutant_score
            + 0.25 * completeness_score
            + 0.25 * temporal_score
            + 0.15 * weather_score,
            2,
        )

        return {
            "station_name": station_name,
            "start_time": str(start_time),
            "end_time": str(end_time),
            "total_records": actual_records,
            "expected_hours": expected_hours,
            "temporal_coverage_pct": temporal_coverage_pct,
            "pollutant_metrics": pollutant_metrics,
            "weather_metrics": weather_metrics,
            "has_pm25": has_pm25,
            "has_pm10": has_pm10,
            "has_nh3": has_nh3,
            "has_pb": has_pb,
            "valid_pollutants_count": valid_pollutants_count,
            "weather_parameters_count": weather_available_count,
            "longest_consecutive_valid_hours": longest_valid_block,
            "mean_overall_missingness_pct": mean_overall_missing,
            "composite_quality_score": composite_score,
        }

    def rank_stations(
        self, station_datasets: Dict[str, pd.DataFrame]
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Ranks multiple candidate stations and returns a leaderboard DataFrame
        along with the top-ranked station metadata.

        Args:
            station_datasets: Dictionary mapping station_name -> DataFrame.

        Returns:
            Tuple of (leaderboard_df, best_station_dict)
        """
        eval_reports = []
        for name, df in station_datasets.items():
            report = self.evaluate_station_data(name, df)
            eval_reports.append(report)

        if not eval_reports:
            raise ValueError("No station datasets provided for evaluation.")

        # Create leaderboard
        records = []
        for r in eval_reports:
            records.append(
                {
                    "Station": r["station_name"],
                    "Composite_Score": r["composite_quality_score"],
                    "Temporal_Coverage_%": r["temporal_coverage_pct"],
                    "Missingness_%": r["mean_overall_missingness_pct"],
                    "Criteria_Pollutants": r["valid_pollutants_count"],
                    "Weather_Params": r["weather_parameters_count"],
                    "Has_PM2.5": r["has_pm25"],
                    "Has_PM10": r["has_pm10"],
                    "Has_NH3": r["has_nh3"],
                    "Has_Pb": r["has_pb"],
                    "Longest_Valid_Block_Hours": r["longest_consecutive_valid_hours"],
                    "Total_Records": r["total_records"],
                }
            )

        leaderboard_df = pd.DataFrame(records).sort_values(
            by=["Composite_Score", "Longest_Valid_Block_Hours"], ascending=False
        ).reset_index(drop=True)

        best_station_name = leaderboard_df.iloc[0]["Station"]
        best_station_report = next(r for r in eval_reports if r["station_name"] == best_station_name)

        return leaderboard_df, best_station_report
