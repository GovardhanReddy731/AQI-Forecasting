"""
Data Preprocessing and Spike-Preserving Cleaning Module.

Implements:
1. Hourly DateTime index alignment and regular continuous grid reindexing.
2. Controlled gap imputation (short gap time-weighted interpolation; preserving long gap boundaries).
3. Spike preservation: Preserves genuine atmospheric pollution spikes while clamping impossible negative sensor noise.
4. Column standardization and physical sanity clamping.
5. Meteorological vector transformations (U and V wind vector components).
"""

from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from src.data.validation import PHYSICAL_BOUNDS


class Preprocessor:
    """Preprocesses raw ambient air quality time series with spike preservation."""

    def __init__(
        self,
        max_interpolation_gap_hours: int = 3,
        bounds: Optional[Dict[str, Tuple[float, float]]] = None,
    ):
        self.max_gap = max_interpolation_gap_hours
        self.bounds = bounds or PHYSICAL_BOUNDS

    def standardize_column_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Maps diverse raw column names from CPCB/OpenAQ sources to standard names:
        PM2.5, PM10, NO2, SO2, CO, O3, NH3, Pb, Temperature, RH, WS, WD.
        """
        df_clean = df.copy()

        # Mapping dictionary
        name_mapping = {
            "pm25": "PM2.5",
            "pm2.5": "PM2.5",
            "pm10": "PM10",
            "no2": "NO2",
            "so2": "SO2",
            "co": "CO",
            "o3": "O3",
            "ozone": "O3",
            "nh3": "NH3",
            "pb": "Pb",
            "temp": "Temperature",
            "temperature": "Temperature",
            "at": "Temperature",
            "ambient_temperature": "Temperature",
            "rh": "RH",
            "relative_humidity": "RH",
            "humidity": "RH",
            "ws": "WS",
            "wind_speed": "WS",
            "wd": "WD",
            "wind_direction": "WD",
            "v_wind": "WS",
        }

        import re

        new_cols = {}
        for c in df_clean.columns:
            base = re.sub(r"\(.*?\)", "", str(c)).strip()
            c_norm = base.lower().replace(" ", "_").replace("-", "_")
            if c_norm in name_mapping:
                new_cols[c] = name_mapping[c_norm]
            else:
                # Check substrings
                for k, v in name_mapping.items():
                    if c_norm == k or c_norm.endswith(f"_{k}") or c_norm.startswith(f"{k}_"):
                        new_cols[c] = v
                        break

        return df_clean.rename(columns=new_cols)

    def align_to_hourly_grid(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensures strict hourly continuous DateTimeIndex.
        Aggregates sub-hourly observations to hourly mean and creates an unbroken time index.
        """
        df_grid = df.copy()

        if not isinstance(df_grid.index, pd.DatetimeIndex):
            # Attempt to convert index or search for DateTime column
            for col in ["datetime", "timestamp", "date", "from_date", "to_date", "Date", "Timestamp"]:
                if col in df_grid.columns:
                    df_grid[col] = pd.to_datetime(df_grid[col], errors="coerce")
                    df_grid = df_grid.set_index(col)
                    break

        if not isinstance(df_grid.index, pd.DatetimeIndex):
            raise TypeError("Could not parse or find DatetimeIndex in DataFrame.")

        # Drop invalid timestamps
        df_grid = df_grid[df_grid.index.notna()]

        # Remove duplicate timestamps by averaging
        if df_grid.index.has_duplicates:
            df_grid = df_grid.groupby(df_grid.index).mean(numeric_only=True)

        # Sort chronologically
        df_grid = df_grid.sort_index()

        # Resample to strict 1-hour frequency
        df_hourly = df_grid.resample("1h").mean(numeric_only=True)
        return df_hourly

    def clamp_physical_bounds(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clamps physically impossible values (e.g. negative concentrations < 0).
        Preserves high genuine spikes within maximum physical atmospheric bounds.
        """
        df_clamped = df.copy()

        for col in df_clamped.columns:
            if col in self.bounds:
                min_b, max_b = self.bounds[col]
                # Negative values clamped to 0.0 (sensor baseline calibration offset)
                # Values above upper bound clamped only if impossible physical glitch
                df_clamped[col] = df_clamped[col].clip(lower=min_b, upper=max_b)

        return df_clamped

    def impute_short_gaps(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies time-weighted linear interpolation strictly to short gaps (<= max_gap hours).
        Leaves long unobserved blocks intact to avoid fabricating multi-day artificial trends.
        """
        df_imputed = df.copy()

        for col in df_imputed.select_dtypes(include=[np.number]).columns:
            # Linear time-weighted interpolation with limit
            df_imputed[col] = df_imputed[col].interpolate(
                method="time", limit=self.max_gap, limit_direction="forward"
            )

        return df_imputed

    def add_wind_components(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Computes meteorological U (Zonal: East-West) and V (Meridional: North-South)
        orthogonal wind vector components from Wind Speed (WS) and Wind Direction (WD).

        Formula:
            U = -WS * sin(WD_rad)
            V = -WS * cos(WD_rad)
        """
        df_wind = df.copy()

        if "WS" in df_wind.columns and "WD" in df_wind.columns:
            ws = df_wind["WS"].fillna(0.0)
            wd_rad = np.radians(df_wind["WD"].fillna(0.0))
            df_wind["Wind_U"] = -ws * np.sin(wd_rad)
            df_wind["Wind_V"] = -ws * np.cos(wd_rad)

        return df_wind

    def preprocess_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executes full preprocessing pipeline:
        1. Standardize column names
        2. Align to continuous hourly grid
        3. Clamp impossible negative bounds (preserving genuine spikes)
        4. Time-weighted interpolation on short gaps (<= max_gap)
        5. Compute U/V wind vectors
        """
        df_std = self.standardize_column_names(df)
        df_grid = self.align_to_hourly_grid(df_std)
        df_clamped = self.clamp_physical_bounds(df_grid)
        df_imputed = self.impute_short_gaps(df_clamped)
        df_final = self.add_wind_components(df_imputed)
        return df_final
