"""
Feature Engineering Module with Strict Temporal Non-Leakage.

Constructs:
1. Multi-step autoregressive lags (t, t-1, ... t-72) for AQI and predictor pollutants/weather.
2. Backward-looking rolling statistics (6h, 12h, 24h, 72h means, stds, mins, maxs).
3. Cyclical sine/cosine encodings for diurnal, weekly, and annual periodicities.
4. Atmospheric interaction ratios (PM2.5/PM10 ratio, wind-temperature ventilation proxies).
5. Non-leaking multi-horizon dataset pairing for horizons h in [1, 3, 6, 12, 24, 48, 72, 168].
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


class FeatureEngineer:
    """Generates strictly causal time-series features for AQI forecasting."""

    def __init__(
        self,
        lags: Optional[List[int]] = None,
        rolling_windows: Optional[List[int]] = None,
        rolling_stats: Optional[List[str]] = None,
        target_col: str = "AQI_operational",
    ):
        self.lags = lags or [1, 2, 3, 6, 12, 24, 48, 72]
        self.rolling_windows = rolling_windows or [6, 12, 24, 72]
        self.rolling_stats = rolling_stats or ["mean", "std", "min", "max"]
        self.target_col = target_col

    def add_cyclical_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds smooth continuous trigonometric encodings for time cycles:
        - Hour of day (24h)
        - Day of week (7d)
        - Month of year (12m)
        - Day of year (365.25d)
        - Weekend indicator
        """
        df_feat = df.copy()
        dt = df_feat.index

        # Hour of day (0 to 23)
        df_feat["hour_sin"] = np.sin(2.0 * np.pi * dt.hour / 24.0)
        df_feat["hour_cos"] = np.cos(2.0 * np.pi * dt.hour / 24.0)

        # Day of week (0=Mon, 6=Sun)
        df_feat["dow_sin"] = np.sin(2.0 * np.pi * dt.dayofweek / 7.0)
        df_feat["dow_cos"] = np.cos(2.0 * np.pi * dt.dayofweek / 7.0)

        # Month of year (1 to 12)
        df_feat["month_sin"] = np.sin(2.0 * np.pi * (dt.month - 1) / 12.0)
        df_feat["month_cos"] = np.cos(2.0 * np.pi * (dt.month - 1) / 12.0)

        # Day of year (1 to 366)
        df_feat["doy_sin"] = np.sin(2.0 * np.pi * dt.dayofyear / 365.25)
        df_feat["doy_cos"] = np.cos(2.0 * np.pi * dt.dayofyear / 365.25)

        # Weekend indicator
        df_feat["is_weekend"] = (dt.dayofweek >= 5).astype(float)

        return df_feat

    def add_lag_features(
        self, df: pd.DataFrame, columns_to_lag: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Generates backward-looking lags for specified columns.
        Strictly causal: Lag k represents the value observed at timestamp t-k.
        """
        if columns_to_lag is None:
            # Default to target and numeric pollutant/weather columns
            columns_to_lag = [
                c
                for c in df.select_dtypes(include=[np.number]).columns
                if not c.endswith(("_sin", "_cos", "_is_weekend"))
            ]

        new_cols = {}
        for col in columns_to_lag:
            if col in df.columns:
                for lag in self.lags:
                    new_cols[f"{col}_lag_{lag}"] = df[col].shift(lag)

        if new_cols:
            return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        return df.copy()

    def add_rolling_features(
        self, df: pd.DataFrame, columns_to_roll: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Generates backward-looking rolling statistics (mean, std, min, max).
        Strictly causal: `center=False` ensures statistics only incorporate observations <= t.
        """
        if columns_to_roll is None:
            columns_to_roll = [
                c
                for c in [self.target_col, "PM2.5", "PM10", "NO2", "SO2", "CO", "O3", "Temperature", "WS"]
                if c in df.columns
            ]

        new_cols = {}
        for col in columns_to_roll:
            if col in df.columns:
                for win in self.rolling_windows:
                    # Minimum periods set to 50% of window size for robustness
                    min_p = max(1, win // 2)
                    roll = df[col].rolling(window=win, min_periods=min_p, center=False)

                    if "mean" in self.rolling_stats:
                        new_cols[f"{col}_roll_mean_{win}"] = roll.mean()
                    if "std" in self.rolling_stats:
                        new_cols[f"{col}_roll_std_{win}"] = roll.std().fillna(0.0)
                    if "min" in self.rolling_stats:
                        new_cols[f"{col}_roll_min_{win}"] = roll.min()
                    if "max" in self.rolling_stats:
                        new_cols[f"{col}_roll_max_{win}"] = roll.max()

        if new_cols:
            return pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)
        return df.copy()

    def add_domain_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds atmospheric and pollutant interaction features:
        - PM2.5 to PM10 ratio
        - Ventilation index proxy (Wind Speed * Boundary layer/Temp proxy)
        - Photochemical ozone formation proxy (NO2 * Temperature)
        """
        df_feat = df.copy()

        # Particulate ratio
        if "PM2.5" in df_feat.columns and "PM10" in df_feat.columns:
            pm10_safe = np.where(df_feat["PM10"] > 0, df_feat["PM10"], np.nan)
            df_feat["PM_ratio"] = (df_feat["PM2.5"] / pm10_safe).clip(0.0, 1.5)

        # Thermal ventilation proxy
        if "WS" in df_feat.columns and "Temperature" in df_feat.columns:
            df_feat["Ventilation_proxy"] = df_feat["WS"] * (df_feat["Temperature"] + 273.15) / 100.0

        # Photochemical proxy
        if "NO2" in df_feat.columns and "Temperature" in df_feat.columns:
            df_feat["Photochemical_proxy"] = df_feat["NO2"] * df_feat["Temperature"]

        return df_feat

    def build_full_feature_matrix(
        self, df: pd.DataFrame, pollutant_weather_cols: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Runs the complete non-leaking feature engineering pipeline.

        Args:
            df: Cleaned hourly DataFrame with target_col and pollutant/weather columns.

        Returns:
            Feature-engineered DataFrame with all causal lag, rolling, cyclical, and domain features.
        """
        df_cyclical = self.add_cyclical_time_features(df)
        df_lags = self.add_lag_features(df_cyclical, columns_to_lag=pollutant_weather_cols)
        df_rolling = self.add_rolling_features(df_lags, columns_to_roll=pollutant_weather_cols)
        df_final = self.add_domain_interaction_features(df_rolling)
        return df_final

    def create_horizon_dataset(
        self,
        feature_df: pd.DataFrame,
        horizon_hours: int,
        target_col: Optional[str] = None,
        drop_na_rows: bool = True,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Constructs (X_t, y_{t+h}) training pairs for a specific forecast horizon h.

        Strict Non-Leakage Guarantee:
            - Features X at row t are constructed strictly from time <= t.
            - Target y at row t is the AQI value observed at future time t + horizon_hours.

        Args:
            feature_df: Full feature matrix indexed by timestamp t.
            horizon_hours: Forecast step h in hours (e.g. 1, 3, 6, 12, 24, 48, 72, 168).
            target_col: Column name of target (default self.target_col).
            drop_na_rows: Whether to drop rows where lag features or future target are NaN.

        Returns:
            Tuple of (X_df, y_series) aligned at timestamp t.
        """
        tgt = target_col or self.target_col
        if tgt not in feature_df.columns:
            raise KeyError(f"Target column '{tgt}' not found in feature DataFrame.")

        # Target at future step t + h (shifted backward so row t aligns with y_{t+h})
        y_future = feature_df[tgt].shift(-horizon_hours)
        y_future.name = f"{tgt}_h{horizon_hours}"

        # Feature matrix X at time t (exclude the future target)
        X = feature_df.copy()

        if drop_na_rows:
            # Combine temporarily to drop any row missing features or future target
            combined = pd.concat([X, y_future], axis=1).dropna()
            X_clean = combined.drop(columns=[y_future.name])
            y_clean = combined[y_future.name]
            return X_clean, y_clean

        return X, y_future
