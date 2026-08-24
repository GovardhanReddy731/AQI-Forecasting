"""
CPCB AQI Calculator and Operational Target Formulation Module.

Implements:
1. Official Indian Central Pollution Control Board (CPCB) piecewise-linear sub-index calculation,
   pollutant-specific averaging requirements (24h for PM2.5, PM10, NO2, SO2, NH3, Pb; 8h for CO, O3),
   and official CPCB validity rules (minimum 3 criteria pollutants including at least one PM).
2. Operational Hourly AQI target formulation for continuous multi-horizon ML/DL forecasting.
"""

from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd


# Official CPCB Concentration Breakpoints and AQI Category Sub-Index Ranges
CPCB_AQI_BREAKPOINTS = [
    (0, 50),       # Good
    (51, 100),     # Satisfactory
    (101, 200),    # Moderate
    (201, 300),    # Poor
    (301, 400),    # Very Poor
    (401, 500),    # Severe
]

CPCB_POLLUTANT_BREAKPOINTS = {
    "PM2.5": [
        (0.0, 30.0),
        (30.1, 60.0),
        (60.1, 90.0),
        (90.1, 120.0),
        (120.1, 250.0),
        (250.1, 500.0),
    ],
    "PM10": [
        (0.0, 50.0),
        (50.1, 100.0),
        (100.1, 250.0),
        (250.1, 350.0),
        (350.1, 430.0),
        (430.1, 600.0),
    ],
    "NO2": [
        (0.0, 40.0),
        (40.1, 80.0),
        (80.1, 180.0),
        (180.1, 280.0),
        (280.1, 400.0),
        (400.1, 600.0),
    ],
    "SO2": [
        (0.0, 40.0),
        (40.1, 80.0),
        (80.1, 380.0),
        (380.1, 800.0),
        (800.1, 1600.0),
        (1600.1, 2000.0),
    ],
    "CO": [
        (0.0, 1.0),
        (1.01, 2.0),
        (2.01, 10.0),
        (10.01, 17.0),
        (17.01, 34.0),
        (34.01, 50.0),
    ],
    "O3": [
        (0.0, 50.0),
        (50.1, 100.0),
        (100.1, 168.0),
        (168.1, 208.0),
        (208.1, 748.0),
        (748.1, 1000.0),
    ],
    "NH3": [
        (0.0, 200.0),
        (200.1, 400.0),
        (400.1, 800.0),
        (800.1, 1200.0),
        (1200.1, 1800.0),
        (1800.1, 2500.0),
    ],
    "Pb": [
        (0.0, 0.5),
        (0.51, 1.0),
        (1.01, 2.0),
        (2.01, 3.0),
        (3.01, 3.5),
        (3.51, 5.0),
    ],
}


def calculate_sub_index(pollutant: str, concentration: float) -> Optional[float]:
    """
    Computes the CPCB sub-index for a given pollutant concentration using
    piecewise linear interpolation across official breakpoint tables.

    Formula:
        Ip = I_low + ((I_high - I_low) / (B_high - B_low)) * (Cp - B_low)

    Args:
        pollutant: Standard pollutant identifier ('PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3', 'NH3', 'Pb').
        concentration: Measured pollutant concentration in standard units (ug/m3, except CO in mg/m3).

    Returns:
        Sub-index value (rounded to 1 decimal place) or None if concentration is invalid/out-of-range.
    """
    if concentration is None or np.isnan(concentration) or concentration < 0.0:
        return None

    # Handle alias / case normalization
    p_key = pollutant.upper()
    if p_key == "PM25":
        p_key = "PM2.5"

    if p_key not in CPCB_POLLUTANT_BREAKPOINTS:
        return None

    breakpoints = CPCB_POLLUTANT_BREAKPOINTS[p_key]

    for idx, (b_low, b_high) in enumerate(breakpoints):
        if b_low <= concentration <= b_high:
            i_low, i_high = CPCB_AQI_BREAKPOINTS[idx]
            # Linear interpolation
            sub_index = i_low + ((i_high - i_low) / (b_high - b_low)) * (concentration - b_low)
            return float(round(sub_index, 1))

    # If concentration exceeds the highest breakpoint, extrapolate on the highest tier
    if concentration > breakpoints[-1][1]:
        b_low, b_high = breakpoints[-1]
        i_low, i_high = CPCB_AQI_BREAKPOINTS[-1]
        sub_index = i_low + ((i_high - i_low) / (b_high - b_low)) * (concentration - b_low)
        return float(round(min(sub_index, 500.0), 1))

    return None


def calculate_cpcb_aqi_from_sub_indices(
    sub_indices: Dict[str, Optional[float]]
) -> Tuple[Optional[float], Optional[str], bool]:
    """
    Applies official CPCB aggregation rules to compute the overall AQI from individual sub-indices.

    Official CPCB Rules:
    1. At least 3 criteria pollutants must have valid sub-indices.
    2. At least one of the valid pollutants must be particulate matter (PM2.5 or PM10).
    3. Overall AQI = max(valid sub-indices).
    4. The pollutant responsible for the maximum sub-index is designated the 'Prominent Pollutant'.

    Args:
        sub_indices: Dictionary mapping pollutant names to their computed sub-indices.

    Returns:
        Tuple of (overall_aqi, prominent_pollutant, is_valid)
    """
    valid_sub_indices = {
        p: v for p, v in sub_indices.items() if v is not None and not np.isnan(v)
    }

    has_pm = "PM2.5" in valid_sub_indices or "PM10" in valid_sub_indices or "PM25" in valid_sub_indices
    count_valid = len(valid_sub_indices)

    if count_valid >= 3 and has_pm:
        prominent = max(valid_sub_indices, key=valid_sub_indices.get)
        overall_aqi = valid_sub_indices[prominent]
        return float(round(overall_aqi, 1)), prominent, True
    else:
        # Does not meet official CPCB validity criteria
        if valid_sub_indices:
            prominent = max(valid_sub_indices, key=valid_sub_indices.get)
            return float(round(valid_sub_indices[prominent], 1)), prominent, False
        return None, None, False


def compute_official_cpcb_aqi_series(
    df: pd.DataFrame,
    pm25_col: str = "PM2.5",
    pm10_col: str = "PM10",
    no2_col: str = "NO2",
    so2_col: str = "SO2",
    co_col: str = "CO",
    o3_col: str = "O3",
    nh3_col: Optional[str] = "NH3",
    pb_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Computes the official CPCB AQI time series from hourly pollutant concentrations.

    Applies the official averaging periods:
    - 24-hour backward rolling averages for PM2.5, PM10, NO2, SO2, NH3, Pb (min 16 valid hours required)
    - 8-hour backward rolling averages for CO, O3 (min 6 valid hours required)

    Args:
        df: Input DataFrame with DatetimeIndex and hourly pollutant columns.

    Returns:
        DataFrame containing rolling averaged concentrations, sub-indices, official AQI,
        prominent pollutant, and CPCB validity flag.
    """
    res = pd.DataFrame(index=df.index)

    # 24-hour rolling averages for PM2.5, PM10, NO2, SO2, NH3, Pb
    for p, col, win, min_p in [
        ("PM2.5", pm25_col, 24, 16),
        ("PM10", pm10_col, 24, 16),
        ("NO2", no2_col, 24, 16),
        ("SO2", so2_col, 24, 16),
        ("NH3", nh3_col, 24, 16),
        ("Pb", pb_col, 24, 16),
        ("CO", co_col, 8, 6),
        ("O3", o3_col, 8, 6),
    ]:
        if col and col in df.columns:
            roll_avg = df[col].rolling(window=win, min_periods=min_p).mean()
            res[f"{p}_avg"] = roll_avg
            res[f"{p}_sub_index"] = roll_avg.apply(lambda x: calculate_sub_index(p, x))
        else:
            res[f"{p}_avg"] = np.nan
            res[f"{p}_sub_index"] = np.nan

    # Calculate overall CPCB AQI for each timestamp
    aqi_list, prominent_list, valid_list = [], [], []
    sub_cols = [c for c in res.columns if c.endswith("_sub_index")]

    for idx, row in res.iterrows():
        sub_dict = {
            c.replace("_sub_index", ""): row[c]
            for c in sub_cols
            if not np.isnan(row[c])
        }
        aqi_val, prom, is_v = calculate_cpcb_aqi_from_sub_indices(sub_dict)
        aqi_list.append(aqi_val)
        prominent_list.append(prom)
        valid_list.append(is_v)

    res["AQI_cpcb_official"] = aqi_list
    res["prominent_pollutant"] = prominent_list
    res["cpcb_valid"] = valid_list

    return res


def compute_operational_hourly_aqi(
    df: pd.DataFrame,
    pm25_col: str = "PM2.5",
    pm10_col: str = "PM10",
    no2_col: str = "NO2",
    so2_col: str = "SO2",
    co_col: str = "CO",
    o3_col: str = "O3",
    nh3_col: Optional[str] = "NH3",
) -> pd.Series:
    """
    Constructs the operational continuous hourly AQI forecasting target.

    Computes instantaneous hourly sub-indices across available criterion pollutants
    and assigns the maximum sub-index as the operational AQI target at time t.

    This continuous hourly target reflects real-time atmospheric dynamics for multi-step
    machine learning forecasting, while strictly distinguishing itself from the official
    24h/8h aggregated CPCB reporting index.

    Args:
        df: Input DataFrame with hourly pollutant measurements.

    Returns:
        pd.Series containing the continuous operational hourly AQI.
    """
    sub_df = pd.DataFrame(index=df.index)

    pollutant_cols = {
        "PM2.5": pm25_col,
        "PM10": pm10_col,
        "NO2": no2_col,
        "SO2": so2_col,
        "CO": co_col,
        "O3": o3_col,
    }
    if nh3_col and nh3_col in df.columns:
        pollutant_cols["NH3"] = nh3_col

    for p_name, c_name in pollutant_cols.items():
        if c_name in df.columns:
            sub_df[p_name] = df[c_name].apply(lambda x: calculate_sub_index(p_name, x))

    # Operational target is the maximum available hourly sub-index
    operational_aqi = sub_df.max(axis=1, skipna=True)
    operational_aqi.name = "AQI_operational"
    return operational_aqi
