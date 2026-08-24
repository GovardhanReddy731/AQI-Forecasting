"""
CPCB Health Risk Classification Module
Maps continuous AQI values to official 6-tier CPCB categories and visual color encodings.
"""

from typing import Dict, List, Optional, Union
import numpy as np
import pandas as pd


CPCB_CATEGORIES = [
    {
        "name": "Good",
        "min": 0,
        "max": 50,
        "color": "#00E400",
        "severity_index": 0,
        "impact_summary": "Minimal impact",
    },
    {
        "name": "Satisfactory",
        "min": 51,
        "max": 100,
        "color": "#92D050",
        "severity_index": 1,
        "impact_summary": "Minor breathing discomfort to sensitive people",
    },
    {
        "name": "Moderate",
        "min": 101,
        "max": 200,
        "color": "#FFFF00",
        "severity_index": 2,
        "impact_summary": "Breathing discomfort to the people with lungs, asthma and heart diseases",
    },
    {
        "name": "Poor",
        "min": 201,
        "max": 300,
        "color": "#FF7E00",
        "severity_index": 3,
        "impact_summary": "Breathing discomfort to most people on prolonged exposure",
    },
    {
        "name": "Very Poor",
        "min": 301,
        "max": 400,
        "color": "#FF0000",
        "severity_index": 4,
        "impact_summary": "Respiratory illness on prolonged exposure",
    },
    {
        "name": "Severe",
        "min": 401,
        "max": 5000,
        "color": "#7E0023",
        "severity_index": 5,
        "impact_summary": "Affects healthy people and seriously impacts those with existing diseases",
    },
]


def classify_aqi_category(aqi_value: Optional[float]) -> str:
    """
    Classifies a continuous AQI value into one of the 6 official CPCB categories.

    Args:
        aqi_value: Continuous AQI value.

    Returns:
        Category string ('Good', 'Satisfactory', 'Moderate', 'Poor', 'Very Poor', 'Severe', or 'Unknown').
    """
    if aqi_value is None or np.isnan(aqi_value) or aqi_value < 0:
        return "Unknown"

    val = round(aqi_value)
    for cat in CPCB_CATEGORIES:
        if cat["min"] <= val <= cat["max"]:
            return cat["name"]

    if val > 500:
        return "Severe"

    return "Unknown"


def get_category_color(category_name: str) -> str:
    """Returns the official hex color code for a given CPCB category."""
    for cat in CPCB_CATEGORIES:
        if cat["name"].lower() == category_name.lower():
            return cat["color"]
    return "#808080"  # Neutral Gray for Unknown


def get_category_details(aqi_value: Optional[float]) -> Dict[str, Union[str, int, float, None]]:
    """
    Returns full metadata dictionary for an AQI value including category name, color,
    severity index, and impact summary.
    """
    cat_name = classify_aqi_category(aqi_value)
    for cat in CPCB_CATEGORIES:
        if cat["name"] == cat_name:
            return {
                "aqi": aqi_value,
                "category": cat["name"],
                "color": cat["color"],
                "severity_index": cat["severity_index"],
                "impact_summary": cat["impact_summary"],
            }
    return {
        "aqi": aqi_value,
        "category": "Unknown",
        "color": "#808080",
        "severity_index": -1,
        "impact_summary": "No data available",
    }


def classify_aqi_series(aqi_series: Union[pd.Series, np.ndarray, List[float]]) -> pd.Series:
    """
    Vectorized categorization of an AQI series/array into CPCB category labels.
    """
    s = pd.Series(aqi_series)
    return s.apply(classify_aqi_category)
