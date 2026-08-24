"""
Public Health Advisories Module
Provides standardized, general public-health guidance segmented for the
General Population and Potentially Sensitive Groups based on CPCB AQI classifications.

DISCLAIMER: This information provides general public-health guidance and does NOT
constitute personalized medical advice. Individuals with specific medical conditions
should consult licensed healthcare professionals.
"""

from typing import Any, Dict, List, Optional
from src.health.risk_classifier import classify_aqi_category


PUBLIC_HEALTH_ADVISORIES = {
    "Good": {
        "cpcb_category": "Good",
        "aqi_range": "0 – 50",
        "general_population": {
            "summary": "Air quality is satisfactory and clean.",
            "outdoor_activity": "Enjoy normal outdoor activities.",
            "ventilation": "Open windows to allow natural fresh air circulation.",
            "mask_recommendation": "Not required.",
        },
        "sensitive_groups": {
            "summary": "Air pollution poses little or no risk to sensitive individuals.",
            "outdoor_activity": "Safe for regular outdoor exertion, play, and sports.",
            "precautions": "No special precautions needed.",
        },
    },
    "Satisfactory": {
        "cpcb_category": "Satisfactory",
        "aqi_range": "51 – 100",
        "general_population": {
            "summary": "Air quality is acceptable.",
            "outdoor_activity": "Safe for standard outdoor activities.",
            "ventilation": "Standard ventilation is acceptable.",
            "mask_recommendation": "Not required for the general public.",
        },
        "sensitive_groups": {
            "summary": "Minor breathing discomfort may occur for extremely sensitive individuals.",
            "outdoor_activity": "Unusually sensitive people should observe symptoms during prolonged heavy exertion.",
            "precautions": "Keep prescribed respiratory inhalers or medications accessible if prone to asthma.",
        },
    },
    "Moderate": {
        "cpcb_category": "Moderate",
        "aqi_range": "101 – 200",
        "general_population": {
            "summary": "Air quality may cause slight discomfort on prolonged outdoor exposure.",
            "outdoor_activity": "Consider taking breaks during prolonged intense outdoor exercise.",
            "ventilation": "Keep windows closed during peak traffic hours.",
            "mask_recommendation": "Optional when near heavy traffic corridors.",
        },
        "sensitive_groups": {
            "summary": "May cause breathing discomfort to individuals with lung diseases, asthma, and heart conditions.",
            "outdoor_activity": "Reduce prolonged or heavy outdoor exertion.",
            "precautions": "Avoid strenuous morning or late evening outdoor jogging; substitute with indoor light exercise.",
        },
    },
    "Poor": {
        "cpcb_category": "Poor",
        "aqi_range": "201 – 300",
        "general_population": {
            "summary": "Breathing discomfort is possible on prolonged exposure for most people.",
            "outdoor_activity": "Reduce intense outdoor activities; shift workouts indoors.",
            "ventilation": "Keep windows and doors closed to avoid ambient particulate infiltration.",
            "mask_recommendation": "Consider particulate-filtering masks (e.g. N95) during outdoor transit.",
        },
        "sensitive_groups": {
            "summary": "Heightened risk of respiratory symptoms and aggravation of asthma/cardiac symptoms.",
            "outdoor_activity": "Avoid prolonged outdoor exertion entirely.",
            "precautions": "Use indoor HEPA air filtration where feasible; consult healthcare providers if symptoms worsen.",
        },
    },
    "Very Poor": {
        "cpcb_category": "Very Poor",
        "aqi_range": "301 – 400",
        "general_population": {
            "summary": "May cause respiratory illness on prolonged exposure. Significant physical effect on all individuals.",
            "outdoor_activity": "Avoid prolonged or heavy outdoor exertion.",
            "ventilation": "Keep all windows sealed; run indoor air purifiers.",
            "mask_recommendation": "Wear certified N95/FFP2 masks if going outdoors.",
        },
        "sensitive_groups": {
            "summary": "Serious health risk. Significant breathing discomfort and symptom aggravation.",
            "outdoor_activity": "Remain indoors and keep physical exertion low.",
            "precautions": "Maintain strict adherence to prescribed medical regimens; keep emergency contacts handy.",
        },
    },
    "Severe": {
        "cpcb_category": "Severe",
        "aqi_range": "401 – 500+",
        "general_population": {
            "summary": "Emergency conditions. Health impacts affect the entire population severely.",
            "outdoor_activity": "Discontinue all outdoor physical activities.",
            "ventilation": "Seal doors/windows; operate high-efficiency indoor air purification.",
            "mask_recommendation": "N95/KN95 masks mandatory if outdoor transit is unavoidable.",
        },
        "sensitive_groups": {
            "summary": "Severe danger to individuals with pre-existing heart/lung disease, elderly, and young children.",
            "outdoor_activity": "Strictly remain indoors inside purified air environments.",
            "precautions": "Monitor vitals; seek prompt medical care at earliest onset of breathing difficulty or chest tightness.",
        },
    },
}


def get_health_advisory(aqi_value: Optional[float]) -> Dict[str, Any]:
    """
    Returns structured public health advisories for a given forecasted or observed AQI value.

    Args:
        aqi_value: Continuous AQI value.

    Returns:
        Dictionary containing CPCB category, AQI range, general population advisory,
        sensitive groups advisory, and medical disclaimer.
    """
    cat = classify_aqi_category(aqi_value)
    advisory = PUBLIC_HEALTH_ADVISORIES.get(
        cat,
        {
            "cpcb_category": "Unknown",
            "aqi_range": "N/A",
            "general_population": {
                "summary": "Air quality data is currently unavailable.",
                "outdoor_activity": "Check local monitoring stations.",
                "ventilation": "N/A",
                "mask_recommendation": "N/A",
            },
            "sensitive_groups": {
                "summary": "No data available.",
                "outdoor_activity": "N/A",
                "precautions": "Follow standard health precautions.",
            },
        },
    )

    return {
        "aqi": aqi_value,
        "category": cat,
        "advisory": advisory,
        "disclaimer": "This information provides generalized public health guidance and does not constitute personalized medical advice.",
    }
