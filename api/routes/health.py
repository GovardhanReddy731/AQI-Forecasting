"""
Health Advisories and Categories Router for FastAPI.
"""

from typing import Any, Dict, List
from fastapi import APIRouter, Query
from api.schemas.request_response import HealthAdvisoryResponse
from src.health.advisories import get_health_advisory
from src.health.risk_classifier import CPCB_CATEGORIES, classify_aqi_category, get_category_color

router = APIRouter(prefix="/api/v1/health", tags=["Health Risk & Advisories"])


@router.get("/risk", response_model=HealthAdvisoryResponse)
async def get_aqi_health_risk(
    aqi: float = Query(..., description="Continuous AQI value", ge=0.0, le=5000.0)
):
    """
    Returns the official CPCB health category and generalized public-health advisories
    segmented for the General Population and Potentially Sensitive Groups.
    """
    adv = get_health_advisory(aqi)
    cat = adv["category"]
    color = get_category_color(cat)

    return {
        "aqi": aqi,
        "cpcb_category": cat,
        "category_color": color,
        "general_population_advice": adv["advisory"]["general_population"],
        "sensitive_groups_advice": adv["advisory"]["sensitive_groups"],
        "medical_disclaimer": adv["disclaimer"],
    }


@router.get("/categories")
async def get_cpcb_category_definitions() -> List[Dict[str, Any]]:
    """Returns all 6 official Indian CPCB AQI categories, color codes, and breakpoints."""
    return CPCB_CATEGORIES
