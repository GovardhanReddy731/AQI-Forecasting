"""
Forecast Router for FastAPI.
"""

from fastapi import APIRouter, Depends, HTTPException
from api.schemas.request_response import ForecastResponse, PollutantInputVector
from api.services.model_service import ModelService, get_model_service

router = APIRouter(prefix="/api/v1/forecast", tags=["Forecasting"])


@router.post("", response_model=ForecastResponse)
async def get_multi_horizon_forecast(
    measurements: PollutantInputVector,
    service: ModelService = Depends(get_model_service),
):
    """
    Computes multi-horizon AQI forecasts across 1h, 3h, 6h, 12h, 24h, 48h, 72h, and 168h
    using the Ridge Stacking Ensemble with Monte Carlo uncertainty estimation.
    """
    try:
        meas_dict = measurements.model_dump(by_alias=True)
        res = service.generate_multi_horizon_forecast(meas_dict)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Forecasting pipeline error: {str(e)}")
