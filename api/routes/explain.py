"""
Explainability Router for FastAPI.
"""

from fastapi import APIRouter, Depends, HTTPException
from api.schemas.request_response import ExplanationRequest, ExplanationResponse
from api.services.model_service import ModelService, get_model_service

router = APIRouter(prefix="/api/v1/explain", tags=["Explainability (XAI)"])


@router.post("", response_model=ExplanationResponse)
async def explain_forecast_drivers(
    req: ExplanationRequest,
    service: ModelService = Depends(get_model_service),
):
    """
    Returns SHAP and LIME feature attributions explaining the drivers
    of predicted AQI for the requested forecast horizon.
    """
    try:
        meas_dict = req.measurements.model_dump(by_alias=True)
        res = service.explain_forecast(meas_dict, horizon=req.horizon_hours)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Explainability module error: {str(e)}")
