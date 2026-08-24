"""
Anomaly Detection Router for FastAPI.
"""

from fastapi import APIRouter, Depends, HTTPException
from api.schemas.request_response import AnomalyDetectRequest, AnomalyDetectResponse
from api.services.model_service import ModelService, get_model_service

router = APIRouter(prefix="/api/v1/anomaly", tags=["Anomaly Detection"])


@router.post("/detect", response_model=AnomalyDetectResponse)
async def detect_anomalies(
    req: AnomalyDetectRequest,
    service: ModelService = Depends(get_model_service),
):
    """
    Runs multivariate Isolation Forest detection and secondary 3-tier contextual classification:
    - 'likely sensor/data-quality anomaly'
    - 'likely atmospheric pollution event'
    - 'uncertain anomaly'
    """
    try:
        meas_dict = req.measurements.model_dump(by_alias=True)
        res = service.detect_measurement_anomaly(meas_dict, recent_pm25=req.recent_pm25_history)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Anomaly detection error: {str(e)}")
