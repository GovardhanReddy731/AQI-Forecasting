"""
Pydantic Schemas for FastAPI Request and Response Payloads.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class PollutantInputVector(BaseModel):
    """Real-time pollutant and meteorological measurement vector at timestamp t."""
    model_config = ConfigDict(populate_by_name=True)

    PM25: float = Field(..., description="PM2.5 concentration in ug/m3", alias="PM2.5")
    PM10: float = Field(..., description="PM10 concentration in ug/m3")
    NO2: float = Field(..., description="NO2 concentration in ug/m3")
    SO2: float = Field(..., description="SO2 concentration in ug/m3")
    CO: float = Field(..., description="CO concentration in mg/m3")
    O3: float = Field(..., description="O3 concentration in ug/m3")
    NH3: Optional[float] = Field(None, description="NH3 concentration in ug/m3")
    Temperature: Optional[float] = Field(25.0, description="Ambient temperature in Celsius")
    RH: Optional[float] = Field(60.0, description="Relative Humidity percentage")
    WS: Optional[float] = Field(2.0, description="Wind Speed in m/s")
    WD: Optional[float] = Field(180.0, description="Wind Direction in degrees")


class HorizonForecast(BaseModel):
    """Forecast details for a specific horizon h."""
    horizon_hours: int
    predicted_aqi: float
    cpcb_category: str
    category_color: str
    uncertainty_p10: Optional[float] = None
    uncertainty_p90: Optional[float] = None
    epistemic_std: Optional[float] = None


class ForecastResponse(BaseModel):
    """Full multi-horizon AQI forecast response."""
    station_name: str
    forecast_timestamp: str
    base_model_used: str
    horizons: List[HorizonForecast]
    general_health_summary: str


class AnomalyDetectRequest(BaseModel):
    """Request payload for anomaly detection."""
    measurements: PollutantInputVector
    recent_pm25_history: Optional[List[float]] = Field(
        default=[], description="Recent 6-12 hours of PM2.5 measurements for temporal rate-of-change analysis"
    )


class AnomalyDetectResponse(BaseModel):
    """Anomaly detection and 3-tier contextual classification response."""
    is_statistical_anomaly: bool
    anomaly_score: float
    classification: str = Field(
        ...,
        description="'likely sensor/data-quality anomaly', 'likely atmospheric pollution event', 'uncertain anomaly', or 'normal'",
    )
    confidence: str
    contributing_reasons: List[str]


class ExplanationRequest(BaseModel):
    """Request for model explainability."""
    horizon_hours: int = 1
    measurements: PollutantInputVector


class ExplanationResponse(BaseModel):
    """Feature attribution explanation response."""
    horizon_hours: int
    predicted_aqi: float
    method: str
    top_feature_attributions: List[Dict[str, Any]]
    summary_insight: str


class HealthAdvisoryResponse(BaseModel):
    """CPCB public health advisory response."""
    aqi: float
    cpcb_category: str
    category_color: str
    general_population_advice: Dict[str, str]
    sensitive_groups_advice: Dict[str, str]
    medical_disclaimer: str
