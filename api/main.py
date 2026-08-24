"""
FastAPI Application Main Entrypoint.

Provides REST API endpoints for:
- Multi-horizon AQI forecasting
- Post-hoc model explainability (SHAP/LIME)
- Primary and secondary anomaly detection
- CPCB health risk classification and public advisories
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import anomaly, explain, forecast, health
from src.utils.config import get_config
from src.utils.logging_utils import logger

config = get_config()

app = FastAPI(
    title=config.get("project.title", "AQI Forecasting Framework"),
    description=(
        "Production REST API for multi-horizon Air Quality Index forecasting, "
        "model explainability (SHAP/LIME), anomaly detection, and CPCB public health advisories."
    ),
    version=config.get("project.version", "1.0.0"),
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable CORS for Streamlit / external dashboard clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API Routers
app.include_router(forecast.router)
app.include_router(explain.router)
app.include_router(anomaly.router)
app.include_router(health.router)


@app.get("/", tags=["Root"])
async def root():
    """Service status and meta information."""
    return {
        "project": config.get("project.title"),
        "version": config.get("project.version"),
        "status": "operational",
        "city": config.get("project.target_city", "Bengaluru"),
        "horizons_supported_hours": config.horizons,
        "docs_url": "/docs",
    }


@app.get("/health", tags=["Health"])
async def health_check():
    """Service health check endpoint."""
    return {"status": "healthy", "service": "AQI-Forecasting-API"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
