import logging
import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routes import metrics, predictions, sensors
from backend.services.model_service import model_service
from backend.services.sensor_service import DATA_FILES, DATA_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="COOLAI Cooling Intelligence API",
    description="Sensor monitoring and inlet-temperature forecasting for the selected data-center node.",
    version="1.0.0",
)

configured_origins = os.getenv(
    "COOLAI_CORS_ORIGINS",
    "http://localhost:5500,http://127.0.0.1:5500,"
    "http://localhost:8000,http://127.0.0.1:8000",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in configured_origins.split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

app.include_router(predictions.router)
app.include_router(metrics.router)
app.include_router(sensors.router)


@app.get("/health")
def health_check() -> dict:
    dataset_files_present = all((DATA_DIR / filename).is_file() for filename in DATA_FILES.values())
    return {
        "status": "ok",
        "dataset_available": dataset_files_present,
        "model_available": model_service.status()["ready"],
    }


@app.get("/models/status")
def model_status() -> dict:
    return model_service.status()


FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"
app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")