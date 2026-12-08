import logging
from datetime import timedelta

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.services.model_service import ModelUnavailableError, model_service
from backend.services.sensor_service import SELECTED_SENSOR, get_sensor_data

logger = logging.getLogger(__name__)
router = APIRouter(tags=["predictions"])


class TemperaturePredictionRequest(BaseModel):
    sensor_id: str = Field(default=SELECTED_SENSOR, min_length=1)


@router.post("/prediction/temperature")
def predict_temperature(request: TemperaturePredictionRequest) -> dict:
    if request.sensor_id != SELECTED_SENSOR:
        raise HTTPException(
            status_code=404,
            detail=f"Sensor {request.sensor_id!r} is not available in this project.",
        )

    try:
        data = get_sensor_data()
        prediction = model_service.predict_latest(data)
    except FileNotFoundError as exc:
        logger.error("Prediction data is unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ModelUnavailableError as exc:
        logger.error("Temperature prediction is unavailable: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        logger.error("Could not prepare prediction input: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    latest_timestamp = data.index[-1]
    forecast_timestamp = latest_timestamp + timedelta(minutes=30)
    record = {
        "sensor_id": request.sensor_id,
        "observed_through": latest_timestamp.isoformat(),
        "forecast_for": forecast_timestamp.isoformat(),
        "horizon_minutes": 30,
        "predicted_inlet_temperature_c": prediction,
        "unit": "°C",
    }
    try:
        model_service.record_prediction(record)
    except (OSError, ValueError) as exc:
        logger.exception("Could not save prediction history.")
        raise HTTPException(status_code=500, detail="Prediction succeeded but history could not be saved.") from exc
    return record


@router.get("/predictions/history")
def prediction_history() -> dict:
    try:
        records = model_service.prediction_history()
    except (OSError, ValueError) as exc:
        logger.exception("Could not read prediction history.")
        raise HTTPException(status_code=500, detail="Prediction history could not be read.") from exc
    return {"available": bool(records), "predictions": records}
