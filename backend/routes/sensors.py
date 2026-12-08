import logging

from fastapi import APIRouter, HTTPException, Query

from backend.services.sensor_service import (
    SELECTED_SENSOR,
    get_sensor_data,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/sensors", tags=["sensors"])


@router.get("")
def list_sensors() -> dict:
    try:
        data = get_sensor_data()
    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.exception("Could not load the local sensor dataset.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "available": True,
        "source": "local Zenodo dataset",
        "sensors": [
            {
                "sensor_id": SELECTED_SENSOR,
                "name": "Marconi A2",
                "inlet_temperature_c": float(data["inlet_temp"].iloc[-1]),
                "outlet_temperature_c": float(data["outlet_temp"].iloc[-1]),
                "power_consumption": float(data["power_consumption"].iloc[-1]),
                "latest_timestamp": data.index[-1].isoformat(),
                "record_count": int(len(data)),
            }
        ],
    }


@router.get("/{sensor_id}/history")
def sensor_history(
    sensor_id: str,
    limit: int = Query(default=288, ge=1, le=2016),
) -> dict:
    if sensor_id != SELECTED_SENSOR:
        raise HTTPException(status_code=404, detail=f"Sensor {sensor_id!r} is not available.")

    try:
        data = get_sensor_data().tail(limit)
    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.exception("Could not load sensor history.")
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    rows = []
    for timestamp, row in data.iterrows():
        rows.append(
            {
                "timestamp": timestamp.isoformat(),
                "inlet_temperature_c": float(row["inlet_temp"]),
                "outlet_temperature_c": float(row["outlet_temp"]),
                "power_consumption": float(row["power_consumption"]),
            }
        )
    return {
        "sensor_id": sensor_id,
        "source": "local Zenodo dataset",
        "interval_minutes": 5,
        "readings": rows,
    }
