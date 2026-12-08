import logging

import pandas as pd
from fastapi import APIRouter, HTTPException

from backend.services.model_service import MODEL_DIR

logger = logging.getLogger(__name__)
router = APIRouter(tags=["metrics"])
METRICS_PATH = MODEL_DIR / "metrics.json"
TEST_PREDICTIONS_PATH = MODEL_DIR / "test_predictions.csv"


@router.get("/metrics")
def model_metrics() -> dict:
    if not METRICS_PATH.is_file():
        return {
            "available": False,
            "metrics": None,
            "comparison": [],
            "message": "No verified evaluation metrics are available. Train and evaluate the model first.",
        }

    import json

    try:
        with METRICS_PATH.open("r", encoding="utf-8") as metrics_file:
            metrics_data = json.load(metrics_file)
        comparison = []
        if TEST_PREDICTIONS_PATH.is_file():
            frame = pd.read_csv(TEST_PREDICTIONS_PATH).tail(100)
            comparison = frame.to_dict(orient="records")
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        logger.exception("Could not load evaluation metrics.")
        raise HTTPException(status_code=500, detail="Evaluation metrics could not be read.") from exc

    return {
        "available": True,
        "metrics": metrics_data,
        "comparison": comparison,
        "message": None,
    }
