import json
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from backend.services.sensor_service import FEATURE_COLUMNS, LOOKBACK_STEPS, latest_model_window

logger = logging.getLogger(__name__)
PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "cooling_ann_model.keras"
SCALER_X_PATH = MODEL_DIR / "cooling_scaler_X.pkl"
SCALER_Y_PATH = MODEL_DIR / "cooling_scaler_y.pkl"
HISTORY_PATH = PROJECT_DIR / "data" / "prediction_history.json"
EXPECTED_INPUT_FEATURES = LOOKBACK_STEPS * len(FEATURE_COLUMNS)


class ModelUnavailableError(RuntimeError):
    pass


class ModelService:
    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        scaler_x_path: Path = SCALER_X_PATH,
        scaler_y_path: Path = SCALER_Y_PATH,
        history_path: Path = HISTORY_PATH,
    ) -> None:
        self.model_path = model_path
        self.scaler_x_path = scaler_x_path
        self.scaler_y_path = scaler_y_path
        self.history_path = history_path
        self._model = None
        self._scaler_x = None
        self._scaler_y = None
        self._load_error = None
        self._load_attempted = False

    def _load_artifacts(self) -> None:
        if self._load_attempted:
            missing = [
                path
                for path in (self.model_path, self.scaler_x_path, self.scaler_y_path)
                if not path.is_file()
            ]
            if missing and self._load_error and self._load_error.startswith("Missing model artifact"):
                return
            if not missing and self._load_error and self._load_error.startswith("Missing model artifact"):
                self._load_attempted = False
            else:
                return
        self._load_attempted = True

        missing = [
            path.name
            for path in (self.model_path, self.scaler_x_path, self.scaler_y_path)
            if not path.is_file()
        ]
        if missing:
            self._load_error = "Missing model artifact(s): " + ", ".join(missing)
            return

        try:
            import joblib
            from tensorflow.keras.models import load_model

            model = load_model(self.model_path)
            scaler_x = joblib.load(self.scaler_x_path)
            scaler_y = joblib.load(self.scaler_y_path)
        except (ImportError, OSError, ValueError, EOFError, pickle.UnpicklingError) as exc:
            self._load_error = f"Model artifacts could not be loaded: {exc}"
            logger.exception("Model artifacts failed to load.")
            return

        if getattr(scaler_x, "n_features_in_", None) != EXPECTED_INPUT_FEATURES:
            self._load_error = (
                f"Input scaler expects {getattr(scaler_x, 'n_features_in_', 'unknown')} "
                f"features; this API requires {EXPECTED_INPUT_FEATURES}."
            )
            return
        model_input_shape = getattr(model, "input_shape", None)
        if not model_input_shape or model_input_shape[-1] != EXPECTED_INPUT_FEATURES:
            self._load_error = f"Model input shape must end in {EXPECTED_INPUT_FEATURES} features."
            return

        self._model = model
        self._scaler_x = scaler_x
        self._scaler_y = scaler_y

    def status(self) -> dict:
        self._load_artifacts()
        ready = self._model is not None
        return {
            "ready": ready,
            "model_file": self.model_path.name,
            "scaler_x_file": self.scaler_x_path.name,
            "scaler_y_file": self.scaler_y_path.name,
            "expected_input_shape": [LOOKBACK_STEPS, len(FEATURE_COLUMNS)],
            "flattened_features": EXPECTED_INPUT_FEATURES,
            "feature_order": FEATURE_COLUMNS,
            "forecast_horizon_minutes": 30,
            "prediction_unit": "°C",
            "message": "Model and scalers loaded." if ready else self._load_error,
        }

    def predict_latest(self, data: pd.DataFrame) -> float:
        self._load_artifacts()
        if self._model is None or self._scaler_x is None or self._scaler_y is None:
            raise ModelUnavailableError(self._load_error or "Model artifacts are unavailable.")

        flattened_window = latest_model_window(data)
        scaled_input = self._scaler_x.transform(flattened_window)
        scaled_prediction = self._model.predict(scaled_input, verbose=0)
        prediction_celsius = self._scaler_y.inverse_transform(
            np.asarray(scaled_prediction).reshape(-1, 1)
        )[0, 0]
        if not np.isfinite(prediction_celsius):
            raise ValueError("The model returned a non-finite temperature.")
        return float(prediction_celsius)

    def record_prediction(self, record: dict) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        records = self.prediction_history()
        records.append(record)
        with self.history_path.open("w", encoding="utf-8") as history_file:
            json.dump(records[-500:], history_file, indent=2)

    def prediction_history(self) -> list[dict]:
        if not self.history_path.is_file():
            return []
        with self.history_path.open("r", encoding="utf-8") as history_file:
            records = json.load(history_file)
        if not isinstance(records, list):
            raise ValueError("Prediction history must contain a JSON list.")
        return records


model_service = ModelService()
