import numpy as np
import pandas as pd
import pytest

from backend.services.model_service import ModelService, ModelUnavailableError
from backend.services.sensor_service import (
    FEATURE_COLUMNS,
    FORECAST_STEPS,
    LOOKBACK_STEPS,
    build_feature_frame,
    latest_model_window,
)
from train_model import create_time_windows


def test_feature_order_and_flattened_model_input():
    index = pd.date_range("2020-01-01", periods=14, freq="5min")
    source = pd.DataFrame(
        {
            "inlet_temp": np.arange(20.0, 34.0),
            "outlet_temp": np.arange(24.0, 38.0),
            "power_consumption": np.arange(100.0, 114.0),
        },
        index=index,
    )

    featured = build_feature_frame(source)
    window = latest_model_window(featured)

    assert list(featured.columns[-len(FEATURE_COLUMNS):]) == FEATURE_COLUMNS
    assert window.shape == (1, LOOKBACK_STEPS * 8)
    assert np.isfinite(window).all()


def test_training_window_targets_six_steps_after_last_input_row():
    rows = 24
    data = pd.DataFrame(
        {
            **{feature: np.arange(rows, dtype=np.float32) for feature in FEATURE_COLUMNS},
            "inlet_temp": np.arange(rows, dtype=np.float32),
        }
    )

    inputs, targets, target_positions = create_time_windows(data)

    assert inputs.shape[1] == 96
    assert target_positions[0] == LOOKBACK_STEPS - 1 + FORECAST_STEPS
    assert targets[0] == data["inlet_temp"].iloc[target_positions[0]]


def test_missing_model_artifacts_are_reported_without_prediction(tmp_path):
    service = ModelService(
        model_path=tmp_path / "cooling_ann_model.keras",
        scaler_x_path=tmp_path / "cooling_scaler_X.pkl",
        scaler_y_path=tmp_path / "cooling_scaler_y.pkl",
        history_path=tmp_path / "history.json",
    )

    status = service.status()

    assert status["ready"] is False
    assert "Missing model artifact" in status["message"]
    with pytest.raises(ModelUnavailableError):
        service.predict_latest(pd.DataFrame())
