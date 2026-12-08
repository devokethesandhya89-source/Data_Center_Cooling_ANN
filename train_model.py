import json
import logging
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from backend.services.sensor_service import (
    FEATURE_COLUMNS,
    FORECAST_STEPS,
    LOOKBACK_STEPS,
    PROJECT_DIR,
    load_sensor_data,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
MODEL_DIR = PROJECT_DIR / "models"


def create_time_windows(data):
    feature_values = data[FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    target_values = data["inlet_temp"].to_numpy(dtype=np.float32)
    sample_count = len(data) - LOOKBACK_STEPS - FORECAST_STEPS + 1
    if sample_count <= 0:
        raise ValueError("Not enough sensor rows to create training windows.")

    inputs = np.empty((sample_count, LOOKBACK_STEPS * len(FEATURE_COLUMNS)), dtype=np.float32)
    targets = np.empty(sample_count, dtype=np.float32)
    target_positions = np.empty(sample_count, dtype=np.int64)
    for start in range(sample_count):
        end = start + LOOKBACK_STEPS
        inputs[start] = feature_values[start:end].reshape(-1)
        target_positions[start] = end - 1 + FORECAST_STEPS
        targets[start] = target_values[target_positions[start]]
    return inputs, targets, target_positions


def main() -> None:
    try:
        import joblib
        import tensorflow as tf
        from tensorflow.keras.callbacks import EarlyStopping
        from tensorflow.keras.layers import Dense, Dropout, Input
        from tensorflow.keras.models import Sequential
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is installed but cannot be imported in this Python environment. "
            "The local Windows Application Control policy blocked a TensorFlow DLL; "
            "ask your administrator to allow the installed package before training."
        ) from exc

    logger.info("Reading the existing local sensor files; no dataset download is performed.")
    data = load_sensor_data()
    inputs, targets, target_positions = create_time_windows(data)

    train_boundary = int(len(data) * 0.70)
    validation_boundary = int(len(data) * 0.85)
    train_mask = target_positions < train_boundary
    validation_mask = (target_positions >= train_boundary) & (
        target_positions < validation_boundary
    )
    test_mask = target_positions >= validation_boundary
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("Dataset is too small for the 70/15/15 chronological split.")

    scaler_x = StandardScaler()
    scaler_y = StandardScaler()
    train_x = scaler_x.fit_transform(inputs[train_mask])
    validation_x = scaler_x.transform(inputs[validation_mask])
    test_x = scaler_x.transform(inputs[test_mask])
    train_y = scaler_y.fit_transform(targets[train_mask].reshape(-1, 1))
    validation_y = scaler_y.transform(targets[validation_mask].reshape(-1, 1))

    tf.random.set_seed(42)
    model = Sequential(
        [
            Input(shape=(inputs.shape[1],)),
            Dense(128, activation="relu"),
            Dropout(0.20),
            Dense(64, activation="relu"),
            Dropout(0.15),
            Dense(32, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="mean_squared_error",
    )
    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
    )
    model.fit(
        train_x,
        train_y,
        validation_data=(validation_x, validation_y),
        epochs=50,
        batch_size=256,
        callbacks=[early_stopping],
        shuffle=False,
        verbose=1,
    )

    scaled_predictions = model.predict(test_x, verbose=0)
    predictions_celsius = scaler_y.inverse_transform(scaled_predictions).ravel()
    actual_celsius = targets[test_mask]
    metrics = {
        "mae": float(mean_absolute_error(actual_celsius, predictions_celsius)),
        "rmse": float(np.sqrt(mean_squared_error(actual_celsius, predictions_celsius))),
        "r2": float(r2_score(actual_celsius, predictions_celsius)),
        "unit": "°C",
        "target": "future inlet air temperature",
        "forecast_horizon_minutes": 30,
        "lookback_minutes": 60,
        "test_samples": int(len(actual_celsius)),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_DIR / "cooling_ann_model.keras")
    joblib.dump(scaler_x, MODEL_DIR / "cooling_scaler_X.pkl")
    joblib.dump(scaler_y, MODEL_DIR / "cooling_scaler_y.pkl")
    with (MODEL_DIR / "metrics.json").open("w", encoding="utf-8") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    test_target_times = data.index[target_positions[test_mask]]
    test_predictions = {
        "timestamp": [timestamp.isoformat() for timestamp in test_target_times],
        "actual_temperature_c": actual_celsius.tolist(),
        "predicted_temperature_c": predictions_celsius.tolist(),
    }
    import pandas as pd

    pd.DataFrame(test_predictions).to_csv(MODEL_DIR / "test_predictions.csv", index=False)
    logger.info("Saved model, scalers, metrics, and test predictions in %s", MODEL_DIR)
    logger.info("Test metrics (Celsius): %s", metrics)


if __name__ == "__main__":
    main()
