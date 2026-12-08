from pathlib import Path
from threading import Lock

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "dataset" / "raw"
SELECTED_SENSOR = "r065c01s01"
DATA_FILES = {
    "inlet_temp": "Marconi_A2_Inlet_Air_Temp.csv.gz",
    "outlet_temp": "Marconi_A2_Outlet_Air_Temp.csv.gz",
    "power_consumption": "Marconi_A2_Power_Consumption.csv.gz",
}
FEATURE_COLUMNS = [
    "inlet_temp",
    "outlet_temp",
    "power_consumption",
    "temp_difference",
    "inlet_avg",
    "power_avg",
    "hour_sin",
    "hour_cos",
]
LOOKBACK_STEPS = 12
FORECAST_STEPS = 6
RESAMPLE_INTERVAL = "5min"


def build_feature_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Create the same ordered features used by the training pipeline."""
    data = data.copy()
    data["temp_difference"] = data["outlet_temp"] - data["inlet_temp"]
    data["inlet_avg"] = data["inlet_temp"].rolling(window=3).mean()
    data["power_avg"] = data["power_consumption"].rolling(window=3).mean()
    data["hour_sin"] = np.sin(2 * np.pi * data.index.hour / 24)
    data["hour_cos"] = np.cos(2 * np.pi * data.index.hour / 24)
    return data.dropna()


def load_sensor_data(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    series_by_name = {}
    for name, filename in DATA_FILES.items():
        file_path = data_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Required sensor dataset is missing: {file_path}")

        frame = pd.read_csv(
            file_path,
            compression="gzip",
            usecols=["index", SELECTED_SENSOR],
        )
        frame["index"] = pd.to_datetime(frame["index"], errors="coerce")
        frame[SELECTED_SENSOR] = pd.to_numeric(frame[SELECTED_SENSOR], errors="coerce")
        frame = frame.dropna(subset=["index", SELECTED_SENSOR])
        series_by_name[name] = (
            frame.groupby("index")[SELECTED_SENSOR].mean().sort_index().rename(name)
        )

    data = pd.concat(series_by_name.values(), axis=1).sort_index()
    data = data.resample(RESAMPLE_INTERVAL).mean()
    data = data.interpolate(method="time", limit=2, limit_area="inside").dropna()
    data = data[
        (data["inlet_temp"] > 0)
        & (data["outlet_temp"] > 0)
        & (data["power_consumption"] >= 0)
    ]
    if data.empty:
        raise ValueError("The selected sensor has no usable readings after preprocessing.")

    featured = build_feature_frame(data)
    if len(featured) < LOOKBACK_STEPS:
        raise ValueError("The selected sensor does not have enough readings for a 12-step input.")
    return featured


_sensor_data = None
_sensor_data_lock = Lock()


def get_sensor_data() -> pd.DataFrame:
    """Load and preprocess the local files once per API process."""
    global _sensor_data
    if _sensor_data is None:
        with _sensor_data_lock:
            if _sensor_data is None:
                _sensor_data = load_sensor_data()
    return _sensor_data


def latest_model_window(data: pd.DataFrame) -> np.ndarray:
    if len(data) < LOOKBACK_STEPS:
        raise ValueError(f"At least {LOOKBACK_STEPS} feature rows are required.")
    window = data[FEATURE_COLUMNS].tail(LOOKBACK_STEPS).to_numpy(dtype=np.float32)
    if window.shape != (LOOKBACK_STEPS, len(FEATURE_COLUMNS)):
        raise ValueError("Prepared model input does not match the expected 12-by-8 feature shape.")
    if not np.isfinite(window).all():
        raise ValueError("Prepared model input contains missing or non-finite values.")
    return window.reshape(1, LOOKBACK_STEPS * len(FEATURE_COLUMNS))
