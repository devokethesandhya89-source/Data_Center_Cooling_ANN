# Data Center Cooling Failure Prediction using ANN

# COOLAI - Cooling Intelligence

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)](https://fastapi.tiangolo.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-Not%20specified-lightgrey)](#license)

An ANN-based data-center cooling monitoring and temperature forecasting project developed by **Sandhya Devokethe**.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Dataset](#dataset)
- [Machine Learning Methodology](#machine-learning-methodology)
- [ANN Model Configuration](#ann-model-configuration)
- [Model Evaluation](#model-evaluation)
- [Project Architecture](#project-architecture)
- [Folder Structure](#folder-structure)
- [Installation and Setup](#installation-and-setup)
- [API Documentation](#api-documentation)
- [Dashboard Screenshots](#dashboard-screenshots)
- [Results and Observations](#results-and-observations)
- [Future Improvements](#future-improvements)
- [Limitations](#limitations)
- [Author](#author)
- [License](#license)

## Project Overview

COOLAI monitors historical Marconi A2 data-center sensor readings and uses a trained Artificial Neural Network (ANN) to forecast the future inlet air temperature 30 minutes ahead. The project combines local sensor data processing, Keras inference, FastAPI endpoints, and a responsive dashboard.

This is a temperature forecasting project. It does not identify a cooling failure directly or control physical cooling equipment.

## Objectives

- Analyze inlet temperature, outlet temperature, and power consumption readings.
- Perform five-minute resampling and chronological feature engineering.
- Forecast future inlet air temperature for the selected sensor node.
- Provide latest readings and historical sensor charts.
- Display verified model performance and prediction history.

## Key Features

- Loads three local Zenodo CSV.GZ sensor datasets.
- Uses selected sensor node `r065c01s01`.
- Builds a 60-minute, 12-step feature window with 8 features per step.
- Runs inference with the saved Keras ANN and existing scaler files.
- Returns inverse-scaled predictions in Celsius.
- Saves and retrieves predictions in local JSON history.
- Provides health, model status, sensor, prediction, metrics, and history APIs.
- Serves a responsive COOLAI dashboard from FastAPI.

## Technology Stack

| Area | Technology |
|---|---|
| Programming | Python |
| Machine learning | TensorFlow, Keras, Scikit-learn |
| Data processing | NumPy, Pandas, Joblib |
| Backend | FastAPI, Uvicorn, Pydantic |
| Frontend | HTML, CSS, JavaScript |
| Visualization | Chart.js |
| Testing | Pytest, FastAPI TestClient |
| Version control | Git and GitHub |

## Dataset

Source: [Zenodo record 10050368](https://zenodo.org/records/10050368)

The project uses:

- `Marconi_A2_Inlet_Air_Temp.csv.gz`
- `Marconi_A2_Outlet_Air_Temp.csv.gz`
- `Marconi_A2_Power_Consumption.csv.gz`

The selected sensor node is `r065c01s01`. The backend:

1. Reads the three gzip-compressed CSV files.
2. Converts timestamps and numeric values.
3. Aligns and averages readings by timestamp.
4. Resamples at five-minute intervals.
5. Interpolates short gaps only within existing data.
6. Removes invalid or negative input readings.
7. Engineers cyclic and rolling features.

The dataset is historical. The dashboard is not connected to a live cooling system.

## Machine Learning Methodology

1. Data cleaning and timestamp alignment.
2. Five-minute resampling.
3. Feature engineering:
   - `temp_difference = outlet_temp - inlet_temp`
   - Three-row rolling averages for inlet temperature and power
   - Hour sine and cosine features
4. Ordered feature list:
   `inlet_temp`, `outlet_temp`, `power_consumption`, `temp_difference`, `inlet_avg`, `power_avg`, `hour_sin`, `hour_cos`
5. Chronological 70/15/15 train/validation/test split.
6. Independent StandardScaler fitting for inputs and target.
7. ANN training with validation and early stopping.
8. Held-out test evaluation and inverse scaling to Celsius.

## ANN Model Configuration

The architecture is defined in `train_model.py` and was not retrained or replaced for this completion:

| Configuration | Value |
|---|---|
| Lookback | 12 time steps / 60 minutes |
| Sampling interval | 5 minutes |
| Features per step | 8 |
| Flattened input | 96 features |
| Forecast horizon | 6 steps / 30 minutes |
| Target | Future inlet air temperature |
| Output unit | Celsius |
| ANN layers | Input 96 -> Dense 128 -> Dense 64 -> Dense 32 -> Dense 1 |
| Hidden activation | ReLU |
| Dropout | 20% after 128 units; 15% after 64 units |
| Optimizer | Adam, learning rate 0.001 |
| Loss | Mean squared error |

## Model Evaluation

Verified values loaded from `models/metrics.json`:

| Metric | Value | Meaning |
|---|---:|---|
| MAE | 1.0427466631 °C | Average absolute temperature error |
| RMSE | 1.2678261912 °C | Error magnitude, with larger errors weighted more heavily |
| R² | 0.6534659863 | Proportion of target variance explained on the test set |
| Test samples | 15,172 | Held-out chronological samples |

R² is not prediction accuracy. It compares model variance explanation against predicting a constant baseline.

## Project Architecture

```mermaid
flowchart LR
    A[Zenodo Sensor Dataset] --> B[Data Cleaning and 5-Minute Resampling]
    B --> C[Feature Engineering]
    C --> D[Saved ANN Model and Scalers]
    D --> E[FastAPI Backend]
    E --> F[COOLAI Dashboard]
```

## Folder Structure

```text
Data_Center_Cooling_ANN/
├── backend/
│   ├── main.py
│   ├── routes/
│   │   ├── metrics.py
│   │   ├── predictions.py
│   │   └── sensors.py
│   └── services/
│       ├── model_service.py
│       └── sensor_service.py
├── data/
│   └── prediction_history.json
├── dataset/
│   └── raw/
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── styles.css
├── models/
│   ├── cooling_ann_model.keras
│   ├── cooling_scaler_X.pkl
│   ├── cooling_scaler_y.pkl
│   ├── metrics.json
│   └── test_predictions.csv
├── tests/
│   ├── test_model_service.py
│   └── test_api.py
├── train_model.py
├── requirements.txt
└── README.md
```

## Installation and Setup

Open PowerShell in the project directory.

### 1. Clone

```powershell
git clone https://github.com/devokethesandhya89-source/Student_Management_System.git
cd Student_Management_System
cd ANN_project\Data_Center_Cooling_ANN
```

Adjust the second path if the project was cloned under a different repository layout.

### 2. Create and activate an environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If Windows PowerShell policy blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

TensorFlow must be runnable in the selected interpreter. On a Windows environment where Application Control blocks a TensorFlow DLL, use an approved working Python environment before starting predictions or retraining.

### 3. Start the FastAPI backend

```powershell
python -m uvicorn backend.main:app --reload
```

Open:

- Dashboard: http://127.0.0.1:8000
- API docs: http://127.0.0.1:8000/docs
- OpenAPI JSON: http://127.0.0.1:8000/openapi.json

### 4. Run tests

```powershell
python -m pytest -q
```

## API Documentation

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/health` | API, dataset, and model readiness |
| `GET` | `/models/status` | Saved artifact and input shape status |
| `GET` | `/sensors` | Latest values for `r065c01s01` |
| `GET` | `/sensors/r065c01s01/history?limit=288` | Historical values, maximum 2016 |
| `POST` | `/prediction/temperature` | Generate a 30-minute forecast |
| `GET` | `/predictions/history` | Read generated predictions |
| `GET` | `/metrics` | Verified test metrics and comparison rows |

Example prediction request:

```json
{
  "sensor_id": "r065c01s01"
}
```

PowerShell:

```powershell
Invoke-RestMethod -Method Post `
  -Uri "http://127.0.0.1:8000/prediction/temperature" `
  -ContentType "application/json" `
  -Body '{"sensor_id":"r065c01s01"}'
```

Example response fields:

```json
{
  "sensor_id": "r065c01s01",
  "observed_through": "2020-01-01T00:00:00",
  "forecast_for": "2020-01-01T00:30:00",
  "horizon_minutes": 30,
  "predicted_inlet_temperature_c": 25.4,
  "unit": "°C"
}
```

## Dashboard Screenshots

Add real files under `docs/screenshots/` and update these sections:

### Dashboard Overview

Screenshot not yet included.

### Sensor Monitoring

Screenshot not yet included.

### ANN Prediction

Screenshot not yet included.

### Model Performance

Screenshot not yet included.

### Prediction History

Screenshot not yet included.

## Results and Observations

- The local sensor files successfully populate the sensor and history APIs.
- The held-out test set contains 15,172 samples.
- MAE is approximately 1.043 °C and RMSE is approximately 1.268 °C.
- R² is approximately 0.653, indicating moderate variance explanation in the held-out dataset.
- The prediction API requires TensorFlow to load successfully. It does not generate fallback or fake predictions.

## Future Improvements

- Add live sensor ingestion.
- Add anomaly thresholds and cooling-failure alert severity.
- Tune the ANN or compare with recurrent or temporal models.
- Add authentication and role-based access.
- Deploy the backend and dashboard securely.
- Add retraining and model-version management.
- Add notification integrations.

## Limitations

- The data is local historical sensor data, not a live facility feed.
- The model forecasts temperature only; it does not classify cooling failures.
- Forecast accuracy may degrade under equipment changes or new operating conditions.
- Actual temperatures for future predictions become available only when corresponding observed data exists.
- The system does not directly control HVAC or cooling equipment.

## Author

**Sandhya Devokethe**

B.Tech Graduate | Aspiring Data Scientist

This project is presented honestly as a student-developed machine-learning portfolio project.

## License

No license file or license declaration is currently present in the repository. Reuse terms are not specified.

## Git and Git LFS Notes

The three raw dataset files are about 227 MB, 302 MB, and 492 MB and are excluded by `.gitignore`. Download the dataset from Zenodo or configure Git LFS where required. The model and scaler files are included as verified artifacts and should not be retrained or replaced for a new run without updating all documentation and metrics.

Before publishing:

```powershell
git status
git add .
git commit -m "Complete COOLAI dashboard and documentation"
git push
```

Do not push until you have reviewed the staged files and obtained the repository owner’s permission.
