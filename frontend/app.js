const API_BASE = window.COOLAI_API_BASE || "http://127.0.0.1:8000";
const SENSOR_ID = "r065c01s01";
const charts = {};

function showGlobalError(message) {
  const box = document.getElementById("global-error");
  box.textContent = message;
  box.classList.remove("hidden");
}

async function apiGet(path) {
  const response = await fetch(`${API_BASE}${path}`);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload.detail || `Backend returned HTTP ${response.status}`);
  }
  return payload;
}

function chartOptions(unit) {
  return {
    responsive: true,
    maintainAspectRatio: false,
    interaction: { intersect: false, mode: "index" },
    plugins: {
      legend: { labels: { color: "#a7b5c7", usePointStyle: true, boxWidth: 7 } },
      tooltip: { backgroundColor: "#07111f", borderColor: "#263950", borderWidth: 1 },
    },
    scales: {
      x: { ticks: { color: "#718198", maxTicksLimit: 7 }, grid: { color: "#1b2c40" } },
      y: { title: { display: true, text: unit, color: "#8292a8" }, ticks: { color: "#718198" }, grid: { color: "#1b2c40" } },
    },
  };
}

function drawChart(id, config) {
  if (typeof Chart === "undefined") {
    throw new Error("Chart.js did not load. Check the browser network connection.");
  }
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(document.getElementById(id), config);
}

function setApiStatus(connected, label) {
  document.getElementById("api-dot").className = `status-dot ${connected ? "connected" : "disconnected"}`;
  document.getElementById("api-label").textContent = label;
}

function formatNumber(value, digits = 1) {
  return Number.isFinite(Number(value)) ? `${Number(value).toFixed(digits)} °C` : "—";
}

async function loadOverview() {
  const [health, model, sensors, metrics, history, sensorHistory] = await Promise.all([
    apiGet("/health"),
    apiGet("/models/status"),
    apiGet("/sensors"),
    apiGet("/metrics"),
    apiGet("/predictions/history"),
    apiGet(`/sensors/${encodeURIComponent(SENSOR_ID)}/history?limit=288`),
  ]);
  setApiStatus(true, "Backend connected");
  document.getElementById("source-label").textContent = sensors.source;
  const sensor = sensors.sensors.find((item) => item.sensor_id === SENSOR_ID);
  if (sensor) {
    document.getElementById("inlet-value").textContent = formatNumber(sensor.inlet_temperature_c);
    document.getElementById("outlet-value").textContent = formatNumber(sensor.outlet_temperature_c);
    document.getElementById("power-value").textContent = Number(sensor.power_consumption).toFixed(1);
    document.getElementById("inlet-time").textContent = `Recorded ${new Date(sensor.latest_timestamp).toLocaleString()}`;
    document.getElementById("last-updated").textContent = `Latest observation · ${new Date(sensor.latest_timestamp).toLocaleString()}`;
  }
  document.getElementById("model-state").textContent = model.ready ? "Ready" : "Unavailable";
  document.getElementById("model-detail").textContent = model.message || "Artifacts loaded";
  document.getElementById("predict-button").disabled = !model.ready;
  document.getElementById("prediction-message").textContent = model.ready
    ? "Prediction uses the selected sensor’s latest 12 feature rows."
    : model.message || "Model artifacts are not available.";

  renderSensorCharts(sensorHistory.readings || []);
  renderMetrics(metrics);
  renderPredictionHistory(history.predictions || []);
  document.getElementById("loading").classList.add("hidden");
  if (!health.dataset_available) showGlobalError("The API is running, but one or more local sensor dataset files are missing.");
}

function renderSensorCharts(readings) {
  if (!readings.length) {
    document.getElementById("temperature-empty").classList.remove("hidden");
    document.getElementById("power-empty").classList.remove("hidden");
    return;
  }
  const labels = readings.map((row) => new Date(row.timestamp).toLocaleString());
  drawChart("temperature-chart", {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "Inlet", data: readings.map((row) => row.inlet_temperature_c), borderColor: "#f5ca45", backgroundColor: "#f5ca4518", pointRadius: 0, borderWidth: 2, tension: 0.25 },
        { label: "Outlet", data: readings.map((row) => row.outlet_temperature_c), borderColor: "#54b7ee", backgroundColor: "#54b7ee18", pointRadius: 0, borderWidth: 2, tension: 0.25 },
      ],
    },
    options: chartOptions("°C"),
  });
  drawChart("power-chart", {
    type: "line",
    data: {
      labels,
      datasets: [{ label: "Power", data: readings.map((row) => row.power_consumption), borderColor: "#67d9ad", backgroundColor: "#67d9ad18", fill: true, pointRadius: 0, borderWidth: 2, tension: 0.25 }],
    },
    options: chartOptions("Recorded power"),
  });
}

function renderMetrics(response) {
  if (!response.available || !response.metrics) {
    document.getElementById("metric-note").textContent = response.message || "No verified evaluation results";
    return;
  }
  const metrics = response.metrics;
  document.getElementById("mae-value").textContent = Number(metrics.mae).toFixed(3);
  document.getElementById("rmse-value").textContent = Number(metrics.rmse).toFixed(3);
  document.getElementById("r2-value").textContent = Number(metrics.r2).toFixed(3);
  document.getElementById("metric-note").textContent = `Test set · ${metrics.forecast_horizon_minutes}-minute horizon · ${metrics.test_samples} samples`;
  const rows = response.comparison || [];
  if (!rows.length) return;
  const actualKey = "actual_temperature_c";
  const predictedKey = "predicted_temperature_c";
  if (!rows.every((row) => Number.isFinite(Number(row[actualKey])) && Number.isFinite(Number(row[predictedKey])))) return;
  document.getElementById("comparison-empty").classList.add("hidden");
  drawChart("comparison-chart", {
    type: "line",
    data: {
      labels: rows.map((row) => new Date(row.timestamp).toLocaleString()),
      datasets: [
        { label: "Actual", data: rows.map((row) => row[actualKey]), borderColor: "#54b7ee", pointRadius: 0, borderWidth: 2 },
        { label: "Predicted", data: rows.map((row) => row[predictedKey]), borderColor: "#f5ca45", pointRadius: 0, borderWidth: 2 },
      ],
    },
    options: chartOptions("°C"),
  });
}

function renderPredictionHistory(records) {
  const body = document.getElementById("history-body");
  if (!records.length) {
    body.innerHTML = '<tr><td colspan="5" class="table-empty">No prediction history is available.</td></tr>';
    return;
  }
  body.innerHTML = records.slice().reverse().map((row) => `
    <tr>
      <td>${new Date(row.observed_through).toLocaleString()}</td>
      <td>${row.sensor_id}</td>
      <td>${new Date(row.forecast_for).toLocaleString()}</td>
      <td>${formatNumber(row.predicted_inlet_temperature_c, 2)}</td>
      <td>${Number.isFinite(Number(row.actual_temperature_c)) ? formatNumber(row.actual_temperature_c, 2) : "Not observed"}</td>
    </tr>`).join("");
}

async function generatePrediction() {
  const button = document.getElementById("predict-button");
  const message = document.getElementById("prediction-message");
  button.disabled = true;
  button.textContent = "Predicting…";
  message.textContent = "Preparing the latest sensor window and running the ANN.";
  try {
    const response = await fetch(`${API_BASE}/prediction/temperature`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sensor_id: SENSOR_ID }),
    });
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) throw new Error(payload.detail || `Backend returned HTTP ${response.status}`);
    document.getElementById("prediction-value").textContent = formatNumber(payload.predicted_inlet_temperature_c, 2);
    document.getElementById("prediction-time").textContent = `Forecast for ${new Date(payload.forecast_for).toLocaleString()}`;
    message.textContent = "Prediction returned by the trained ANN; output was inverse-scaled to Celsius.";
    const history = await apiGet("/predictions/history");
    renderPredictionHistory(history.predictions || []);
  } catch (error) {
    message.textContent = error.message;
  } finally {
    button.textContent = "Generate prediction";
    button.disabled = document.getElementById("model-state").textContent !== "Ready";
  }
}

document.getElementById("predict-button").addEventListener("click", generatePrediction);
document.querySelectorAll(".nav-link").forEach((link) => {
  link.addEventListener("click", () => {
    document.querySelectorAll(".nav-link").forEach((item) => item.classList.remove("active"));
    link.classList.add("active");
  });
});

loadOverview().catch((error) => {
  setApiStatus(false, "Backend unavailable");
  document.getElementById("loading").classList.add("hidden");
  showGlobalError(`Could not load dashboard data: ${error.message}. Start the FastAPI server and refresh.`);
});
