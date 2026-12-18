const form = document.getElementById("prediction-form");
const predictButton = document.getElementById("predict-button");
const loadExampleButton = document.getElementById("load-example");
const resultCard = document.getElementById("result-card");
const predictionEmpty = document.getElementById("prediction-empty");
const predictionContent = document.getElementById("prediction-content");
const predictionValue = document.getElementById("prediction-value");
const predictionModel = document.getElementById("prediction-model");
const interval80 = document.getElementById("interval-80");
const interval95 = document.getElementById("interval-95");
const intervalRange = document.getElementById("interval-range");
const scaleMarker = document.getElementById("scale-marker");
const topDrivers = document.getElementById("top-drivers");
const errorCard = document.getElementById("error-card");
const debugOutput = document.getElementById("debug-output");
const modelStatus = document.getElementById("model-status");
const modelInfoBody = document.getElementById("model-info-body");

const example = {
  school: "GP",
  sex: "F",
  age: 18,
  address: "U",
  famsize: "LE3",
  Pstatus: "T",
  Medu: 2,
  Fedu: 2,
  Mjob: "teacher",
  Fjob: "at_home",
  reason: "course",
  guardian: "mother",
  traveltime: 2,
  studytime: 2,
  failures: 1,
  schoolsup: "yes",
  famsup: "no",
  paid: "no",
  activities: "no",
  nursery: "yes",
  higher: "yes",
  internet: "yes",
  romantic: "no",
  famrel: 4,
  freetime: 3,
  goout: 3,
  Dalc: 1,
  Walc: 1,
  health: 3,
  absences: 6,
};

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[character]);
}

function formatGrade(value) {
  return Number(value).toFixed(1);
}

function formatDetail(data, status) {
  const detail = data && data.detail;
  if (Array.isArray(detail)) {
    return detail
      .map((item) => {
        const path = Array.isArray(item.loc) ? item.loc.slice(1).join(".") : "";
        return path ? `${path}: ${item.msg}` : item.msg;
      })
      .join("\n");
  }
  if (typeof detail === "string" && detail) {
    return detail;
  }
  if (detail && typeof detail === "object") {
    return JSON.stringify(detail);
  }
  return `Request failed with status ${status}.`;
}

function setLoading(isLoading) {
  predictButton.disabled = isLoading;
  predictButton.textContent = isLoading ? "Predicting…" : "Predict final grade";
  predictButton.setAttribute("aria-busy", String(isLoading));
  resultCard.setAttribute("aria-busy", String(isLoading));
}

function clearResult() {
  predictionEmpty.hidden = false;
  predictionContent.hidden = true;
  resultCard.classList.add("empty");
  predictionEmpty.textContent = "Enter the student details and choose “Predict final grade”.";
  topDrivers.innerHTML = "";
  debugOutput.textContent = "No prediction yet.";
  errorCard.hidden = true;
  errorCard.textContent = "";
}

function showError(message) {
  errorCard.textContent = message;
  errorCard.hidden = false;
  predictionEmpty.hidden = false;
  predictionEmpty.textContent = "Prediction unavailable.";
  predictionContent.hidden = true;
  resultCard.classList.add("empty");
}

function fillForm(values) {
  for (const [key, value] of Object.entries(values)) {
    const element = form.elements[key];
    if (element) {
      element.value = value;
    }
  }
}

function collectPayload() {
  const payload = {};
  for (const element of form.elements) {
    if (!element.name || (element.tagName !== "INPUT" && element.tagName !== "SELECT")) {
      continue;
    }
    payload[element.name] =
      element.type === "number" ? Number(element.value) : element.value;
  }
  return payload;
}

function renderDriver(driver, maximum) {
  const magnitude = Math.abs(driver.contribution);
  const width = maximum > 0 ? Math.min(100, (magnitude / maximum) * 100) : 0;
  const direction = driver.contribution >= 0 ? "positive" : "negative";
  const value = `${driver.contribution >= 0 ? "+" : ""}${driver.contribution.toFixed(3)}`;
  return `
    <div class="driver-row">
      <div class="driver-label">
        <span>${escapeHtml(driver.feature)}</span>
        <span class="driver-value ${direction}">${value}</span>
      </div>
      <div class="driver-track">
        <div class="driver-fill ${direction}" style="width: ${width}%"></div>
      </div>
    </div>
  `;
}

function renderPrediction(request, data) {
  predictionEmpty.hidden = true;
  predictionContent.hidden = false;
  resultCard.classList.remove("empty");

  predictionValue.textContent = formatGrade(data.prediction);
  predictionModel.textContent = data.model;
  interval80.textContent = `${formatGrade(data.interval_80[0])} – ${formatGrade(data.interval_80[1])}`;
  interval95.textContent = `${formatGrade(data.interval_95[0])} – ${formatGrade(data.interval_95[1])}`;

  const predictionPercent = Math.min(100, Math.max(0, (data.prediction / 20) * 100));
  scaleMarker.style.left = `${predictionPercent}%`;

  const low95 = Math.max(0, data.interval_95[0]);
  const high95 = Math.min(20, data.interval_95[1]);
  const rangeLeft = (low95 / 20) * 100;
  const rangeWidth = Math.max(0, ((high95 - low95) / 20) * 100);
  intervalRange.style.left = `${rangeLeft}%`;
  intervalRange.style.width = `${rangeWidth}%`;

  const maximum = Math.max(
    ...data.top_features.map((driver) => Math.abs(driver.contribution)),
    0.000001,
  );
  topDrivers.innerHTML = data.top_features.map((driver) => renderDriver(driver, maximum)).join("");

  debugOutput.textContent = JSON.stringify({ request, response: data }, null, 2);
}

async function predict() {
  clearResult();
  setLoading(true);
  predictionEmpty.textContent = "Calculating…";
  const payload = collectPayload();

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(formatDetail(data, response.status));
    }
    renderPrediction(payload, data);
  } catch (error) {
    const message =
      error instanceof TypeError
        ? "Unable to reach the prediction API. Check that the server is running."
        : error.message || "Unable to make a prediction.";
    showError(message);
  } finally {
    setLoading(false);
  }
}

function renderModelInfo(info) {
  const metrics = info.holdout_metrics;
  const conformal = info.conformal_intervals;
  const interval80Info = conformal["0.8"];
  const interval95Info = conformal["0.95"];
  const params = Object.entries(info.params)
    .map(([key, value]) => `${key}: ${String(value)}`)
    .join(", ");

  modelInfoBody.innerHTML = `
    <dl class="info-list">
      <div class="info-row"><dt>Model</dt><dd>${escapeHtml(info.model)}</dd></div>
      <div class="info-row"><dt>Trained on</dt><dd>${info.training_rows} development rows · ${info.holdout_rows} holdout rows</dd></div>
      <div class="info-row"><dt>Features</dt><dd>${info.feature_count} (${info.numeric_features.length} numeric, ${info.categorical_features.length} categorical)</dd></div>
      <div class="info-row"><dt>Hyperparameters</dt><dd>${escapeHtml(params)}</dd></div>
      <div class="info-row"><dt>Holdout MAE</dt><dd>${Number(metrics.mae).toFixed(4)}</dd></div>
      <div class="info-row"><dt>Holdout RMSE</dt><dd>${Number(metrics.rmse).toFixed(4)}</dd></div>
      <div class="info-row"><dt>Holdout R²</dt><dd>${Number(metrics.r2).toFixed(4)}</dd></div>
      <div class="info-row"><dt>Holdout mean error</dt><dd>${Number(metrics.mean_error).toFixed(4)}</dd></div>
      <div class="info-row"><dt>Within 5 / 10 points</dt><dd>${Number(metrics.within_5_pct).toFixed(2)}% / ${Number(metrics.within_10_pct).toFixed(2)}%</dd></div>
      <div class="info-row"><dt>80% interval</dt><dd>${Number(interval80Info.coverage).toFixed(4)} coverage · width ${Number(interval80Info.average_width).toFixed(4)}</dd></div>
      <div class="info-row"><dt>95% interval</dt><dd>${Number(interval95Info.coverage).toFixed(4)} coverage · width ${Number(interval95Info.average_width).toFixed(4)}</dd></div>
    </dl>
    <p class="fine-print-block">${escapeHtml(info.disclaimer)}</p>
  `;
}

async function loadModelInfo() {
  try {
    const response = await fetch("/api/model");
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const info = await response.json();
    renderModelInfo(info);
    modelStatus.textContent = `${info.model} · ${info.training_rows} dev rows`;
  } catch (error) {
    modelStatus.textContent = "Model unavailable";
    modelInfoBody.textContent = `Could not load model information: ${error.message}`;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  predict();
});

loadExampleButton.addEventListener("click", () => {
  fillForm(example);
  predict();
});

form.addEventListener("reset", () => {
  window.setTimeout(clearResult, 0);
});

loadModelInfo();