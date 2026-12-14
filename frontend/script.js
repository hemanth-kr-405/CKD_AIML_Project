"use strict";

const SAMPLE_CKD_PATIENT = {
  age: 62,
  bp: 90,
  sg: "1.01",
  al: "3",
  su: "2",
  rbc: "abnormal",
  pc: "abnormal",
  pcc: "present",
  ba: "notpresent",
  bgr: 215,
  bu: 98,
  sc: 4.2,
  sod: 131,
  pot: 5.4,
  hemo: 9.2,
  pcv: 28,
  wc: 10400,
  rc: 3.3,
  htn: "yes",
  dm: "yes",
  cad: "yes",
  appet: "poor",
  pe: "yes",
  ane: "yes",
};

const SAMPLE_HEALTHY_PATIENT = {
  age: 36,
  bp: 70,
  sg: "1.025",
  al: "0",
  su: "0",
  rbc: "normal",
  pc: "normal",
  pcc: "notpresent",
  ba: "notpresent",
  bgr: 96,
  bu: 26,
  sc: 0.8,
  sod: 142,
  pot: 4.2,
  hemo: 15.2,
  pcv: 46,
  wc: 7200,
  rc: 5.2,
  htn: "no",
  dm: "no",
  cad: "no",
  appet: "good",
  pe: "no",
  ane: "no",
};

const NUMERIC_FIELDS = new Set([
  "age",
  "bp",
  "sg",
  "al",
  "su",
  "bgr",
  "bu",
  "sc",
  "sod",
  "pot",
  "hemo",
  "pcv",
  "wc",
  "rc",
]);

let metricsLoaded = false;

function initTheme() {
  const savedTheme = localStorage.getItem("ckd-theme") || "dark";
  applyTheme(savedTheme);

  const toggleBtn = document.getElementById("theme-toggle");
  toggleBtn.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    const next = current === "dark" ? "light" : "dark";
    applyTheme(next);
    localStorage.setItem("ckd-theme", next);
  });
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const icon = document.getElementById("theme-icon");
  const label = document.getElementById("theme-label");
  if (theme === "light") {
    icon.innerHTML = "&#9728;";
    label.textContent = "Light";
  } else {
    icon.innerHTML = "&#9790;";
    label.textContent = "Dark";
  }
}

function initTabs() {
  const buttons = document.querySelectorAll(".tab-btn");
  const panels = document.querySelectorAll(".tab-panel");

  buttons.forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;

      buttons.forEach((b) => {
        const isActive = b === btn;
        b.classList.toggle("active", isActive);
        b.setAttribute("aria-selected", String(isActive));
      });

      panels.forEach((panel) => {
        panel.classList.toggle("active", panel.id === `tab-${target}`);
      });

      if (target === "performance" && !metricsLoaded) {
        loadMetrics();
      }
    });
  });
}

function fillForm(values) {
  const form = document.getElementById("ckd-form");
  Object.entries(values).forEach(([key, value]) => {
    const el = form.elements.namedItem(key);
    if (el) {
      el.value = value === null || value === undefined ? "" : String(value);
    }
  });
}

function initPresets() {
  document.getElementById("btn-sample-ckd").addEventListener("click", () => {
    fillForm(SAMPLE_CKD_PATIENT);
  });

  document.getElementById("btn-sample-healthy").addEventListener("click", () => {
    fillForm(SAMPLE_HEALTHY_PATIENT);
  });

  document.getElementById("btn-reset").addEventListener("click", () => {
    document.getElementById("ckd-form").reset();
    document.getElementById("result-output").classList.add("hidden");
    document.getElementById("result-error").classList.add("hidden");
    document.getElementById("result-placeholder").classList.remove("hidden");
  });
}

function collectPayload() {
  const form = document.getElementById("ckd-form");
  const formData = new FormData(form);
  const payload = {};

  for (const [key, rawValue] of formData.entries()) {
    const trimmed = String(rawValue).trim();
    if (trimmed === "") {
      payload[key] = null;
    } else if (NUMERIC_FIELDS.has(key)) {
      const num = Number(trimmed);
      payload[key] = Number.isNaN(num) ? null : num;
    } else {
      payload[key] = trimmed;
    }
  }

  return payload;
}

function renderPrediction(data) {
  const placeholder = document.getElementById("result-placeholder");
  const output = document.getElementById("result-output");
  const errorBox = document.getElementById("result-error");

  placeholder.classList.add("hidden");
  errorBox.classList.add("hidden");
  output.classList.remove("hidden");

  const isCkd = data.prediction === "CKD Detected";

  const titleEl = document.getElementById("prediction-title");
  titleEl.textContent = data.prediction;
  titleEl.className = `prediction-title ${isCkd ? "positive" : "negative"}`;

  const badgeEl = document.getElementById("risk-badge");
  badgeEl.textContent = `${data.risk_level} Risk`;
  badgeEl.className = `risk-badge risk-${data.risk_level.toLowerCase()}`;

  const confValue = Number(data.probability).toFixed(2);
  document.getElementById("confidence-value").textContent = `${confValue}%`;

  const barEl = document.getElementById("confidence-bar");
  barEl.style.width = `${Math.min(100, Math.max(0, data.probability))}%`;
  barEl.className = `progress-fill ${isCkd ? "fill-danger" : "fill-success"}`;

  document.getElementById("ckd-prob-value").textContent = `${Number(data.ckd_probability).toFixed(2)}%`;
  document.getElementById("healthy-prob-value").textContent = `${Number(data.no_ckd_probability).toFixed(2)}%`;

  const noteEl = document.getElementById("clinical-note");
  if (data.risk_level === "High") {
    noteEl.textContent =
      "High predicted probability of Chronic Kidney Disease. Recommend confirmatory nephrology labs (eGFR, ACR, repeat serum creatinine) and clinical evaluation.";
  } else if (data.risk_level === "Moderate") {
    noteEl.textContent =
      "Borderline / moderate CKD risk indicators detected. Consider follow-up renal function panel and urinalysis monitoring.";
  } else {
    noteEl.textContent =
      "Clinical parameters align with a low likelihood of Chronic Kidney Disease based on the trained ANN model.";
  }
}

function initFormSubmit() {
  const form = document.getElementById("ckd-form");
  const submitBtn = document.getElementById("submit-btn");
  const btnText = submitBtn.querySelector(".btn-text");
  const spinner = submitBtn.querySelector(".spinner");
  const errorBox = document.getElementById("result-error");

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    submitBtn.disabled = true;
    btnText.textContent = "Running ANN Inference...";
    spinner.classList.remove("hidden");
    errorBox.classList.add("hidden");

    try {
      const payload = collectPayload();
      const response = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });

      if (!response.ok) {
        const errBody = await response.json().catch(() => ({}));
        throw new Error(errBody.detail || `Prediction request failed (${response.status})`);
      }

      const data = await response.json();
      renderPrediction(data);
    } catch (err) {
      document.getElementById("result-placeholder").classList.add("hidden");
      document.getElementById("result-output").classList.add("hidden");
      errorBox.textContent = err.message || "Unable to complete prediction.";
      errorBox.classList.remove("hidden");
    } finally {
      submitBtn.disabled = false;
      btnText.textContent = "Analyze & Predict CKD";
      spinner.classList.add("hidden");
    }
  });
}

function formatPct(val) {
  return `${(Number(val) * 100).toFixed(2)}%`;
}

function renderCrossValidation(cv) {
  const meanEl = document.getElementById("kpi-cv-accuracy");
  const stdEl = document.getElementById("kpi-cv-accuracy-std");
  const pillsEl = document.getElementById("cv-mean-pills");
  const tbody = document.getElementById("cv-folds-body");
  const subtitle = document.getElementById("cv-summary-subtitle");

  if (!cv || !cv.mean || !Array.isArray(cv.folds)) {
    meanEl.textContent = "--";
    stdEl.textContent = "CV data unavailable";
    pillsEl.innerHTML = "";
    tbody.innerHTML = '<tr><td colspan="8" class="cv-empty">Cross-validation results unavailable.</td></tr>';
    return;
  }

  const mean = cv.mean;
  const std = cv.std || {};
  meanEl.textContent = `${formatPct(mean.accuracy)} ± ${formatPct(std.accuracy ?? 0)}`;
  stdEl.textContent = `${cv.n_splits || 5}-fold Stratified CV (Leakage-Free)`;
  subtitle.textContent = `${cv.n_splits || 5}-fold Stratified CV • Per-fold preprocessing fitted on training fold only`;

  const cvPills = [
    `CV Accuracy: <strong>${formatPct(mean.accuracy)} ± ${formatPct(std.accuracy ?? 0)}</strong>`,
    `CV Precision: <strong>${formatPct(mean.precision)} ± ${formatPct(std.precision ?? 0)}</strong>`,
    `CV Recall: <strong>${formatPct(mean.recall)} ± ${formatPct(std.recall ?? 0)}</strong>`,
    `CV F1: <strong>${formatPct(mean.f1_score)} ± ${formatPct(std.f1_score ?? 0)}</strong>`,
    `CV ROC-AUC: <strong>${Number(mean.roc_auc).toFixed(4)} ± ${Number(std.roc_auc ?? 0).toFixed(4)}</strong>`,
  ];
  pillsEl.innerHTML = cvPills.map((item) => `<span class="meta-pill">${item}</span>`).join("");

  const foldRows = cv.folds
    .map(
      (f) => `
      <tr>
        <td>Fold ${f.fold}</td>
        <td>${f.val_samples}</td>
        <td>${formatPct(f.accuracy)}</td>
        <td>${formatPct(f.precision)}</td>
        <td>${formatPct(f.recall)}</td>
        <td>${formatPct(f.f1_score)}</td>
        <td>${Number(f.roc_auc).toFixed(4)}</td>
        <td>${f.epochs_trained}</td>
      </tr>`
    )
    .join("");

  const meanRow = `
    <tr class="cv-mean-row">
      <td>Mean ± Std</td>
      <td>${cv.n_splits || 5} folds</td>
      <td>${formatPct(mean.accuracy)} ± ${formatPct(std.accuracy ?? 0)}</td>
      <td>${formatPct(mean.precision)} ± ${formatPct(std.precision ?? 0)}</td>
      <td>${formatPct(mean.recall)} ± ${formatPct(std.recall ?? 0)}</td>
      <td>${formatPct(mean.f1_score)} ± ${formatPct(std.f1_score ?? 0)}</td>
      <td>${Number(mean.roc_auc).toFixed(4)} ± ${Number(std.roc_auc ?? 0).toFixed(4)}</td>
      <td>--</td>
    </tr>`;

  tbody.innerHTML = foldRows + meanRow;
}

async function loadMetrics() {
  const errorBox = document.getElementById("metrics-error");
  errorBox.classList.add("hidden");

  try {
    const response = await fetch("/api/metrics", { cache: "no-store" });
    if (!response.ok) {
      const errBody = await response.json().catch(() => ({}));
      throw new Error(errBody.detail || `Failed to fetch metrics (${response.status})`);
    }
    const data = await response.json();
    metricsLoaded = true;

    document.getElementById("kpi-accuracy").textContent = formatPct(data.accuracy);
    document.getElementById("kpi-precision").textContent = formatPct(data.precision);
    document.getElementById("kpi-recall").textContent = formatPct(data.recall);
    document.getElementById("kpi-f1").textContent = formatPct(data.f1_score);
    document.getElementById("kpi-auc").textContent = Number(data.roc_auc).toFixed(4);

    const info = data.model_info || {};
    const ds = data.dataset_info || {};
    const isAuthentic = Boolean(ds.is_authentic ?? info.is_authentic) && !Boolean(ds.used_synthetic ?? info.used_synthetic);

    const authBadge = document.getElementById("dataset-auth-badge");
    authBadge.textContent = isAuthentic ? "Authentic UCI Dataset" : "Non-Authentic / Synthetic";
    authBadge.className = `badge-pill ${isAuthentic ? "badge-authentic" : "badge-warning"}`;

    document.getElementById("dataset-source-text").textContent =
      ds.source || info.dataset_source || "Unknown dataset source";

    const dist = ds.class_distribution || {};
    const dsPills = [
      `Dataset: <strong>${ds.filename ?? "--"}</strong>`,
      `Authenticity: <strong>${isAuthentic ? "Authentic" : "Synthetic / Unverified"}</strong>`,
      `Total Records: <strong>${ds.total_rows ?? info.dataset_rows ?? "--"}</strong>`,
      `Features: <strong>${ds.feature_count ?? "--"}</strong>`,
      `CKD / Non-CKD: <strong>${dist.ckd ?? "--"} / ${dist.notckd ?? "--"}</strong>`,
      `Train / Test Samples: <strong>${ds.train_rows ?? info.train_rows ?? "--"} / ${ds.test_rows ?? info.test_rows ?? "--"}</strong>`,
      `Missing Imputed: <strong>${ds.missing_values_handled ?? "--"}</strong>`,
    ];
    document.getElementById("dataset-meta-pills").innerHTML = dsPills
      .map((item) => `<span class="meta-pill">${item}</span>`)
      .join("");

    document.getElementById("test-split-label").textContent =
      `20% Stratified Holdout Split (n = ${ds.test_rows ?? info.test_rows ?? "--"})`;

    const metaPills = [
      `Model: <strong>${info.architecture || "MLPClassifier (64, 32)"}</strong>`,
      `Activation: <strong>${info.activation || "relu"}</strong>`,
      `Optimizer: <strong>${info.optimizer || "adam"}</strong>`,
      `L2 Alpha: <strong>${info.alpha ?? 0.001}</strong>`,
      `Batch / LR: <strong>${info.batch_size ?? 32} / ${info.learning_rate_init ?? 0.003}</strong>`,
      `Epochs: <strong>${info.epochs_trained ?? "--"}</strong>`,
    ];
    document.getElementById("model-meta-pills").innerHTML = metaPills
      .map((item) => `<span class="meta-pill">${item}</span>`)
      .join("");

    const cm = data.confusion_matrix || {};
    const cmPills = [
      `TP: <strong>${cm.tp ?? 0}</strong>`,
      `TN: <strong>${cm.tn ?? 0}</strong>`,
      `FP: <strong>${cm.fp ?? 0}</strong>`,
      `FN: <strong>${cm.fn ?? 0}</strong>`,
    ];
    document.getElementById("cm-summary").innerHTML = cmPills
      .map((item) => `<span class="meta-pill">${item}</span>`)
      .join("");

    renderCrossValidation(data.cross_validation);

    const cacheBust = `?t=${Date.now()}`;
    if (data.plots) {
      document.getElementById("img-confusion-matrix").src = `${data.plots.confusion_matrix}${cacheBust}`;
      document.getElementById("img-roc-curve").src = `${data.plots.roc_curve}${cacheBust}`;
      document.getElementById("img-loss-curve").src = `${data.plots.loss_curve}${cacheBust}`;
    }
  } catch (err) {
    console.error("Error loading model metrics:", err);
    errorBox.textContent = err.message || "Unable to load model metrics.";
    errorBox.classList.remove("hidden");
  }
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  initTabs();
  initPresets();
  initFormSubmit();
  loadMetrics();
});
