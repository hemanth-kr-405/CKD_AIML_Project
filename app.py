"""FastAPI server for Chronic Kidney Disease (CKD) Prediction using ANN."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.evaluate import PLOTS_DIR, evaluate_ann_model
from src.preprocess import (
    BASE_DIR,
    FEATURE_COLS,
    MODELS_DIR,
    load_preprocessing_artifacts,
    transform_features,
)
from src.train import train_ann_model

FRONTEND_DIR = BASE_DIR / "frontend"
STATIC_DIR = BASE_DIR / "static"


class PatientInput(BaseModel):
    """Clinical parameters for CKD prediction (24 UCI CKD features)."""

    age: Optional[float] = Field(default=None, ge=0, le=120, description="Age in years")
    bp: Optional[float] = Field(default=None, ge=30, le=250, description="Blood pressure (mm/Hg)")
    sg: Optional[float] = Field(default=None, ge=1.000, le=1.040, description="Specific gravity")
    al: Optional[float] = Field(default=None, ge=0, le=5, description="Albumin (0-5)")
    su: Optional[float] = Field(default=None, ge=0, le=5, description="Sugar (0-5)")
    rbc: Optional[str] = Field(default=None, description="Red blood cells (normal/abnormal)")
    pc: Optional[str] = Field(default=None, description="Pus cell (normal/abnormal)")
    pcc: Optional[str] = Field(default=None, description="Pus cell clumps (present/notpresent)")
    ba: Optional[str] = Field(default=None, description="Bacteria (present/notpresent)")
    bgr: Optional[float] = Field(default=None, ge=20, le=600, description="Blood glucose random (mgs/dl)")
    bu: Optional[float] = Field(default=None, ge=1, le=400, description="Blood urea (mgs/dl)")
    sc: Optional[float] = Field(default=None, ge=0.1, le=30, description="Serum creatinine (mgs/dl)")
    sod: Optional[float] = Field(default=None, ge=90, le=180, description="Sodium (mEq/L)")
    pot: Optional[float] = Field(default=None, ge=1.5, le=12, description="Potassium (mEq/L)")
    hemo: Optional[float] = Field(default=None, ge=2, le=22, description="Hemoglobin (gms)")
    pcv: Optional[float] = Field(default=None, ge=5, le=65, description="Packed cell volume (%)")
    wc: Optional[float] = Field(default=None, ge=1000, le=40000, description="White blood cell count (cells/cumm)")
    rc: Optional[float] = Field(default=None, ge=1.0, le=9.0, description="Red blood cell count (millions/cmm)")
    htn: Optional[str] = Field(default=None, description="Hypertension (yes/no)")
    dm: Optional[str] = Field(default=None, description="Diabetes mellitus (yes/no)")
    cad: Optional[str] = Field(default=None, description="Coronary artery disease (yes/no)")
    appet: Optional[str] = Field(default=None, description="Appetite (good/poor)")
    pe: Optional[str] = Field(default=None, description="Pedal edema (yes/no)")
    ane: Optional[str] = Field(default=None, description="Anemia (yes/no)")


class PredictionResponse(BaseModel):
    """Prediction response payload."""

    prediction: Literal["CKD Detected", "No CKD Detected"]
    probability: float
    ckd_probability: float
    no_ckd_probability: float
    risk_level: Literal["Low", "Moderate", "High"]


class ModelState:
    """In-memory cache for loaded model and preprocessing artifacts."""

    model = None
    artifacts: dict | None = None


state = ModelState()


def _ensure_model_artifacts() -> None:
    """Load saved model and preprocessing artifacts, training if absent."""
    model_file = MODELS_DIR / "ann_model.joblib"
    metrics_file = MODELS_DIR / "metrics.json"
    plots_exist = all(
        (PLOTS_DIR / name).exists()
        for name in ("confusion_matrix.png", "roc_curve.png", "loss_curve.png")
    )

    if not model_file.exists():
        train_ann_model(MODELS_DIR)
    if not metrics_file.exists() or not plots_exist:
        evaluate_ann_model(MODELS_DIR, PLOTS_DIR)

    state.model = joblib.load(model_file)
    state.artifacts = load_preprocessing_artifacts(MODELS_DIR)


@asynccontextmanager
async def lifespan(_: FastAPI):
    _ensure_model_artifacts()
    yield


app = FastAPI(
    title="Chronic Kidney Disease (CKD) Prediction using ANN",
    description="Full-stack machine learning API and dashboard powered by scikit-learn MLPClassifier.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def disable_dashboard_cache(request: Request, call_next):
    """Prevent stale browser caching of dashboard HTML/CSS/JS and metrics JSON."""
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/frontend/") or path == "/api/metrics":
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
        response.headers["Pragma"] = "no-cache"
    return response

STATIC_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/frontend", StaticFiles(directory=str(FRONTEND_DIR)), name="frontend")


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serve the main single-page dashboard."""
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok", "model_loaded": str(state.model is not None).lower()}


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_ckd(patient: PatientInput) -> PredictionResponse:
    """Predict Chronic Kidney Disease risk from patient clinical parameters."""
    if state.model is None or state.artifacts is None:
        try:
            _ensure_model_artifacts()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    payload = patient.model_dump()
    row = {col: payload.get(col) for col in FEATURE_COLS}
    df = pd.DataFrame([row])

    features = transform_features(df, state.artifacts)
    probs = state.model.predict_proba(features)[0]
    p_no_ckd = float(probs[0])
    p_ckd = float(probs[1])

    predicted_ckd = p_ckd >= 0.5
    prediction: Literal["CKD Detected", "No CKD Detected"] = (
        "CKD Detected" if predicted_ckd else "No CKD Detected"
    )
    confidence_pct = round((p_ckd if predicted_ckd else p_no_ckd) * 100.0, 2)

    if p_ckd >= 0.70:
        risk_level: Literal["Low", "Moderate", "High"] = "High"
    elif p_ckd >= 0.35:
        risk_level = "Moderate"
    else:
        risk_level = "Low"

    return PredictionResponse(
        prediction=prediction,
        probability=confidence_pct,
        ckd_probability=round(p_ckd * 100.0, 2),
        no_ckd_probability=round(p_no_ckd * 100.0, 2),
        risk_level=risk_level,
    )


@app.get("/api/metrics")
async def get_metrics() -> dict:
    """Return evaluation metrics and static plot URLs."""
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        try:
            _ensure_model_artifacts()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return {
        **metrics,
        "plots": {
            "confusion_matrix": "/static/plots/confusion_matrix.png",
            "roc_curve": "/static/plots/roc_curve.png",
            "loss_curve": "/static/plots/loss_curve.png",
        },
    }
