"""Automated test suite for CKD ANN pipeline, provenance, leakage checks, and API."""

from __future__ import annotations

import asyncio
import json
import unittest
from pathlib import Path

import joblib
import numpy as np

import app as ckd_app
from src.evaluate import PLOTS_DIR
from src.preprocess import (
    DATA_PATH,
    FEATURE_COLS,
    MODELS_DIR,
    TARGET_COL,
    assess_dataset_provenance,
    fit_preprocessor,
    generate_synthetic_ckd_data,
    load_cleaned_dataset,
    load_raw_dataset,
    prepare_train_test_data,
)


class TestAuthenticDatasetAndPreprocessing(unittest.TestCase):
    """Verify authentic UCI dataset provenance and leakage-free preprocessing."""

    def test_authentic_uci_dataset_present_and_verified(self) -> None:
        raw_df, provenance = load_raw_dataset(DATA_PATH)
        self.assertEqual(len(raw_df), 400)
        self.assertTrue(provenance["is_authentic"])
        self.assertFalse(provenance["used_synthetic"])
        self.assertTrue(provenance["has_uci_column_names"])
        self.assertEqual(provenance["missing_values_count"], 1012)

        cleaned_df, X_df, y, _ = load_cleaned_dataset(DATA_PATH)
        self.assertEqual(len(cleaned_df), 400)
        self.assertEqual(list(X_df.columns), FEATURE_COLS)
        self.assertNotIn(TARGET_COL, FEATURE_COLS)
        self.assertEqual(int((y == 1).sum()), 250)
        self.assertEqual(int((y == 0).sum()), 150)

    def test_missing_dataset_raises_instead_of_synthetic_fallback(self) -> None:
        missing_path = Path("data/__nonexistent_uci_ckd__.csv")
        with self.assertRaises(FileNotFoundError):
            load_raw_dataset(missing_path)

    def test_synthetic_data_never_marked_authentic(self) -> None:
        synth_df = generate_synthetic_ckd_data(n_rows=400, random_state=42, save_path=None)
        prov = assess_dataset_provenance(synth_df, data_path=None)
        self.assertFalse(prov["is_authentic"])
        self.assertTrue(prov["used_synthetic"])

    def test_no_data_leakage_in_split_and_scaler(self) -> None:
        bundle = prepare_train_test_data(DATA_PATH)
        self.assertEqual(len(bundle["y_train"]), 320)
        self.assertEqual(len(bundle["y_test"]), 80)

        # Saved scaler must match 80% training split, not full 400-row dataset
        saved_scaler = joblib.load(MODELS_DIR / "scaler.joblib")
        self.assertLess(
            float(np.max(np.abs(saved_scaler.mean_ - bundle["artifacts"]["scaler"].mean_))),
            1e-9,
        )
        full_artifacts = fit_preprocessor(bundle["X_df"])
        self.assertGreater(
            float(np.max(np.abs(saved_scaler.mean_ - full_artifacts["scaler"].mean_))),
            1e-3,
        )

        # No exact row overlap between train and test feature vectors
        train_rows = set(map(tuple, bundle["X_train"]))
        test_rows = set(map(tuple, bundle["X_test"]))
        self.assertEqual(len(train_rows & test_rows), 0)


class TestModelArtifactsAndEvaluation(unittest.TestCase):
    """Verify preserved ANN architecture, 5-fold CV, and evaluation outputs."""

    def test_preserved_ann_architecture(self) -> None:
        model = joblib.load(MODELS_DIR / "ann_model.joblib")
        self.assertEqual(model.n_features_in_, 24)
        self.assertEqual(model.hidden_layer_sizes, (64, 32))
        self.assertEqual(model.activation, "relu")
        self.assertEqual(model.solver, "adam")
        self.assertEqual(model.alpha, 0.001)
        self.assertEqual(model.batch_size, 32)
        self.assertEqual(model.learning_rate_init, 0.003)
        self.assertEqual(model.max_iter, 500)
        self.assertTrue(model.early_stopping)
        self.assertEqual(model.random_state, 42)

    def test_metrics_json_and_plots_exist(self) -> None:
        metrics_path = MODELS_DIR / "metrics.json"
        self.assertTrue(metrics_path.exists())
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))

        for key in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "confusion_matrix"):
            self.assertIn(key, metrics)

        cm = metrics["confusion_matrix"]
        self.assertEqual(cm["tp"] + cm["tn"] + cm["fp"] + cm["fn"], 80)

        cv = metrics["cross_validation"]
        self.assertEqual(cv["n_splits"], 5)
        self.assertTrue(cv["leakage_free"])
        self.assertEqual(len(cv["folds"]), 5)
        for metric_key in ("accuracy", "precision", "recall", "f1_score", "roc_auc"):
            self.assertIn(metric_key, cv["mean"])
            self.assertIn(metric_key, cv["std"])

        ds = metrics["dataset_info"]
        self.assertTrue(ds["is_authentic"])
        self.assertFalse(ds["used_synthetic"])

        for plot_name in ("confusion_matrix.png", "roc_curve.png", "loss_curve.png"):
            self.assertTrue((PLOTS_DIR / plot_name).exists(), f"Missing plot: {plot_name}")

    def test_roc_auc_uses_positive_ckd_class_probabilities(self) -> None:
        from sklearn.metrics import roc_auc_score

        model = joblib.load(MODELS_DIR / "ann_model.joblib")
        self.assertEqual(list(model.classes_), [0, 1])  # 1 = CKD positive class

        bundle = prepare_train_test_data(DATA_PATH)
        y_prob = model.predict_proba(bundle["X_test"])[:, 1]
        computed_auc = round(float(roc_auc_score(bundle["y_test"], y_prob)), 4)

        metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
        self.assertEqual(computed_auc, metrics["roc_auc"])


class TestFastAPIEndpoints(unittest.TestCase):
    """Verify dashboard routes, metrics API, and prediction handlers."""

    @classmethod
    def setUpClass(cls) -> None:
        ckd_app._ensure_model_artifacts()

    def test_dashboard_and_static_assets(self) -> None:
        index_resp = asyncio.run(ckd_app.serve_frontend())
        self.assertEqual(index_resp.status_code, 200)
        self.assertTrue((ckd_app.FRONTEND_DIR / "style.css").exists())
        self.assertTrue((ckd_app.FRONTEND_DIR / "script.js").exists())

        health = asyncio.run(ckd_app.health_check())
        self.assertEqual(health["status"], "ok")
        self.assertEqual(health["model_loaded"], "true")

    def test_metrics_endpoint_payload(self) -> None:
        data = asyncio.run(ckd_app.get_metrics())
        self.assertTrue(data["dataset_info"]["is_authentic"])
        self.assertFalse(data["dataset_info"]["used_synthetic"])
        self.assertEqual(data["cross_validation"]["n_splits"], 5)
        self.assertIn("plots", data)
        for plot_url in data["plots"].values():
            self.assertTrue(plot_url.startswith("/static/plots/"))

    def test_predict_endpoints_ckd_and_healthy(self) -> None:
        ckd_patient = ckd_app.PatientInput(
            age=62, bp=90, sg=1.01, al=3, su=2,
            rbc="abnormal", pc="abnormal", pcc="present", ba="notpresent",
            bgr=215, bu=98, sc=4.2, sod=131, pot=5.4,
            hemo=9.2, pcv=28, wc=10400, rc=3.3,
            htn="yes", dm="yes", cad="yes", appet="poor", pe="yes", ane="yes",
        )
        healthy_patient = ckd_app.PatientInput(
            age=36, bp=70, sg=1.025, al=0, su=0,
            rbc="normal", pc="normal", pcc="notpresent", ba="notpresent",
            bgr=96, bu=26, sc=0.8, sod=142, pot=4.2,
            hemo=15.2, pcv=46, wc=7200, rc=5.2,
            htn="no", dm="no", cad="no", appet="good", pe="no", ane="no",
        )
        r_ckd = asyncio.run(ckd_app.predict_ckd(ckd_patient))
        self.assertEqual(r_ckd.prediction, "CKD Detected")

        r_ok = asyncio.run(ckd_app.predict_ckd(healthy_patient))
        self.assertEqual(r_ok.prediction, "No CKD Detected")


if __name__ == "__main__":
    unittest.main()
