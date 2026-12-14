"""Train the Artificial Neural Network (MLPClassifier) for CKD prediction."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
from sklearn.neural_network import MLPClassifier

from src.preprocess import (
    MODELS_DIR,
    prepare_train_test_data,
    save_preprocessing_artifacts,
)


def build_ann_model() -> MLPClassifier:
    """Create the configured MLPClassifier ANN with preserved architecture and hyperparameters."""
    return MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=32,
        learning_rate_init=0.003,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=15,
        random_state=42,
    )


def train_ann_model(models_dir: Path = MODELS_DIR) -> dict:
    """Run data preparation, train the MLPClassifier ANN, and save artifacts."""
    data = prepare_train_test_data()
    X_train = data["X_train"]
    y_train = data["y_train"]
    artifacts = data["artifacts"]
    provenance = data["provenance"]

    model = build_ann_model()
    model.fit(X_train, y_train)

    models_dir.mkdir(parents=True, exist_ok=True)
    save_preprocessing_artifacts(artifacts, models_dir=models_dir)
    joblib.dump(model, models_dir / "ann_model.joblib")

    training_summary = {
        "n_samples": data["n_samples"],
        "train_samples": len(y_train),
        "test_samples": len(data["y_test"]),
        "used_synthetic": provenance["used_synthetic"],
        "is_authentic": provenance["is_authentic"],
        "dataset_source": provenance["dataset_source"],
        "dataset_filename": provenance["dataset_filename"],
        "dataset_sha256": provenance["dataset_sha256"],
        "missing_values_count": provenance["missing_values_count"],
        "class_distribution": data["class_distribution"],
        "epochs_trained": int(model.n_iter_),
        "final_loss": float(model.loss_curve_[-1]),
    }
    joblib.dump(training_summary, models_dir / "training_summary.joblib")
    return training_summary


if __name__ == "__main__":
    summary = train_ann_model()
    print(
        f"ANN training complete | Epochs: {summary['epochs_trained']} | "
        f"Final Loss: {summary['final_loss']:.4f} | "
        f"Samples: {summary['n_samples']} (train={summary['train_samples']}, test={summary['test_samples']}) | "
        f"Synthetic fallback: {summary['used_synthetic']}"
    )
