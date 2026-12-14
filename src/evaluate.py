"""Evaluate the trained CKD ANN model and generate metrics + plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.preprocess import (  # noqa: E402
    BASE_DIR,
    DATA_PATH,
    FEATURE_COLS,
    MODELS_DIR,
    fit_preprocessor,
    load_preprocessing_artifacts,
    prepare_train_test_data,
    transform_features,
)
from src.train import build_ann_model  # noqa: E402

PLOTS_DIR = BASE_DIR / "static" / "plots"


def _apply_plot_style() -> None:
    """Configure consistent high-clarity plot styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#1e293b",
            "axes.edgecolor": "#475569",
            "axes.labelcolor": "#e2e8f0",
            "axes.titlecolor": "#f8fafc",
            "xtick.color": "#cbd5e1",
            "ytick.color": "#cbd5e1",
            "text.color": "#f8fafc",
            "grid.color": "#334155",
            "grid.alpha": 0.6,
            "font.size": 11,
        }
    )


def _save_confusion_matrix_plot(cm: np.ndarray, output_path: Path) -> None:
    """Render and save an annotated Seaborn confusion matrix heatmap."""
    _apply_plot_style()
    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)

    total = cm.sum()
    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = (cm[i, j] / total * 100.0) if total > 0 else 0.0
            annot[i, j] = f"{cm[i, j]}\n({pct:.1f}%)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        square=True,
        linewidths=1.5,
        linecolor="#0f172a",
        xticklabels=["No CKD (0)", "CKD (1)"],
        yticklabels=["No CKD (0)", "CKD (1)"],
        annot_kws={"size": 13, "weight": "bold"},
        ax=ax,
    )
    ax.set_title("ANN Confusion Matrix (Test Set)", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Predicted Label", fontsize=12, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Label", fontsize=12, fontweight="bold", labelpad=10)

    cbar = ax.collections[0].colorbar
    if cbar is not None:
        cbar.ax.yaxis.set_tick_params(color="#cbd5e1")
        plt.setp(cbar.ax.get_yticklabels(), color="#cbd5e1")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_roc_curve_plot(
    y_test: np.ndarray, y_prob: np.ndarray, auc_score: float, output_path: Path
) -> None:
    """Render and save the ROC curve with AUC score and diagonal baseline."""
    _apply_plot_style()
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=200)
    ax.plot(
        fpr,
        tpr,
        color="#38bdf8",
        linewidth=2.6,
        label=f"ANN (AUC = {auc_score:.4f})",
    )
    ax.fill_between(fpr, tpr, alpha=0.18, color="#38bdf8")
    ax.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        linewidth=1.6,
        color="#94a3b8",
        label="Random Baseline (AUC = 0.5000)",
    )
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.04])
    ax.set_title("Receiver Operating Characteristic (ROC) Curve", fontsize=13.5, fontweight="bold", pad=14)
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("True Positive Rate (Sensitivity)", fontsize=11.5, fontweight="bold", labelpad=10)
    legend = ax.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#475569")
    for text in legend.get_texts():
        text.set_color("#f8fafc")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def _save_loss_curve_plot(loss_curve: list[float], output_path: Path) -> None:
    """Render and save the ANN training loss curve over epochs."""
    _apply_plot_style()
    epochs = np.arange(1, len(loss_curve) + 1)

    fig, ax = plt.subplots(figsize=(6.8, 5.2), dpi=200)
    ax.plot(epochs, loss_curve, color="#a78bfa", linewidth=2.5, label="Training Log-Loss")
    ax.fill_between(epochs, loss_curve, alpha=0.15, color="#a78bfa")

    min_idx = int(np.argmin(loss_curve))
    ax.scatter(
        [epochs[min_idx]],
        [loss_curve[min_idx]],
        color="#34d399",
        s=65,
        zorder=5,
        label=f"Min Loss: {loss_curve[min_idx]:.4f} (Epoch {epochs[min_idx]})",
    )

    ax.set_title("ANN Training Loss Curve Over Epochs", fontsize=14, fontweight="bold", pad=14)
    ax.set_xlabel("Epoch", fontsize=11.5, fontweight="bold", labelpad=10)
    ax.set_ylabel("Loss", fontsize=11.5, fontweight="bold", labelpad=10)
    legend = ax.legend(loc="upper right", frameon=True, facecolor="#0f172a", edgecolor="#475569")
    for text in legend.get_texts():
        text.set_color("#f8fafc")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)


def _compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
) -> tuple[dict[str, float], dict]:
    """Compute core classification metrics and confusion matrix counts."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    scores = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }
    cm_dict = {
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "matrix": cm.tolist(),
    }
    return scores, cm_dict


def run_stratified_cross_validation(
    X_df, y: np.ndarray, n_splits: int = 5, random_state: int = 42
) -> dict:
    """Run leakage-free Stratified K-Fold CV with per-fold preprocessing."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds: list[dict] = []

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_df, y), start=1):
        X_tr_df = X_df.iloc[train_idx]
        X_va_df = X_df.iloc[val_idx]
        y_tr = y[train_idx]
        y_va = y[val_idx]

        fold_artifacts = fit_preprocessor(X_tr_df)
        X_tr = transform_features(X_tr_df, fold_artifacts)
        X_va = transform_features(X_va_df, fold_artifacts)

        fold_model = build_ann_model()
        fold_model.fit(X_tr, y_tr)

        y_va_pred = fold_model.predict(X_va)
        y_va_prob = fold_model.predict_proba(X_va)[:, 1]
        fold_scores, fold_cm = _compute_classification_metrics(y_va, y_va_pred, y_va_prob)

        folds.append(
            {
                "fold": fold_idx,
                "train_samples": int(len(y_tr)),
                "val_samples": int(len(y_va)),
                "epochs_trained": int(fold_model.n_iter_),
                **fold_scores,
                "confusion_matrix": fold_cm,
            }
        )

    metric_keys = ("accuracy", "precision", "recall", "f1_score", "roc_auc")
    mean_scores = {
        key: round(float(np.mean([f[key] for f in folds])), 4) for key in metric_keys
    }
    std_scores = {
        key: round(float(np.std([f[key] for f in folds])), 4) for key in metric_keys
    }

    return {
        "n_splits": n_splits,
        "random_state": random_state,
        "leakage_free": True,
        "folds": folds,
        "mean": mean_scores,
        "std": std_scores,
    }


def evaluate_ann_model(
    models_dir: Path = MODELS_DIR,
    plots_dir: Path = PLOTS_DIR,
    data_path: Path = DATA_PATH,
) -> dict:
    """Evaluate the saved ANN model on the 20% stratified test split, run 5-fold CV, and save metrics/plots."""
    model = joblib.load(models_dir / "ann_model.joblib")
    artifacts = load_preprocessing_artifacts(models_dir=models_dir)

    bundle = prepare_train_test_data(data_path=data_path)
    X_df = bundle["X_df"]
    y = bundle["y"]
    X_test_df = bundle["X_test_df"]
    y_test = bundle["y_test"]
    provenance = bundle["provenance"]

    X_test = transform_features(X_test_df, artifacts)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    test_scores, cm_dict = _compute_classification_metrics(y_test, y_pred, y_prob)
    cm = np.array(cm_dict["matrix"])

    cv_results = run_stratified_cross_validation(X_df, y, n_splits=5, random_state=42)

    plots_dir.mkdir(parents=True, exist_ok=True)
    _save_confusion_matrix_plot(cm, plots_dir / "confusion_matrix.png")
    _save_roc_curve_plot(y_test, y_prob, test_scores["roc_auc"], plots_dir / "roc_curve.png")
    _save_loss_curve_plot(list(model.loss_curve_), plots_dir / "loss_curve.png")

    metrics = {
        **test_scores,
        "confusion_matrix": cm_dict,
        "cross_validation": cv_results,
        "dataset_info": {
            "source": provenance["dataset_source"],
            "filename": provenance["dataset_filename"],
            "sha256": provenance["dataset_sha256"],
            "is_authentic": bool(provenance["is_authentic"]),
            "used_synthetic": bool(provenance["used_synthetic"]),
            "total_rows": int(bundle["n_samples"]),
            "train_rows": int(len(bundle["y_train"])),
            "test_rows": int(len(y_test)),
            "feature_count": len(FEATURE_COLS),
            "missing_values_handled": int(provenance["missing_values_count"]),
            "class_distribution": bundle["class_distribution"],
        },
        "model_info": {
            "architecture": "MLPClassifier (64, 32)",
            "activation": str(model.activation),
            "optimizer": str(model.solver),
            "alpha": float(model.alpha),
            "batch_size": int(model.batch_size),
            "learning_rate_init": float(model.learning_rate_init),
            "max_iter": int(model.max_iter),
            "early_stopping": bool(model.early_stopping),
            "epochs_trained": int(model.n_iter_),
            "final_loss": round(float(model.loss_curve_[-1]), 6),
            "dataset_rows": int(bundle["n_samples"]),
            "train_rows": int(len(bundle["y_train"])),
            "test_rows": int(len(y_test)),
            "dataset_source": provenance["dataset_source"],
            "is_authentic": bool(provenance["is_authentic"]),
            "used_synthetic": bool(provenance["used_synthetic"]),
        },
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    with open(models_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    results = evaluate_ann_model()
    print(json.dumps(results, indent=2))
