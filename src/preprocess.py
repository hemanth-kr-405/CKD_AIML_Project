"""Data loading, synthetic fallback generation, cleaning, and preprocessing for CKD."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "uci_chronic_kidney_disease.csv"
MODELS_DIR = BASE_DIR / "models"

UCI_COLUMN_ALIASES: dict[str, str] = {
    "wbcc": "wc",
    "rbcc": "rc",
    "class": "classification",
}

NUMERICAL_COLS: list[str] = [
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
]

CATEGORICAL_COLS: list[str] = [
    "rbc",
    "pc",
    "pcc",
    "ba",
    "htn",
    "dm",
    "cad",
    "appet",
    "pe",
    "ane",
]

FEATURE_COLS: list[str] = NUMERICAL_COLS + CATEGORICAL_COLS
TARGET_COL: str = "classification"

DEFAULT_CATEGORIES: dict[str, list[str]] = {
    "rbc": ["normal", "abnormal"],
    "pc": ["normal", "abnormal"],
    "pcc": ["notpresent", "present"],
    "ba": ["notpresent", "present"],
    "htn": ["no", "yes"],
    "dm": ["no", "yes"],
    "cad": ["no", "yes"],
    "appet": ["good", "poor"],
    "pe": ["no", "yes"],
    "ane": ["no", "yes"],
}

SPECIFIC_GRAVITY_LEVELS = np.array([1.005, 1.010, 1.015, 1.020, 1.025])


def generate_synthetic_ckd_data(
    n_rows: int = 400,
    random_state: int = 42,
    save_path: Path | None = DATA_PATH,
) -> pd.DataFrame:
    """Generate a realistic 400-row synthetic UCI-compatible CKD dataset."""
    rng = np.random.default_rng(random_state)
    n_ckd = int(round(n_rows * 0.625))  # 250 CKD, 150 healthy (matching UCI CKD)
    n_healthy = n_rows - n_ckd

    def _sample_ckd(count: int) -> pd.DataFrame:
        severity = rng.uniform(0.25, 1.0, size=count)
        sg_probs = np.array([0.12, 0.36, 0.34, 0.14, 0.04])
        return pd.DataFrame(
            {
                "age": np.clip(rng.normal(55, 14, count), 12, 90).round(0),
                "bp": np.clip(rng.normal(81, 13, count), 50, 140).round(0),
                "sg": rng.choice(SPECIFIC_GRAVITY_LEVELS, size=count, p=sg_probs),
                "al": rng.choice([0, 1, 2, 3, 4, 5], size=count, p=[0.18, 0.24, 0.24, 0.18, 0.12, 0.04]),
                "su": rng.choice([0, 1, 2, 3, 4, 5], size=count, p=[0.52, 0.14, 0.14, 0.10, 0.06, 0.04]),
                "rbc": rng.choice(["normal", "abnormal"], size=count, p=[0.55, 0.45]),
                "pc": rng.choice(["normal", "abnormal"], size=count, p=[0.48, 0.52]),
                "pcc": rng.choice(["notpresent", "present"], size=count, p=[0.74, 0.26]),
                "ba": rng.choice(["notpresent", "present"], size=count, p=[0.84, 0.16]),
                "bgr": np.clip(rng.normal(168 + 25 * severity, 58, count), 70, 490).round(0),
                "bu": np.clip(rng.normal(62 + 30 * severity, 34, count), 15, 240).round(1),
                "sc": np.clip(rng.lognormal(mean=0.95 + 0.35 * severity, sigma=0.58, size=count), 0.9, 15.0).round(2),
                "sod": np.clip(rng.normal(135, 5.2, count), 115, 150).round(1),
                "pot": np.clip(rng.normal(4.8, 0.85, count), 2.8, 7.6).round(1),
                "hemo": np.clip(rng.normal(10.6 - 1.2 * severity, 1.8, count), 4.5, 15.5).round(1),
                "pcv": np.clip(rng.normal(32.5 - 3.0 * severity, 5.5, count), 15, 48).round(0),
                "wc": np.clip(rng.normal(8900, 2900, count), 3200, 21000).round(0),
                "rc": np.clip(rng.normal(3.9 - 0.3 * severity, 0.65, count), 2.1, 6.0).round(1),
                "htn": rng.choice(["no", "yes"], size=count, p=[0.38, 0.62]),
                "dm": rng.choice(["no", "yes"], size=count, p=[0.44, 0.56]),
                "cad": rng.choice(["no", "yes"], size=count, p=[0.82, 0.18]),
                "appet": rng.choice(["good", "poor"], size=count, p=[0.66, 0.34]),
                "pe": rng.choice(["no", "yes"], size=count, p=[0.68, 0.32]),
                "ane": rng.choice(["no", "yes"], size=count, p=[0.74, 0.26]),
                "classification": ["ckd"] * count,
            }
        )

    def _sample_healthy(count: int) -> pd.DataFrame:
        sg_probs = np.array([0.0, 0.02, 0.08, 0.45, 0.45])
        return pd.DataFrame(
            {
                "age": np.clip(rng.normal(45, 14, count), 18, 80).round(0),
                "bp": np.clip(rng.normal(71, 9, count), 55, 95).round(0),
                "sg": rng.choice(SPECIFIC_GRAVITY_LEVELS, size=count, p=sg_probs),
                "al": rng.choice([0, 1], size=count, p=[0.94, 0.06]),
                "su": rng.choice([0, 1], size=count, p=[0.96, 0.04]),
                "rbc": rng.choice(["normal", "abnormal"], size=count, p=[0.96, 0.04]),
                "pc": rng.choice(["normal", "abnormal"], size=count, p=[0.97, 0.03]),
                "pcc": ["notpresent"] * count,
                "ba": ["notpresent"] * count,
                "bgr": np.clip(rng.normal(105, 20, count), 68, 155).round(0),
                "bu": np.clip(rng.normal(31, 9, count), 10, 52).round(1),
                "sc": np.clip(rng.normal(0.88, 0.22, count), 0.4, 1.35).round(2),
                "sod": np.clip(rng.normal(141, 3.4, count), 133, 150).round(1),
                "pot": np.clip(rng.normal(4.3, 0.45, count), 3.3, 5.2).round(1),
                "hemo": np.clip(rng.normal(14.9, 1.25, count), 11.8, 17.8).round(1),
                "pcv": np.clip(rng.normal(45.5, 3.8, count), 37, 54).round(0),
                "wc": np.clip(rng.normal(7600, 1700, count), 4200, 11500).round(0),
                "rc": np.clip(rng.normal(5.05, 0.48, count), 4.0, 6.4).round(1),
                "htn": rng.choice(["no", "yes"], size=count, p=[0.93, 0.07]),
                "dm": rng.choice(["no", "yes"], size=count, p=[0.94, 0.06]),
                "cad": rng.choice(["no", "yes"], size=count, p=[0.97, 0.03]),
                "appet": rng.choice(["good", "poor"], size=count, p=[0.96, 0.04]),
                "pe": rng.choice(["no", "yes"], size=count, p=[0.97, 0.03]),
                "ane": rng.choice(["no", "yes"], size=count, p=[0.97, 0.03]),
                "classification": ["notckd"] * count,
            }
        )

    df = pd.concat([_sample_ckd(n_ckd), _sample_healthy(n_healthy)], ignore_index=True)
    df = df.sample(frac=1.0, random_state=random_state).reset_index(drop=True)

    # Inject realistic UCI-like missingness (~7%) while preserving target
    for col in FEATURE_COLS:
        mask = rng.random(len(df)) < 0.07
        df.loc[mask, col] = np.nan

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


def assess_dataset_provenance(raw_df: pd.DataFrame, data_path: Path | None = None) -> dict[str, Any]:
    """Verify whether the loaded dataset matches authentic UCI CKD or synthetic/custom data."""
    normalized = raw_df.copy()
    normalized.columns = [str(c).strip().lower() for c in normalized.columns]
    for src_col, dst_col in UCI_COLUMN_ALIASES.items():
        if src_col in normalized.columns and dst_col not in normalized.columns:
            normalized = normalized.rename(columns={src_col: dst_col})

    missing_tokens = {"", "?", "nan", "none", "null", "na", "n/a"}
    missing_per_col: dict[str, int] = {}
    for col in FEATURE_COLS:
        if col not in normalized.columns:
            missing_per_col[col] = len(normalized)
            continue
        if normalized[col].dtype == object or pd.api.types.is_string_dtype(normalized[col]):
            vals = normalized[col].astype(str).str.replace("\t", "", regex=False).str.strip().str.lower()
            missing_per_col[col] = int((normalized[col].isna() | vals.isin(missing_tokens)).sum())
        else:
            missing_per_col[col] = int(normalized[col].isna().sum())

    total_missing = int(sum(missing_per_col.values()))
    col_missing_counts = np.array(list(missing_per_col.values()), dtype=float)
    missing_std = float(np.std(col_missing_counts)) if len(col_missing_counts) else 0.0
    rbc_missing = missing_per_col.get("rbc", 0)
    ane_missing = missing_per_col.get("ane", 0)

    has_uci_raw_cols = {"wbcc", "rbcc", "class"}.issubset(
        {str(c).strip().lower() for c in raw_df.columns}
    )
    # Synthetic fallback has ~7% uniform random missingness (std ~4-6, rbc ~28, total ~650),
    # whereas authentic UCI CKD has 1009 missing cells with rbc=152 and ane=1 (std ~44).
    looks_synthetic = (
        not has_uci_raw_cols
        and len(normalized) == 400
        and 15 <= rbc_missing <= 45
        and 15 <= ane_missing <= 45
        and missing_std < 12.0
    )
    is_authentic = (
        not looks_synthetic
        and len(normalized) == 400
        and rbc_missing >= 100
        and total_missing >= 900
    )

    dataset_sha256 = None
    if data_path is not None and data_path.exists():
        dataset_sha256 = hashlib.sha256(data_path.read_bytes()).hexdigest()

    if is_authentic:
        source_label = "UCI Machine Learning Repository — Chronic Kidney Disease (ID 336)"
    elif looks_synthetic:
        source_label = "Synthetic Fallback Dataset (Not Authentic UCI)"
    else:
        source_label = "Custom / Unverified CSV Dataset"

    return {
        "dataset_path": str(data_path) if data_path is not None else None,
        "dataset_filename": data_path.name if data_path is not None else None,
        "dataset_sha256": dataset_sha256,
        "dataset_source": source_label,
        "is_authentic": bool(is_authentic),
        "used_synthetic": bool(looks_synthetic),
        "has_uci_column_names": bool(has_uci_raw_cols),
        "missing_values_count": total_missing,
    }


def load_raw_dataset(data_path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load the authentic CKD CSV dataset; fail explicitly if unavailable (no synthetic fallback)."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Authentic UCI Chronic Kidney Disease dataset not found at '{data_path}'. "
            "Silent synthetic data fallback is disabled. Please place the authentic UCI CKD "
            "dataset (ID 336) CSV at this path before training or evaluating."
        )
    df = pd.read_csv(data_path)
    provenance = assess_dataset_provenance(df, data_path=data_path)
    return df, provenance


def clean_dataframe(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    """Clean whitespace/tabs, normalize UCI column names and categoricals, and coerce numerics."""
    cleaned = df.copy()
    cleaned.columns = [str(c).strip().lower() for c in cleaned.columns]

    for src_col, dst_col in UCI_COLUMN_ALIASES.items():
        if src_col in cleaned.columns and dst_col not in cleaned.columns:
            cleaned = cleaned.rename(columns={src_col: dst_col})

    if "id" in cleaned.columns:
        cleaned = cleaned.drop(columns=["id"])

    missing_tokens = {"", "?", "nan", "none", "null", "na", "n/a"}

    # Clean all string/object cells globally first
    for col in cleaned.columns:
        if cleaned[col].dtype == object or pd.api.types.is_string_dtype(cleaned[col]):
            series = cleaned[col].astype(str).str.replace("\t", "", regex=False).str.strip()
            lowered = series.str.lower()
            series = series.where(~lowered.isin(missing_tokens), np.nan)
            cleaned[col] = series

    # Ensure all expected feature columns exist
    for col in FEATURE_COLS:
        if col not in cleaned.columns:
            cleaned[col] = np.nan

    # Coerce numerical columns
    for col in NUMERICAL_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Normalize categorical columns
    cat_aliases = {
        "true": "yes",
        "false": "no",
        "1": "yes",
        "0": "no",
        "present ": "present",
    }
    for col in CATEGORICAL_COLS:
        s = cleaned[col].astype(object)
        mask = s.notna()
        if mask.any():
            vals = s.loc[mask].astype(str).str.strip().str.lower()
            vals = vals.replace(cat_aliases)
            s.loc[mask] = vals
        cleaned[col] = s

    if is_training and TARGET_COL in cleaned.columns:
        target = (
            cleaned[TARGET_COL]
            .astype(str)
            .str.replace("\t", "", regex=False)
            .str.strip()
            .str.lower()
        )
        target_map = {"ckd": 1, "1": 1, "yes": 1, "notckd": 0, "no ckd": 0, "0": 0, "no": 0}
        cleaned[TARGET_COL] = target.map(target_map)
        cleaned = cleaned.dropna(subset=[TARGET_COL]).reset_index(drop=True)
        cleaned[TARGET_COL] = cleaned[TARGET_COL].astype(int)

    return cleaned


def fit_preprocessor(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit median/mode imputers, categorical LabelEncoders, and numerical StandardScaler."""
    medians: dict[str, float] = {}
    modes: dict[str, str] = {}
    encoders: dict[str, LabelEncoder] = {}

    imputed = train_df[FEATURE_COLS].copy()

    for col in NUMERICAL_COLS:
        med = float(imputed[col].median())
        if np.isnan(med):
            med = 0.0
        medians[col] = med
        imputed[col] = imputed[col].fillna(med)

    for col in CATEGORICAL_COLS:
        non_null = imputed[col].dropna()
        mode_val = str(non_null.mode().iloc[0]) if not non_null.empty else DEFAULT_CATEGORIES[col][0]
        modes[col] = mode_val
        imputed[col] = imputed[col].fillna(mode_val).astype(str)

        le = LabelEncoder()
        known_classes = sorted(set(DEFAULT_CATEGORIES[col]) | set(imputed[col].unique()))
        le.fit(known_classes)
        encoders[col] = le
        imputed[col] = le.transform(imputed[col])

    scaler = StandardScaler()
    scaler.fit(imputed[NUMERICAL_COLS].to_numpy(dtype=np.float64))

    return {
        "medians": medians,
        "modes": modes,
        "encoders": encoders,
        "scaler": scaler,
        "feature_names": FEATURE_COLS,
        "numerical_cols": NUMERICAL_COLS,
        "categorical_cols": CATEGORICAL_COLS,
    }


def transform_features(df: pd.DataFrame, artifacts: dict[str, Any]) -> np.ndarray:
    """Impute, encode, and scale feature DataFrame using fitted preprocessing artifacts."""
    cleaned = clean_dataframe(df, is_training=False)
    work = cleaned[FEATURE_COLS].copy()

    medians: dict[str, float] = artifacts["medians"]
    modes: dict[str, str] = artifacts["modes"]
    encoders: dict[str, LabelEncoder] = artifacts["encoders"]
    scaler: StandardScaler = artifacts["scaler"]

    for col in NUMERICAL_COLS:
        work[col] = work[col].fillna(medians[col]).astype(np.float64)

    work[NUMERICAL_COLS] = scaler.transform(work[NUMERICAL_COLS].to_numpy(dtype=np.float64))

    for col in CATEGORICAL_COLS:
        mode_val = modes[col]
        le = encoders[col]
        known = set(le.classes_)
        series = work[col].fillna(mode_val).astype(str)
        series = series.where(series.isin(known), mode_val)
        work[col] = le.transform(series).astype(np.float64)

    return work[FEATURE_COLS].to_numpy(dtype=np.float64)


def load_cleaned_dataset(
    data_path: Path = DATA_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, dict[str, Any]]:
    """Load and clean the CKD dataset, returning (cleaned_df, X_df, y, provenance)."""
    raw_df, provenance = load_raw_dataset(data_path)
    cleaned_df = clean_dataframe(raw_df, is_training=True)
    X_df = cleaned_df[FEATURE_COLS]
    y = cleaned_df[TARGET_COL].to_numpy(dtype=int)
    return cleaned_df, X_df, y, provenance


def prepare_train_test_data(
    data_path: Path = DATA_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Load, clean, split (80/20 stratified), and preprocess train/test datasets."""
    cleaned_df, X_df, y, provenance = load_cleaned_dataset(data_path)

    X_train_df, X_test_df, y_train, y_test = train_test_split(
        X_df,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    artifacts = fit_preprocessor(X_train_df)
    X_train = transform_features(X_train_df, artifacts)
    X_test = transform_features(X_test_df, artifacts)

    return {
        "X_df": X_df,
        "y": y,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_df": X_train_df,
        "X_test_df": X_test_df,
        "artifacts": artifacts,
        "provenance": provenance,
        "used_synthetic": provenance["used_synthetic"],
        "is_authentic": provenance["is_authentic"],
        "dataset_source": provenance["dataset_source"],
        "n_samples": len(cleaned_df),
        "class_distribution": {
            "ckd": int((y == 1).sum()),
            "notckd": int((y == 0).sum()),
        },
    }


def save_preprocessing_artifacts(artifacts: dict[str, Any], models_dir: Path = MODELS_DIR) -> None:
    """Persist scaler, encoders, imputers, and feature names to models/."""
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifacts["scaler"], models_dir / "scaler.joblib")
    joblib.dump(artifacts["encoders"], models_dir / "encoders.joblib")
    joblib.dump(
        {"medians": artifacts["medians"], "modes": artifacts["modes"]},
        models_dir / "imputers.joblib",
    )
    joblib.dump(artifacts["feature_names"], models_dir / "feature_names.joblib")


def load_preprocessing_artifacts(models_dir: Path = MODELS_DIR) -> dict[str, Any]:
    """Load scaler, encoders, imputers, and feature names from models/."""
    scaler = joblib.load(models_dir / "scaler.joblib")
    encoders = joblib.load(models_dir / "encoders.joblib")
    imputers = joblib.load(models_dir / "imputers.joblib")
    feature_names = joblib.load(models_dir / "feature_names.joblib")
    return {
        "scaler": scaler,
        "encoders": encoders,
        "medians": imputers["medians"],
        "modes": imputers["modes"],
        "feature_names": feature_names,
        "numerical_cols": NUMERICAL_COLS,
        "categorical_cols": CATEGORICAL_COLS,
    }


if __name__ == "__main__":
    bundle = prepare_train_test_data()
    print(
        f"Dataset ready: {bundle['n_samples']} rows "
        f"(synthetic={bundle['used_synthetic']}, "
        f"train={len(bundle['y_train'])}, test={len(bundle['y_test'])}, "
        f"classes={bundle['class_distribution']})"
    )
