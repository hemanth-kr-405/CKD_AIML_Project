# Chronic Kidney Disease (CKD) Prediction using Artificial Neural Network (ANN)

A production-ready full-stack machine learning web application for screening Chronic Kidney Disease (CKD) risk using an Artificial Neural Network (`MLPClassifier`), built with **FastAPI**, **scikit-learn**, **Matplotlib/Seaborn**, and a modern **glassmorphism HTML/CSS/JS** dashboard.

## Project Structure

```text
├── app.py                     # FastAPI application (API + static frontend server)
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── data/
│   └── kidney_disease.csv     # UCI CKD dataset (or auto-generated 400-row fallback)
├── src/
│   ├── __init__.py
│   ├── preprocess.py          # Data loading, cleaning, imputation, encoding & scaling
│   ├── train.py               # MLPClassifier (64, 32) ANN training & artifact export
│   └── evaluate.py            # Test-set metrics & high-res evaluation plot generation
├── models/
│   ├── ann_model.joblib       # Trained MLPClassifier model
│   ├── scaler.joblib          # StandardScaler for numerical features
│   ├── encoders.joblib        # LabelEncoders for categorical features
│   ├── imputers.joblib        # Training medians and modes
│   ├── feature_names.joblib   # Ordered feature schema (24 clinical features)
│   └── metrics.json           # Accuracy, Precision, Recall, F1, ROC-AUC, CM
├── static/
│   └── plots/
│       ├── confusion_matrix.png
│       ├── roc_curve.png
│       └── loss_curve.png
└── frontend/
    ├── index.html             # Responsive two-tab glassmorphism UI
    ├── style.css              # Dark/light theme glassmorphism styles
    └── script.js              # Fetch API integration, presets & theme toggle
```

## ML Pipeline & ANN Architecture

1. **Data Preprocessing (`src/preprocess.py`)**
   - Supports the standard 24-feature UCI Chronic Kidney Disease dataset (`data/kidney_disease.csv`).
   - Automatically generates a realistic 400-row synthetic CKD dataset with identical columns if `data/kidney_disease.csv` is absent.
   - Strips tabs/whitespace, coerces numeric strings, imputes numerical features with training medians and categorical features with training modes, label-encodes categorical columns, and standardizes numerical features with `StandardScaler`.
   - Uses an 80/20 stratified train-test split (`random_state=42`).

2. **ANN Model (`src/train.py`)**
   - `MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu", solver="adam", alpha=0.001, early_stopping=True)`
   - Early stopping + L2 regularization (`alpha=0.001`) mitigate overfitting on tabular clinical data.

3. **Evaluation (`src/evaluate.py`)**
   - Computes Accuracy, Precision, Recall (Sensitivity), F1 Score, ROC-AUC Score, and Confusion Matrix (`TP`, `TN`, `FP`, `FN`).
   - Saves metrics to `models/metrics.json` and exports `confusion_matrix.png`, `roc_curve.png`, and `loss_curve.png` to `static/plots/`.

## Setup & Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train & Evaluate the ANN Model
```bash
python src/train.py
python src/evaluate.py
```

### 3. Run the FastAPI Web Server
```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```
Open `http://localhost:8000` in your browser.

## API Endpoints

- `GET /` — Serves the interactive CKD Prediction & Model Performance dashboard.
- `POST /api/predict` — Accepts 24 patient clinical parameters (missing fields are imputed automatically) and returns:
  - `prediction`: `"CKD Detected"` or `"No CKD Detected"`
  - `probability`: Model confidence percentage
  - `ckd_probability` & `no_ckd_probability`: Class probabilities (%)
  - `risk_level`: `"Low"`, `"Moderate"`, or `"High"`
- `GET /api/metrics` — Returns `models/metrics.json` and URLs for the saved evaluation plots.
- `GET /api/health` — Service health status.
