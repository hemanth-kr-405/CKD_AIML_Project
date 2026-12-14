@echo off
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Chronic Kidney Disease (CKD) Prediction - ANN Web App
echo ============================================================

if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment ^(.venv^)...
    call ".venv\Scripts\activate.bat"
) else if exist "venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment ^(venv^)...
    call "venv\Scripts\activate.bat"
)

set "PY_CMD=python"
%PY_CMD% -c "import uvicorn, fastapi" >nul 2>&1
if errorlevel 1 (
    py -3.14 -c "import uvicorn, fastapi" >nul 2>&1
    if not errorlevel 1 (
        set "PY_CMD=py -3.14"
    ) else (
        echo [ERROR] Required packages ^(uvicorn, fastapi^) are not installed.
        echo Run: python -m pip install -r requirements.txt
        pause
        exit /b 1
    )
)

if not exist "models\ann_model.joblib" (
    echo [INFO] Trained model not found. Running training pipeline...
    %PY_CMD% src\train.py
    if errorlevel 1 (
        echo [ERROR] Model training failed.
        pause
        exit /b 1
    )
)

set "NEED_EVAL=0"
if not exist "models\metrics.json" set "NEED_EVAL=1"
if not exist "static\plots\confusion_matrix.png" set "NEED_EVAL=1"
if not exist "static\plots\roc_curve.png" set "NEED_EVAL=1"
if not exist "static\plots\loss_curve.png" set "NEED_EVAL=1"

if "%NEED_EVAL%"=="1" (
    echo [INFO] Metrics or evaluation plots not found. Running evaluation pipeline...
    %PY_CMD% src\evaluate.py
    if errorlevel 1 (
        echo [ERROR] Model evaluation failed.
        pause
        exit /b 1
    )
)

echo [INFO] Starting FastAPI server at http://localhost:8000 ...
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i = 0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://localhost:8000'; break } } catch {}; Start-Sleep -Seconds 1 }"
%PY_CMD% -m uvicorn app:app --host 127.0.0.1 --port 8000

if errorlevel 1 (
    echo [ERROR] Server stopped unexpectedly.
    pause
)
