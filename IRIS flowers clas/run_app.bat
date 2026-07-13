@echo off
echo ============================================
echo   IRIS Flower Classification App
echo ============================================
echo.

cd /d "%~dp0"

echo [1/3] Checking dependencies...
python -m pip install numpy pandas scikit-learn matplotlib seaborn streamlit --quiet --user

echo [2/3] Downloading dataset (if needed)...
if not exist "data\iris.csv" (
    python download_dataset.py
) else (
    echo       data\iris.csv already exists, skipping.
)

echo [3/3] Training model (if needed)...
if not exist "models\iris_model.pkl" (
    python train.py
) else (
    echo       models\iris_model.pkl already exists, skipping.
)

echo.
echo Starting Streamlit app...
echo Open your browser at: http://localhost:8501
echo Press Ctrl+C to stop.
echo.
python -m streamlit run app.py

pause
