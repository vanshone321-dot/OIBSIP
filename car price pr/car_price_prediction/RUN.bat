@echo off
echo ========================================
echo   CAR PRICE PREDICTION - OASIS TASK 3
echo ========================================
echo.

echo Installing / checking core dependencies...
pip install "pandas>=1.5.0" --quiet
pip install "numpy>=1.23.0" --quiet
pip install "matplotlib>=3.6.0" --quiet
pip install "seaborn>=0.12.0" --quiet
pip install "scikit-learn>=1.2.0" --quiet
pip install "joblib>=1.2.0" --quiet

echo Installing xgboost (optional)...
pip install "xgboost>=1.7.0" --quiet
if %ERRORLEVEL% NEQ 0 (
    echo   xgboost install failed - script will skip it automatically.
)

echo.
echo Running the model...
echo.

python car_price_prediction.py

echo.
echo ========================================
echo   DONE! Check outputs/ folder for results
echo ========================================
echo.
pause
