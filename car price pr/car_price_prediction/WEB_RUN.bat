@echo off
echo ========================================
echo   CAR PRICE PREDICTION - WEB APP
echo   OASIS INFOBYTE - Task 3
echo ========================================
echo.

echo Installing Flask...
pip install "flask>=2.3.0" --quiet

echo Installing other dependencies...
pip install "pandas>=1.5.0" --quiet
pip install "numpy>=1.23.0" --quiet
pip install "scikit-learn>=1.2.0" --quiet
pip install "joblib>=1.2.0" --quiet

echo.
echo Starting web server...
echo.
echo ========================================
echo   Open your browser and go to:
echo   http://127.0.0.1:5000
echo ========================================
echo.
echo Press Ctrl+C to stop the server.
echo.

python app.py

pause
