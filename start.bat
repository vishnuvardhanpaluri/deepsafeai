@echo off
title WomenSafetyAI — Starting...

echo ============================================
echo   Women Safety ^& Tracking System
echo   AI-Powered Harassment Detection
echo ============================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found. Install Python 3.10+ first.
    pause
    exit /b 1
)

:: Create venv if not exists
if not exist "venv" (
    echo [1/3] Creating virtual environment...
    python -m venv venv
)

:: Activate venv
call venv\Scripts\activate.bat

:: Install dependencies
echo [2/3] Installing dependencies...
pip install -r requirements.txt --quiet

:: Create .env from example if not exists
if not exist ".env" (
    if exist ".env.example" (
        copy .env.example .env >nul
        echo [INFO] Created .env from template — edit it with your credentials.
    )
)

:: Create model directories
if not exist "models" mkdir models
if not exist "data\uploads" mkdir data\uploads
if not exist "data\evidence" mkdir data\evidence
if not exist "static\incidents" mkdir static\incidents

:: Initialize database
python -c "from database import init_database; init_database()"

echo.
echo [3/3] Starting server at http://localhost:8000
echo ============================================
echo.

python app.py

pause
