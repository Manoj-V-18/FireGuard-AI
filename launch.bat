@echo off
echo ================================================
echo  Fire and Smoke Detection - Launching App
echo ================================================

set PYTHON=C:\Users\ASUS\AppData\Local\Programs\Python\Python310\python.exe
cd /d "%~dp0"

echo Checking Python...
"%PYTHON%" --version
if errorlevel 1 (
    echo ERROR: Python not found at expected path!
    pause
    exit /b 1
)

echo Fixing NumPy compatibility...
"%PYTHON%" -m pip install "numpy<1.24" -q

echo Starting application...
"%PYTHON%" app_gui.py
if errorlevel 1 (
    echo Application exited with error.
    pause
)
