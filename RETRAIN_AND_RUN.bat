@echo off
cd /d "%~dp0"
echo Deleting old model...
del /f /q "models\fire_smoke_model.h5" 2>nul
del /f /q "models\best_model.h5" 2>nul
echo Old model deleted. Launching app for retraining...
python app_gui.py
if errorlevel 1 (
    "C:\Users\ASUS\AppData\Local\Programs\Python\Python310\python.exe" app_gui.py
)
pause
