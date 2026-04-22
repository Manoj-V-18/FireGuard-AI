@echo off
cd /d "%~dp0"
python app_gui.py
if errorlevel 1 (
    echo.
    echo ERROR: Failed to run. Trying full Python path...
    "C:\Users\ASUS\AppData\Local\Programs\Python\Python310\python.exe" app_gui.py
)
pause
