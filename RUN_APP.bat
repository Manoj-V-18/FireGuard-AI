@echo off
cd /d "%~dp0"
set PYTHONPATH=E:\pylibs;%PYTHONPATH%
echo Launching app with Python 3.13...
py -3.13 app_gui.py
pause
