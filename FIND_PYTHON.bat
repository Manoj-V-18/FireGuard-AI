@echo off
cd /d "%~dp0"
echo Searching for Python installations...
echo.
dir C:\Users\ASUS\AppData\Local\Programs\Python\* /b 2>nul
echo.
echo Trying py launcher...
py --version 2>nul
echo.
echo Trying py -3.10...
py -3.10 -c "import tkinter; print('tkinter OK')" 2>nul
echo.
echo Trying py -3.14...
py -3.14 -c "import tkinter; print('tkinter OK')" 2>nul
echo.
pause
