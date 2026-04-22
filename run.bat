@echo off
REM Fire & Smoke Detection - Quick Run Script for Windows

echo.
echo =========================================================
echo  Fire and Smoke Detection using Deep Learning
echo =========================================================
echo.
echo Select what you want to do:
echo.
echo 1. Install Dependencies
echo 2. Check Environment
echo 3. Create Sample Data
echo 4. Train Model
echo 5. Run Webcam Detection
echo 6. Run Video Detection
echo 7. Run Image Detection
echo 8. View Dataset Stats
echo 0. Exit
echo.

set /p choice="Enter your choice (0-8): "

if "%choice%"=="0" goto end
if "%choice%"=="1" goto install
if "%choice%"=="2" goto check
if "%choice%"=="3" goto sample
if "%choice%"=="4" goto train
if "%choice%"=="5" goto webcam
if "%choice%"=="6" goto video
if "%choice%"=="7" goto image
if "%choice%"=="8" goto stats
goto invalid

:install
echo.
echo Installing dependencies...
pip install -r requirements.txt
echo.
pause
exit /b

:check
echo.
echo Checking environment...
python setup_test.py
echo.
pause
exit /b

:sample
echo.
echo Creating sample dataset...
python dataset_utils.py create_sample
echo.
pause
exit /b

:train
echo.
echo Starting model training...
python train.py
echo.
pause
exit /b

:webcam
echo.
echo Starting webcam detection...
python detect.py --mode webcam
echo.
pause
exit /b

:video
echo.
set /p video_path="Enter video file path: "
python detect.py --mode video --source "%video_path%" --save
echo.
pause
exit /b

:image
echo.
set /p image_path="Enter image file path: "
python detect.py --mode image --source "%image_path%"
echo.
pause
exit /b

:stats
echo.
echo Dataset Statistics...
python dataset_utils.py stats
echo.
pause
exit /b

:invalid
echo Invalid choice. Please try again.
pause
goto start

:end
echo Goodbye!
exit /b
