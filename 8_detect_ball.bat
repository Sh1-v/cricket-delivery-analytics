@echo off
cd /d "%~dp0"
echo ==========================================================
echo  AUTOMATIC BALL DETECTION + TRACKING on clip_001
echo ==========================================================
.venv\Scripts\python -c "import ultralytics" >nul 2>nul
if errorlevel 1 (
  echo First time only: installing the YOLO library. This downloads a few hundred MB
  echo and can take 5-10 minutes. Please wait...
  .venv\Scripts\python -m pip install ultralytics
)
.venv\Scripts\python src\detect_demo.py --clip clip_001
echo.
pause
