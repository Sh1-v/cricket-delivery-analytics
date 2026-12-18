@echo off
cd /d "%~dp0"
echo ==========================================================
echo  TRAIN BALL MODEL v2 ON OUR OWN CLIPS (runs on this laptop)
echo ==========================================================
echo Takes roughly 20-60 minutes. Keep this window open.
echo When it finishes, refresh the dashboard: it uses ball_v2 automatically.
echo.
.venv\Scripts\python -c "import ultralytics" >nul 2>nul
if errorlevel 1 .venv\Scripts\python -m pip install ultralytics
.venv\Scripts\python src\train_v2.py %*
echo.
echo Results table: data\output\results\finetune_v2.csv
pause
