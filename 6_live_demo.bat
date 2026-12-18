@echo off
cd /d "%~dp0"
echo ==========================================================
echo  LIVE DEMO - crease points are pre-loaded, just click the ball
echo ==========================================================
.venv\Scripts\python src\live_demo.py --clip clip_001
echo.
pause
