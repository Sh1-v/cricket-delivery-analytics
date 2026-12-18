@echo off
cd /d "%~dp0"
if not exist .venv (
  echo Run 1_setup.bat first.
  pause
  exit /b 1
)
echo Opening the practice clip. Follow the instructions at the TOP of the window.
echo Press q in the video window when you are finished.
.venv\Scripts\python src\click_tool.py --clip data\practice\practice_001.mp4 --out data\practice\practice_001.json
echo.
.venv\Scripts\python src\check_practice.py
echo.
pause
