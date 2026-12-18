@echo off
cd /d "%~dp0"
echo Clips available:
dir /b data\clips\*.mp4
echo.
set /p CLIP=Type the clip name without .mp4 (for example clip_001) and press Enter: 
if not exist "data\clips\%CLIP%.mp4" (
  echo Could not find data\clips\%CLIP%.mp4
  pause
  exit /b 1
)
.venv\Scripts\python src\click_tool.py --clip "data\clips\%CLIP%.mp4"
echo.
echo Saved your clicks in data\annotations\%CLIP%.json
pause
