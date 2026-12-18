@echo off
cd /d "%~dp0"
echo ==========================================================
echo  OUR TRAINED MODEL: ball detection + tracking
echo ==========================================================
if not exist "weights\ball_v1_best.pt" (
  echo Could not find weights\ball_v1_best.pt
  echo Download it from Google Drive: cricket-delivery-analytics\weights\ball_v1_best.pt
  pause
  exit /b 1
)
echo Labelled clips:
dir /b data\annotations\*.json
echo.
set /p CLIP=Type the clip name without .json (for example clip_002) and press Enter: 
if not exist "data\annotations\%CLIP%.json" (
  echo No clicks found for %CLIP%. Label it first with 4_label_clip.bat.
  pause
  exit /b 1
)
.venv\Scripts\python src\detect_demo.py --clip %CLIP% --model weights\ball_v1_best.pt --ball-class 0 --imgsz 640
echo.
pause
