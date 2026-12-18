@echo off
cd /d "%~dp0"
echo Downloading and trimming every clip listed in data\clips.csv ...
.venv\Scripts\python -m pip install -q --upgrade yt-dlp
.venv\Scripts\python src\clips.py
echo.
echo The trimmed clips are in data\clips
pause
