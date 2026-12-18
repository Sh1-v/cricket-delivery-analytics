@echo off
cd /d "%~dp0"
echo Opening the saved result (backup if the live demo has a problem)...
start "" "data\output\bounce\clip_001_bounce.mp4"
start "" "data\output\bounce\clip_001_trajectory.png"
start "" "data\output\bounce\clip_001_pitchmap.png"
