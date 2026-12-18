@echo off
cd /d "%~dp0"
echo ==========================================================
echo  ACCURACY STUDY (test deliveries in data\annotations\truth)
echo ==========================================================
echo Runs every model version with and without camera correction.
echo First run takes a few minutes (the models look at every frame).
echo.
.venv\Scripts\python src\accuracy_study.py
echo.
echo Results: data\output\results\accuracy_study.csv
pause
