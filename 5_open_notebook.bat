@echo off
cd /d "%~dp0"
echo Opening the notebook in your web browser...
echo KEEP THIS BLACK WINDOW OPEN while you use the notebook. Close it when finished.
.venv\Scripts\python -m notebook notebooks\04_bounce_feasibility.ipynb
pause
