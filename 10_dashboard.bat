@echo off
cd /d "%~dp0"
echo ==========================================================
echo  CRICKET DELIVERY ANALYTICS - DASHBOARD
echo ==========================================================
.venv\Scripts\python -c "import streamlit" >nul 2>nul
if errorlevel 1 goto install_streamlit
:check_yolo
.venv\Scripts\python -c "import ultralytics" >nul 2>nul
if errorlevel 1 goto install_yolo
:start
echo.
echo The dashboard will open in your web browser in a few seconds.
echo KEEP THIS BLACK WINDOW OPEN while you use it. Close it to stop the dashboard.
echo If the browser page is blank, wait 5 seconds and press F5.
echo.
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8501"
.venv\Scripts\python -m streamlit run app\app.py --server.headless true --browser.gatherUsageStats false
pause
exit /b 0

:install_streamlit
echo First time only: installing Streamlit. This takes 2-5 minutes...
.venv\Scripts\python -m pip install streamlit
goto check_yolo

:install_yolo
echo Installing the YOLO library for automatic mode. This takes 5-10 minutes...
.venv\Scripts\python -m pip install ultralytics
goto start
