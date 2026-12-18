@echo off
cd /d "%~dp0"
echo ==========================================================
echo  Setting up the project. First time takes 3-10 minutes.
echo ==========================================================
echo.

where py >nul 2>nul
if errorlevel 1 goto nopython

rem ---- Find a Python version that all our libraries support: 3.13, 3.12 or 3.11 ----
call :findpython
if defined PYCMD goto havepython

echo Your default Python is too new for some libraries.
echo Trying to install Python 3.13 next to it. Answer Y if it asks a question.
echo.
py install 3.13
call :findpython
if defined PYCMD goto havepython
goto need313

:havepython
echo Using: %PYCMD%
%PYCMD% --version
echo.

rem ---- Remove an old environment made with an unsupported Python ----
if not exist .venv\Scripts\python.exe goto makevenv
.venv\Scripts\python -c "import sys; v=sys.version_info[:2]; sys.exit(0 if v in [(3,11),(3,12),(3,13)] else 1)" >nul 2>nul
if not errorlevel 1 goto install
echo Removing the old .venv folder (it was made with the wrong Python version)...
rmdir /s /q .venv

:makevenv
echo Creating a private Python environment in the .venv folder...
%PYCMD% -m venv .venv
if not exist .venv\Scripts\python.exe goto venvfail

:install
echo.
echo Installing the main libraries...
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install opencv-python numpy pandas matplotlib yt-dlp imageio-ffmpeg
.venv\Scripts\python -c "import cv2, numpy, pandas, matplotlib, yt_dlp, imageio_ffmpeg"
if errorlevel 1 goto corefail
echo.
echo Main libraries OK. Installing Jupyter Notebook...
.venv\Scripts\python -m pip install notebook
.venv\Scripts\python -c "import notebook" >nul 2>nul
if errorlevel 1 goto nbfail
echo.
echo ==========================================================
echo  SUCCESS: everything is installed.
echo  Next: double-click 2_practice.bat
echo ==========================================================
echo.
pause
exit /b 0

rem ---------------------------------------------------------------
:findpython
set "PYCMD="
for %%V in (3.13 3.12 3.11) do (
  if not defined PYCMD (
    py -%%V -c "import sys" >nul 2>nul && set "PYCMD=py -%%V"
  )
)
if defined PYCMD exit /b 0
for %%V in (3.13 3.12 3.11) do (
  if not defined PYCMD (
    py -V:%%V -c "import sys" >nul 2>nul && set "PYCMD=py -V:%%V"
  )
)
exit /b 0

:nopython
echo  Python was not found.
echo  Install Python 3.13 from python.org first - see START_HERE.txt, Step 1.
echo.
pause
exit /b 1

:need313
echo.
echo  Could not find or install Python 3.13 automatically.
echo  Please install it by hand:
echo    1. Open https://www.python.org/downloads/windows/
echo    2. Find "Python 3.13.x" and click "Windows installer (64-bit)"
echo    3. Run it, tick "Add python.exe to PATH", click Install Now
echo    4. Then double-click this 1_setup.bat again.
echo  Keep the other Python too, they can live side by side.
echo.
pause
exit /b 1

:venvfail
echo.
echo  Could not create the .venv folder. Take a screenshot and send it to Claude.
pause
exit /b 1

:corefail
echo.
echo  The main libraries did not install. Scroll up, take a screenshot of the
echo  first red error, and send it to Claude.
pause
exit /b 1

:nbfail
echo.
echo  The main tools ARE installed, so 2_practice.bat and 4_label_clip.bat will work.
echo  Only Jupyter Notebook failed. Take a screenshot and send it to Claude.
pause
exit /b 1
