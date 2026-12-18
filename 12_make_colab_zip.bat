@echo off
cd /d "%~dp0"
echo ==========================================================
echo  MAKE colab_upload.zip FOR TRAINING ON GOOGLE COLAB
echo ==========================================================
powershell -NoProfile -ExecutionPolicy Bypass -File tools\make_colab_zip.ps1
echo.
echo Next: open notebooks\04_train_v2_colab.ipynb in Google Colab and upload colab_upload.zip.
explorer /select,"%~dp0colab_upload.zip"
pause
