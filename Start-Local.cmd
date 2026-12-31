@echo off
setlocal
cd /d "%~dp0"
set "HF_HUB_OFFLINE=1"
set "VITE_API_BASE_URL=/api"
if exist "frontend\dist-local\index.html" goto serve
pushd frontend
node node_modules\vite\bin\vite.js build --outDir dist-local
if errorlevel 1 goto failed
popd
:serve
echo Keep this window open while using the detector.
".venv\Scripts\python.exe" -u run_local.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Could not start the detector. Please check the message above.
pause
exit /b 1
