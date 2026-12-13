@echo off
rem Movement Analysis: start the local app (if not running) and open it in the browser
cd /d "%~dp0"
netstat -ano | findstr ":8765" | findstr LISTENING >nul
if errorlevel 1 (
  start "Movement Analysis server (close this window to stop)" .venv\Scripts\python -m ma.app
  timeout /t 4 /nobreak >nul
)
start "" http://127.0.0.1:8765
