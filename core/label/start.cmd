@echo off
rem Click tool for gloves and joints: starts it (if it is not running) and opens the browser
cd /d "%~dp0..\.."
netstat -ano | findstr "127.0.0.1:8770" | findstr LISTENING >nul
if errorlevel 1 (
  .venv\Scripts\python -m core.label
) else (
  start "" http://127.0.0.1:8770
)
