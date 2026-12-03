@echo off
REM Start the API and the web interface in two windows. Double-click, or run: run_app.bat
REM Close both windows (or press Ctrl+C in each) to stop.
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
  echo The virtual environment .venv was not found. See docs\milestone_02_setup.md
  pause
  exit /b 1
)
start "EIP API" cmd /k ".venv\Scripts\activate.bat && python scripts\run_api.py"
echo Waiting 10 seconds for the API to start...
timeout /t 10 /nobreak >nul
start "EIP UI" cmd /k ".venv\Scripts\activate.bat && python scripts\run_ui.py"
