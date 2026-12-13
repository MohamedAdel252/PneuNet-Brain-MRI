@echo off
cd /d "%~dp0"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
if exist "..\.pneunet_python" set /p PY=<"..\.pneunet_python"
echo Starting the PneuNet demo...
"%PY%" app.py %*
pause
