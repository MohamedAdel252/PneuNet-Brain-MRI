@echo off
cd /d "%~dp0"
set "PY=python"
if exist "..\.venv\Scripts\python.exe" set "PY=%~dp0..\.venv\Scripts\python.exe"
if exist "..\.pneunet_python" set /p PY=<"..\.pneunet_python"
echo Starting the PneuNet demo with a public link.
echo Send your teammates the https://....gradio.live link shown below, and keep this window open while they use it.
"%PY%" app.py --share %*
pause
