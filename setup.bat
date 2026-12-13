@echo off
rem ======================================================================
rem  PneuNet demo app setup for Windows.
rem
rem  Installs the demo app's packages (app\requirements.txt) into your
rem  normal Python. Packages you already have are kept as they are and not
rem  downloaded again; only missing ones, or ones older than the app needs,
rem  are installed. Nothing is force-reinstalled or downgraded.
rem
rem  Double-click it, or run:   setup.bat         normal Python
rem                             setup.bat venv    use a private .venv
rem                                               folder instead
rem ======================================================================
setlocal EnableExtensions
cd /d "%~dp0"
title PneuNet demo app setup

set "ENVMODE=%~1"
if /i "%ENVMODE%"=="app" set "ENVMODE=%~2"
if "%ENVMODE%"=="" goto env_ok
if /i "%ENVMODE%"=="venv" goto env_ok
goto bad_arg
:env_ok

set "PYFILE=%~dp0.pneunet_python"
set "REQTMP=%~dp0.pneunet_requirements.tmp"
set "CK1=%~dp0.pneunet_check_before.tmp"
set "CK2=%~dp0.pneunet_check_after.tmp"

rem ---------- 1. Find Python 3.11+ ---------------------------------------
set "BASEPY="
call :try_python py -3
if not defined BASEPY call :try_python python
if not defined BASEPY call :try_python python3
if not defined BASEPY goto no_python

if /i "%ENVMODE%"=="venv" goto make_venv
%BASEPY% -c "import sys; print(sys.executable)" > "%PYFILE%"
set /p PY=<"%PYFILE%"
goto python_ready

:make_venv
set "PY=%~dp0.venv\Scripts\python.exe"
if exist "%PY%" goto python_ready
echo  Creating a private environment in .venv ...
%BASEPY% -m venv "%~dp0.venv"
if errorlevel 1 goto venv_fail
if not exist "%PY%" goto venv_fail

:python_ready
"%PY%" -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if errorlevel 1 goto no_python
"%PY%" -m pip --version >nul 2>nul
if errorlevel 1 goto no_pip
echo.
"%PY%" -c "import sys; print(' Python', sys.version.split()[0], 'at', sys.executable)"
> "%PYFILE%" echo %PY%

rem ---------- 2. Which ONNX Runtime? -------------------------------------
rem onnxruntime, onnxruntime-directml and onnxruntime-gpu all provide the same
rem "onnxruntime" module and clash if two are installed. Keep the one you have.
set "ORT=onnxruntime-directml>=1.20"
set "HAVE="
set "HAVE_DML="
set "HAVE_PLAIN="
"%PY%" -m pip show onnxruntime-directml >nul 2>nul
if not errorlevel 1 set "HAVE_DML=1"
if defined HAVE_DML set "HAVE=%HAVE% onnxruntime-directml"
"%PY%" -m pip show onnxruntime-gpu >nul 2>nul
if not errorlevel 1 set "HAVE=%HAVE% onnxruntime-gpu"
"%PY%" -m pip show onnxruntime >nul 2>nul
if not errorlevel 1 set "HAVE_PLAIN=1"
if defined HAVE_PLAIN set "HAVE=%HAVE% onnxruntime"
if not defined HAVE goto ort_ok
set "ORT="
echo  ONNX Runtime already installed:%HAVE% - kept as it is.
if defined HAVE_PLAIN if not defined HAVE_DML echo  [It runs the app on the CPU. For the GPU you would need onnxruntime-directml instead.]
if not defined HAVE_DML goto ort_ok
if not defined HAVE_PLAIN goto ort_ok
echo  WARNING: both onnxruntime and onnxruntime-directml are installed; they clash and the GPU
echo  may not be used. The app still runs on the CPU. To fix it, if nothing else needs plain onnxruntime:
echo     "%PY%" -m pip uninstall -y onnxruntime onnxruntime-directml
echo     "%PY%" -m pip install onnxruntime-directml
:ort_ok

rem Same for OpenCV: opencv-python, opencv-python-headless and the contrib builds all provide
rem the same "cv2" module. Keep the one you have; add opencv-python-headless only if there is none.
set "OCV=opencv-python-headless"
for %%O in (opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless) do (
  "%PY%" -m pip show %%O >nul 2>nul && set "OCV="
  "%PY%" -m pip show %%O >nul 2>nul && echo  OpenCV already installed: %%O - kept as it is.
)

rem ---------- 3. Install only what is missing ----------------------------
rem The app requirements without the ONNX Runtime and OpenCV lines; ORT and OCV are added separately.
findstr /v /i /c:"onnxruntime" /c:"opencv" "app\requirements.txt" > "%REQTMP%"

"%PY%" -m pip check > "%CK1%" 2>&1
echo.
echo  Installing what is missing [already installed packages are skipped] ...
if defined ORT >> "%REQTMP%" echo onnxruntime-directml^>=1.20
if defined OCV >> "%REQTMP%" echo opencv-python-headless
"%PY%" -m pip install --disable-pip-version-check -r "%REQTMP%"
if errorlevel 1 goto pip_fail

rem ---------- 4. Did the install break anything? ------------------------
"%PY%" -m pip check > "%CK2%" 2>&1
"%PY%" -c "import sys; r=lambda p: set(open(p, errors='replace').read().splitlines()); new=sorted(l for l in r(sys.argv[2]) - r(sys.argv[1]) if l.strip() and 'No broken' not in l); print('  pip check: no new conflicts.' if not new else '  WARNING: new package conflicts after this install:\n    ' + '\n    '.join(new)); print('  [Conflicts that were already there before are not listed.]' if not new and 'No broken' not in open(sys.argv[2], errors='replace').read() else '')" "%CK1%" "%CK2%"

rem ---------- 5. Check that it works ------------------------------------
echo.
"%PY%" app\check_setup.py
if errorlevel 1 goto check_fail

:done
echo.
echo  =====================================================================
echo   Setup finished.
echo     Demo app:   double-click app\run_local.bat   [app\run_share.bat for a public link]
echo  =====================================================================
set "RC=0"
goto end

rem ---------- errors ---------------------------------------------------
:bad_arg
echo  Unknown option. Use:  setup.bat   or   setup.bat venv   [private .venv folder]
set "RC=2"
goto end

:no_python
echo  No Python 3.11 or newer was found.
echo  Install Python 3.12 from https://www.python.org/downloads/
echo  and tick "Add python.exe to PATH" in the installer, then run setup.bat again.
set "RC=1"
goto end

:no_pip
echo  This Python has no pip. Run:  "%PY%" -m ensurepip --upgrade   then run setup.bat again.
set "RC=1"
goto end

:venv_fail
echo  Could not create the .venv folder. Check that the project folder is not read-only.
set "RC=1"
goto end

:pip_fail
echo  Installing the packages failed; see the messages above. Nothing that was already
echo  installed was removed. Check your internet connection and run setup.bat again.
echo  If your Python setup is unusual, try a private environment:  setup.bat venv
set "RC=1"
goto end

:check_fail
echo  The packages are installed, but the check failed; see the messages above.
set "RC=1"
goto end

rem ---------- helper: use %* if it is Python 3.11+ ---------------------
:try_python
%* -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" >nul 2>nul
if not errorlevel 1 set "BASEPY=%*"
exit /b 0

:end
del "%REQTMP%" "%CK1%" "%CK2%" >nul 2>nul
if "%~1"=="" pause
exit /b %RC%
