@echo off
title Pothole Vision - Train and Build
cd /d "%~dp0"
echo ============================================================
echo   Pothole Vision: computer vision pothole detector
echo ============================================================
echo.
set "PY="
for /d %%D in ("%LOCALAPPDATA%\Python\pythoncore-3*") do if exist "%%D\python.exe" set "PY=%%D\python.exe"
if not defined PY for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do if exist "%%D\python.exe" set "PY=%%D\python.exe"
if not defined PY (where py >nul 2>nul && set "PY=py")
if not defined PY (echo Python was not found. Install it from python.org and try again. & pause & exit /b 1)
echo Using Python: %PY%
"%PY%" --version

if not exist ".venv\Scripts\python.exe" (
    echo.
    echo [setup] Creating virtual environment...
    "%PY%" -m venv .venv || (pause & exit /b 1)
)
set VPY=.venv\Scripts\python.exe
echo.
echo [setup] Installing packages (first run downloads PyTorch, a few minutes)...
%VPY% -m pip install --upgrade pip -q
%VPY% -m pip install -r requirements.txt > install_log.txt 2>&1
if errorlevel 1 (type install_log.txt & echo. & echo Package install failed - send the error above to Claude. & pause & exit /b 1)
echo Packages ready.
echo.
echo [tests]
%VPY% -m pytest -q
echo.
set PYTHONUNBUFFERED=1
set POLARS_SKIP_CPU_CHECK=1
%VPY% run_all.py %*
if errorlevel 1 (echo. & echo Something failed - the error is saved in error_log.txt. Tell Claude. & pause & exit /b 1)
echo.
echo ============================================================
echo   Done. The project page opened in your browser.
echo   reports\pothole_story.html
echo ============================================================
pause
