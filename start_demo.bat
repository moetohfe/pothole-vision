@echo off
title Pothole Vision - Live Demo
cd /d "%~dp0"
for /f "tokens=5" %%P in ('netstat -ano ^| findstr :8502 ^| findstr LISTENING') do taskkill /PID %%P /F >nul 2>nul
set POLARS_SKIP_CPU_CHECK=1
start "" /min powershell -NoProfile -Command "Start-Sleep -Seconds 10; Start-Process 'http://localhost:8502'"
.venv\Scripts\python.exe -m streamlit run app.py --server.port 8502 --server.headless true
pause
