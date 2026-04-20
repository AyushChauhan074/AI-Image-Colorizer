@echo off
echo Starting Backend Server...
if "%PORT%"=="" set PORT=5500
python -m uvicorn app:app --reload --host 0.0.0.0 --port %PORT%
