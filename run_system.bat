@echo off
title Kaithi-Drishyam Server Launcher
echo ===================================================
echo   Starting Kaithi-Drishyam Digitalization System
echo ===================================================
echo.
echo Starting Backend (FastAPI) on http://127.0.0.1:8000 ...
start "Kaithi Backend" cmd /k "python -m uvicorn kaithi_drishyam.api.main:app --host 127.0.0.1 --port 8000 --reload"

timeout /t 2 /nobreak >nul

echo Starting Frontend (Streamlit) on http://127.0.0.1:8501 ...
start "Kaithi Frontend" cmd /k "python -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1"

echo.
echo ===================================================
echo   System running!
echo   Frontend: http://127.0.0.1:8501
echo   Backend:  http://127.0.0.1:8000/docs
echo ===================================================
pause
