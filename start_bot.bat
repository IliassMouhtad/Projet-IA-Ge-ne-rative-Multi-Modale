@echo off
title MAINTiDOC — API FastAPI + Bot Telegram
echo ======================================================================
echo   Lancement de l'API FastAPI (8000) et du Bot Telegram (long-polling)
echo ======================================================================
cd /d "%~dp0"
call .\.venv\Scripts\activate.bat

start "MAINTiDOC FastAPI (8000)" cmd /k "python -m uvicorn src.api:app --host 127.0.0.1 --port 8000"
timeout /t 3 /nobreak > nul
start "MAINTiDOC Telegram Bot" cmd /k "python -m src.telegram_bot"

echo Services lances ! Ouvrez https://t.me/ai_agent_multiModale_bot sur votre telephone.
pause

