@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" app.py --camera 1 %*
pause
