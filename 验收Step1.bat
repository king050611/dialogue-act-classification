@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" src\download_data.py --verify-only
pause
