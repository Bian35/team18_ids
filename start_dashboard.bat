@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run setup.ps1 or follow README.md to install the environment first.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" app.py
pause

