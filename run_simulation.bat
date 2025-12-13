@echo off
echo [Run] Activating virtual environment...
if not exist "venv" (
    echo [Error] 'venv' not found. Please run setup_env.bat first.
    pause
    exit /b 1
)
call venv\Scripts\activate

echo [Run] Setting PYTHONPATH...
set PYTHONPATH=.

echo [Run] Starting Default Simulation (Dry Run) (src/main.py)...
python src\main.py

echo [Run] Simulation finished.

