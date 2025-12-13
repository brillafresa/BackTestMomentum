@echo off
echo [Run] Activating virtual environment...
if not exist "venv" (
    echo [Error] 'venv' not found. Please run setup_env.bat first.
    exit /b 1
)
call venv\Scripts\activate

echo [Run] Setting PYTHONPATH...
set PYTHONPATH=.

echo [Run] Starting Full Scale Simulation (src/main.py --full)...
python src\main.py --full

echo [Run] Simulation finished.
