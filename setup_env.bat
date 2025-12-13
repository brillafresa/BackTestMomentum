@echo off
echo [Setup] Checking for virtual environment...

if not exist "venv" (
    echo [Setup] Creating virtual environment 'venv'...
    python -m venv venv
) else (
    echo [Setup] 'venv' already exists.
)

echo [Setup] Activating venv...
call venv\Scripts\activate

echo [Setup] Installing dependencies from requirements.txt...
pip install -r requirements.txt

echo [Setup] Done.

