@echo off
cd /d "%~dp0"
python -m src.data.us_listed_universe -o universe\screened_universe.csv
pause
