@echo off
REM Launch the AI-Multifunctional-RIS research application.
cd /d "%~dp0"
if exist .venv\Scripts\python.exe (
  .venv\Scripts\python.exe -m ris.application.main_window
) else (
  set PYTHONPATH=%~dp0src
  python -m ris.application.main_window
)
