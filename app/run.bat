@echo off
rem Starts the comparison app (Windows). Needs uv: https://docs.astral.sh/uv/
rem The first run downloads Python and the dependencies; later runs start right away.
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
    echo uv is not installed. Install it with this command in PowerShell:
    echo     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    echo then open a new terminal and run this script again.
    pause
    exit /b 1
)
set UV_PYTHON_PREFERENCE=only-managed
uv run python app\compare_app.py
if errorlevel 1 pause
