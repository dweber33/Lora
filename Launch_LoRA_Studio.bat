@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [LoRA Studio] First-time setup: creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo Failed to create Python virtual environment. Please ensure Python 3.10+ is installed.
        pause
        exit /b 1
    )
    echo [LoRA Studio] Installing GUI dependencies...
    ".venv\Scripts\pip.exe" install -r requirements.txt
)

start "" ".venv\Scripts\pythonw.exe" -m lora_studio
endlocal
