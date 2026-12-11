@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [LoRA Studio] Creating virtual environment...
    python -m venv .venv
    ".venv\Scripts\pip.exe" install -r requirements.txt
)

echo.
echo [LoRA Studio] Installing PyTorch with NVIDIA CUDA support (cu130)...
".venv\Scripts\pip.exe" install torch torchvision --index-url https://download.pytorch.org/whl/cu130
if errorlevel 1 (
    echo.
    echo CUDA cu130 wheel failed; falling back to standard PyTorch install...
    ".venv\Scripts\pip.exe" install torch torchvision
)

echo.
echo [LoRA Studio] Installing Diffusers, PEFT, Transformers, Accelerate, and Safetensors...
".venv\Scripts\pip.exe" install -r requirements-ml.txt

echo.
echo [LoRA Studio] Training engine installation complete!
pause
endlocal
