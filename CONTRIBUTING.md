# Contributing to LoRA Studio

Contributions, bug reports, and ideas that make LoRA training even easier to understand are always welcome!

## Local Development Setup

```powershell
git clone https://github.com/dweber33/Lora.git
cd Lora
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt pytest
```

Launch the app locally:
```powershell
.\.venv\Scripts\python.exe -m lora_studio
```

## Running the Test Suite

```powershell
.\.venv\Scripts\pytest.exe -v
```

Please make sure all existing tests pass and add tests for any new core logic (presets, config validation, dataset helpers, or trainer event parsing).

## Guidelines

- Keep the UI approachable: every new setting should include an entry in `FIELD_EXPLANATIONS` (`lora_studio/core/config.py`) with a clear plain-English explanation.
- Keep heavy ML imports (`torch`, `diffusers`, `peft`) lazy/isolated inside `lora_studio/core/trainer.py` so the desktop GUI remains fast to open on any machine.
