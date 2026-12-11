# LoRA Studio Architecture

This document outlines the structure of LoRA Studio for developers and contributors.

---

## Module Layout

```text
Lora Trainer/
├── lora_studio/
│   ├── __init__.py          # App name, version, repo metadata
│   ├── __main__.py          # `python -m lora_studio` launcher
│   ├── app.py               # QApplication bootstrap, Fusion theme, vector badge icon
│   ├── core/
│   │   ├── presets.py       # ModelFamily, QualityPreset, hyperparameter matrix, VRAM evaluator
│   │   ├── config.py        # TrainingConfig dataclass, JSON persistence, validation, plain-English glossary
│   │   ├── dataset.py       # Image scanning, caption I/O, starter captions, trigger-word helpers, health checks
│   │   ├── system_info.py   # Live NVIDIA GPU telemetry via nvidia-smi + ML dependency checks
│   │   └── trainer.py       # Diffusers + PEFT LoRA training engine (SD 1.5, SDXL, Flux) + Dry-Run mode
│   └── ui/
│       ├── theme.py         # Modern dark studio Qt stylesheet and palette tokens
│       ├── widgets.py       # SelectableCard, MetricCard, native QPainter LossChartWidget, FolderDropZone
│       ├── main_window.py   # Sidebar-navigated MainWindow coordinating all 5 pages
│       └── pages/
│           ├── setup_page.py    # Step 1: Model & Preset cards + GPU fit banner
│           ├── dataset_page.py  # Step 2: Drag-and-drop dataset manager & inline caption editor
│           ├── settings_page.py # Step 3: Project basics + Save/Load + collapsible Advanced settings
│           ├── train_page.py    # Step 4: Preflight checks, QProcess runner, live chart, GPU monitor
│           └── guide_page.py    # Learn & Setup: Environment checker, 1-click installer, Field Guide
├── scripts/
│   └── run_trainer_cli.py   # Isolated training subprocess invoked by the GUI
└── tests/                   # Unit, subprocess, and offscreen PySide6 GUI smoke tests
```

---

## Design Decisions

### 1. Isolated Training Subprocess (`QProcess` + JSON-Line Protocol)
The GUI never imports PyTorch or allocates CUDA memory in the UI process. Instead, clicking **Start LoRA Training** serializes `TrainingConfig` to a temporary JSON file and launches `scripts/run_trainer_cli.py` via `QProcess`.

**Benefits:**
- **Instant GUI startup** — Launching the desktop app takes under a second even before PyTorch is installed.
- **100% VRAM release** — When training completes or is cancelled, the OS reclaims every byte of GPU memory as the worker process exits.
- **Crash isolation** — Out-of-memory errors or missing HF tokens never freeze or crash the GUI window.

### 2. Structured Live Event Stream
The worker emits newline-delimited JSON events prefixed with `__LORA_EVENT__:`:
- `stage` — High-level phase updates (loading model, training, saving `.safetensors`).
- `progress` — Step, total steps, epoch, loss, learning rate, and ETA seconds.
- `checkpoint` — Emitted whenever an intermediate epoch checkpoint is written.
- `log` — Human-readable informational lines.
- `completed` / `cancelled` / `error` — Terminal run states.

Non-prefixed stdout/stderr lines (e.g., Hugging Face download progress) pass straight through to the live log console.

### 3. Single Source of Truth for Plain-English Help
All setting labels, short helper captions, plain-English explanations, and tuning tips live in `FIELD_EXPLANATIONS` inside `lora_studio/core/config.py`, keeping UI labels and tooltips consistent across the application.
