# LoRA Studio Architecture (v0.2.0)

This document outlines the multi-modal architecture of LoRA Studio for developers and contributors.

---

## Module Layout

```text
Lora Trainer/
├── lora_studio/
│   ├── __init__.py          # App metadata & version (0.2.0)
│   ├── __main__.py          # `python -m lora_studio` entry point
│   ├── app.py               # QApplication bootstrap, Fusion theme, icon
│   ├── core/
│   │   ├── presets.py       # Modality (Image/Text/Voice), 9 ModelFamilies, 27 PresetHyperparams, VRAM fit
│   │   ├── config.py        # Multi-modal TrainingConfig, JSON persistence, validation, FIELD_EXPLANATIONS
│   │   ├── dataset.py       # Image folder scanner, .txt caption editor, starter captions, trigger-word helpers
│   │   ├── text_dataset.py  # Text JSONL/JSON/CSV loader (Alpaca/ChatML/prompt-response), editor, starter creator
│   │   ├── voice_dataset.py # Audio clip scanner (.wav stdlib + soundfile), transcript editor, metadata.csv export
│   │   ├── system_info.py   # Live NVIDIA GPU telemetry via nvidia-smi + modality-aware dependency inspection
│   │   └── trainer.py       # Multi-modal PEFT LoRA engine (Diffusers, CausalLM/QLoRA, Whisper, SpeechT5, Orpheus) + Dry-Run
│   └── ui/
│       ├── theme.py         # Dark studio Qt stylesheet & palette tokens
│       ├── widgets.py       # SelectableCard, MetricCard, native QPainter LossChartWidget, FolderDropZone
│       ├── main_window.py   # Sidebar-navigated MainWindow with dynamic Active Mode pill
│       └── pages/
│           ├── setup_page.py    # Step 1: Modality, Model & Guided Preset cards + GPU fit banner
│           ├── dataset_page.py  # Step 2: Stacked Image / Text / Voice dataset studios
│           ├── settings_page.py # Step 3: Context-aware project & collapsible advanced settings
│           ├── train_page.py    # Step 4: Multi-modal preflight, QProcess runner, live chart, GPU monitor
│           └── guide_page.py    # Learn & Setup: Engine status, 1-click installer, Multi-Modal Field Guide
├── scripts/
│   └── run_trainer_cli.py   # Isolated subprocess worker invoked by the GUI
└── tests/                   # 18 automated tests across core, datasets, subprocess dry-run, and GUI
```

---

## Key Engineering Decisions

### 1. Isolated Subprocess Execution (`QProcess` + JSON-Line Protocol)
All heavy ML imports (`torch`, `diffusers`, `transformers`, `peft`, `bitsandbytes`) happen exclusively inside `scripts/run_trainer_cli.py`, spawned as a child process by `TrainPage`.
- **Fast startup:** The desktop GUI opens instantaneously even before ML packages are installed.
- **100% GPU VRAM cleanup:** When a run finishes or is stopped, OS process exit guarantees complete CUDA memory release.
- **Unified telemetry:** Image, Text, and Voice engines all emit the exact same `__LORA_EVENT__:` JSON-line events (`stage`, `progress`, `checkpoint`, `log`, `completed`, `cancelled`, `error`), so the GUI dashboard works identically across every modality.

### 2. Modality-Driven UI Adaptation
`TrainingConfig.modality` (`image`, `text`, `voice`) serves as the single source of truth:
- **Step 1** dynamically rebuilds the Base Model row for the chosen modality.
- **Step 2** switches its internal `QStackedWidget` between the Image Gallery, Text JSONL Editor, and Voice Audio Studio.
- **Step 3** shows only modality-relevant inputs (e.g., Trigger Word & Resolution for Image; System Prompt, Max Seq Length & 4-Bit QLoRA for Text; Speaker Label, Sample Rate & Max Clip Length for Voice).
- **Step 4** runs modality-specific dataset validation and package readiness checks.
