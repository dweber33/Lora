# Changelog

All notable changes to **LoRA Studio** are documented in this file.

## [0.2.0] — 2026-12-10

### Added
- **Multi-Modal LoRA Support (Image, Text / LLM, and Voice / Audio)** in one unified native desktop workflow:
  - **Step 1 Modality Switcher:** Choose between **Image LoRA** (SD 1.5, SDXL, Flux.1), **Text / LLM LoRA** (Qwen 2.5 3B, Llama 3.2 3B, Qwen 2.5 7B QLoRA), and **Voice / Audio LoRA** (Whisper Small, SpeechT5 TTS, Orpheus 3B) — 27 curated presets total.
  - **Text / LLM Dataset Studio (`lora_studio/core/text_dataset.py`):** Load and edit `.jsonl`, `.json`, and `.csv` datasets (supports `prompt`/`response`, `instruction`/`output`, and OpenAI `messages` formats), 1-click starter `.jsonl` template creator, inline Prompt → Response editor, and token-length readiness checks.
  - **Voice / Audio Dataset Studio (`lora_studio/core/voice_dataset.py`):** Drag-and-drop audio clip manager supporting `.wav`, `.flac`, `.mp3`, `.ogg`, automatic duration/sample-rate inspection, inline transcript editor, `metadata.csv` import & export, and clip-length checks.
  - **Real Text / LLM LoRA & 4-Bit QLoRA Engine:** Response-masked Causal LM training with `AutoModelForCausalLM`, PEFT `LoraConfig`, optional `bitsandbytes` 4-bit NF4 QLoRA, gradient checkpointing, and standard Hugging Face PEFT adapter saving.
  - **Real Voice / Audio LoRA Engine:** PEFT LoRA fine-tuning for **Whisper** (`WhisperForConditionalGeneration`), **SpeechT5 TTS** (`SpeechT5ForTextToSpeech`), and **Orpheus 3B**, including automatic mono WAV resampling without requiring external FFmpeg binaries.
  - **Context-Aware Step 3 Settings & Sidebar Active Mode Pill:** Dynamically adapts visible settings and navigation labels to match the selected modality.
  - Expanded test suite to **18 passing tests** covering Image, Text, and Voice datasets, all 27 presets, multi-modal subprocess dry-run, and GUI synchronization.

## [0.1.0] — 2026-12-10

### Added
- Native desktop GUI built with **PySide6 (Qt 6)** and a modern dark studio theme.
- Guided 4-step workflow for Image LoRA training (SD 1.5, SDXL 1.0, Flux.1) with Beginner / Balanced / High Quality presets and automatic NVIDIA GPU VRAM fit banner.
- Built-in Image Dataset & Caption Manager with drag-and-drop folder picker, inline caption editor, auto-caption helper, and dataset readiness checklist.
- Isolated subprocess training engine (`scripts/run_trainer_cli.py`), native `QPainter` live Loss Chart, live GPU telemetry, Practice / Dry-Run mode, and 1-click Windows launchers (`Launch_LoRA_Studio.bat`, `Setup_Training_Engine.bat`).
