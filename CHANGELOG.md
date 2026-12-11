# Changelog

All notable changes to **LoRA Studio** are documented in this file.

## [0.1.0] — 2026-12-10

### Added
- Native desktop GUI built with **PySide6 (Qt 6)** and a modern dark studio theme.
- **Step 1 — Model & Guided Presets:** Interactive cards for Stable Diffusion 1.5, SDXL 1.0, and Flux.1 paired with Beginner, Balanced, and High Quality presets plus automatic GPU VRAM fit recommendations.
- **Step 2 — Dataset & Captions:** Drag-and-drop folder picker, thumbnail browser, inline `.txt` caption editor, one-click starter caption generator, batch trigger-word prepender, and automatic dataset health checklist.
- **Step 3 — Project & Training Settings:** Save/load reusable JSON profiles, local checkpoint browser, and collapsible Advanced Settings where every control includes plain-English explanations and tooltips.
- **Step 4 — Train & Monitor:** Pre-flight validation banner, isolated subprocess trainer (`scripts/run_trainer_cli.py`), native `QPainter` live loss curve, live NVIDIA GPU VRAM/temperature monitor, Practice / Dry-Run mode, and safe cancellation.
- **Learn & Setup:** Hardware and ML package readiness inspector, built-in 1-click CUDA PyTorch + Diffusers/PEFT installer, and plain-English LoRA Field Guide.
- **Real LoRA Training Engine:** Supports SD 1.5, SDXL, and Flux.1 using Diffusers + PEFT with mixed precision (`bf16`/`fp16`), gradient checkpointing, gradient accumulation, cosine/linear/constant LR scheduling, intermediate checkpoints, and standard `.safetensors` export.
- Windows one-click launchers (`Launch_LoRA_Studio.bat` and `Setup_Training_Engine.bat`).
- Automated test suite (`pytest`) covering presets, configuration, dataset tools, subprocess dry-run & cancellation, and GUI smoke tests.
- Complete documentation (`README.md`, `docs/BEGINNER_GUIDE.md`, `docs/PRESETS.md`, `docs/ARCHITECTURE.md`).
