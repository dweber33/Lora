# LoRA Studio

**A native, beginner-friendly desktop application for training image-generation LoRAs (Stable Diffusion 1.5, SDXL, and Flux.1).**

LoRA Studio replaces cryptic command-line flags and scattered config files with a guided 4-step native desktop workflow, hardware-aware presets, plain-English explanations for every setting, a visual dataset & caption editor, and a live training monitor.

![Step 1 — Choose Model & Guided Preset](docs/screenshots/01_model_and_preset.png)

---

## Highlights

- **Native Desktop GUI (PySide6 / Qt 6)** — Runs directly on your computer with zero browser tabs, native file pickers, drag-and-drop folders, and instant startup.
- **Guided Model & Preset Cards** — Choose **Stable Diffusion 1.5**, **SDXL 1.0**, or **Flux.1**, then pick **Beginner (Fast & Safe)**, **Balanced**, or **High Quality**.
- **Automatic GPU & VRAM Fit Check** — Detects your NVIDIA GPU (e.g., RTX 5070 Ti) and tells you immediately whether your chosen model and preset fit comfortably in VRAM.
- **Plain-English Explanations Everywhere** — Every setting includes a clear subtitle and `?` tooltip explaining what it actually controls and how to tune it. Advanced settings stay neatly tucked away until you want them.
- **Built-in Dataset & Caption Helper** — Drag and drop an image folder, inspect thumbnails, edit `.txt` captions inline, auto-fill starter captions, prepend trigger words in one click, and run automatic dataset health checks.
- **Live Training Dashboard & Isolated GPU Runner** — Watch real-time progress, ETA, a native live loss curve, and live GPU VRAM/temperature telemetry. Training runs in an isolated subprocess so stopping or finishing releases **100% of GPU memory**.
- **Practice / Dry-Run Mode** — Test your entire workflow, dataset checks, and live charts in seconds without downloading multi-gigabyte model weights.
- **Standard `.safetensors` Outputs** — Produces LoRA files ready to drop directly into **ComfyUI**, **Automatic1111**, **SD Forge**, or **Diffusers**.

---

## Screenshots

| Step 2 — Dataset & Captions | Step 3 — Settings with Plain-English Help |
| :---: | :---: |
| ![Dataset and Captions](docs/screenshots/02_dataset_and_captions.png) | ![Project Settings](docs/screenshots/03_project_settings.png) |

| Step 4 — Live Training Monitor | Learn & Environment Setup |
| :---: | :---: |
| ![Train and Monitor](docs/screenshots/04_train_and_monitor.png) | ![Learn and Setup](docs/screenshots/05_learn_and_setup.png) |

---

## Quick Start (Windows)

### 1. Clone the repository
```bash
git clone https://github.com/dweber33/Lora.git
cd Lora
```

### 2. Launch the native GUI
Double-click **`Launch_LoRA_Studio.bat`** (it automatically creates `.venv` and installs GUI dependencies on first run), or run from PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m lora_studio
```

### 3. Install the GPU Training Engine (for real LoRA training)
You have two easy options:
- **Inside the app:** Open **Learn & Setup** and click **Install / Update GPU Training Engine**.
- **One-click script:** Double-click **`Setup_Training_Engine.bat`** (installs PyTorch with NVIDIA CUDA + `diffusers`, `peft`, `transformers`, `accelerate`, and `safetensors`).

> **Want to try the app before downloading ML packages?** Enable **Practice / Dry-Run Mode** on Step 4 to run a fast end-to-end simulation on your dataset folder.

---

## Guided 4-Step Workflow

1. **Model & Preset** — Pick SD 1.5, SDXL, or Flux.1 and choose Beginner, Balanced, or High Quality. Review the automatic GPU VRAM fit banner.
2. **Dataset & Captions** — Drag and drop a folder of 10–30 sharp images, set your Trigger Word, auto-fill or customize `.txt` captions, and verify the Dataset Readiness Checklist.
3. **Project Settings** — Name your LoRA, confirm your output folder, save/load reusable JSON profiles, and optionally expand **Advanced Settings**.
4. **Train & Monitor** — Start training, monitor the live Loss curve and GPU VRAM/temperature, and click **Open Output Folder** when your `.safetensors` LoRA is ready.

---

## Using Your Trained LoRA

When training finishes, open your project's output folder (`outputs/<project_name>/`):
- **ComfyUI:** Copy `<project_name>.safetensors` to `ComfyUI/models/loras/` and attach a **Load LoRA** node.
- **Automatic1111 / Forge:** Copy `<project_name>.safetensors` to `models/Lora/` and add `<lora:<project_name>:0.8>` plus your trigger word to your prompt.

---

## Documentation

- [Beginner's Guide to Training LoRAs](docs/BEGINNER_GUIDE.md) — Plain-English guide to datasets, captions, trigger words, loss curves, and avoiding overfitting.
- [Guided Presets Reference](docs/PRESETS.md) — Exact settings for every Model × Preset combination and VRAM requirements.
- [Architecture Overview](docs/ARCHITECTURE.md) — Codebase layout, subprocess training isolation, and live JSON event protocol.
- [Changelog](CHANGELOG.md) — Version history and release notes.
- [Contributing](CONTRIBUTING.md) — How to run tests and contribute improvements.

---

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

Tests verify preset matrices, config persistence and validation, dataset scanning and caption helpers, end-to-end subprocess dry-run training + cancellation, and offscreen PySide6 GUI navigation.

---

## License

MIT License — see [LICENSE](LICENSE).
