# LoRA Studio

**A native, beginner-friendly desktop application for training Image, Text (LLM), and Voice / Audio LoRAs.**

LoRA Studio replaces cryptic command-line scripts and scattered config files with a **project-based native desktop studio** — opening directly into your **`Projects & Stats`** hub, followed by a guided 5-step workflow (**Project & Preset** → **Dataset & Labels** → **Tuning & Advanced** → **Train & Monitor** → **Try Your LoRA**) with hardware-aware presets and plain-English explanations for every setting.

![Projects & Stats — Default Landing Hub](docs/screenshots/08_projects_and_stats.png)

---

## Project-Based Workflow

1. **`Projects & Stats` (Default Landing Hub):** Launch into an overview of all your projects, completed runs, saved dataset/voice recording sessions, and local disk storage. Click **`+ New LoRA Project`** to start fresh, **`Resume in Builder →`** on any in-progress recording/captioning session, or **`Resume / Edit`** / **`Try LoRA →`** directly on any past run card.
2. **`1. Project & Preset`:** Name your **LoRA Project** right at the top — automatically syncing that name as the default folder, trigger word (`ohwx_<name>`), speaker label, and JSONL filename in Step 2's Guided Dataset Builder and Step 4 outputs — then pick Image, Text (LLM), or Voice/Audio, your base model, and a hardware-checked preset.
3. **`2. Dataset & Labels`:** Drop in photos, text pairs, or voice clips — or launch the **✨ Guided Dataset Builder** (Per-Photo Coach, Text Flashcards, or Built-In Voice Recording Coach) pre-configured with your project name.
4. **`3. Tuning & Advanced`:** Optionally customize your Base Model checkpoint, Output Folder, Hugging Face token, Checkpoint Preview Prompts, Save/Load Profile, or expand **Advanced Hyperparameters**.
5. **`4. Train & Monitor`:** Watch live loss charts, VRAM telemetry, progress & ETA in an isolated worker (`Stop & Save` supported, 100% VRAM released on exit).
6. **`5. Try Your LoRA`:** Compare **Base Model vs With Your LoRA** side-by-side with a strength slider right inside the app.

---

## Supported Modalities & Models

| Modality | Built-in Models | Dataset Format | Output Adapter |
| :--- | :--- | :--- | :--- |
| **Image LoRA** | Stable Diffusion 1.5, SDXL 1.0, Flux.1 | Folder of photos + `.txt` captions | `.safetensors` for ComfyUI, A1111, Forge, Diffusers |
| **Text / LLM LoRA** | Qwen 2.5 (3B / 7B QLoRA), Llama 3.2 (3B) | `.jsonl`, `.json`, or `.csv` Prompt → Response pairs | PEFT LoRA adapter (`adapter_model.safetensors`) for Transformers, vLLM, Ollama, LM Studio |
| **Voice / Audio LoRA** | Whisper Small, Whisper Medium, SpeechT5 TTS | Folder of short `.wav`/`.flac`/`.mp3` clips + `.txt` or `metadata.csv` | PEFT Voice/Audio adapter + saved `speaker_embedding.pt` (TTS) |

---

## Highlights

- **Native Desktop GUI (PySide6 / Qt 6)** — Fast startup, zero browser tabs, native file dialogs, and drag-and-drop folders.
- **27 Guided Presets (9 Models × 3 Tiers)** — Pick **Beginner (Fast & Safe)**, **Balanced**, or **High Quality** for any Image, Text, or Voice model.
- **Automatic GPU & VRAM Fit Check** — Reads your NVIDIA GPU telemetry (e.g., RTX 5070 Ti 16 GB) and checks whether your chosen recipe fits comfortably in VRAM.
- **✨ Guided Dataset Builder (Novice Coach)** — Click **✨ Guided Dataset Builder** on Step 2 to pick your goal (*Person/Face*, *Pet*, *Product/Object*, *Art Style*, *Writing Voice*, *Domain Q&A*, *Structured Assistant*, *Whisper Dictation*, or *SpeechT5 Voice*), follow a concrete **Shot-by-Shot Guide**, **Golden Rules of Captioning & Variety**, and **Good vs. Weak Caption** examples (while keeping your Step 1 model selection intact), then prepare your dataset:
  - **Interactive Per-Photo Coach (Images):** Step through imported photos one by one with a live **Coverage Progress** bar (Close-ups / Waist-up / Full-body / Side Profile), assign per-photo shot categories, build unique captions with clickable chips + unedited fallback, preview the live **square crop overlay** with **Top-Weighted (Portraits) / Center / Bottom** alignment so heads never get cut off, and catch blurry, dark, low-res (`<768px`), duplicate, or tall-portrait photos automatically.
  - **Text Flashcard Coach:** Walks you one question at a time in plain English and exports a clean `.jsonl` file.
  - **Built-In Voice Recording Coach & Teleprompter (No Audacity Needed):** Organizes 80 phonetically balanced sentences across 5 explicit categories (*Phonetically Balanced Core*, *Questions & Rising Intonation*, *Natural Pauses/Lists*, *Numbers/Dates/Acronyms*, *Expressive Tone*), tracks live per-category progress & recorded minutes, and records directly from your chosen microphone with a live dBFS volume/clipping meter (`-18` to `-6 dBFS` ideal green zone, red clip alert, amber room-noise warning), Spacebar **Record / Stop**, **Play Back**, **Re-Record**, lossless native mic-rate mono 16-bit PCM WAV export with optional silence trim (`>0.25s`) & `-18 dBFS` RMS average-loudness matching, plus `RECORDING_SCRIPT.txt`, `.txt`, and `metadata.csv` generation.
- **Dedicated Dataset Studios for All 3 Modalities**
  - **Images:** Drag-and-drop gallery, inline `.txt` caption editor, one-click starter captions, batch trigger-word prepender, resolution & readiness checks.
  - **Text / LLM:** Built-in Prompt → Ideal Response editor, 1-click starter `.jsonl` template creator, OpenAI/Alpaca/CSV auto-parser, token-length checks.
  - **Voice / Audio:** Audio clip inspector (duration, sample rate, channels), inline transcript editor, `metadata.csv` import & export, clip-length checks.
- **Plain-English Explanations Everywhere** — Every setting includes a clear subtitle and `?` tooltip; Advanced Settings stay collapsed until needed and automatically show only controls relevant to your active modality.
- **Step 5 — Try Your LoRA Playground** — Test your trained Image (SD 1.5, SDXL, 4-bit NF4 Flux.1), Text (including 4-bit QLoRA 7B), or Voice (multi-language Whisper, SpeechT5) LoRA right inside LoRA Studio with auto-detected run `config.json` settings, deterministic **Base Model vs With Your LoRA** comparison, a **LoRA Strength slider**, **Cancel**, and GPU mutual-exclusion protection against concurrent training runs.
- **Project-First `Projects & Stats` Landing Hub & Resumable Builder Sessions** — Opens directly to your workspace hub with a prominent **`+ New LoRA Project`** action, 1-click **`Resume in Builder →`** cards for auto-saved Voice (`voice_session.json`), Image, and Text (`builder_session.json`) prep sessions, 1-click **`Resume / Edit`** & **`Try LoRA →`** buttons on side-by-side run comparison cards, best-loss highlights, and local disk storage breakdown (Outputs / Datasets / Hugging Face cache).
- **Isolated Packaged Worker (`python -m lora_studio.worker`) + Live Loss Curve** — Training runs in an isolated worker so stopping or finishing releases **100% of GPU VRAM**. Supports **Stop & Save**, live `tqdm` download progress streaming, Hugging Face tokens for gated models, and **Practice / Dry-Run Mode** for all three modalities.

---

## Screenshots

| Step 1 — Project Name, Model & Guided Preset | Step 3 — Tuning & Advanced Settings |
| :---: | :---: |
| ![Step 1 Project and Preset](docs/screenshots/01_model_and_preset.png) | ![Step 3 Tuning and Advanced](docs/screenshots/03_project_settings.png) |

| Step 2 (Image) — Images & Captions | Step 2 (Text / LLM) — Prompt → Response Studio |
| :---: | :---: |
| ![Image Dataset](docs/screenshots/02_dataset_and_captions.png) | ![Text Dataset](docs/screenshots/02b_text_dataset.png) |

| Step 2 (Voice) — Audio Clips & Transcripts | Step 4 — Live Training Monitor |
| :---: | :---: |
| ![Voice Dataset](docs/screenshots/02c_voice_dataset.png) | ![Train and Monitor](docs/screenshots/04_train_and_monitor.png) |

| Guided Builder — Shot-by-Shot Guide & Golden Rules | Guided Builder — Interactive Per-Photo Coach & Crop Preview |
| :---: | :---: |
| ![Guided Dataset Builder](docs/screenshots/06b_builder_coach.png) | ![Guided Builder Prepare](docs/screenshots/06c_builder_prepare.png) |

| Guided Builder — Voice Phonetic Script Plan | Guided Builder — Built-In Voice Recording Coach |
| :---: | :---: |
| ![Voice Phonetic Script Plan](docs/screenshots/06e_builder_voice_plan.png) | ![Built-In Voice Recording Coach](docs/screenshots/06d_builder_voice_teleprompter.png) |

| Step 5 — Try Your LoRA (Base vs LoRA) | Learn & Environment Setup |
| :---: | :---: |
| ![Try Your LoRA](docs/screenshots/07_try_your_lora.png) | ![Learn and Setup](docs/screenshots/05_learn_and_setup.png) |

---

## Quick Start (Windows)

### 1. Clone the repository
```bash
git clone https://github.com/dweber33/Lora.git
cd Lora
```

### 2. Launch the native GUI
Double-click **`Launch_LoRA_Studio.bat`** (automatically creates `.venv` and installs GUI packages on first launch), or run from PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\python.exe -m lora_studio
```

### 3. Install the GPU Training Engine (for real GPU training)
- **Inside the app:** Open **Learn & Setup** and click **Install / Update GPU Training Engine**.
- **One-click script:** Double-click **`Setup_Training_Engine.bat`** (installs PyTorch with NVIDIA CUDA `cu130` + `diffusers`, `peft`, `transformers`, `accelerate`, `safetensors`, `soundfile`).
- **Optional 4-bit QLoRA for 7B+ Text LLMs:** `.\.venv\Scripts\pip.exe install bitsandbytes`

> **How base models work (Download Once, Cached Locally):** Base models are **not** bundled with LoRA Studio. The first time you train with a Hugging Face model ID, it downloads automatically and caches locally in `%USERPROFILE%\.cache\huggingface\hub\`. Every run after that loads straight from disk with no re-download. You can also click **Local File…** on Step 3 to point directly to any `.safetensors` checkpoint you already have on disk.

> **Want to test all 3 modalities immediately?** Enable **Practice / Dry-Run Mode** on Step 4 to run a fast end-to-end simulation without downloading model weights.

---

## Using Your Trained LoRA

Outputs are saved in `outputs/<project_name>/` alongside `config.json` and `training_summary.json`:

- **Image LoRA (`.safetensors`):**
  - **ComfyUI:** Copy to `ComfyUI/models/loras/` and attach a **Load LoRA** node.
  - **Automatic1111 / Forge:** Copy to `models/Lora/` and use `<lora:<name>:0.8>` + your trigger word.
- **Text / LLM LoRA (PEFT adapter folder):**
  - Load directly with Hugging Face `PeftModel.from_pretrained(base_model, "outputs/<project_name>")`, serve via **vLLM** (`--lora-modules`), or merge & convert to GGUF for **Ollama / LM Studio**.
- **Voice / Audio LoRA (PEFT adapter folder):**
  - Load directly with `PeftModel.from_pretrained(...)` alongside the saved `WhisperProcessor` or `SpeechT5Processor` in the output folder.

---

## Documentation

- [Beginner's Guide (Image, Text & Voice)](docs/BEGINNER_GUIDE.md)
- [Guided Presets Reference (All 27 Recipes)](docs/PRESETS.md)
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Changelog](CHANGELOG.md)
- [Contributing](CONTRIBUTING.md)

---

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -v
```

Tests cover all 27 preset combinations, config persistence/validation, Image/Text/Voice dataset managers, isolated subprocess dry-run & cancellation for all 3 modalities, and offscreen PySide6 multi-modal GUI navigation.

---

## License

MIT License — see [LICENSE](LICENSE).
