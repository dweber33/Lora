# LoRA Studio

**A native, beginner-friendly desktop application for training Image, Text (LLM), and Voice / Audio LoRAs.**

LoRA Studio replaces cryptic command-line scripts and scattered config files with a **project-based native desktop studio** — opening directly into your **`Projects & Stats`** hub, followed by a guided 5-step workflow (**Project & Preset** → **Dataset & Labels** → **Tuning & Advanced** → **Train & Monitor** → **Try Your LoRA**) with hardware-aware presets and plain-English explanations for every setting.

![Projects & Stats — Default Landing Hub](docs/screenshots/08_projects_and_stats.png)

---

## Project-Based Workflow

1. **`Projects & LoRAs` (Default Landing Hub):** Leads with visual **"Your LoRAs"** cards (sample preview thumbnail, trigger word, best loss, and 1-click **`Try →`**, **`Export…`**, **`Retrain`** actions), auto-saved dataset/voice sessions (`Resume in Builder →`), run comparison, and Recycle Bin deletion (`send2trash`). Remembers your active `project.json` and automatically reopens your last project on launch.
2. **`1. Project & Preset`:** Compact, above-the-fold setup with upfront **LoRA Name** (auto-synced to Dataset Builder defaults and outputs), GPU-aware auto-selected model/preset, and expandable card details.
3. **`2. Dataset & Labels`:** Drop in photos, text pairs, or voice clips — or launch the **✨ Guided Dataset Builder** (Per-Photo Coach, Text Flashcards, or Built-In Voice Recording Coach) pre-configured with your project name.
4. **`3. Tuning & Advanced`:** Optionally customize your Base Model checkpoint, Output Folder, Hugging Face token, Checkpoint Preview Prompts, Save/Load Profile, or expand **Advanced Hyperparameters**.
5. **`4. Train & Monitor`:** Watch live loss charts, a **Live Checkpoint Preview Gallery** (clickable thumbnails as checkpoints render), VRAM telemetry, and training logs in an isolated background process (`Stop & Save` supported, 100% VRAM released on exit).
6. **`5. Evaluate & Export`:** Inspect automatic **next-step training advice**, compare **Base vs LoRA** side-by-side or run an **Epoch × Strength Grid** across saved checkpoints, loop straight back to **Adjust Data** or **Tune & Retrain**, or **Export LoRA…** in 1 click (auto-detecting ComfyUI / A1111 / Forge folders, generating an Ollama `Modelfile`, or exporting a `use_my_voice.py` script).

---

## Supported Modalities & Models

| Modality | Built-in Models | Dataset Format | Output Adapter |
| :--- | :--- | :--- | :--- |
| **Image LoRA** | Stable Diffusion 1.5, SDXL 1.0, Flux.1 | Folder of photos + `.txt` captions | `.safetensors` for ComfyUI, A1111, Forge, Diffusers |
| **Text / LLM LoRA** | Qwen 2.5 (3B / 7B QLoRA), Llama 3.2 (3B) | `.jsonl`, `.json`, or `.csv` Prompt → Response pairs | PEFT LoRA adapter (`adapter_model.safetensors`) for Transformers, vLLM, Ollama, LM Studio |
| **Voice / Audio LoRA** | Orpheus 3B (24 kHz Studio Voice), SpeechT5 TTS, Whisper Small, Whisper Medium | Folder of short `.wav`/`.flac`/`.mp3` clips + `.txt` or `metadata.csv` | PEFT Voice/Audio adapter (24 kHz Orpheus SNAC, SpeechT5 + `speaker_embedding.pt`, or Whisper) |

---

## Highlights

- **Native Desktop GUI (PySide6 / Qt 6)** — Fast startup, zero browser tabs, native file dialogs, and drag-and-drop folders.
- **30 Guided Presets (10 Models × 3 Tiers)** — Pick **Beginner (Fast & Safe)**, **Balanced**, or **High Quality** for any Image, Text, or Voice model — including **Orpheus 3B** (24 kHz SNAC studio-grade voice cloning in 4-bit QLoRA with zero HF token required).
- **Automatic GPU & VRAM Fit Check** — Reads your NVIDIA GPU telemetry (e.g., RTX 5070 Ti 16 GB) and checks whether your chosen recipe fits comfortably in VRAM.
- **✨ Guided Dataset Builder (Novice Coach)** — Click **✨ Guided Dataset Builder** on Step 2 to pick your goal (*Person/Face*, *Pet*, *Product/Object*, *Art Style*, *Writing Voice*, *Domain Q&A*, *Structured Assistant*, *Whisper Dictation*, or *SpeechT5 Voice*), follow a concrete **Shot-by-Shot Guide**, **Golden Rules of Captioning & Variety**, and **Good vs. Weak Caption** examples (while keeping your Step 1 model selection intact), then prepare your dataset:
  - **Interactive Per-Photo Coach (Images):** Step through imported photos one by one with a live **Coverage Progress** bar (Close-ups / Waist-up / Full-body / Side Profile), assign per-photo shot categories, build unique captions with clickable chips + unedited fallback, preview the live **square crop overlay** with **Top-Weighted (Portraits) / Center / Bottom** alignment so heads never get cut off, and catch blurry, dark, low-res (`<768px`), duplicate, or tall-portrait photos automatically.
  - **Text Flashcard Coach:** Walks you one question at a time in plain English and exports a clean `.jsonl` file.
  - **Built-In Voice Recording Coach, Teleprompter & 3 Dataset Tiers (No Audacity Needed):** Pick **Base** (~60 clips, ~6–8 min), **Medium — Expressive & Animated** (~200 clips, ~20–25 min: 60% Podcast Anchor + 40% natural energy, questions, playful pauses & Orpheus `<chuckle>`/`<laugh>`/`<sigh>`/`<gasp>` tags), or **Pro — Ultimate Voice Clone** (550–1,200 unique clips across multi-session auto-saves). Displays per-line **Delivery Cue** badges above the teleprompter, lets you **Upgrade Tier (+Append)** existing Base recordings without overwriting `clip_001.wav..clip_060.wav`, tracks live per-category progress & recorded minutes, records directly from your chosen microphone with a live dBFS volume/clipping meter (`-18` to `-6 dBFS` green zone), Spacebar **Record / Stop**, **Play Back**, **Re-Record**, lossless native mic-rate WAV export with optional silence trim & `-18 dBFS` RMS matching, plus smart Orpheus epoch scaling (`~60 → 6–8 ep`, `~200 → 4–5 ep`, `400+ → 2–3 ep`).
- **Dedicated Dataset Studios for All 3 Modalities**
  - **Images:** Drag-and-drop gallery, inline `.txt` caption editor, one-click starter captions, batch trigger-word prepender, resolution & readiness checks.
  - **Text / LLM:** Built-in Prompt → Ideal Response editor, 1-click starter `.jsonl` template creator, OpenAI/Alpaca/CSV auto-parser, token-length checks.
  - **Voice / Audio:** Audio clip inspector (duration, sample rate, channels), inline transcript editor, `metadata.csv` import & export, clip-length checks.
- **3-Depth Educational Architecture (`Simple` / `Why` / `Under the hood`) & Automatic Lab Notebooks** — Every setting and concept reads from a single 30-concept YAML library (with math, code links, and original paper citations), controlled by a global sidebar **Learning Depth** switch and tracked on `Learn & Setup` (`X of 30 concepts explored`). Includes interactive live **VRAM Breakdown**, **LoRA Anatomy ($W_0 + B \times A$)**, **LR Schedule Preview**, **Dataset Histograms**, **EMA-Smoothed + Hold-Out Validation Loss**, **OOM-Teaching Memory Bars**, and an automatic **`lab_notebook.html`** + **`lab_notebook.md`** generated for every run.
- **Plain-English Explanations Everywhere** — Every setting includes a clear subtitle and `?` tooltip; Advanced Settings stay collapsed until needed and automatically show only controls relevant to your active modality.
- **Step 5 — Evaluate & Export Loop** — Automatic next-step training advice (convergence / overfitting hints), deterministic **Base Model vs With Your LoRA** side-by-side comparison, an **Epoch × Strength Grid** across saved checkpoints, 1-click **Adjust Data** / **Tune & Retrain** loop buttons, and **1-Click Tool Export** (copies Image `.safetensors` + trigger cheat sheet straight into detected ComfyUI / A1111 / Forge folders, generates an Ollama `Modelfile` + model card for Text LoRAs, and exports `use_my_voice.py` for Voice LoRAs).
- **Persistent `ProjectState` (`project.json`) & Visual `Your LoRAs` Home Hub** — Saves each project's state with `schema_version` (`project.json`, `config.json`, `training_summary.json`), automatically reopens your last active project on launch, leads Home with visual **"Your LoRAs"** cards (sample thumbnail, trigger word, Try / Export / Retrain), preserves auto-saved Voice/Image/Text builder sessions, and sends deleted runs safely to the OS Recycle Bin (`send2trash`).
- **Live Checkpoint Preview Gallery & Isolated Background Training** — Displays generated checkpoint preview images right on Step 4 as training progresses (clickable full-size thumbnails) alongside a resizable loss chart & log splitter, **Stop & Save**, live `tqdm` download progress, and **Practice / Dry-Run Mode** for all three modalities.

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
