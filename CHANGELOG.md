# Changelog

All notable changes to **LoRA Studio** are documented in this file.

## [0.4.0] — 2026-12-10

### Added
- **✨ Guided Dataset Builder Add-On (`lora_studio/core/dataset_builder.py`, `lora_studio/ui/dataset_builder_dialog.py`):**
  - Launched directly from **Step 2 → ✨ Guided Dataset Builder**, walking novices through 3 clear stages: **1. Choose Your Goal** → **2. Blueprint & Golden Rules** → **3. Build & Prepare Dataset**.
  - **9 Goal Blueprints** with interactive coverage checklists, plain-English Do / Avoid cards, and recommended model/preset suggestions:
    - *Image:* Person / Face / Character, Pet / Animal, Product / Object / Prop, Art Style / Aesthetic.
    - *Text / LLM:* Writing Voice & Tone, Domain Expert / Knowledge Q&A, Structured Format / Assistant.
    - *Voice / Audio:* Voice & Accent Recognition (Whisper), Custom Speaking Voice (SpeechT5 TTS).
  - **Image Auto-Preparation Pipeline:** Safe non-destructive copy of raw photos, EXIF phone rotation fix, optional smart resize (max 1536px), exact-duplicate and tiny-file filtering, 1-click safe trigger word generator (`ohwx_<name>`), and clickable starter caption tag chips.
  - **Text Flashcard Coach:** Generates topic/tone-tailored starter prompts and lets novices write ideal answers one card at a time, saving clean `.jsonl` files automatically.
  - **Voice Recording Workspace & On-Screen Teleprompter:** Generates phonetically diverse scripts woven with optional custom jargon, writes `RECORDING_SCRIPT.txt`, `metadata.csv`, and pre-matched `.txt` transcripts, and displays a crisp on-screen teleprompter.
  - Expanded automated test suite to **32 tests** (31 passed, 1 optional ML skipped).

## [0.3.1] — 2026-12-10

### Added
- **4-Bit NF4 Quantized Flux.1 LoRA Training for 12–16 GB GPUs:**
  - Implemented 3-stage low-VRAM Flux pipeline in `lora_studio/core/trainer.py`: (1) pre-cache VAE image latents and unload VAE, (2) pre-cache CLIP + 4-bit NF4 T5-XXL text embeddings and unload both encoders, (3) load `FluxTransformer2DModel` in 4-bit NF4 via `diffusers.BitsAndBytesConfig` (~7 GB weights vs ~24 GB in bf16) and export standard full-precision `.safetensors` LoRAs.
  - Enabled 4-Bit NF4 by default on Flux presets (~11.5–14.8 GB VRAM, fitting comfortably on 16 GB GPUs like the RTX 5070 Ti), with dynamic VRAM recalculation (`estimate_effective_vram_gb`) that accurately jumps back to 24–28 GB if 4-Bit NF4 is unchecked.

## [0.3.0] — 2026-12-10

### Fixed
- **Packaged Worker & In-App Installer:** Moved the worker inside the package as `lora_studio/worker.py` (launched via `sys.executable -m lora_studio.worker`) and centralized ML package specs in `lora_studio/core/dependencies.py`, fixing the `parents[2]` "Worker Missing" bug and broken wheel installs.
- **Stop Race Condition & Windows Termination:** Bound the 6-second fallback timer strictly to the stopped `QProcess` instance (never killing a subsequent run) and switched Windows fallback to `QProcess.kill()`.
- **Diffusers/ComfyUI/A1111 LoRA Key Export:** Image LoRAs now export through `convert_state_dict_to_diffusers(get_peft_model_state_dict(model))`, eliminating internal PEFT `.default.` key names.
- **Voice Models & SpeechT5 Speaker Persistence:** Removed non-audio text-only Orpheus training, added **Whisper Medium**, switched audio resampling to band-limited anti-aliased resampling (`torchaudio` → `scipy.signal.resample_poly` → windowed sinc), and saved reusable SpeechT5 speaker embeddings (`speaker_embedding.pt` + `.json`, using SpeechBrain x-vector when installed or deterministic SHA-256 fallback).
- **Honest VRAM & Hard QLoRA Guard:** Updated Flux presets to honest `24–28 GB` VRAM requirements while pre-caching text embeddings and unloading T5-XXL before GPU training; made `bitsandbytes` a hard preflight + runtime requirement whenever 4-bit QLoRA is enabled; switched SD 1.5 defaults to `bf16` with automatic `torch.amp.GradScaler("cuda")` whenever `fp16` is selected.
- **Data Handling Bugs:** Applied `ImageOps.exif_transpose` for portrait phone photos; fixed LJSpeech `metadata.csv` parsing when transcripts contain commas; preserved multi-turn chat conversations with per-assistant-turn `-100` label masking; dropped overlong prompts whose prompt alone exceeds `max_seq_length`; allocated unique per-run subfolders (`run_YYYYMMDD_HHMMSS`) so repeated runs never collide.
- **UI Responsiveness:** Replaced full-image thumbnail decoding on the UI thread with EXIF-aware `QImageReader.setScaledSize` + `mtime` cache and O(1) caption row updates; moved `nvidia-smi` polling off the UI thread and paused it whenever the Train page is hidden; debounced preflight refreshes; added live `\r` `tqdm` download progress streaming.

### Added
- **Stop & Save** button to finish the current step and persist LoRA weights before exiting.
- **Hugging Face Access Token** input on Step 3 (passed securely via `HF_TOKEN` environment variable, never persisted to `config.json`).
- **Checkpoint Preview Prompts (`sample_prompts`)** wired into Step 3 and Image training checkpoints.
- Unified shared `_run_training_loop(...)` eliminating duplicate loop code across Image, Text, and Voice trainers, plus self-contained Flux latent packing helpers (no private Diffusers methods) and upper-bounded dependency pins.
- Full numeric validation (`batch_size`, `gradient_accumulation_steps`, `lora_alpha`, `max_audio_seconds`, `save_every_n_epochs`) and CWD-independent default output folder (`~/LoRA_Studio_Outputs`).
- Expanded test suite to **27 tests** (including GUI Start-button click test, Stop-vs-Next-Run race test, EXIF rotation, multi-turn masking, LJSpeech commas, LoRA key export, and optional CPU PEFT roundtrip) plus **GitHub Actions CI on `windows-latest`** (`.github/workflows/ci.yml`).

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
