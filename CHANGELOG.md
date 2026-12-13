# Changelog

All notable changes to **LoRA Studio** are documented in this file.

## [0.25.0] — 2026-12-13

### Added & Improved
- **Uniquely Named Checkpoints & Automatic "Best Overall" Identification (`trainer.py`, `export_tools.py`, `project_tracker.py`, `project_state.py`, `test_page.py`):**
  - Epoch checkpoints are now saved in globally unique, self-describing folders: `<project_slug>_<model_family>_<run_stamp>_ep<NN>` (while retaining 100% backward compatibility discovering/loading legacy `checkpoint_epoch_NN` folders).
  - At the end of every run, LoRA Studio automatically selects the **Best Overall Checkpoint** (lowest held-out `val_loss`, or lowest smoothed train loss), saves `best_epoch`, `best_val_loss`, `best_checkpoint_path`, and `best_checkpoint_export` in `training_summary.json`, creates a clearly named `BEST_<slug>_<model>_<stamp>_ep<NN>_val<score>/` copy in the run folder, and records the best checkpoint per project+model in `project.json` and on Projects & Stats cards.
  - Step 5 (**Evaluate & Export**) badges the winning checkpoint as `★ Best (Ep N • val X.XXXX)` and **auto-selects it by default** when loading a run (while still letting you switch freely to Final or any other epoch).
- **Clear Plain-English Audio Evaluation Cards & Standalone Save (`test_page.py`):**
  - Added clear plain-English descriptions and `?` hover tooltips to all 3 VoxCPM2 audio comparison cards (**Base + Ref — Zero-Shot**, **Trained LoRA Alone — No Ref**, and **Trained LoRA + Ref — Combined**) as well as the 2-way Orpheus/SpeechT5 cards.
  - Added a **`Save Clip As…`** button directly on the **Trained LoRA Alone** card so you can save your winning standalone take in one click.
- **Full Historical Run Logs (`trainer.py`, `lab_notebook.py`):**
  - Every timestamped training event (stage, step loss/LR/grad-norm, validation scores, checkpoints, warnings, Best Checkpoint selection) is saved to `training_log.txt` inside the run folder, embedded in a collapsible `<details>` block in `lab_notebook.html`, and appended as a fenced code block in `lab_notebook.md`.
- **4 ML Diagnostic Graphs in Step 4 & Lab Notebook + GPU VRAM Takeaway Fix (`widgets.py`, `train_page.py`, `lab_notebook.py`):**
  - Upgraded Step 4 (`Train & Monitor`) into a 4-tab live ML telemetry panel: **Loss & Validation** (with `Grad clips: N` and `| Grad clip` in legend + `★` best epoch marker), **Gradient Norm (`||g||₂`)** (with dashed red `max_grad_norm` ceiling line), **Learning Rate** (actual logged per-step curve), and **Epoch Summary** (paired Avg Train vs. Held-Out Val loss bars highlighting the `★ Best` epoch).
  - Upgraded `lab_notebook.html` with self-contained inline SVG charts for all 4 ML graphs + Best Checkpoint banner, and fixed the GPU Memory takeaway so runs with measured VRAM never say `"No NVIDIA GPU detected"`.

## [0.24.0] — 2026-12-13

### Added & Fixed (Milestone 1 — Data Safety, Project Identity & VoxCPM2 Accuracy)
- **Crash-Safe Atomic File I/O (`lora_studio/core/safe_io.py`, `config.py`, `project_state.py`, `dataset_builder.py`):**
  - All `project.json`, `app_state.json`, `config.json`, `voice_session.json`, `builder_session.json`, and recorded `.wav` files now write through `.tmp` + `fsync` + `os.replace` (keeping a `.bak` snapshot for JSON files) so crashes mid-save can never corrupt project state or recordings.
- **Autosave, Stable `project_id`, In-Place Rename & Active Project Sidebar Switcher (`project_state.py`, `main_window.py`):**
  - Added ~1s debounced autosave on `config_changed`, `dataset_changed`, `project_name_changed`, and `preset_applied`, plus automatic flush before `+ New LoRA Project`, opening another project, resuming a session, or closing the app — eliminating silent loss of edits.
  - Added stable `project_id` (UUID) and `project_folder` anchoring to `project.json` so renaming a project updates `project.json` in place instead of spawning duplicate folders and stranding older runs.
  - Added an **Active Project** card at the top of the sidebar showing the project name, a **Recent Projects Switcher dropdown** (`app_state.json` `recent_projects` + `+ New LoRA Project` + `Open Project File…`), model & dataset count, live **`Saved ✓` / `Saving…`** pill, and dynamic window title.
- **Untrained Projects List & Safe "Resume in Builder" (`project_tracker.py`, `projects_page.py`, `main_window.py`):**
  - `ProjectsPage` now discovers and displays EVERY saved `project.json` (including untrained 0-run draft projects) with 1-click **Open Project**, plus **Try** / **Export** when trained.
  - Clicking **Resume in Builder** on a recording session now detects which saved project owns that dataset and prompts (**Open owning project & Resume** / **Attach to current** / **Cancel**) instead of silently overwriting an unrelated open project's dataset.
- **Three VoxCPM2 Quality Fixes (`inference.py`, `test_page.py`, `trainer.py`):**
  - **Fair 3-Way Step 5 Comparison:** Passes the same `reference_wav_path` to BOTH Base (zero-shot) and Trained VoxCPM2, plus synthesizes a 3rd **Trained LoRA Alone (No Ref)** clip so you can compare zero-shot vs. pure LoRA vs. LoRA + reference side by side.
  - **Seeded Held-Out Validation:** Wraps `_voice_val_fn` in `torch.random.fork_rng()` with a fixed validation seed so epoch-to-epoch validation losses use identical diffusion noise.
  - **Capped Warmup (~10%):** Caps `lr_warmup_steps` at `min(requested, max(1, round(0.10 * total_steps)))` so short 60-clip runs don't spend most of training stuck in warmup.
- **Six Wording Fixes & Step 2 Layout Upgrade (`dataset_builder.py`, `presets.py`, `config.py`, `train_page.py`, `dataset_page.py`):**
  - Updated `voice_tts` blueprint wording for VoxCPM2 48 kHz / 300 clips / `-18 dBFS RMS` leveling; fixed `Medium (120–349 clips)` label; subtracted the 10% validation split in Step 4's step estimate; scaled Step 4's VoxCPM2 time hint dynamically with active clip count & epochs.
  - Collapsed Step 2's Voice drop zone once loaded, ensured the `Remove` button in **Included Voice Datasets** is never clipped, expanded the transcript box, and added a built-in **Waveform + ▶ Play Clip** preview directly inside Step 2's clip inspector.
  - Added regression tests in `tests/test_projects_and_sessions.py` (**124 total tests passing**).

## [0.23.1] — 2026-12-13

### Fixed
- **Voice Builder Tab 2 Folder-Switching & Open-Time Session Sync (`dataset_builder.py`, `dataset_builder_dialog.py`, `dataset_page.py`):**
  - Fixed the one-way folder trap in `select_voice_script_pack()` & `suggest_voice_dataset_dir()`: switching `Studio Classic` → `Everyday Easy` (`DanielVoice_easy`) and back to `Studio Classic` now switches cleanly back to `DanielVoice` and immediately resumes the existing session (restoring recorded clip counts, clip target, and `Studio Classic` badge).
  - Opening the Guided Dataset Builder on an existing Voice dataset folder (passed via `initial_dataset_dir` from Step 2 or inferred from `project_name`) now automatically syncs Tab 2's selected Script Style card, clip target, Expressive Tags checkbox, and Tab 3's pack badge from the existing `voice_session.json` (defaulting legacy sessions safely to `Studio Classic`).
  - Added a color-coded **Target Folder** status line right below the Script Style cards on Tab 2 clearly showing whether the chosen folder is **Resuming an existing session** (emerald), creating a **New sibling folder** that protects existing clips from the other pack (sky blue), or starting fresh.
- **Classic Clip Count When Expressive Tags Unchecked (`voice_script_packs.py`):**
  - Fixed `Studio Classic` clamping `300 clips` down to `240` when `Include expressive cue tags` was unchecked — selecting `300`, `550`, or `1,000` clips on Classic without tags now pulls from the full non-tagged corpus and hits the exact requested count with zero `<tag>` markers.
- **Pack-Unique Clip Filenames (`dataset_builder.py`):**
  - Preserved existing `Studio Classic` filenames untouched (`<slug>_001.wav`, e.g. `danielvoice_001.wav`) while prefixing new `Everyday Easy` workspaces with `<slug>_easy_001.wav` (e.g. `danielvoice_easy_001.wav` + matching `.txt` and `metadata.csv` entries) so clips from both packs are always visually distinguishable and never collide even if manually copied together.
  - Added full regression coverage in `tests/test_everyday_easy_and_multidataset.py` (**121 total tests passing**).

## [0.23.0] — 2026-12-13

### Added
- **New 1,000-Line `"Everyday Easy"` (5th-Grade Reading Level) Voice Script Pack (`lora_studio/core/voice_script_easy.py`, `voice_script_packs.py`, `dataset_builder.py`):**
  - Added 1,005 completely unique, natural everyday conversational sentences (~12–22 words, zero jargon, zero tongue-twisters, zero duplicates, full 8/8 English sound-group coverage) plus a separate optional pool of 65 easy expressive-tag lines (`<laugh>`, `<chuckle>`, `<sigh>`, `<gasp>`) ONLY mixed in when Expressive Cue Tags are enabled.
  - Preserved the original 1,000-line script 100% untouched as **`Studio Classic (Original)`** (`pack_id="classic"`), defaulting legacy `voice_session.json` files safely to `classic` + `include_expressive_tags=True` so existing datasets never shift.
  - Persisted `script_pack_id` and `include_expressive_tags` in `voice_session.json` and added smart side-by-side folder suggestions (`<project>_easy` vs `<project>_classic`) when switching packs over an already-recorded folder.
- **Redesigned Guided Voice Builder Tab 2 (`"2. Plan & Script Setup"`) (`dataset_builder_dialog.py`):**
  - Streamlined Tab 2 around 3 visual choices: (1) a clickable **Clip Recommendations Table** (`60` Quick Test, `150` Starter, `300` Balanced, `550` Pro Studio, `1,000` Master Archive) + custom clip target spinbox (`10–1,000`), (2) **Script Style** selector cards (`Everyday Easy` vs. `Studio Classic`), and (3) **Expressive Cue Tags** checkbox that auto-defaults from the active model (`True` for Orpheus 3B; `False` for VoxCPM2, SpeechT5, and Whisper).
- **Multi-Dataset Voice Folder Support (`config.py`, `voice_dataset.py`, `trainer.py`, `lab_notebook.py`, `dataset_page.py`, `train_page.py`, `test_page.py`):**
  - Added backward-compatible `extra_voice_dataset_dirs` and `disabled_voice_dataset_dirs` to `TrainingConfig` so users can train on a single folder or combine multiple voice datasets (e.g., Studio Classic + Everyday Easy) seamlessly.
  - Added the **"Included Voice Datasets"** panel in Step 2 with **`+ Add Dataset Folder…`**, per-folder enable/disable checkboxes, per-folder clip counts & duration, and `Remove` for extra folders.
  - Added collision-safe `clip_key` (`<folder>/<filename>`) provenance so identically named clips across folders never collide in manual exclusion or filtering, and wired combined folders cleanly through Step 4 preflight, `trainer.py`, VoxCPM2 reference clip auto-pick, `training_summary.json`, and `lab_notebook.md` / `.html`.
  - Added `tests/test_everyday_easy_and_multidataset.py` (**119 total tests passing**).

## [0.22.0] — 2026-12-13

### Added
- **"Record Once, Adapt per Model" Non-Destructive Voice Dataset Filters (`voice_dataset.py`, `config.py`, `trainer.py`, `dataset_page.py`, `train_page.py`, `lab_notebook.py`):**
  - Added backward-compatible voice filter settings to `TrainingConfig`: **Expressive Tags** (`"auto"` | `"include"` | `"exclude"`), **Min Sample Rate** (`0` / `24000` / `48000` Hz), **Excluded Categories** (from `voice_session.json`), and **Manual Per-Clip Exclusion** checkboxes — never deleting or modifying any `.wav` or `.txt` files on disk.
  - In **`Auto`** mode, **Orpheus 3B** keeps `<gasp>`/`<laugh>`/`<sigh>`/`<chuckle>` clips intact, while **VoxCPM2**, **SpeechT5**, and **Whisper** automatically exclude tagged clips so unexplained vocalizations aren't trained against stripped text.
  - Added a clean **Dataset Filter Bar** on Step 2 with live active vs. excluded counts/reasons, dimmed excluded rows with reason badges (`Expressive tag`, `< 48 kHz`, `Category`, `Manual`), per-clip checkboxes, and **Reset to Model Default**.
  - Wired Step 4 preflight, step estimation, `trainer.py` train/val loading, `training_summary.json`, and `lab_notebook.md` / `lab_notebook.html` to use and record the exact same filtered clip list.
- **Guided Voice Recorder Expressive Tag Badge (`dataset_builder_dialog.py`):**
  - Displays a subtle **`✨ Orpheus Expressive Tag`** pill on script lines containing non-verbal tags with a plain-English tooltip explaining model-aware handling.
- **Base-Voice Overlap Elimination (`inference.py`, `test_page.py`, `settings_page.py`):**
  - **VoxCPM2 Reference Voice Clip (.wav):** Step 5 now offers `Auto-pick cleanest 5–8s dataset clip`, `Choose custom .wav…`, or `None (Standalone LoRA)` and passes the chosen clip via `reference_wav_path` to `vox_model.generate(...)` so synthesis anchors onto your actual timbre instead of VoxCPM2's default narrator prior.
  - **Orpheus 3B Base Speaker Anchor Helper:** Step 3 now includes a quick-pick selector for Orpheus's built-in voice anchors (**Male:** `dan`, `leo`, `zac`; **Female:** `tara`, `leah`, `jess`, `mia`, `zoe`; or **Custom name**) with plain-English guidance.
  - Added `tests/test_voice_filters_and_anchors.py` (**113 total tests passing**).

## [0.21.0] — 2026-12-13

### Added
- **VoxCPM2 (`openbmb/VoxCPM2`) Native 48 kHz Voice LoRA Training, Evaluation & Export (`lora_studio/core/voxcpm_bridge.py`, `presets.py`, `trainer.py`, `inference.py`, `export_tools.py`, `project_tracker.py`, `system_info.py`, `setup_page.py`, `settings_page.py`, `train_page.py`, `test_page.py`):**
  - Added **VoxCPM2 (48 kHz Studio Voice Cloning)** as a first-class Voice model on Step 1 with **Beginner**, **Balanced**, and **High Quality** presets, LoRA anatomy / VRAM breakdown estimates, `48000 Hz` sample-rate support in Step 3, and smart dataset-size epoch scaling (~60 / ~200 / 400+ clips).
  - **16 GB GPU-Friendly Real LoRA Training:** Pre-encodes all training & validation clips once through VoxCPM2's **AudioVAE V2**, offloads the frozen AudioVAE to CPU, drops unused inference KV caches, casts frozen base weights to `bf16` while keeping LoRA weights in `fp32`, and enables non-reentrant gradient checkpointing on VoxCPM2's MiniCPM LM blocks so the 2B model fits comfortably in ~10–13 GB VRAM (ideal for 16 GB GPUs like RTX 5070 Ti!). Automatically strips any Orpheus `<gasp>`/`<chuckle>` tags so existing datasets train out of the box.
  - **Upstream-Compatible LoRA Checkpoints:** Saves `lora_weights.safetensors` + `lora_config.json` per epoch and at completion — loadable directly by both LoRA Studio's **Evaluate & Export** tab and upstream `VoxCPM.from_pretrained(..., lora_weights_path=...)`.
  - **Instant 48 kHz Base vs. LoRA Comparison + Strength Slider in Step 5:** Loads `openbmb/VoxCPM2` once (`load_denoiser=False`, `optimize=False`), toggles LoRA scaling to `0.0` for Base Voice and `lora_strength` for your Trained Voice, and saves native 48 kHz WAV comparisons plus a ready-to-run `use_my_voice.py` export script.
  - Added `tests/test_voxcpm2.py` (**108 total tests passing**).

## [0.20.0] — 2026-12-12

### Added
- **Voice Recording Start/End Buffer Helper & Edge-Cut Protection (`lora_studio/ui/dataset_builder_dialog.py`, `lora_studio/core/dataset_builder.py`):**
  - **Start Lead-In Cue (default `0.6s`, configurable in `⚙ Studio Setup`):** Pressing `● Record (Space)` pre-warms the mic and shows a brief warm-amber `⏳ Get ready…` countdown so your Spacebar click clears before capture begins, then flashes emerald green **`🎙 SPEAK NOW`** the instant recording starts. Pressing Spacebar during lead-in cancels cleanly without saving.
  - **Automatic End Tail Hold (default `0.4s`, configurable in `⚙ Studio Setup`):** Pressing `■ Stop & Save (Space)` holds capture quietly for `0.4s` (`⏳ Holding tail…`) before saving so trailing consonants (`s`, `t`, `d`) and natural breath decay are never chopped off even if you tap Stop a split-second early.
  - **Quick Transport Toggle (`Start/End buffer`):** Enabled by default right on the recorder transport bar, with customizable timings (`Off` / `0.3–1.0s`) inside `⚙ Studio Setup → Audio Capture & Cleanup`.
  - **Edge-Cut Detector & 10 ms Micro-Fade Cushion:** Automatically detects rushed starts (`0.0s`) or cut-off endings (`cut_start` / `cut_end`) with plain-English warnings, and applies a subtle 10 ms edge fade so saved WAV boundaries never click or pop.
  - Added `test_recording_buffer_helper_lead_in_tail_hold_and_edge_cut_warnings` in `tests/test_mic_quality_and_guide.py` (**105 total tests passing**).

## [0.19.0] — 2026-12-12

### Added & Improved
- **True Full-Sentence Word-by-Word Phonetic Respelling (`lora_studio/core/phonetics.py`, `dataset_builder_dialog.py`, `pyproject.toml`, `requirements.txt`):**
  - Replaced the narrow ~100-word tech/food lookup with the offline **126,000+ word CMU Pronouncing Dictionary (`cmudict`)** paired with an English maximal-onset syllabifier, stressed-syllable CAPS formatter, morphological/hyphen resolver, curated everyday overrides, and a rule-based fallback for rare or coined words.
  - The **`Say it:`** line in the Voice Teleprompter now phonetically respells **every single word** in the full sentence (e.g., `"Wait—<gasp> look at that baby fawn peeking right out from behind the lilac bushes!"` → `"wayt — / (quick gasp) look at that BAY-bee fawn PEEK-ing ryte owt frum bih-HYND thuh LIE-lak BUSH-iz!"`), highlighting multi-syllable, tricky, custom, and numeric tokens in bold sky-blue while keeping saved `.txt` / `metadata.csv` transcripts 100% unmodified.
  - Added `test_full_sentence_word_by_word_phonetic_respelling` in `tests/test_phonetics.py` (**104 total tests passing**).

## [0.18.2] — 2026-12-12

### Fixed
- **Prevented Stage 3 Teleprompter Overlap & Button Clipping When Opening Studio Setup (`lora_studio/ui/dataset_builder_dialog.py`):**
  - Converted **⚙ Studio Setup** from an inline expandable drawer into a spacious pop-out modal dialog (`Studio & Script Setup`) organized into three clean cards (**1. Workspace & Script**, **2. Audio Capture & Cleanup**, and **3. Extra Words / Names to Practice (Optional)**) so opening setup never pushes down or smooshes the teleprompter and never clips buttons horizontally.
  - Wrapped the right-side teleprompter card in a frameless `QScrollArea` so the prompt, Phonetic Helper, VU meter, and Record buttons can never overlap even at smaller window heights.

## [0.18.1] — 2026-12-12

### Fixed & Improved
- **Fixed Blank Microphone Dropdown on Clicking `↻` Refresh (`lora_studio/ui/dataset_builder_dialog.py`):**
  - `QPushButton.clicked` emits a `bool` (`checked=False`), which previously passed `False` into `_refresh_mic_devices(devices_override)` after clearing the combobox and raised `TypeError: 'bool' object is not iterable`. Made `devices_override` keyword-only, wired the refresh click safely, preserved the currently selected microphone across refreshes, and added live status confirmation.
- **Decluttered Stage 3 Built-In Voice Recording Coach (Same Full Functionality, Much More Breathing Room):**
  - Replaced the dense 4-row top config grid with a single clean **Studio Toolbar** (`Mic`, live quality badge, `↻`, `? Mic Help`, `⚙ Studio & Script Setup ▾`, `Resume…`, `Open Folder`).
  - Tucked workspace folder, clip prefix, script length, capture rate, audio processing checkboxes, `Build / Update Script`, `⬆ Upgrade Tier…`, `📄 Import / Paste Script (.txt)…`, and optional practice words into a collapsible **Studio & Script Setup** drawer (collapsed by default).
  - Hides the inline mic note automatically when the mic is clean `Studio HD` (showing it immediately if Bluetooth 16 kHz cap or manual upsampling is active).
  - Renamed `"Custom Words"` to **`Extra Words / Names (Optional)`** with a plain-English explanation right below it clarifying that you leave it blank for normal voice cloning unless you want extra practice sentences for specific names, brands, or jargon.
  - Replaced the 12+ cramped/truncated category pills in the progress banner with 4 crisp non-truncating pills (`Tier`, `Clips • Minutes`, `Categories: X/Y done ⓘ` with full per-category breakdown on hover, and `🔤 Sounds: X/8`).
  - Expanded regression tests in `tests/test_mic_quality_and_guide.py` (**103 total tests passing**).

## [0.18.0] — 2026-12-12

### Added
- **Microphone Native Sample-Rate Visibility, Capture Rate Control & Pop-Out Mic Guide (`lora_studio/ui/mic_guide_dialog.py`, `dataset_builder_dialog.py`, `guide_page.py`, `voice_dataset.py`):**
  - **True Native Rate in Mic Picker:** Each microphone now shows its real hardware sample rate from `device.preferredFormat()` right in the dropdown (e.g., `Headset Microphone (Jabra Evolve2 55) — 48.0 kHz` vs. `Headset (Jabra Evolve2 55 Dweb) — 16.0 kHz`).
  - **Capture Rate Picker (`Auto (Native)` + supported rates):** Defaults to the mic's true native rate so 16 kHz Bluetooth headsets are never silently software-upsampled to 48 kHz; manually selecting a rate above native clearly labels it `(upsampled from 16.0 kHz — no extra highs added)`.
  - **Live Color-Coded Mic Quality Badge:** Green (`✓ 48.0 kHz Native — Studio HD`) for >= 24 kHz mics, or Amber (`▲ 16.0 kHz Native — Headset/Bluetooth Cap`) with inline USB-cable guidance for 16 kHz Bluetooth headsets, plus exact per-clip sample rates in the clip list & status bar.
  - **Mixed Sample-Rate Readiness Check:** `scan_voice_dataset()` gently flags datasets containing mixed sample rates (e.g. `16.0 kHz + 48.0 kHz mixed`) in the Voice Dataset Readiness Checklist.
  - **Pop-Out `🎙 Mic & Recording Guide` (`? Mic Help` & `Learn & Setup`):** Shows a Live Hardware Diagnostic card (device, native rate, active rate, channels, bit format, Whisper 16 kHz & Orpheus 24 kHz compatibility badges) plus 4 plain-English guides on kHz/Bluetooth vs. USB, mic distance & voice consistency, silence padding & expressive tags, and Windows Sound Settings.
  - Added `tests/test_mic_quality_and_guide.py` (**103 total tests passing**).

## [0.17.0] — 2026-12-12

### Added
- **Preset Default Hints, Modified Highlights & One-Click Reset in Advanced Settings (`lora_studio/ui/pages/settings_page.py`):**
  - Every Advanced hyperparameter (Rank, Alpha, Learning Rate, Epochs, Resolution / Seq Length / Sample Rate, Batch Size, Grad Accumulation, Precision, Scheduler, Seed, Max Audio Clip Length, Whisper Language, and VRAM/Flip/4-bit toggles) now displays its active **Model + Preset default** right in its header (`Default: 32`) so you can always compare against the original value.
  - Modifying any Advanced setting highlights its badge in amber (`Modified • Default: 32`), reveals a 1-click per-field **`↺`** revert button, and updates a live modified counter on the Advanced header & toggle button (`(N modified)`).
  - Added **`↺ Reset Advanced to Defaults`** to restore all Advanced hyperparameters back to your active Model + Preset defaults in one click (keeping Base Model, Output Folder, HF Token, Trigger/Speaker, and Prompts untouched).
  - Added GUI test `test_advanced_settings_default_hints_single_field_reset_and_reset_all` in `tests/test_gui_smoke.py` (**100 total tests passing**).

## [0.16.3] — 2026-12-12

### Fixed
- **Capture True Native Studio Microphone Rate Instead of 16 kHz WASAPI Downsampling (`lora_studio/ui/dataset_builder_dialog.py`):**
  - Updated `VoiceAudioController._choose_input_format()` to prefer the microphone's native `device.preferredFormat()` (>= 24 kHz) and studio mono Int16 rates (`48,000` → `44,100` → `24,000` Hz), falling back to `16,000` Hz only when no higher rate is supported — preserving full 24 kHz high-frequency fidelity for Orpheus 3B SNAC voice cloning.
  - Added unit test `test_choose_input_format_prefers_native_studio_rate_over_16khz` in `tests/test_dataset_builder.py` (**99 total tests passing**).

## [0.16.2] — 2026-12-12

### Fixed
- **Protected Settings Controls Against Accidental Mouse-Wheel Scrolling (`lora_studio/ui/widgets.py`, `app.py`, `main_window.py`, `settings_page.py`, `dataset_builder_dialog.py`):**
  - Added `WheelScrollGuard` and `install_scroll_wheel_guard()` across the entire application so scrolling up and down Step 3 (**Tuning & Advanced Settings**) — or any other page/dialog — never accidentally modifies hovered spinboxes, dropdowns, or sliders (including hovering over a spinbox's inner text field).
  - Wheel events over protected controls are forwarded smoothly to the parent `QScrollArea`, so page scrolling never stalls while typing, up/down buttons, keyboard arrows, dropdown menus, and slider dragging continue working normally.
  - Added GUI regression test `test_scroll_wheel_over_settings_controls_scrolls_page_without_changing_values` in `tests/test_gui_smoke.py` (**98 total tests passing**).

## [0.16.1] — 2026-12-12

### Fixed
- **Eliminated Spurious Post-Completion Windows CUDA Teardown Crash Errors (`lora_studio/worker.py`, `train_page.py`, `test_page.py`):**
  - Flush `stdout`/`stderr` and exit cleanly via `os._exit(exit_code)` on Windows in `lora_studio/worker.py` (`__main__`) after training or inference finishes, preventing PyTorch/CUDA/bitsandbytes DLL teardown from raising `0xC0000005` after all adapters and summaries have already saved cleanly.
  - Updated `TrainPage._on_process_error()` and `TestLoRAPage._on_error()` to drain buffered stdout and ignore benign post-completion `ProcessError.Crashed` signals once a terminal event (`completed`, `cancelled`, `infer_result`, `error`) has already been received — and distinguish genuine mid-run crashes from launch failures (`FailedToStart`).
  - Added regression test `test_post_completion_teardown_crash_does_not_overwrite_done_state` in `tests/test_gui_smoke.py` (**97 total tests passing**).

## [0.16.0] — 2026-12-12

### Added & Changed
- **Overhauled Pro Voice Script Corpus (`lora_studio/core/voice_script_corpus.py`, `voice_script_packs.py`):**
  - Replaced the repetitive Mad-Libs `_EXPANSION_BANKS` template matrix and dense AI/developer tongue-twisters (`7 interleaved SNAC codebooks`, `4-bit NF4 QLoRA`, `HTTP 200`, etc.) with **1,288 100% unique, hand-crafted, natural conversational sentences** (~11–20 words each, ~4–8 seconds spoken in one relaxed breath).
  - Covers everyday stories, travel, food, weather, nature, hobbies, home life, clean everyday numbers/dates/times/prices, natural questions, authentic light `<chuckle>`/`<laugh>`/`<sigh>`/`<gasp>` moments, and Harvard-style phonetically balanced sentences across all 44 English phonemes.
- **Import / Paste Custom Script (.txt) on Stage 3 (`dataset_builder.py`, `dataset_builder_dialog.py`):**
  - Added `split_custom_script_into_lines()`, `append_custom_script_lines()`, `refresh_unrecorded_voice_lines()`, and a **`📄 Import / Paste Script (.txt)…`** button in the Built-In Voice Recorder that splits any pasted article, story, or `.txt` book excerpt into smooth 10–18 word teleprompter lines and appends them cleanly after existing recorded clips.
- **Tests:** Added regression tests verifying 1,200-clip uniqueness, non-repetitive starters, natural sentence length, zero dense tech jargon, custom script splitting/appending, and byte-for-byte protection of recorded clips during unrecorded refresh (**96 total tests passing**).

## [0.15.2] — 2026-12-12

### Changed
- **Cleaner, Calm 2-Row Voice Phonetic Coach Card (`lora_studio/core/phonetics.py`, `lora_studio/ui/dataset_builder_dialog.py`):**
  - Replaced cluttered colored pronunciation badges and textbook sound-group labels inside the Teleprompter card with a sleek, readable 2-row layout:
    - **Say it:** Inline phonetic reading of the sentence (softly highlighting tricky words, acronyms, years, times, prices, and custom `Term = Hint` respellings in sky-blue, subtle `/` breath spots, and inline cues like *(soft chuckle)* — while skipping trivial standalone numbers like `12` or `80`).
    - **Rhythm & Style:** Plain-English coaching on tempo, pauses, pitch lift, and vocal delivery style tailored to each line's punctuation, delivery cue, and expressive tags.

## [0.15.1] — 2026-12-12

### Fixed
- **Non-Destructive Voice Tier Stepping Down & Lossless Re-Expansion (`lora_studio/core/dataset_builder.py`, `lora_studio/ui/dataset_builder_dialog.py`):**
  - Added `trim_unrecorded_voice_drafts()` so stepping back down from Pro (550) to Medium (200) or Base (60) cleanly adjusts the active clip list instead of remaining stuck at 550 clips — hiding ONLY unrecorded lines while keeping 100% of recorded `.wav`/`.txt` takes safe and visible (even if you have already recorded more clips than the lower tier's target).
  - Re-expanding back up to Medium/Pro reuses existing on-disk `.txt` files for those clip numbers so switching tiers back and forth (`Base ↔ Medium ↔ Pro`) is 100% lossless and never scrambles or deletes any recordings.
  - Added regression test `test_switching_tier_up_and_back_down_adjusts_clip_count_without_losing_recordings` in `tests/test_voice_dataset_tiers.py` (**93 total tests passing**).

## [0.15.0] — 2026-12-12

### Added
- **Offline Voice Teleprompter Phonetic Helper (`lora_studio/core/phonetics.py`, `dataset_builder.py`, `dataset_builder_dialog.py`):**
  - **Plain-English Pronunciation Callouts (zero external dependencies):** Detects tricky words, loanwords, audio/AI jargon (`biscotti → bis-KOT-ee`, `sourdough → SOW-er-doh`, `café → ka-FAY`, `cadence → KAY-dens`, `acoustics → uh-KOO-stiks`, `nuance → NOO-ahns`, `LoRA → LOH-rah`, `QLoRA → Q-LOH-rah`, `Orpheus → OR-fee-us`, `WAV → wave`, `dBFS → D-B-F-S`, `GPU → G-P-U`), numbers/times/prices (`9:30 → nine thirty`, `$42 → forty-two dollars`), and uppercase acronyms.
  - **Pacing & Expressive Tag Guide:** Annotates light `/` pause markers at commas, em-dashes, and ellipses, and displays brief performance tips whenever `<chuckle>`, `<laugh>`, `<sigh>`, or `<gasp>` appears.
  - **Custom `Term = PRON-un-see-AY-shun` Support:** Stage 3's Custom Words box accepts optional pronunciation hints shown in the helper while automatically stripping `= HINT` from generated `.txt` and `metadata.csv` transcripts.
  - **Built-In `"🔊 Hear Line"` OS TTS Preview (`PySide6.QtTextToSpeech.QTextToSpeech`):** Reads any teleprompter line aloud (stripping inline `<tag>` markup), gracefully disables if no OS speech engine is available, and stops automatically before microphone recording starts so audio never bleeds into takes.
  - **English Sound-Group Coverage Pill:** Tracks recorded coverage across 8 key phonetic/prosody families (plosives, fricatives `th/sh/zh`, liquids `r/l`, diphthongs, consonant clusters, rising questions, numbers/acronyms, and cadence/expression) with a tooltip listing any still-unrecorded groups.
  - Added unit and GUI smoke tests in `tests/test_phonetics.py` (**92 total tests passing**).

## [0.14.2] — 2026-12-12

### Fixed
- **On-Disk `.txt` Transcripts Are Now Source of Truth in `load_voice_session()` (`lora_studio/core/dataset_builder.py`):**
  - Whenever both a clip's `.wav` and `.txt` exist on disk, `load_voice_session()` reads the `.txt` file as the authoritative transcript for that recorded clip — preventing `voice_session.json` and `.txt` files from ever drifting out of sync even if an older session file or external edit modified one of them.
  - Added regression test `test_load_voice_session_uses_disk_txt_as_source_of_truth_for_recorded_clips` in `tests/test_voice_dataset_tiers.py` (**86 total tests passing**).

## [0.14.1] — 2026-12-12

### Fixed
- **Prevented Voice Tier Switches from Overwriting Recorded `.txt` Transcripts (`lora_studio/core/dataset_builder.py`, `lora_studio/ui/dataset_builder_dialog.py`):**
  - Added `protect_recorded=True` to `create_voice_workspace()` so any clip whose `.wav` already exists on disk never has its `.txt` transcript overwritten (preserving its real transcript in `.txt`, `metadata.csv`, and `RECORDING_SCRIPT.txt`).
  - Automatically routed `_run_voice_workspace_build()` and `_ensure_voice_workspace_initialized()` through `upgrade_voice_workspace_tier()` whenever the target folder already contains recorded `.wav` clips — locking existing clips in place and appending new Medium/Pro lines cleanly after them.
  - Updated Stage 3's script preview (`_preview_voice_script_without_disk_write()`) to keep existing recorded clips locked at their original indices and preview appended tier lines cleanly after them.
  - Added regression tests in `tests/test_voice_dataset_tiers.py` (**85 total tests passing**).

## [0.14.0] — 2026-12-11

### Added
- **Selectable Voice Dataset Tiers — Base, Medium (Expressive), & Pro (Ultimate Voice Clone) (`lora_studio/core/voice_script_packs.py`, `dataset_builder.py`, `dataset_builder_dialog.py`):**
  - **Base (~60 clips, ~6–8 min):** Preserves the exact existing 5-category balanced starter pack and defaults for 100% backwards compatibility.
  - **Medium — Expressive & Animated (~200 clips, ~20–25 min):** Built to eliminate monotone/flat delivery with ~60% warm **"Podcast Anchor"** storytelling + ~40% natural expressive range (upbeat reactions, genuine questions `?`/`?!`, playful wit & pauses `—`/`...`, and naturally placed Orpheus expressive tags `<chuckle>`, `<laugh>`, `<sigh>`, `<gasp>`).
  - **Pro — Ultimate Voice Clone (550 clips default, scalable up to 1,200 clips, ~1–2.5 hrs across sessions):** Studio-grade corpus covering conversational storytelling, energetic narration, emotional arcs, tricky consonant clusters, numbers/dates/acronyms, pacing shifts, and full Orpheus emotion-tag coverage — 100% unique 5–14s spoken lines.
- **Per-Line Delivery Cues & 1-Click Workspace Tier Upgrade (`dataset_builder_dialog.py`, `dataset_builder.py`):**
  - Added optional `delivery_cue` to `VoiceScriptLine` and a color-coded **Delivery Cue Banner** right above the Stage 3 teleprompter prompt so speakers know *how* to perform each line.
  - Added 3 clickable **Voice Dataset Tier** cards on Stage 2, live per-category progress & multi-session auto-save indicators, and **`⬆ Upgrade Tier…`** in Stage 3 to append Medium or Pro lines onto an existing Base folder without ever overwriting `clip_001.wav`..`clip_060.wav`.
  - Persisted `dataset_tier` inside `voice_session.json` with safe fallback to `"base"` when loading older sessions.
- **Smart Voice Epoch Guidance (`presets.py`, `dataset_page.py`, `setup_page.py`, `train_page.py`):**
  - Added `recommend_voice_training_epochs()` scaling Orpheus 3B epochs cleanly to dataset size (`~60 clips → 6–8 ep`, `~180–250 clips → 4–5 ep`, `400–1,200 clips → 2–3 ep` with per-epoch checkpoints), auto-adjusting when loading Medium/Pro datasets from the Builder and offering a 1-click **`Apply Recommended`** action on Step 4.
- **Tests:** Added `tests/test_voice_dataset_tiers.py` (**83 total tests passing**).

## [0.13.0] — 2026-12-12

### Added
- **3-Depth Concept Library & Global Learning Depth Switch (`lora_studio/core/concepts.yaml`, `concept_library.py`, `project_state.py`, `main_window.py`, `guide_page.py`):**
  - Stored all 30 LoRA concepts (every setting + loss smoothing, hold-out validation, and gradient clipping) in a single YAML source of truth at three depths: **Simple** (default one-liner), **Why** (plain-English intuition + analogy), and **Under the hood** (math, exact code mapping, and original academic paper citations: LoRA, QLoRA, DreamBooth, Whisper, DDPM, SNAC, SGDR, Gradient Checkpointing).
  - Added a persistent global **Learning Depth** toggle (`Simple | Why | Deep`) in the sidebar and transformed `Learn & Setup` into an interactive **Concepts Library** with category filters, per-card depth switches, and live `"X of 30 concepts explored"` progress tracking.
- **Interactive Data-Driven Charts with One-Sentence Takeaways (`lora_studio/ui/edu_widgets.py`, `widgets.py`):**
  - **Step 1 — Live GPU VRAM Breakdown Bar:** Visual stacked memory bar (`Base Weights` / `LoRA` / `Optimizer` / `Activations`) against your detected GPU's VRAM limit, explaining why 4-bit NF4 quantization and gradient checkpointing work.
  - **Step 2 — Modality-Aware Dataset Insight Chart:** Image tag frequency & aspect-ratio breakdown (explaining what the trigger word absorbs), Text token-length histogram against `max_seq_length` with live `[Masked Prompt] → [Trained Answer]` preview, and Voice clip-duration histogram + total recording minutes.
  - **Step 3 — Live LoRA Anatomy & Learning Rate Schedule Preview:** Visualizes frozen base matrix $W_0$ beside low-rank matrices $B$ and $A$ (updating trainable parameter count, `% of base model`, and `.safetensors` file size live as you change Rank/Alpha) alongside a live warmup + decay LR curve.
  - **Step 4 — Smoothed Loss + Validation Loss + Gradient Stability & OOM-Teaching Panel:** Plots raw noisy steps (faint), bold EMA smoothed trend line, held-out validation diamonds, and gradient clipping ticks with a plain-English one-sentence takeaway above the chart, shows expected training time & disk space before Start, and renders the run's VRAM breakdown bar with the exact fix if a run ever hits CUDA Out of Memory.
- **Hold-Out Validation Split, `metrics`/`val_metrics` Events & Automatic Per-Run Lab Notebook (`lora_studio/core/trainer.py`, `lab_notebook.py`):**
  - Deterministically holds back ~10% of datasets with ≥8 items for validation passes (using fixed-seed deterministic noise levels for diffusion models to eliminate Monte Carlo timestep jitter).
  - Emits structured `metrics` (`grad_norm`, `clipped`, `smoothed_loss`, `vram_gb`, `steps_per_sec`) and `val_metrics` events from the worker.
  - Auto-generates a self-contained **`lab_notebook.html`** (with inline SVG Loss/Validation, LR, and VRAM charts + collapsible 3-depth concept deep-dives) and **`lab_notebook.md`** in every run folder, accessible in 1 click from Step 4 and Step 5.

### Fixed
- **Eliminated False Overfitting Alerts (`lora_studio/core/export_tools.py`):**
  - Replaced single-step `final_loss > best_loss * 1.15` (which falsely fired on 94–100% of healthy noisy diffusion runs) with held-out validation loss analysis and EMA-smoothed + OLS drift detection, clearly badging every insight as **`Measured from your run`** or **`Rule of thumb`**.
  - Verified against a 200-run Monte Carlo mild & moderate noise simulation benchmark in `tests/test_educational_v013.py` (**78 total tests passing**).

## [0.12.0] — 2026-12-12

### Added
- **Orpheus 3B — 24 kHz Studio Neural Voice Cloning (`lora_studio/core/orpheus_codec.py`, `presets.py`, `trainer.py`, `inference.py`, `export_tools.py`):**
  - Added **Orpheus 3B** (`unsloth/orpheus-3b-0.1-ft` — open model, no Hugging Face token required) as the flagship Voice Cloning model for 10+ GB GPUs (3 presets: Beginner / Balanced / High Quality, ~7.5–9.5 GB VRAM in 4-bit NF4 QLoRA).
  - Pre-encodes voice clips into 24 kHz 7-codebook **SNAC** neural audio tokens (`hubertsiuzdak/snac_24khz`), unloads SNAC to free VRAM, and trains Orpheus 3B with prompt-masked causal LM loss (`-100` on speaker/text tokens) so every gradient updates speech acoustics, cadence, and timbre.
  - Integrated real 24 kHz Orpheus SNAC synthesis directly into Step 5's built-in side-by-side Voice Player (comparing Base `'tara'` vs Your Trained Voice LoRA) and added a ready-to-run Orpheus 24 kHz `use_my_voice.py` export script.
- **Step-by-Step Hugging Face Token Guide (`lora_studio/ui/hf_token_dialog.py`, `system_info.py`):**
  - Added a guided token dialog showing exact Hugging Face clicks (`Read` token type, gated model license button), live format validation, and online verification against the selected repo.
- **Step 5 Built-In Voice Evaluation Player (`lora_studio/ui/pages/test_page.py`):**
  - Added inline waveform visualization, built-in side-by-side Play/Stop controls, Save Clip As, Trained LoRA & Checkpoint pickers, and quick natural test sentence chips.

### Improved
- **Upgraded SpeechT5 TTS Realism (`lora_studio/core/presets.py`, `trainer.py`, `inference.py`, `orpheus_codec.py`):**
  - Unlocked feed-forward vocal timbre layers (`fc1`, `fc2`) alongside attention projections in SpeechT5 LoRA target modules.
  - Fixed SpeechT5 step & warmup budgets (`batch=1, grad_accum=2`, 20/40/60 epochs, 25–40 warmup steps) so 60-clip datasets get ~600–1,800 real optimizer steps instead of stopping after ~128 steps.
  - Added automatic SpeechT5 text normalization (`normalize_text_for_speecht5`) expanding digits, `$42.50` currency, `%`, `&`, and em-dashes into spoken words so SpeechT5's character vocabulary doesn't drop `<unk>`.
- **2×2 Voice Model Grid on Step 1 (`lora_studio/ui/pages/setup_page.py`):** Renders the 4 Voice models (`Orpheus 3B`, `SpeechT5 TTS`, `Whisper Small`, `Whisper Medium`) in a balanced 2×2 grid so cards never cramp horizontally.
- **Expanded Tests:** Added `tests/test_orpheus_voice.py` (**73 tests** covering SNAC 7-codebook round-trip, prompt masking, SpeechT5 text normalization, presets, dry-run training/inference, export, and 4-card UI grid).

## [0.11.0] — 2026-12-11

### Added
- **Central `ProjectState` & Persistent `project.json` (`lora_studio/core/project_state.py`, `lora_studio/ui/main_window.py`):**
  - Added reactive `ProjectState(QObject)` managing `TrainingConfig`, `project.json` persistence, and `~/.lora_studio/app_state.json` so LoRA Studio remembers and automatically reopens your last active project on launch.
  - Added `"schema_version": 1` to `config.json`, `training_summary.json`, and `project.json` for long-term forward compatibility across releases.
- **Live Checkpoint Preview Gallery on Step 4 (`lora_studio/ui/pages/train_page.py`):**
  - Renders clickable preview image thumbnails (`Epoch 5`, `Final`, etc.) directly inside Step 4 as the worker emits `sample` events instead of only logging file paths.
- **Evaluate & Export Loop — Epoch × Strength Grid, Training Advice & 1-Click Tool Export (`lora_studio/core/export_tools.py`, `lora_studio/ui/export_dialog.py`, `lora_studio/ui/pages/test_page.py`):**
  - Added **Epoch Grid** mode on Step 5 to discover all saved checkpoints (`checkpoint-epoch-N` + Final) and run a sequential **Epoch × Strength (0.5 / 0.8 / 1.0)** visual comparison grid.
  - Added an automatic **Next-Step Training Advice** banner analyzing convergence / late overfitting plus 1-click **`↺ Adjust Data`**, **`↺ Tune & Retrain`**, and **`Export LoRA…`** workspace loop actions.
  - Added **`ExportLoRADialog`**: auto-detects local ComfyUI / Automatic1111 / Forge LoRA folders for 1-click Image `.safetensors` + trigger cheat-sheet copy, generates an **Ollama `Modelfile`** + `README_MODEL_CARD.md` for Text LoRAs, and exports a self-contained **`use_my_voice.py`** script for Voice LoRAs.
- **Visual `"Your LoRAs"` Home Cards & Safe Recycle Bin Delete (`lora_studio/ui/pages/projects_page.py`, `lora_studio/core/project_tracker.py`):**
  - Redesigned the top of Projects Home around visual **"Your LoRAs"** cards showing each project's sample preview thumbnail (or modality badge), model, trigger word, best loss, and 1-click **Try / Export / Retrain** buttons.
  - Switched `delete_training_run()` from permanent `shutil.rmtree` to OS Recycle Bin deletion via **`send2trash`**.

### Fixed & Polished
- **Step 4 Minimum Size (1040×700) Layout Overlap & Button Clipping (`lora_studio/ui/pages/train_page.py`):** Placed the Loss Chart, Live Checkpoint Previews, and Live Training Log inside a vertical `QSplitter` with minimum heights and streamlined the control bar so nothing overlaps or truncates at 1040×700.
- **Dataset Builder `"Include this photo"` Clipping (`lora_studio/ui/dataset_builder_dialog.py`):** Compacted Crop button labels (`Top`, `Center`, `Bottom`, `Full Frame`) and left-aligned `"Include this photo"` next to the filename so it never clips against the scrollbar at default dialog size (1120×790).
- **WCAG AA Contrast & Design System (`lora_studio/ui/theme.py`, `lora_studio/ui/widgets.py`):** Upgraded muted text from `#64748B` (3.4:1) to `#94A3B8` (≥ 6.4:1 contrast on cards), added shared stylesheet objectNames (`#SidebarSection`, `#MutedText`, `#SuccessButton`, `#FilterChip`, `#CompactAction`, `#CompactSuccess`, `#CompactSecondary`, `#SubCard`) and shared `BadgePill`/`SectionHeader` primitives.
- **Compact Above-the-Fold Step 1 (`lora_studio/ui/pages/setup_page.py`):** Added compact card mode with a **`Show Card Details ▾`** toggle so Project Name, Modality, Base Model, Guided Preset, and GPU Fit Banner all fit above the fold on 1280×840.
- **Beginner-Friendly Copy:** Removed `python -m lora_studio.worker` jargon from Step 4's subtitle and updated Voice Builder copy from `"16 kHz WAV clips"` to `"lossless native-rate WAV clips (resampled cleanly during training)"`.
- **Expanded Tests:** Added `tests/test_v011_workspace_and_eval.py` (**63 total tests**: 60 passing locally + 3 real CPU ML tests in CI).

## [0.10.0] — 2026-12-11

### Changed
- **Project-Based Desktop Startup Flow (`lora_studio/ui/main_window.py`, `lora_studio/ui/pages/projects_page.py`):**
  - Promoted **`Projects & Stats`** to the top of the sidebar under **`WORKSPACE`** as the default landing screen when LoRA Studio opens (stack index `0`, aligning Steps 1–5 cleanly with indices `1..5`).
  - Added a prominent **`+ New LoRA Project`** primary action in the header (plus an empty-state quick-start CTA) that resets to a clean new project while preserving your Output Folder, jumps straight to Step 1, and focuses `LoRA Name`.
  - Added 1-click **`Resume / Edit`** and **`Try LoRA →`** buttons directly on each run card inside the side-by-side comparison panel, alongside the 1-click **`Resume in Builder →`** cards for in-progress Voice, Image, and Text dataset sessions.
  - Hardened background dashboard scanner shutdown (`_retired_workers`) so rapid sync/async transitions never leave orphaned QThreads.
- **Upfront Project Naming & Auto-Sync on Step 1 (`lora_studio/ui/pages/setup_page.py`, `lora_studio/ui/pages/dataset_page.py`, `lora_studio/ui/dataset_builder_dialog.py`):**
  - Moved **`LoRA Name`** right to the top of **Step 1 (`1. Project & Preset`)** with a live auto-sync preview showing derived trigger word (`ohwx_<slug>`), speaker label, Guided Dataset Builder folder/JSONL path, and Step 4 output folder.
  - Automatically propagates Step 1's `LoRA Name` into Step 2's Guided Dataset Builder across all three modalities (Image subject/trigger/folder, Text JSONL path, Voice speaker/folder/teleprompter clip prefix) while preserving any manually customized trigger or speaker values.
- **Streamlined Step 3 (`3. Tuning & Advanced`) & Preflight Fix Targets (`lora_studio/ui/pages/settings_page.py`, `lora_studio/ui/pages/train_page.py`):**
  - Focused Step 3 on Base Model override, Output Folder, Hugging Face Token, Checkpoint Preview Prompts, Save/Load Profile, and collapsible Advanced Hyperparameters (removing duplicate `LoRA Name`).
  - Updated Step 4 preflight quick-fix buttons to route missing `LoRA Name` straight to Step 1, missing dataset to Step 2, and tuning/HF token issues to Step 3.
- **UI Polish (`lora_studio/ui/widgets.py`, `lora_studio/ui/pages/dataset_page.py`, `lora_studio/ui/pages/settings_page.py`):**
  - Fixed Qt mnemonic ampersands (`&` → `&&`) on Next buttons, improved wrapped body height calculation on `SelectableCard` (preventing text clipping on long model notes like Flux.1), and refined compact `MetricCard` / side-by-side comparison card layouts.
- **Tests & Docs:** Updated navigation indices across `tests/test_gui_smoke.py` and `tests/test_projects_and_sessions.py`, added `test_startup_landing_new_project_and_project_name_sync` (**56 total tests**: 53 passing locally + 3 real CPU ML tests running in CI), refreshed screenshots, and updated `README.md`.

## [0.9.0] — 2026-12-11

### Added
- **Resumable Dataset & Voice Recording Sessions (`lora_studio/core/dataset_builder.py`, `lora_studio/ui/dataset_builder_dialog.py`):**
  - Auto-saves **`voice_session.json`** inside the dataset folder after every recorded clip, line navigation, WAV scan, or dialog close — storing `blueprint_id`, `speaker_name`, `custom_terms`, categorized `script_lines`, `current_index`, and per-clip state (`recorded`, `duration_sec`, `warnings`, `updated_at`).
  - Added **"Resume Saved Session…"** button and automatic detection of `voice_session.json` when selecting or entering an existing folder, restoring the exact script, checkmarks, total recorded minutes, and saved line position — plus a **"Next Unrecorded Line →"** shortcut (`find_next_unrecorded_index`).
  - Added lightweight **`builder_session.json`** save/resume for Image Per-Photo Coach (tagged categories, captions, crop alignments) and Text Flashcard Coach (answered flashcards & current card index).
- **Projects & Runs Stats Dashboard (`lora_studio/core/project_tracker.py`, `lora_studio/ui/pages/projects_page.py`, `lora_studio/ui/main_window.py`):**
  - Added a new **`Projects & Stats`** page in the sidebar scanning `~/LoRA_Studio_Outputs` (+ active `config.output_dir`), `~/LoRA_Studio_Datasets`, and local Hugging Face cache (`~/.cache/huggingface/hub/`) off the UI thread via `_DashboardScanWorker(QThread)`.
  - **4 Summary KPI Cards:** Projects & Runs (GPU vs Dry-Run breakdown), Trained LoRAs Ready, In-Progress Dataset Sessions, and Local Disk Storage Breakdown (Outputs vs Datasets vs Cached HF Base Models).
  - **Modality Filter Pills** (`All` / `Image` / `Text` / `Voice`), **In-Progress Dataset Sessions** list with progress bars (`18 / 60 clips • 1.8 min`) and 1-click **"Resume in Builder →"** launch straight into Stage 3.
  - **Training Runs & History Table** grouped by project with best-loss (`★`) highlighting, duration, checkpoints, status (`Completed`, `Stopped & Saved`, `Dry-Run`), and size/date.
  - **Side-by-Side Run Comparison Panel** displaying Rank/Alpha, Learning Rate, Epochs/Steps, Final & Best Loss, `★ Best Loss` badge, and sample image preview thumbnails across runs in the selected project.
  - **1-Click Run Actions:** **Load Config into Studio** (reloads into Steps 1–4), **Try This LoRA →** (opens Step 5 pre-loaded with that adapter), **Open Folder**, and **Delete Run** (with confirmation and run-folder safety check).
- **Trainer Duration & Best-Loss Tracking (`lora_studio/core/trainer.py`):**
  - Recorded `elapsed_seconds` and `best_loss` in `training_summary.json` for every real and dry-run training job.
- **Expanded Tests:** Added unit & GUI tests in `tests/test_projects_and_sessions.py` covering `voice_session.json` + Image/Text `builder_session.json` save/resume, Next Unrecorded jump, trainer `elapsed_seconds`/`best_loss`, tracker scanning & storage aggregation, and Dashboard GUI filter/comparison/load-config/try-LoRA/delete flows (**55 total tests**: 52 passing locally + 3 real CPU ML tests running in CI).

## [0.8.0] — 2026-12-11

### Fixed
- **Try It — Flux LoRA Support & 4-Bit NF4 VRAM Fit (`lora_studio/core/inference.py`):**
  - Switched Flux pipeline LoRA strength kwarg from `cross_attention_kwargs` to **`joint_attention_kwargs`** (`build_image_lora_call_kwargs`), fixing crashes on Diffusers 0.35 Flux pipelines while keeping `cross_attention_kwargs` for SD 1.5 / SDXL.
  - Added `use_4bit` to `InferenceRequest`: Flux Try It now loads `FluxTransformer2DModel` and `T5EncoderModel` in **4-bit NF4** via `bitsandbytes` with model CPU offload so testing Flux LoRAs fits on 12–16 GB GPUs instead of loading a 24 GB bf16 transformer.
- **Try It — Qwen 7B 4-Bit QLoRA & Deterministic Comparison:**
  - Text Try It now honors `use_4bit` via `BitsAndBytesConfig` (`device_map="auto"`) so Qwen 7B QLoRA fits comfortably inside 16 GB VRAM.
  - Re-seeds PyTorch before BOTH Base and LoRA replies and defaults to deterministic greedy decoding (`greedy=True`) so side-by-side differences reflect LoRA learning rather than sampling noise.
- **Try It — Auto-Detect Base Model & Settings from Run `config.json` (`lora_studio/ui/pages/test_page.py`):**
  - Added `resolve_lora_run_metadata()` to read the run folder's `config.json` (including checkpoint subfolders) whenever you browse to an older LoRA, automatically loading its exact `modality`, `model_family`, `base_model`, `use_4bit_qlora`, `system_prompt`, and `whisper_language` instead of assuming Step 1's active model.
- **GPU Mutual Exclusion & Try It Cancel (`main_window.py`, `train_page.py`, `test_page.py`):**
  - Prevented Train (Step 4) and Try Your LoRA (Step 5) from running two GPU jobs simultaneously, and added a **■ Cancel** button to Try Your LoRA.
- **Full-Body Shots No Longer Lose Their Legs (`dataset_builder.py`, `dataset_builder_dialog.py`):**
  - Added `Full Frame (No Crop)` alignment (`crop_align="none"`), automatically selected when tagging a photo as **Full-body**, and skipped square cropping for `full_body` shots during export so standing feet and legs remain intact.
- **Voice Recording Fidelity & Even Loudness (`dataset_builder.py`, `dataset_builder_dialog.py`):**
  - Saved recorded clips directly at the microphone's **native sample rate** (`target_sample_rate=None`) rather than running lossy Python downsampling — eliminating high-frequency rolloff and aliasing distortion on 48 kHz and 44.1 kHz Windows mics (the trainer resamples with `torchaudio`/`scipy`/25-tap PyTorch windowed-sinc at training time).
  - Replaced peak-only `-3 dBFS` normalization with active-speech **RMS average-loudness matching (`-18.0 dBFS` RMS, `-1.0 dBFS` ceiling)** via `normalize_rms_loudness()` for consistent loudness across TTS clips.
- **Fast Non-Blocking Photo Import & Accurate Moderate-Blur Detection (`dataset_builder.py`, `dataset_builder_dialog.py`):**
  - Moved photo analysis onto a background `QThread` (`_PhotoImportWorker`) so importing 30+ phone photos never freezes the UI.
  - Switched sharpness evaluation to JPEG `im.draft("L", (1024, 1024))` + C-accelerated 3×3 Laplacian variance (border-cropped) at ~1024px training resolution (**~12× faster**: ~0.4 s for 30 × 12 MP JPEGs) combined with **set-median relative blur comparison**, reliably flagging moderate 6 px blur.
- **Trainer Resampling Log Paste Bug (`lora_studio/core/trainer.py`):**
  - Removed the mistaken `"SpeechBrain speaker x-vector extractor unavailable"` warnings pasted inside `_resample_waveform` fallbacks and replaced them with a clean once-per-run resampling note.
- **Configurable Whisper Language (`config.py`, `settings_page.py`, `trainer.py`, `inference.py`):**
  - Replaced hardcoded `"en"` with configurable `whisper_language` (supporting 15 languages + Auto-detect) across Settings, Whisper training, and Try It transcription.

### Added
- **Real End-to-End CPU Training + Try It CI Test (`tests/test_lora_weights.py`, `.github/workflows/ci.yml`):**
  - Added `test_real_tiny_llm_training_and_try_it_inference_on_cpu` running a real non-mocked `run_training()` epoch and a real `run_inference()` Base vs LoRA comparison on a local tiny Qwen2 model in GitHub Actions CI.
  - Expanded test suite to **50 total tests** (47 passing locally + 3 real CPU ML tests running in CI).

## [0.7.0] — 2026-12-10

### Added
- **Structured 5-Category Phonetic & Prosody Script Plan (Voice Builder Stage 2 & Core):**
  - Organized `VOICE_SCRIPT_BANK` (80 unique English sentences) into 5 explicit labeled categories (`VOICE_SCRIPT_CATEGORIES`): **Phonetically Balanced Core** (28 Harvard-style phoneme & cluster lines), **Questions & Rising Intonation** (14 yes/no & wh-questions), **Natural Pauses, Lists & Cadence** (14 multi-clause/comma/em-dash lines), **Numbers, Dates, Prices & Acronyms** (12 digit/date/currency/acronym lines), and **Expressive & Conversational Tone** (12 storytelling/conversational lines).
  - Upgraded Voice Stage 2 to display the structured 5-category script plan with targets and sample lines, making clear that the full script and recorder are built right into Stage 3.
  - Added balanced proportional script generation (`generate_categorized_voice_script`) across all 5 categories (+ optional custom jargon) and live per-category progress tracking (`compute_voice_progress`) with total recorded minutes.
- **Built-In Microphone Recording & Playback Studio (Voice Builder Stage 3 — No Audacity Needed):**
  - Implemented `VoiceAudioController` using `PySide6.QtMultimedia` (`QAudioSource`, `QAudioSink`, `QMediaDevices`, `QAudioFormat`) with microphone selector dropdown, non-locking RAM-buffered WAV playback, and safe automatic cleanup on dialog close/stage switch.
  - Built native `QPainter` **`AudioLevelMeterWidget`** (`-60` to `0 dBFS` VU meter with peak-hold tick, emerald `-18` to `-6 dBFS` ideal zone, red clipping warning, and amber room background noise alert).
  - Added one-click **Record / Stop** (plus focus-safe **Spacebar** shortcut that ignores text fields), **Play Back**, **Re-Record**, **Auto-advance after save**, and **Next Missing** navigation.
  - Built pure-Python stdlib WAV DSP pipeline (`pcm_bytes_to_mono_floats`, anti-aliased `resample_mono_floats`, `trim_silence_mono` for >0.25s leading/trailing silence, `normalize_peak_dbfs` to `-3.0 dBFS`, and `save_recorded_wav`) outputting clean **16 kHz mono 16-bit PCM WAV** files alongside automatic `.txt`, `metadata.csv`, and categorized `RECORDING_SCRIPT.txt`.
  - Added live clip list with green `✓` checkmarks, per-clip durations, amber `⚠` audio warnings (clipped / too quiet / >15s / <1s), plus **↻ Scan WAVs** and **Open Recording Folder** for external Audacity/DAW workflows.
- **UI Polish & Tests:**
  - Fixed `QListWidget::item:selected` text contrast in [theme.py](lora_studio/ui/theme.py) across active/inactive windows.
  - Expanded test suite to **46 total tests** (44 passing locally + 2 real CPU ML tests in CI) covering the 5-category phonetic script, 48 kHz→16 kHz resampling, >0.25s silence trimming, `-3 dBFS` normalization, clipping/quiet/long diagnostics, live meter zones, Spacebar shortcut guards, and full Voice Recording Coach GUI states.

## [0.6.0] — 2026-12-10

### Added
- **Concrete Shot-by-Shot Guide & Golden Rules (Guided Dataset Builder Stage 2):**
  - Replaced the generic shot-count checklist with concrete numbered shot guides per category across Image blueprints — including **20 specific Person / Face shots** (*8 Close-ups, 6 Waist-up / Medium, 4 Full-body, 2 Side Profiles*) plus concrete lists for *Pet*, *Product / Object*, and *Art Style*.
  - Added a plain-English **Golden Rules of Captioning & Variety** section explaining how to vary everything except the subject's face, caption changing details (clothes, lighting, pose, background) while leaving permanent facial traits bound to the trigger word, avoid AI-swapped backgrounds / beauty filters / close wide-angle selfies, and keep hair/facial hair consistent.
  - Added side-by-side **Good vs. Weak Caption** example cards tailored to each blueprint (`CaptionExample`).
- **Interactive Per-Photo Coach & Live Crop Preview (Guided Dataset Builder Stage 3):**
  - Upgraded Image Build & Prepare into a photo-by-photo workspace with **Prev / Next navigation**, a **thumbnail strip**, and a **live Coverage Progress bar** tracking each shot category (*Close-up 0/8, Waist-up 0/6, Full-body 0/4, Side Profile 0/2*) with missing-shot hints.
  - Added per-photo **Shot Category** pills, per-photo clickable **Caption Chips** (Framing, Angle, Expression, Outfit, Lighting, Background), unique editable captions per photo, and a one-click **Fill Unedited Photos with Base Trigger + Class** fallback.
  - Built a native `QPainter` **`CropPreviewWidget`** that previews the exact square crop box with rule-of-thirds guides and lets users pick **Top-Weighted (Portraits)**, **Center**, or **Bottom** crop alignment (auto-defaulting tall vertical phone portraits to `top` so foreheads/heads aren't cropped off).
  - Added automatic per-photo **quality checks** on import (`analyze_photo_drafts`) that flag blurry/soft photos, dark/underexposed photos, low-resolution images (`<768px`), tiny files (`<256px`), exact SHA-256 duplicates, and tall vertical aspect ratios.
- **Step 1 Model Preservation:** `DatasetBuilderDialog` now receives the user's currently selected model and defaults **Also apply recommended recipe** to **unchecked** when a compatible model (such as **Flux.1**) is already selected, preventing accidental resets to SDXL.
- **Expanded Tests:** Added unit and offscreen GUI tests covering shot-list blueprints, Golden Rules, Good/Weak examples, Top/Center/Bottom portrait crop math, blur/dark/low-res/duplicate/tall-portrait diagnostics, per-photo captioning + fallback, coverage tracking, and Flux.1 model preservation (**43 total tests**: 41 passed locally + 2 real CPU ML tests in CI).

## [0.5.0] — 2026-12-10

### Fixed
- **Step 2 Freeze Eliminated (300× Faster Scan):** Replaced `ImageOps.exif_transpose` pixel decoding inside `scan_dataset()` with header-only EXIF Orientation (`0x0112`) dimension swapping, eliminated the redundant second scan in `refresh_dataset()`, and switched `_update_image_health()` to pure in-memory computation (zero disk I/O on keystrokes).
- **Dataset Builder Placeholder Leak:** Flashcard scaffolds now keep `response=""` and display the hint via `placeholderText` so unfilled cards are never saved; `scan_text_dataset()` also rejects bracketed template placeholder strings via `is_placeholder_text()`.
- **Voice Overlong Clips & Whisper Limits:** Overlong clips are now **skipped** (with a clear log message) rather than truncating audio under a full transcript; capped Whisper `max_audio_seconds` at 30s in both validator and Settings spinner.
- **Whisper Encoder Gradient Checkpointing & Official Label Formatting:** Enabled `gradient_checkpointing_kwargs={"use_reentrant": False}` + `enable_input_require_grads()` so Whisper Medium encoder LoRA layers receive gradients; configured `WhisperProcessor(..., language="en", task="transcribe")` and stripped duplicate leading `<|startoftranscript|>` BOS tokens via `prepare_whisper_labels()`.
- **SpeechT5 Speaker Embeddings:** Added `speechbrain` to installer specs (`dependencies.py`, `requirements-ml.txt`, `pyproject.toml`) and replaced the silent `except Exception: pass` with an explicit warning log whenever the SHA-256 fallback is used.
- **Older GPU `bf16` Fallback:** GPUs without `bf16` support (e.g. RTX 20-series) now fall back to `fp16` with automatic `GradScaler` instead of `fp32` (preventing OOM).
- **Checkpoint Previews & Safety Checker:** Added final-epoch sample preview generation, removed `pipe.to(device)` in SD 1.5 previews (preventing `safety_checker` from occupying GPU VRAM), and hid the preview prompts box for Flux (which unloads VAE/T5 to fit 12–16 GB GPUs).
- **HF Token Persistence & CLI Detection:** Detects tokens from `huggingface_hub.get_token()` and `~/.cache/huggingface/token` (no false warnings after `hf auth login`), and added a **Remember Token** button saving to standard HF cache (never `config.json`).
- **Worker Launch Failure Handling:** Connected `QProcess.errorOccurred` so failed launches cleanly unlock UI buttons and report the error.
- **Voice Recording Script Length:** Expanded `VOICE_SCRIPT_BANK` to **80 phonetically diverse sentences** and raised the builder spinner cap to 80 (defaulting to 60 for SpeechT5 TTS, 30 for Whisper).
- **Tighter Tested Dependency Ranges & Real CI:** Tightened `transformers>=4.48.0,<5.0.0`, `diffusers>=0.32.0,<0.36.0`, `peft>=0.13.0,<0.18.0`; upgraded `.github/workflows/ci.yml` to build & install a real `.whl` on `windows-latest` and run a real non-mocked CPU PyTorch/PEFT/Diffusers LoRA roundtrip job on `ubuntu-latest`.

### Added
- **Step 5 — Try Your LoRA Playground (`lora_studio/core/inference.py`, `lora_studio/ui/pages/test_page.py`):** Side-by-side **Base Model vs Trained LoRA** testing for Images (with LoRA Strength slider), Text/LLM chat, Whisper transcription, and SpeechT5 voice synthesis — running inside the same isolated worker (`python -m lora_studio.worker --infer`).
- Expanded test suite to **40 tests** (38 passed locally + 2 real CPU ML tests running in CI).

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
