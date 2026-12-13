"""Unit & GUI tests for resumable builder sessions, trainer duration/best_loss, and Projects & Stats Dashboard."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication, QMessageBox

from lora_studio.core.config import TrainingConfig
from lora_studio.core.dataset_builder import (
    BUILDER_SESSION_FILENAME,
    VOICE_SESSION_FILENAME,
    find_next_unrecorded_index,
    load_image_builder_session,
    load_text_builder_session,
    load_voice_session,
    save_recorded_wav,
)
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.project_tracker import (
    delete_training_run,
    scan_dashboard_snapshot,
)
from lora_studio.core.trainer import run_training
from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog
from lora_studio.ui.main_window import MainWindow
from lora_studio.ui.theme import STYLESHEET


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(STYLESHEET)
    return app


def _make_sine(freq_hz: float, dur_sec: float, sr: int = 16000, amp: float = 0.25) -> list[float]:
    n = int(round(dur_sec * sr))
    return [amp * math.sin(2.0 * math.pi * freq_hz * i / float(sr)) for i in range(n)]


def _write_wav(path: Path, seconds: float = 1.2, sr: int = 16000) -> Path:
    save_recorded_wav(
        _make_sine(440.0, seconds, sr=sr, amp=0.25),
        sr,
        path,
        auto_trim_silence=False,
        normalize_audio=False,
    )
    return path


def _make_sharp_photo(size: tuple[int, int] = (900, 900), rgb: tuple[int, int, int] = (50, 80, 120)) -> Image.Image:
    im = Image.new("RGB", size, color=(155, 165, 175))
    draw = ImageDraw.Draw(im)
    for y in range(0, size[1], 40):
        for x in range(0, size[0], 40):
            if ((x // 40) + (y // 40)) % 2 == 0:
                draw.rectangle([x, y, x + 39, y + 39], fill=rgb)
    return im


def test_voice_session_save_resume_and_next_unrecorded_jump(tmp_path: Path):
    app = _get_app()
    voice_dir = tmp_path / "daniel_voice_session"

    # 1. Start a fresh Voice recording session, record clip 0 & clip 1, jump to clip 3, then close
    dlg1 = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.SPEECHT5_TTS)
    dlg1.go_to_stage(2)
    dlg1.v_speaker_edit.setText("daniel")
    dlg1.v_terms_edit.setText("LoRA Studio, PyTorch")
    dlg1.v_count_spin.setValue(10)
    dlg1.v_out_edit.setText(str(voice_dir))
    dlg1._run_voice_workspace_build()

    # Record clip 0
    dlg1.v_record_btn.click()
    dlg1._audio_ctrl.inject_test_audio_chunk(_make_sine(440.0, 2.0, 16000, 0.25), 16000)
    dlg1.v_record_btn.click()

    # Record clip 1
    dlg1._show_voice_line(1)
    dlg1.v_record_btn.click()
    dlg1._audio_ctrl.inject_test_audio_chunk(_make_sine(330.0, 1.8, 16000, 0.25), 16000)
    dlg1.v_record_btn.click()

    # Navigate to clip 3 (index 3 -> Line 4) and close dialog
    dlg1._show_voice_line(3)
    dlg1.close()

    session_file = voice_dir / VOICE_SESSION_FILENAME
    assert session_file.is_file()
    raw = json.loads(session_file.read_text(encoding="utf-8"))
    assert raw["blueprint_id"] == dlg1._selected_bp.id
    assert raw["speaker_name"] == "daniel"
    assert raw["custom_terms"] == ["LoRA Studio", "PyTorch"]
    assert raw["current_index"] == 3
    assert raw["recorded_count"] == 2
    assert raw["total_count"] == 10
    assert raw["script_lines"][0]["recorded"] is True
    assert raw["script_lines"][0]["duration_sec"] > 1.5
    assert raw["script_lines"][0]["updated_at"] != ""

    # 2. Resume in a brand-new dialog directly via resume_session_path -> lands on Stage 3 at Line 4!
    dlg2 = DatasetBuilderDialog(
        Modality.VOICE,
        current_model=ModelFamily.SPEECHT5_TTS,
        resume_session_path=voice_dir,
    )
    app.processEvents()
    assert dlg2.stage_stack.currentIndex() == 2
    assert len(dlg2._voice_drafts) == 10
    assert dlg2._voice_line_idx == 3
    assert dlg2._voice_drafts[0].recorded is True
    assert dlg2._voice_drafts[1].recorded is True
    assert dlg2._voice_drafts[2].recorded is False
    assert "Recorded: 2 / 10 clips" in dlg2.voice_progress_summary_lbl.text()
    assert dlg2.tp_next_unrec_btn.text() == "Next Unrecorded Line →"

    # 3. Verify Next Unrecorded Line jump skips already-recorded lines (from line 0 -> jumps to line 2!)
    dlg2._show_voice_line(0)
    assert find_next_unrecorded_index(dlg2._voice_drafts, start_after=0) == 2
    dlg2.tp_next_unrec_btn.click()
    assert dlg2._voice_line_idx == 2
    dlg2.close()

    # 4. Auto-detect voice_session.json when user enters an existing folder path in Stage 3
    dlg3 = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.SPEECHT5_TTS)
    dlg3.go_to_stage(2)
    dlg3.v_out_edit.setText(str(voice_dir))
    dlg3._check_and_resume_voice_dir()
    assert dlg3._built_voice_dir == voice_dir
    assert dlg3._voice_line_idx == 2  # Saved when dlg2 closed!
    assert sum(1 for d in dlg3._voice_drafts if d.recorded) == 2
    dlg3.close()


def test_image_and_text_builder_session_save_and_resume(tmp_path: Path):
    app = _get_app()

    # 1. Image builder session save & resume
    raw_dir = tmp_path / "raw_imgs"
    raw_dir.mkdir()
    _make_sharp_photo((900, 900), (40, 70, 110)).save(raw_dir / "face_01.png")
    _make_sharp_photo((600, 1000), (70, 110, 60)).save(raw_dir / "full_02.png")

    img_out = tmp_path / "img_session_out"
    dlg_i1 = DatasetBuilderDialog(Modality.IMAGE, current_model=ModelFamily.FLUX)
    dlg_i1.go_to_stage(2)
    dlg_i1.img_subject_edit.setText("Alex")
    dlg_i1._generate_trigger()
    dlg_i1.img_out_edit.setText(str(img_out))
    dlg_i1.load_photo_sources([raw_dir])
    dlg_i1._shot_cat_buttons["close_up"].click()
    dlg_i1._tag_buttons[0].click()
    dlg_i1._step_photo(1)
    dlg_i1._shot_cat_buttons["full_body"].click()  # Automatically sets crop_align = "none"
    dlg_i1.close()

    assert (img_out / BUILDER_SESSION_FILENAME).is_file()
    loaded_img = load_image_builder_session(img_out)
    assert loaded_img is not None
    assert len(loaded_img.drafts) == 2
    assert loaded_img.drafts[0].shot_category == "close_up"
    assert loaded_img.drafts[1].shot_category == "full_body"
    assert loaded_img.drafts[1].crop_align == "none"

    dlg_i2 = DatasetBuilderDialog(Modality.IMAGE, current_model=ModelFamily.FLUX, resume_session_path=img_out)
    app.processEvents()
    assert dlg_i2.stage_stack.currentIndex() == 2
    assert dlg_i2._photo_drafts[0].shot_category == "close_up"
    assert dlg_i2._photo_drafts[1].crop_align == "none"
    assert dlg_i2._current_photo_idx == 1
    dlg_i2.close()

    # 2. Text builder session save & resume
    txt_dir = tmp_path / "txt_session_out"
    txt_file = txt_dir / "espresso.jsonl"
    dlg_t1 = DatasetBuilderDialog(Modality.TEXT, current_model=ModelFamily.QWEN25_3B)
    dlg_t1.go_to_stage(2)
    dlg_t1.txt_topic_edit.setText("espresso")
    dlg_t1.txt_out_edit.setText(str(txt_file))
    dlg_t1._generate_text_cards()
    dlg_t1.fc_response_edit.setPlainText("Aim for a 1:2 ratio in 28 seconds.")
    dlg_t1._step_text_card(1)
    dlg_t1.close()

    assert (txt_dir / BUILDER_SESSION_FILENAME).is_file()
    loaded_txt = load_text_builder_session(txt_dir)
    assert loaded_txt is not None
    assert loaded_txt.current_index == 1
    assert loaded_txt.cards[0].response == "Aim for a 1:2 ratio in 28 seconds."

    dlg_t2 = DatasetBuilderDialog(Modality.TEXT, current_model=ModelFamily.QWEN25_3B, resume_session_path=txt_dir)
    app.processEvents()
    assert dlg_t2.stage_stack.currentIndex() == 2
    assert dlg_t2._text_card_idx == 1
    assert dlg_t2._text_cards[0].response == "Aim for a 1:2 ratio in 28 seconds."
    dlg_t2.close()


def test_trainer_dry_run_records_elapsed_seconds_and_best_loss(tmp_path: Path):
    ds_dir = tmp_path / "imgs"
    ds_dir.mkdir()
    _make_sharp_photo((512, 512)).save(ds_dir / "a.png")
    (ds_dir / "a.txt").write_text("ohwx_test photo", encoding="utf-8")

    out_root = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(
        ModelFamily.SD15,
        QualityPreset.BEGINNER,
        project_name="metrics_check",
        dataset_dir=str(ds_dir),
        output_dir=str(out_root),
    )
    cfg.epochs = 2
    cfg.dry_run = True
    assert run_training(cfg) == 0

    run_dirs = [p for p in (out_root / "metrics_check").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    summary = json.loads((run_dirs[0] / "training_summary.json").read_text(encoding="utf-8"))
    assert isinstance(summary["elapsed_seconds"], (int, float))
    assert summary["elapsed_seconds"] >= 0.0
    assert isinstance(summary["best_loss"], (int, float))
    assert summary["best_loss"] <= summary["final_loss"] + 1e-6


def _seed_fake_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create realistic fake outputs, resumable sessions, and HF cache for tracker + GUI tests."""
    out_root = tmp_path / "outputs"
    ds_root = tmp_path / "datasets"
    hf_root = tmp_path / "hf_hub"

    # Project 1: Flux portrait with 2 real GPU runs (run_2 has better loss + sample preview!)
    r1 = out_root / "flux_portrait" / "run_20261210_100000"
    r1.mkdir(parents=True)
    c1 = TrainingConfig.from_preset(ModelFamily.FLUX, QualityPreset.BEGINNER, project_name="flux_portrait", output_dir=str(out_root))
    c1.lora_rank = 8
    c1.save_json(r1 / "config.json")
    (r1 / "flux_portrait.safetensors").write_bytes(b"0" * 4096)
    (r1 / "training_summary.json").write_text(
        json.dumps(
            {
                "project_name": "flux_portrait",
                "modality": "image",
                "model_family": "flux",
                "dry_run": False,
                "stopped_early_saved": False,
                "items": 20,
                "total_steps": 160,
                "final_loss": 0.0642,
                "best_loss": 0.0590,
                "elapsed_seconds": 1420.5,
                "checkpoints": [str(r1 / "checkpoint_epoch_04")],
                "output_file": str(r1 / "flux_portrait.safetensors"),
                "saved_at": "2026-12-10T10:25:00",
            }
        ),
        encoding="utf-8",
    )

    r2 = out_root / "flux_portrait" / "run_20261210_140000"
    r2.mkdir(parents=True)
    c2 = TrainingConfig.from_preset(ModelFamily.FLUX, QualityPreset.BALANCED, project_name="flux_portrait", output_dir=str(out_root))
    c2.lora_rank = 16
    c2.learning_rate = 8e-5
    c2.save_json(r2 / "config.json")
    (r2 / "flux_portrait.safetensors").write_bytes(b"1" * 8192)
    (r2 / "samples").mkdir()
    _make_sharp_photo((256, 256), (90, 50, 120)).save(r2 / "samples" / "epoch_08_sample_01.png")
    (r2 / "training_summary.json").write_text(
        json.dumps(
            {
                "project_name": "flux_portrait",
                "modality": "image",
                "model_family": "flux",
                "dry_run": False,
                "stopped_early_saved": False,
                "items": 20,
                "total_steps": 240,
                "final_loss": 0.0412,
                "best_loss": 0.0398,
                "elapsed_seconds": 2105.0,
                "checkpoints": [str(r2 / "ckpt_4"), str(r2 / "ckpt_8")],
                "output_file": str(r2 / "flux_portrait.safetensors"),
                "saved_at": "2026-12-10T14:35:00",
            }
        ),
        encoding="utf-8",
    )

    # Project 2: Qwen 7B QLoRA real PEFT adapter run (Stopped & Saved)
    r3 = out_root / "espresso_llm" / "run_20261211_010000"
    r3.mkdir(parents=True)
    c3 = TrainingConfig.from_preset(ModelFamily.QWEN25_7B, QualityPreset.BEGINNER, project_name="espresso_llm", output_dir=str(out_root))
    c3.save_json(r3 / "config.json")
    (r3 / "adapter_model.safetensors").write_bytes(b"2" * 6144)
    (r3 / "training_summary.json").write_text(
        json.dumps(
            {
                "project_name": "espresso_llm",
                "modality": "text",
                "model_family": "qwen25_7b",
                "dry_run": False,
                "stopped_early_saved": True,
                "items": 80,
                "total_steps": 120,
                "final_loss": 0.6120,
                "best_loss": 0.5800,
                "elapsed_seconds": 640.0,
                "checkpoints": [],
                "output_file": str(r3 / "adapter_model.safetensors"),
                "saved_at": "2026-12-11T01:12:00",
            }
        ),
        encoding="utf-8",
    )

    # Project 3: Voice Dry-Run
    r4 = out_root / "narrator_voice" / "run_20261211_020000"
    r4.mkdir(parents=True)
    c4 = TrainingConfig.from_preset(ModelFamily.SPEECHT5_TTS, QualityPreset.BEGINNER, project_name="narrator_voice", output_dir=str(out_root))
    c4.dry_run = True
    c4.save_json(r4 / "config.json")
    (r4 / "narrator_voice_DRY_RUN_README.txt").write_text("dry run", encoding="utf-8")
    (r4 / "training_summary.json").write_text(
        json.dumps(
            {
                "project_name": "narrator_voice",
                "modality": "voice",
                "model_family": "speecht5_tts",
                "dry_run": True,
                "stopped_early_saved": False,
                "items": 30,
                "total_steps": 24,
                "final_loss": 0.4200,
                "best_loss": 0.4050,
                "elapsed_seconds": 2.4,
                "checkpoints": [],
                "output_file": str(r4 / "narrator_voice_DRY_RUN_README.txt"),
                "saved_at": "2026-12-11T02:01:00",
            }
        ),
        encoding="utf-8",
    )

    # Resumable Voice session (3 of 10 clips recorded on disk)
    v_sess_dir = ds_root / "narrator_session"
    v_sess_dir.mkdir(parents=True)
    lines_payload = []
    for i in range(1, 11):
        rec = i <= 3
        fname = f"clip_{i:03d}.wav"
        if rec:
            save_recorded_wav(_make_sine(440.0, 2.5, 16000, 0.25), 16000, v_sess_dir / fname)
        lines_payload.append(
            {
                "index": i,
                "clip_filename": fname,
                "category_key": "phonetic_core",
                "category_label": "Phonetically Balanced Core",
                "text": f"Sentence number {i}.",
                "recorded": rec,
                "duration_sec": 2.5 if rec else 0.0,
                "sample_rate": 16000,
                "updated_at": "2026-12-11T06:30:00" if rec else "",
            }
        )
    (v_sess_dir / VOICE_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "modality": "voice",
                "blueprint_id": "voice_tts",
                "speaker_name": "narrator",
                "custom_terms": [],
                "current_index": 3,
                "updated_at": "2026-12-11T06:30:00",
                "recorded_count": 3,
                "total_count": 10,
                "total_duration_sec": 7.5,
                "script_lines": lines_payload,
            }
        ),
        encoding="utf-8",
    )

    # Fake Hugging Face cache with 1 cached model
    blob_dir = hf_root / "models--black-forest-labs--FLUX.1-dev" / "blobs"
    blob_dir.mkdir(parents=True)
    (blob_dir / "weights.bin").write_bytes(b"x" * 16384)

    return out_root, ds_root, hf_root


def test_project_tracker_scans_runs_sessions_storage_and_delete(tmp_path: Path):
    out_root, ds_root, hf_root = _seed_fake_workspace(tmp_path)

    snap = scan_dashboard_snapshot(
        output_roots=[out_root],
        dataset_roots=[ds_root],
        hf_cache_dir=hf_root,
    )
    assert snap.total_projects == 3
    assert snap.total_runs == 4
    assert snap.real_gpu_runs == 3
    assert snap.dry_runs == 1
    assert snap.ready_adapters_count == 3
    assert snap.in_progress_sessions_count == 1

    best_map = snap.best_loss_by_project()
    assert abs(best_map["flux_portrait"] - 0.0412) < 1e-6
    assert len(snap.runs_for_project("flux_portrait")) == 2

    sess = snap.sessions[0]
    assert sess.modality == "voice"
    assert sess.completed_count == 3
    assert sess.total_count == 10
    assert "3 / 10 clips" in sess.progress_label

    assert snap.storage.outputs_bytes >= 18432
    assert snap.storage.datasets_bytes > 0
    assert snap.storage.hf_cache_bytes >= 16384
    assert snap.storage.hf_cached_models_count == 1

    # Safe delete guard: refuses non-run folder, deletes real run folder
    non_run = tmp_path / "random_dir"
    non_run.mkdir()
    assert delete_training_run(non_run) is False
    assert non_run.exists()

    dry_run_dir = out_root / "narrator_voice" / "run_20261211_020000"
    assert delete_training_run(dry_run_dir) is True
    assert not dry_run_dir.exists()


def test_projects_dashboard_gui_filter_comparison_load_config_and_try_lora(tmp_path: Path, monkeypatch):
    out_root, ds_root, hf_root = _seed_fake_workspace(tmp_path)
    app = _get_app()

    win = MainWindow()
    win.show()
    # Point tracker exclusively at our isolated temp roots for deterministic testing
    win.config.output_dir = str(out_root)
    win.config.dataset_dir = str(ds_root)
    win.projects_page._extra_output_roots = [out_root]
    win.projects_page._extra_dataset_roots = [ds_root]
    win.projects_page._hf_cache_override = hf_root

    # Patch default roots inside project_tracker via ProjectsPage._collect_roots for clean isolation
    win.projects_page._collect_roots = lambda: ([out_root], [ds_root])  # type: ignore[method-assign]
    assert win.stack.currentIndex() == 0  # Opens directly on Projects & Stats
    snap = win.projects_page.refresh_sync()
    app.processEvents()

    assert snap.total_runs == 4
    assert win.projects_page.runs_table.rowCount() == 4
    assert "3 proj" in win.projects_page.kpi_projects.value_label.text()
    assert "3 ready" in win.projects_page.kpi_adapters.value_label.text()
    assert "1 saved" in win.projects_page.kpi_sessions.value_label.text()

    # Filter to Image -> shows only the 2 Flux runs & side-by-side comparison for flux_portrait
    win.projects_page.set_modality_filter("image")
    assert win.projects_page.runs_table.rowCount() == 2
    assert "flux_portrait (2 run(s))" in win.projects_page.cmp_hdr_lbl.text()

    # Select best Flux run (row 0, newest = run_20261210_140000, Rank 16) -> Load Config into Studio!
    win.projects_page.runs_table.selectRow(0)
    win.projects_page.load_cfg_btn.click()
    app.processEvents()
    assert win.stack.currentIndex() == 3  # Jumped to Step 3 Tuning & Advanced!
    assert win.config.project_name == "flux_portrait"
    assert win.config.model_family == ModelFamily.FLUX.value
    assert win.config.lora_rank == 16

    # Go back to Projects & Stats (index 0), filter to Text, click 'Try This LoRA ->' -> preloads Qwen 7B adapter in Step 5!
    win.select_page(0)
    win.projects_page.refresh_sync()
    win.projects_page.set_modality_filter("text")
    assert win.projects_page.runs_table.rowCount() == 1
    win.projects_page.runs_table.selectRow(0)
    win.projects_page.try_lora_btn.click()
    app.processEvents()
    assert win.stack.currentIndex() == 5  # Jumped to Step 5 Try Your LoRA!
    assert "espresso_llm" in win.test_page.lora_path_edit.text()
    req = win.test_page.build_inference_request(tmp_path / "infer_check")
    assert req.model_family == ModelFamily.QWEN25_7B.value
    assert req.use_4bit is True

    # Test Delete Run with mocked confirmation
    win.select_page(0)
    win.projects_page.refresh_sync()
    win.projects_page.set_modality_filter("voice")
    assert win.projects_page.runs_table.rowCount() == 1
    monkeypatch.setattr(QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes)
    win.projects_page.delete_run_btn.click()
    assert not (out_root / "narrator_voice" / "run_20261211_020000").exists()

    win.close()


def test_startup_landing_new_project_and_project_name_sync(tmp_path: Path):
    """Verify v0.10.0 studio flow: Projects landing -> + New LoRA Project -> Step 1 name sync -> Builder & Outputs."""
    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    # 1. Opens directly on Projects & Stats (top of sidebar, stack index 0)
    assert win.stack.currentIndex() == 0
    assert win.projects_page.new_project_btn.isEnabled()

    # Dirty existing state first, then click "+ New LoRA Project" -> clean reset & jump to Step 1 (index 1)
    custom_out = str(tmp_path / "my_outputs")
    win.config.output_dir = custom_out
    win.config.dataset_dir = str(tmp_path / "old_dataset")
    win.config.project_name = "old_experiment"
    win.projects_page.new_project_btn.click()
    app.processEvents()

    assert win.stack.currentIndex() == 1
    assert win.config.dataset_dir == ""
    assert win.config.output_dir == custom_out
    assert win.config.project_name == "new_lora_project"

    # 2. Naming the project on Step 1 auto-syncs trigger, speaker, Step 2/3/4, and Dataset Builder defaults
    win.setup_page.project_name_edit.setText("daniel_portrait")
    app.processEvents()
    assert win.config.project_name == "daniel_portrait"
    assert win.config.trigger_word == "ohwx_daniel_portrait"
    assert win.config.speaker_name == "daniel_portrait"
    assert win.dataset_page.trigger_edit.text() == "ohwx_daniel_portrait"
    assert win.settings_page.trigger_word_edit.text() == "ohwx_daniel_portrait"
    assert "daniel_portrait" in win.settings_page.preset_summary_label.text()
    assert win.config.project_output_path().name == "daniel_portrait"

    # Guided Dataset Builder inherits project name as default folder / trigger / speaker across all 3 modalities
    dlg_img = DatasetBuilderDialog(
        Modality.IMAGE,
        current_model=ModelFamily.FLUX,
        project_name=win.config.project_name,
        initial_trigger_word=win.config.trigger_word,
    )
    assert dlg_img.img_subject_edit.text() == "daniel_portrait"
    assert dlg_img.img_trigger_edit.text() == "ohwx_daniel_portrait"
    assert Path(dlg_img.img_out_edit.text()).name == "daniel_portrait"
    dlg_img.close()

    dlg_txt = DatasetBuilderDialog(
        Modality.TEXT,
        current_model=ModelFamily.QWEN25_3B,
        project_name="espresso_coach",
    )
    txt_out = Path(dlg_txt.txt_out_edit.text())
    assert txt_out.name == "espresso_coach.jsonl"
    assert txt_out.parent.name == "espresso_coach"
    dlg_txt.close()

    dlg_voice = DatasetBuilderDialog(
        Modality.VOICE,
        current_model=ModelFamily.SPEECHT5_TTS,
        project_name="narrator_voice",
        initial_speaker_name="narrator_voice",
    )
    assert dlg_voice.v_speaker_edit.text() == "narrator_voice"
    assert Path(dlg_voice.v_out_edit.text()).name == "narrator_voice"
    assert "narrator_voice_easy_001.wav" in dlg_voice.tp_filename_lbl.text()
    dlg_voice.close()

    # 3. Custom trigger edited on Step 3 is preserved if user later renames project on Step 1
    win.select_page(3)
    win.settings_page.trigger_word_edit.setText("sks_custom_face")
    app.processEvents()
    win.select_page(1)
    win.setup_page.project_name_edit.setText("daniel_portrait_v2")
    app.processEvents()
    assert win.config.project_name == "daniel_portrait_v2"
    assert win.config.trigger_word == "sks_custom_face"

    # 4. Empty project name on Step 4 preflight directs Fix button straight back to Step 1
    win.setup_page.project_name_edit.setText("")
    win.select_page(4)
    app.processEvents()
    assert win.train_page._fix_target_page == 1
    assert "Step 1" in win.train_page.fix_btn.text()

    win.close()


def test_v024_confirmed_project_bugs_autosave_rename_untrained_list_and_safe_resume(tmp_path: Path):
    """Regression suite for all 4 confirmed project bugs from the v0.23.1 review:
    1. '+ New LoRA Project' flushes unsaved edits (excluded clips + changed tag filter) instead of discarding them.
    2. Untrained saved projects appear on the Projects page & sidebar recent-project switcher and can be reopened.
    3. Renaming 'Narrator' -> 'Narrator_v2' updates project.json IN PLACE without creating a second duplicate folder.
    4. 'Resume in Builder' on another project's session does NOT silently attach that dataset to the open project.
    """
    from PySide6.QtWidgets import QApplication

    from lora_studio.core.dataset_builder import (
        VoiceDatasetTier,
        build_voice_clip_drafts,
        generate_tiered_voice_script,
        save_voice_session,
    )
    from lora_studio.core.project_state import load_project_file
    from lora_studio.core.safe_io import backup_path_for
    from lora_studio.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    out_root = tmp_path / "outputs"
    ds_root = tmp_path / "datasets"
    app_state = tmp_path / "app_state.json"

    # Build two real voice dataset folders: NarratorDS and DanielVoice
    narr_ds = ds_root / "NarratorDS"
    dan_ds = ds_root / "DanielVoice"
    for d, prefix in ((narr_ds, "narr"), (dan_ds, "dan")):
        d.mkdir(parents=True)
        lines = generate_tiered_voice_script(VoiceDatasetTier.BASE, num_lines=5, filename_prefix=prefix)
        drafts = build_voice_clip_drafts(d, lines)
        for idx, dr in enumerate(drafts, start=1):
            _write_wav(dr.wav_path, seconds=1.2)
            dr.wav_path.with_suffix(".txt").write_text(dr.line.text, encoding="utf-8")
            dr.recorded = True
        save_voice_session(d, blueprint_id="voice_tts", speaker_name=prefix, custom_terms=[], drafts=drafts, current_index=2)

    win = MainWindow(restore_last_project=True, app_state_path=app_state)
    win.config.output_dir = str(out_root)
    win.projects_page._extra_output_roots = [out_root]
    win.projects_page._extra_dataset_roots = [ds_root]

    # --- Confirmed Bug #1 & #3: Create 'Narrator', edit filters + excluded clips, rename -> NO duplicate folder & NO lost edits ---
    win.config.project_name = "Narrator"
    win.project_state.apply_preset(ModelFamily.VOXCPM2, QualityPreset.BALANCED)
    win.config.dataset_dir = str(narr_ds)
    win.config.voice_expressive_tag_filter = "include"
    win.config.voice_excluded_clips = ["narr_001.wav", "narr_002.wav", "narr_003.wav"]
    win._on_dataset_or_settings_changed()
    assert win._autosave_timer.isActive() is True
    saved_p1 = win.flush_autosave()
    assert saved_p1 is not None and saved_p1.is_file()
    narr_folder = saved_p1.parent
    narr_pid = win.config.project_id
    assert narr_pid != ""

    # Sidebar header + window title show active project name
    assert "Narrator" in win.windowTitle()
    assert "Narrator" in win.project_switcher_btn.text()
    assert "Saved" in win.save_status_lbl.text()

    # Rename 'Narrator' -> 'Narrator_v2': MUST save IN PLACE inside the SAME folder (no duplicate Narrator_v2 folder!)
    win.setup_page.project_name_edit.setText("Narrator_v2")
    app.processEvents()
    win.flush_autosave()
    assert (narr_folder / "project.json").is_file()
    assert backup_path_for(narr_folder / "project.json").is_file()  # atomic write keeps .bak!
    assert not (out_root / "Narrator_v2").exists(), "Renaming must NOT create a duplicate project folder!"
    reloaded_renamed = load_project_file(narr_folder / "project.json")
    assert reloaded_renamed is not None
    assert reloaded_renamed.project_name == "Narrator_v2"
    assert reloaded_renamed.project_id == narr_pid

    # Make MORE unsaved edits, then immediately click '+ New LoRA Project' -> edits MUST be auto-flushed, NEVER lost!
    win.config.voice_expressive_tag_filter = "exclude"
    win.config.voice_excluded_clips = ["narr_001.wav", "narr_002.wav", "narr_003.wav", "narr_004.wav"]
    win._on_dataset_or_settings_changed()
    win.start_new_project()
    after_new = load_project_file(narr_folder / "project.json")
    assert after_new is not None
    assert after_new.voice_expressive_tag_filter == "exclude"
    assert len(after_new.voice_excluded_clips) == 4

    # --- Confirmed Bug #2: Untrained projects (0 runs) MUST appear on the Projects page & recent-project switcher ---
    snap = win.projects_page.refresh_sync()
    assert any(p.project_name == "Narrator_v2" and p.run_count == 0 for p in snap.projects)
    assert win.projects_page.loras_grid.count() >= 1
    recents = win.project_state.recent_project_entries()
    assert any(e["name"] == "Narrator_v2" for e in recents)

    # Reopen Narrator_v2 cleanly from its project.json
    assert win.open_project_file(str(narr_folder / "project.json")) is True
    assert win.config.project_name == "Narrator_v2"
    assert win.config.voice_expressive_tag_filter == "exclude"
    assert len(win.config.voice_excluded_clips) == 4

    # --- Confirmed Bug #4: Resuming 'DanielVoice' while 'Narrator_v2' is open must NOT silently attach DanielVoice ---
    # Save a separate project owning DanielVoice
    dan_proj_dir = out_root / "DanielVoice"
    dan_cfg = TrainingConfig.from_preset(
        ModelFamily.VOXCPM2,
        QualityPreset.BALANCED,
        project_name="DanielVoice",
        dataset_dir=str(dan_ds),
        output_dir=str(out_root),
    )
    from lora_studio.core.project_state import save_project_file

    save_project_file(dan_cfg, project_file=dan_proj_dir / "project.json")

    # Cancel policy leaves Narrator_v2's dataset 100% untouched
    win.resume_builder_session(Modality.VOICE.value, str(dan_ds / "voice_session.json"), attach_policy="cancel")
    assert win.config.project_name == "Narrator_v2"
    assert Path(win.config.dataset_dir) == narr_ds

    win.close()
    app.processEvents()


def test_v024_voxcpm2_fixes_fair_3way_comparison_warmup_cap_wording_and_step2_waveform(tmp_path: Path, monkeypatch):
    """Verify 3 VoxCPM2 fixes (fair 3-way Step 5, seeded val, 10% warmup cap), 6 wording fixes, and Step 2 waveform/play."""
    import sys
    import types

    import torch

    from lora_studio.core.dataset_builder import get_blueprint
    from lora_studio.core.inference import InferenceRequest, run_inference
    from lora_studio.core.presets import estimate_voice_time_hint, recommend_voice_training_epochs
    from lora_studio.core.trainer import effective_warmup_steps

    # 1. Warmup cap at ~10% of total steps (e.g. 30 requested on 49 total steps -> capped to 5)
    assert effective_warmup_steps(30, 49) == 5
    assert effective_warmup_steps(30, 156) == 16
    assert effective_warmup_steps(5, 200) == 5
    assert effective_warmup_steps(0, 100) == 0

    # 2. Step estimate subtracts 10% validation holdout when val_fraction=0.10
    cfg = TrainingConfig.from_preset(ModelFamily.VOXCPM2, QualityPreset.BALANCED)
    cfg.batch_size = 1
    cfg.gradient_accumulation_steps = 8
    cfg.epochs = 7
    assert cfg.estimate_total_steps(60, val_fraction=0.10) == 49  # 54 train clips / 8 = 7 steps/ep * 7 = 49
    assert cfg.estimate_total_steps(60, val_fraction=0.0) == 56

    # 3. Wording fixes: Medium (120-349 clips), dynamic VoxCPM2 time hint, updated voice_tts blueprint
    rec = recommend_voice_training_epochs(ModelFamily.VOXCPM2, 150, current_epochs=7)
    assert "120–349" in rec.tier_label
    hint_60 = estimate_voice_time_hint(ModelFamily.VOXCPM2, QualityPreset.BALANCED, 60, 7)
    hint_455 = estimate_voice_time_hint(ModelFamily.VOXCPM2, QualityPreset.BALANCED, 455, 3)
    assert "(60 clips)" in hint_60
    assert "(455 clips)" in hint_455
    bp = get_blueprint("voice_tts")
    assert "VoxCPM2" in bp.title
    assert "48 kHz" in bp.summary
    assert "-3 dBFS" not in "\n".join(bp.golden_rules) + "\n".join(bp.dos)

    # 4. Fair 3-way Step 5 VoxCPM2 comparison passes SAME reference_wav_path to Base & Trained, PLUS standalone LoRA!
    adapter_dir = tmp_path / "vox_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "lora_weights.safetensors").write_bytes(b"stub")
    (adapter_dir / "lora_config.json").write_text(json.dumps({"base_model": "openbmb/VoxCPM2", "lora_config": {"r": 16, "alpha": 16}}), encoding="utf-8")
    ref_wav = _write_wav(tmp_path / "ref_daniel.wav", seconds=2.0, sr=48000)

    gen_calls = []

    class _FakeVoxModel:
        def __init__(self):
            self.tts_model = types.SimpleNamespace(sample_rate=48000)

        def generate(self, **kwargs):
            gen_calls.append(dict(kwargs))
            return [0.0] * 4800

    import importlib.machinery

    fake_vox_mod = types.ModuleType("voxcpm")
    fake_vox_mod.__spec__ = importlib.machinery.ModuleSpec("voxcpm", None)
    fake_vox_mod.VoxCPM = types.SimpleNamespace(from_pretrained=lambda **kw: _FakeVoxModel())
    fake_vox_model_pkg = types.ModuleType("voxcpm.model")
    fake_vox_model_pkg.__spec__ = importlib.machinery.ModuleSpec("voxcpm.model", None)
    fake_vox_cfg = types.ModuleType("voxcpm.model.voxcpm2")
    fake_vox_cfg.__spec__ = importlib.machinery.ModuleSpec("voxcpm.model.voxcpm2", None)
    fake_vox_cfg.LoRAConfig = lambda **kw: kw
    fake_sf = types.ModuleType("soundfile")
    fake_sf.__spec__ = importlib.machinery.ModuleSpec("soundfile", None)
    fake_sf.write = lambda p, data, sr: _write_wav(Path(p), seconds=0.1, sr=sr)

    monkeypatch.setitem(sys.modules, "voxcpm", fake_vox_mod)
    monkeypatch.setitem(sys.modules, "voxcpm.model", fake_vox_model_pkg)
    monkeypatch.setitem(sys.modules, "voxcpm.model.voxcpm2", fake_vox_cfg)
    monkeypatch.setitem(sys.modules, "soundfile", fake_sf)
    monkeypatch.setattr("lora_studio.core.voxcpm_bridge.set_voxcpm_lora_strength", lambda m, s: None)

    emitted = []
    monkeypatch.setattr("lora_studio.core.inference.emit_event", lambda kind, **kw: emitted.append({"type": kind, **kw}))

    req = InferenceRequest(
        modality=Modality.VOICE.value,
        model_family=ModelFamily.VOXCPM2.value,
        base_model="openbmb/VoxCPM2",
        lora_path=str(adapter_dir),
        prompt="Hello fair comparison!",
        output_dir=str(tmp_path / "eval_out"),
        compare_base=True,
        lora_strength=0.8,
        reference_wav_path=str(ref_wav),
        dry_run=False,
    )
    rc = run_inference(req)
    assert rc == 0, f"Inference failed: {emitted}"
    # Exactly 3 calls: (1) Base + Ref, (2) Trained Standalone (no ref), (3) Trained + Ref!
    assert len(gen_calls) == 3
    assert gen_calls[0].get("reference_wav_path") == str(ref_wav)
    assert "reference_wav_path" not in gen_calls[1]
    assert gen_calls[2].get("reference_wav_path") == str(ref_wav)
    res_evts = [e for e in emitted if e.get("type") == "infer_result"]
    assert len(res_evts) == 1
    assert Path(res_evts[0]["base_audio"]).is_file()
    assert Path(res_evts[0]["lora_standalone_audio"]).is_file()
    assert Path(res_evts[0]["lora_audio"]).is_file()

    # 5. Step 2 DatasetPage Voice inspector has waveform & play button + hides drop zone when loaded
    from PySide6.QtWidgets import QApplication
    from lora_studio.ui.pages.dataset_page import DatasetPage

    app = QApplication.instance() or QApplication([])
    vdir = tmp_path / "step2_voice"
    vdir.mkdir()
    _write_wav(vdir / "clip_001.wav", seconds=1.5, sr=48000)
    (vdir / "clip_001.txt").write_text("Step two waveform test.", encoding="utf-8")
    cfg2 = TrainingConfig.from_preset(ModelFamily.VOXCPM2, QualityPreset.BEGINNER, dataset_dir=str(vdir))
    dp = DatasetPage(cfg2)
    dp.refresh_voice_dataset()
    assert dp.voice_drop_zone.isHidden() is True
    assert dp.play_voice_clip_btn.isEnabled() is True
    assert dp.voice_transcript_edit.minimumHeight() >= 88
    dp.close()
    app.processEvents()
