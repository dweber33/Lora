"""Tests for v0.11.0: ProjectState persistence, schema_version, send2trash, Tool Export, Live Previews & Epoch x Strength Grid."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from lora_studio.core.config import CONFIG_SCHEMA_VERSION, TrainingConfig
from lora_studio.core.export_tools import (
    analyze_training_advice,
    discover_run_checkpoints,
    export_lora_package,
)
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.project_state import PROJECT_FILENAME, PROJECT_SCHEMA_VERSION, ProjectState, load_project_file
from lora_studio.core.project_tracker import delete_training_run
from lora_studio.core.trainer import EVENT_PREFIX, run_training
from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog
from lora_studio.ui.main_window import MainWindow
from lora_studio.ui.theme import PALETTE, STYLESHEET


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(STYLESHEET)
    return app


def test_schema_version_present_in_config_summary_and_project_json(tmp_path: Path):
    ds_dir = tmp_path / "imgs"
    ds_dir.mkdir()
    for i in range(2):
        Image.new("RGB", (512, 512), color=(40, 80, 140)).save(ds_dir / f"p{i}.png")
        (ds_dir / f"p{i}.txt").write_text("ohwx_test portrait", encoding="utf-8")

    cfg = TrainingConfig.from_preset(
        ModelFamily.SDXL,
        QualityPreset.BEGINNER,
        project_name="versioned_proj",
        dataset_dir=str(ds_dir),
        output_dir=str(tmp_path / "outputs"),
    )
    cfg.dry_run = True
    cfg.epochs = 2
    assert cfg.to_dict()["schema_version"] == CONFIG_SCHEMA_VERSION

    rc = run_training(cfg)
    assert rc == 0

    runs = list((tmp_path / "outputs" / "versioned_proj").glob("run_*"))
    assert len(runs) == 1
    saved_cfg = json.loads((runs[0] / "config.json").read_text(encoding="utf-8"))
    saved_sum = json.loads((runs[0] / "training_summary.json").read_text(encoding="utf-8"))
    assert saved_cfg["schema_version"] == 1
    assert saved_sum["schema_version"] == 1


def test_project_state_persists_project_json_and_reopens_last_project_on_launch(tmp_path: Path):
    app = _get_app()
    state_file = tmp_path / "app_state.json"
    out_dir = tmp_path / "outputs"

    win1 = MainWindow(restore_last_project=True, app_state_path=state_file)
    win1.config.output_dir = str(out_dir)
    win1.select_page(1)
    win1.setup_page.project_name_edit.setText("espresso_barista")
    win1.setup_page._on_modality_clicked(Modality.TEXT.value)
    win1.project_state.save_current_project(remember=True)
    win1.close()
    app.processEvents()

    proj_file = out_dir / "espresso_barista" / PROJECT_FILENAME
    assert proj_file.is_file()
    raw = json.loads(proj_file.read_text(encoding="utf-8"))
    assert raw["schema_version"] == PROJECT_SCHEMA_VERSION
    assert load_project_file(proj_file) is not None

    # Relaunch app pointing to same app_state.json -> automatically restores last project!
    win2 = MainWindow(restore_last_project=True, app_state_path=state_file)
    assert win2.config.project_name == "espresso_barista"
    assert win2.config.modality == Modality.TEXT.value
    assert win2.setup_page.project_name_edit.text() == "espresso_barista"
    win2.close()


def test_delete_training_run_uses_send2trash_and_guards_non_run_dirs(tmp_path: Path, monkeypatch):
    trashed: list[str] = []

    def _fake_send2trash(path_str: str) -> None:
        trashed.append(path_str)
        import shutil

        shutil.rmtree(path_str)

    import send2trash

    monkeypatch.setattr(send2trash, "send2trash", _fake_send2trash)

    non_run = tmp_path / "not_a_run"
    non_run.mkdir()
    assert delete_training_run(non_run) is False
    assert not trashed

    real_run = tmp_path / "run_20261211_100000"
    real_run.mkdir()
    (real_run / "config.json").write_text("{}", encoding="utf-8")
    assert delete_training_run(real_run) is True
    assert len(trashed) == 1
    assert not real_run.exists()


def test_export_lora_package_image_text_and_voice(tmp_path: Path):
    # 1. Image export -> .safetensors + _USAGE.txt
    img_run = tmp_path / "img_run"
    img_run.mkdir()
    img_cfg = TrainingConfig.from_preset(
        ModelFamily.FLUX, QualityPreset.BALANCED, project_name="daniel_face", trigger_word="ohwx_daniel"
    )
    img_cfg.save_json(img_run / "config.json")
    st_file = img_run / "daniel_face.safetensors"
    st_file.write_bytes(b"weights")

    img_dest = tmp_path / "comfy_loras"
    res_img = export_lora_package(st_file, img_dest)
    assert (img_dest / "daniel_face.safetensors").is_file()
    usage_txt = (img_dest / "daniel_face_USAGE.txt").read_text(encoding="utf-8")
    assert "ohwx_daniel" in usage_txt
    assert res_img["modality"] == "image"

    # 2. Text export -> adapter + Ollama Modelfile + README_MODEL_CARD.md
    txt_run = tmp_path / "txt_run"
    txt_run.mkdir()
    txt_cfg = TrainingConfig.from_preset(ModelFamily.QWEN25_7B, QualityPreset.BALANCED, project_name="code_coach")
    txt_cfg.system_prompt = "You are a concise Python mentor."
    txt_cfg.save_json(txt_run / "config.json")
    (txt_run / "adapter_model.safetensors").write_bytes(b"peft")

    txt_dest = tmp_path / "text_exports"
    export_lora_package(txt_run, txt_dest)
    modelfile = (txt_dest / "code_coach" / "Modelfile").read_text(encoding="utf-8")
    assert "FROM qwen2.5:7b" in modelfile
    assert "Python mentor" in modelfile
    assert (txt_dest / "code_coach" / "README_MODEL_CARD.md").is_file()

    # 3. Voice TTS export -> adapter + use_my_voice.py
    vox_run = tmp_path / "vox_run"
    vox_run.mkdir()
    vox_cfg = TrainingConfig.from_preset(ModelFamily.SPEECHT5_TTS, QualityPreset.BEGINNER, project_name="studio_narrator")
    vox_cfg.save_json(vox_run / "config.json")
    (vox_run / "speaker_embedding.pt").write_bytes(b"spk")

    vox_dest = tmp_path / "voice_exports"
    export_lora_package(vox_run, vox_dest)
    script = (vox_dest / "studio_narrator" / "use_my_voice.py").read_text(encoding="utf-8")
    assert "SpeechT5ForTextToSpeech" in script
    assert "speaker_embedding.pt" in script


def test_discover_checkpoints_and_training_advice(tmp_path: Path):
    run_dir = tmp_path / "run_01"
    run_dir.mkdir()
    (run_dir / "checkpoint-epoch-4").mkdir()
    (run_dir / "checkpoint-epoch-4" / "lora.safetensors").write_bytes(b"4")
    (run_dir / "checkpoint-epoch-8").mkdir()
    (run_dir / "checkpoint-epoch-8" / "lora.safetensors").write_bytes(b"8")
    final_st = run_dir / "final.safetensors"
    final_st.write_bytes(b"12")
    (run_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "epochs": 12,
                "final_loss": 0.09,
                "best_loss": 0.05,
                "loss_history": [0.40, 0.32, 0.25, 0.19, 0.14, 0.10, 0.08, 0.06],
                "val_loss_history": [
                    {"epoch": 4, "loss": 0.22},
                    {"epoch": 8, "loss": 0.14},
                    {"epoch": 12, "loss": 0.21},
                ],
                "dry_run": False,
            }
        ),
        encoding="utf-8",
    )

    ckpts = discover_run_checkpoints(final_st)
    assert [c.epoch for c in ckpts] == [4, 8, 12]
    assert ckpts[1].is_best is True
    assert ckpts[1].label == "★ Best (Ep 8 • val 0.1400)"

    adv_over = analyze_training_advice(run_dir)
    assert adv_over["status"] == "warn"
    assert adv_over["source_label"] == "Measured from your run"
    assert "overfitting" in adv_over["headline"].lower() or "overfitting" in adv_over["advice"].lower()

    adv_good = analyze_training_advice(losses=[0.50, 0.40, 0.30, 0.20, 0.14, 0.10, 0.08, 0.07, 0.06])
    assert adv_good["status"] in ("ok", "info")


def test_step4_live_preview_gallery_and_step5_epoch_strength_grid_dry_run(tmp_path: Path):
    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    # Step 4: Live preview gallery adds clickable tile on sample event
    sample_png = tmp_path / "epoch_04_sample.png"
    Image.new("RGB", (256, 256), color=(30, 100, 200)).save(sample_png)
    assert win.train_page.preview_gallery_card.isVisible() is False
    win.train_page._handle_line(
        f"{EVENT_PREFIX}{json.dumps({'event': 'sample', 'epoch': 4, 'path': str(sample_png), 'prompt': 'ohwx portrait'})}"
    )
    assert win.train_page._preview_count == 1
    assert "Live Checkpoint Previews (1)" in win.train_page.preview_gallery_hdr.text()

    # Step 5: Epoch x Strength Grid in Dry-Run mode renders all 3 strength cells cleanly
    win.select_page(5)
    win.test_page.dry_run_check.setChecked(True)
    win.test_page.prompt_edit.setText("ohwx_grid studio portrait")
    win.test_page.set_eval_mode(True)
    assert win.test_page.out_stack.currentIndex() == 3

    win.test_page.run_btn.click()
    deadline = time.monotonic() + 25.0
    while time.monotonic() < deadline:
        app.processEvents()
        if win.test_page.run_btn.isEnabled() and "Done" in win.test_page.status_lbl.text():
            break
        time.sleep(0.05)

    assert win.test_page.run_btn.isEnabled()
    assert "Done" in win.test_page.status_lbl.text()
    assert len(win.test_page._grid_cells) == 3
    for cell in win.test_page._grid_cells.values():
        assert not cell.pixmap().isNull()

    win.close()


def test_ui_contrast_wording_and_step1_compact_toggle():
    app = _get_app()
    # WCAG AA contrast fix: text_muted is upgraded from #64748B to >= 6.4:1 (#94A3B8)
    assert PALETTE["text_muted"].upper() != "#64748B"

    win = MainWindow()
    win.show()
    app.processEvents()

    # Step 1 compact cards start collapsed (above the fold) and expand on toggle
    win.select_page(1)
    assert win.setup_page.details_toggle_btn.isChecked() is False
    first_card = next(iter(win.setup_page._modality_cards.values()))
    assert first_card.body_label.isVisible() is False
    win.setup_page.details_toggle_btn.click()
    assert first_card.body_label.isVisible() is True

    # Step 4 subtitle no longer exposes python -m lora_studio.worker technical jargon
    from PySide6.QtWidgets import QLabel

    train_texts = " ".join(lbl.text() for lbl in win.train_page.findChildren(QLabel))
    assert "python -m lora_studio.worker" not in train_texts

    # Voice Dataset Builder header no longer promises "16 kHz WAV clips"
    dlg_v = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.SPEECHT5_TTS)
    voice_texts = " ".join(lbl.text() for lbl in dlg_v.findChildren(QLabel))
    assert "16 kHz WAV" not in voice_texts
    assert "native-rate WAV clips" in voice_texts
    dlg_v.close()

    win.close()


def test_voice_evaluation_peft_file_normalization_checkpoints_and_builtin_player(tmp_path: Path):
    """Regression test for Voice Step 5: adapter_model.safetensors -> folder, no stale ohwx prompt, built-in player."""
    from lora_studio.core.inference import resolve_peft_adapter_dir, resolve_speaker_embedding_path

    run_dir = tmp_path / "DanielVoice" / "run_20261211_200925"
    run_dir.mkdir(parents=True)
    cfg = TrainingConfig.from_preset(ModelFamily.SPEECHT5_TTS, QualityPreset.BALANCED, project_name="DanielVoice")
    cfg.save_json(run_dir / "config.json")
    (run_dir / "adapter_config.json").write_text("{}", encoding="utf-8")
    adapter_file = run_dir / "adapter_model.safetensors"
    adapter_file.write_bytes(b"peft")
    spk_file = run_dir / "speaker_embedding.pt"
    spk_file.write_bytes(b"emb")
    (run_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "modality": "voice",
                "model_family": "speecht5_tts",
                "epochs": 12,
                "final_loss": 0.6421,
                "best_loss": 0.5760,
                "dry_run": False,
            }
        ),
        encoding="utf-8",
    )
    for ep in (4, 8):
        ck = run_dir / f"checkpoint_epoch_{ep:02d}"
        ck.mkdir()
        (ck / "adapter_config.json").write_text("{}", encoding="utf-8")
        (ck / "adapter_model.safetensors").write_bytes(b"ck")

    # 1. File inside PEFT folder normalizes to parent directory & finds speaker embedding from checkpoint too
    assert resolve_peft_adapter_dir(adapter_file) == run_dir
    assert resolve_speaker_embedding_path(run_dir / "checkpoint_epoch_04") == spk_file

    # 2. Underscore checkpoint names are discovered cleanly as PEFT folders
    ckpts = discover_run_checkpoints(adapter_file)
    assert [c.label for c in ckpts] == ["Epoch 4", "Epoch 8", "Final (Ep 12)"]
    assert all(c.path.is_dir() for c in ckpts)

    # 3. Voice TTS advice is modality-aware (never mentions Image Strength 0.6-1.0 or 'looks sharp')
    adv = analyze_training_advice(adapter_file)
    assert "strength 0.6" not in adv["advice"].lower()
    assert "looks sharp" not in adv["advice"].lower()

    # 4. Step 5 UI normalizes adapter_model.safetensors, clears stale ohwx_ image prompt, shows presets & waveforms
    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    win.select_page(5)
    win.test_page.prompt_edit.setText("ohwx_new_lora_project, warm natural lighting, sharp focus")
    win.test_page.set_lora_path(str(adapter_file))
    app.processEvents()

    assert Path(win.test_page.lora_path_edit.text()) == run_dir
    assert not win.test_page.prompt_edit.text().lower().startswith("ohwx_")
    assert win.test_page.voice_presets_row.isVisible() is True
    assert win.test_page.checkpoint_combo.isVisible() is True
    assert win.test_page.checkpoint_combo.count() == 3
    assert "Speak" in win.test_page.run_btn.text()

    # Run Voice Dry-Run -> populates both waveform previews and enables Play / Save Clip buttons
    win.test_page.dry_run_check.setChecked(True)
    win.test_page.run_btn.click()
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        app.processEvents()
        if win.test_page.run_btn.isEnabled() and "Done" in win.test_page.status_lbl.text():
            break
        time.sleep(0.05)

    assert win.test_page.play_lora_btn.isEnabled() is True
    assert win.test_page.play_base_btn.isEnabled() is True
    assert win.test_page.save_lora_wav_btn.isEnabled() is True
    assert len(win.test_page.lora_waveform._bars) > 10
    assert len(win.test_page.base_waveform._bars) > 10

    win.close()


def test_hf_token_format_validation_guide_dialog_and_step3_model_status():
    from PySide6.QtWidgets import QLabel
    from lora_studio.core.system_info import validate_hf_token_format
    from lora_studio.ui.hf_token_dialog import HFTokenGuideDialog

    # Format checks catch common beginner mistakes (blank, nickname instead of secret, spaces, too short)
    ok, _ = validate_hf_token_format("")
    assert ok is False
    ok, msg = validate_hf_token_format("LoRA Studio")
    assert ok is False and "spaces" in msg.lower()
    ok, msg = validate_hf_token_format("MyTokenNameWithoutPrefix")
    assert ok is False and "hf_" in msg
    ok, _ = validate_hf_token_format("hf_short")
    assert ok is False
    ok, _ = validate_hf_token_format("hf_" + "a" * 34)
    assert ok is True

    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    # Open model (SDXL / SD1.5) clearly states NO token needed
    win.select_page(3)
    assert "not needed" in win.settings_page.hf_status_lbl.text().lower()

    # Gated model (FLUX.1-dev) explains Read token + license acceptance
    win.setup_page._on_model_clicked(ModelFamily.FLUX.value)
    win.select_page(3)
    assert "flux" in win.settings_page.hf_status_lbl.text().lower()
    assert win.settings_page.hf_guide_btn.isVisible()

    # Guide dialog renders exact Read-token + license instructions cleanly
    dlg = HFTokenGuideDialog(
        model_name="Flux.1",
        model_repo="black-forest-labs/FLUX.1-dev",
        requires_token=True,
    )
    all_text = " ".join(lbl.text() for lbl in dlg.findChildren(QLabel))
    assert "Read" in all_text
    assert "Agree and access repository" in all_text
    assert "hf_..." in all_text
    dlg.close()
    win.close()
