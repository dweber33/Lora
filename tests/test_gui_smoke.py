"""Offscreen PySide6 GUI tests including clicking Start in dry-run mode and Stop-vs-Next-Run safety."""

from __future__ import annotations

import os
import struct
import time
import wave
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication

from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.text_dataset import create_starter_text_dataset
from lora_studio.core.voice_dataset import write_transcript
from lora_studio.ui.main_window import MainWindow
from lora_studio.ui.theme import STYLESHEET


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(STYLESHEET)
    return app


def test_gui_clicking_start_launches_packaged_worker_and_completes(tmp_path: Path):
    """Regression test for Bug #1: clicking Start in GUI must launch `python -m lora_studio.worker` cleanly."""
    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    ds_dir = tmp_path / "imgs"
    ds_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (512, 512), color=(40 * i, 100, 180)).save(ds_dir / f"sample_{i}.png")
        (ds_dir / f"sample_{i}.txt").write_text(f"ohwx_gui sample {i}", encoding="utf-8")

    win.config.output_dir = str(tmp_path / "outputs")
    win.select_page(2)
    win.dataset_page._set_folder(str(ds_dir))
    win.select_page(4)
    win.train_page.dry_run_check.setChecked(True)
    app.processEvents()

    assert win.train_page.start_btn.isEnabled()
    win.train_page.start_btn.click()

    # Wait for the real QProcess worker to finish streaming events
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        app.processEvents()
        if not win.train_page.is_running() and win.train_page.progress_bar.value() == 100:
            break
        time.sleep(0.05)

    assert not win.train_page.is_running()
    assert win.train_page.progress_bar.value() == 100
    assert "Done" in win.train_page.stage_card.value_label.text()
    assert len(win.train_page.loss_chart._points) >= 10
    assert win.train_page._last_output_dir is not None
    assert (win.train_page._last_output_dir / "training_summary.json").exists()

    win.close()


def test_stop_fallback_timer_never_kills_a_newer_process():
    """Regression test: a stale Stop timer bound to Run A must NOT kill Run B."""
    app = _get_app()
    win = MainWindow()

    killed_a = False
    killed_b = False

    class _FakeProc:
        def __init__(self, name: str):
            self.name = name

        def state(self):
            return QProcess.ProcessState.Running

        def kill(self):
            nonlocal killed_a, killed_b
            if self.name == "A":
                killed_a = True
            else:
                killed_b = True

        def terminate(self):
            self.kill()

    proc_a = _FakeProc("A")
    proc_b = _FakeProc("B")

    # Run B is now active when Run A's stale timer fires
    win.train_page._process = proc_b  # type: ignore[assignment]
    win.train_page._force_stop_if_needed(proc_a)  # type: ignore[arg-type]

    assert killed_a is False
    assert killed_b is False

    # When Run B's OWN timer fires, Run B IS stopped
    win.train_page._force_stop_if_needed(proc_b)  # type: ignore[arg-type]
    assert killed_b is True

    win.train_page._process = None
    win.close()
    app.processEvents()


def test_process_error_resets_train_page_buttons():
    """Regression test: QProcess.errorOccurred must unlock UI buttons cleanly."""
    app = _get_app()
    win = MainWindow()
    fake = QProcess()
    win.train_page._process = fake
    win.train_page.start_btn.setEnabled(False)
    win.train_page.stop_btn.setEnabled(True)

    win.train_page._on_process_error(fake, QProcess.ProcessError.FailedToStart)
    assert win.train_page._process is None
    assert win.train_page.stop_btn.isEnabled() is False
    assert "Launch Error" in win.train_page.stage_card.value_label.text()
    win.close()
    app.processEvents()


def test_post_completion_teardown_crash_does_not_overwrite_done_state():
    """Regression test: Windows CUDA DLL teardown crash (0xC0000005) after `completed` must NOT show Launch Error."""
    import json
    from lora_studio.core.trainer import EVENT_PREFIX

    app = _get_app()
    win = MainWindow()
    fake = QProcess()
    win.train_page._process = fake
    win.train_page._received_terminal_event = False
    win.train_page.start_btn.setEnabled(False)
    win.train_page.stop_btn.setEnabled(True)

    # Simulate worker emitting clean completed event right before Windows CUDA teardown crash
    completed_line = EVENT_PREFIX + json.dumps({"event": "completed", "output_dir": "/tmp/fake_run", "output_file": "/tmp/fake_run"})
    win.train_page._handle_line(completed_line)
    assert win.train_page._received_terminal_event is True
    assert win.train_page.stage_card.value_label.text() == "Done ✓"

    # QProcess fires Crashed followed by finished(-1073741819)
    win.train_page._on_process_error(fake, QProcess.ProcessError.Crashed)
    win.train_page._on_process_finished(fake, -1073741819, QProcess.ExitStatus.CrashExit)
    assert win.train_page.stage_card.value_label.text() == "Done ✓"
    assert "Could not launch worker process" not in win.train_page.log_view.toPlainText()
    assert win.train_page.stop_btn.isEnabled() is False

    # Same protection on Step 5 TestLoRAPage
    fake_t = QProcess()
    win.test_page._process = fake_t
    win.test_page._received_terminal_event = True
    win.test_page.status_lbl.setText("Done ✓ — Click Play on either card below to listen side-by-side.")
    win.test_page._on_error(fake_t, QProcess.ProcessError.Crashed)
    win.test_page._on_finished(fake_t, -1073741819, QProcess.ExitStatus.CrashExit)
    assert win.test_page.status_lbl.text().startswith("Done ✓")
    assert win.test_page.run_btn.isEnabled() is True

    win.close()
    app.processEvents()


def test_try_your_lora_tab_dry_run_comparison():
    """End-to-end GUI test for the new Step 5 'Try Your LoRA' playground."""
    app = _get_app()
    win = MainWindow()
    win.show()
    win.select_page(5)
    win.test_page.dry_run_check.setChecked(True)
    win.test_page.prompt_edit.setText("ohwx_test sunny portrait")
    win.test_page.run_btn.click()

    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        app.processEvents()
        if win.test_page.run_btn.isEnabled() and "Done" in win.test_page.status_lbl.text():
            break
        time.sleep(0.05)

    assert win.test_page.run_btn.isEnabled()
    assert "Done" in win.test_page.status_lbl.text()
    win.close()


def test_main_window_multimodal_navigation_and_sync(tmp_path: Path):
    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    # Default landing screen is Projects & Stats (index 0)
    assert win.stack.currentIndex() == 0

    for idx in range(7):
        win.select_page(idx)
        assert win.stack.currentIndex() == idx

    # Text mode (Step 1 is index 1, Step 2 is index 2, Step 3 is index 3)
    win.select_page(1)
    win.setup_page._on_modality_clicked(Modality.TEXT.value)
    assert win.config.modality == Modality.TEXT.value
    txt_file = create_starter_text_dataset(tmp_path / "train.jsonl")
    win.select_page(2)
    win.dataset_page._set_text_file(str(txt_file))
    assert win.dataset_page.mode_stack.currentIndex() == 1
    assert win.dataset_page.text_summary.example_count == 5

    # Step 3 (Tuning & Advanced) shows Text controls + HF token field without duplicating LoRA Name
    win.select_page(3)
    assert not hasattr(win.settings_page, "project_name_edit")
    assert win.settings_page.system_prompt_block.isVisible()
    assert not win.settings_page.trigger_block.isVisible()
    win.settings_page.hf_token_edit.setText("hf_test_secret_token")
    assert win.train_page._hf_token == "hf_test_secret_token"

    # Voice mode
    win.select_page(1)
    win.setup_page._on_modality_clicked(Modality.VOICE.value)
    voice_dir = tmp_path / "voice"
    voice_dir.mkdir()
    wav_p = voice_dir / "line_01.wav"
    with wave.open(str(wav_p), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(struct.pack("<16000h", *([0] * 16000)))
    write_transcript(wav_p, "Testing voice mode.")

    win.select_page(2)
    win.dataset_page._set_voice_folder(str(voice_dir))
    assert win.dataset_page.mode_stack.currentIndex() == 2
    assert win.dataset_page.voice_summary.clip_count == 1

    win.close()


def test_try_it_flux_kwargs_run_config_autodetect_4bit_and_gpu_lock(tmp_path: Path, monkeypatch):
    import inspect
    from PySide6.QtWidgets import QMessageBox
    from lora_studio.core.config import TrainingConfig
    from lora_studio.core.inference import build_image_lora_call_kwargs, resolve_lora_run_metadata
    from lora_studio.core.presets import ModelFamily, QualityPreset
    from lora_studio.core.trainer import _resample_waveform

    # 1. Flux uses joint_attention_kwargs (never cross_attention_kwargs); SD/SDXL use cross_attention_kwargs
    assert build_image_lora_call_kwargs(ModelFamily.FLUX, 0.85) == {"joint_attention_kwargs": {"scale": 0.85}}
    assert build_image_lora_call_kwargs(ModelFamily.SDXL, 0.85) == {"cross_attention_kwargs": {"scale": 0.85}}
    assert build_image_lora_call_kwargs(ModelFamily.SD15, 0.70) == {"cross_attention_kwargs": {"scale": 0.70}}

    # 2. _resample_waveform must never log the SpeechBrain speaker warning
    assert "SpeechBrain" not in inspect.getsource(_resample_waveform)

    # 3. Try It auto-detects Flux + 4-bit from an older run's config.json even when Step 1 is SD15
    flux_run = tmp_path / "old_flux_run"
    flux_run.mkdir()
    flux_cfg = TrainingConfig.from_preset(ModelFamily.FLUX, QualityPreset.BEGINNER, project_name="flux_face")
    flux_cfg.save_json(flux_run / "config.json")
    flux_file = flux_run / "flux_face.safetensors"
    flux_file.write_bytes(b"fake")

    meta = resolve_lora_run_metadata(flux_file)
    assert meta is not None
    assert meta["model_family"] == ModelFamily.FLUX.value
    assert meta["use_4bit_qlora"] is True

    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()
    win.setup_page._on_model_clicked(ModelFamily.SD15.value)
    assert win.config.model_family == ModelFamily.SD15.value

    win.select_page(5)
    win.test_page.set_lora_path(str(flux_file))
    req_flux = win.test_page.build_inference_request(tmp_path / "out1")
    assert req_flux.model_family == ModelFamily.FLUX.value
    assert req_flux.base_model == "black-forest-labs/FLUX.1-dev"
    assert req_flux.use_4bit is True

    # 4. Also auto-detects Qwen 7B 4-bit QLoRA and non-English Whisper language from run config.json
    qwen_run = tmp_path / "old_qwen7b"
    qwen_run.mkdir()
    q_cfg = TrainingConfig.from_preset(ModelFamily.QWEN25_7B, QualityPreset.BEGINNER)
    q_cfg.save_json(qwen_run / "config.json")
    win.test_page.set_lora_path(str(qwen_run))
    req_q = win.test_page.build_inference_request(tmp_path / "out2")
    assert req_q.model_family == ModelFamily.QWEN25_7B.value
    assert req_q.use_4bit is True
    assert req_q.greedy is True

    whisper_run = tmp_path / "old_whisper_es"
    whisper_run.mkdir()
    w_cfg = TrainingConfig.from_preset(ModelFamily.WHISPER_SMALL, QualityPreset.BEGINNER)
    w_cfg.whisper_language = "es"
    w_cfg.save_json(whisper_run / "config.json")
    win.test_page.set_lora_path(str(whisper_run))
    req_w = win.test_page.build_inference_request(tmp_path / "out3")
    assert req_w.whisper_language == "es"

    # 5. GPU mutual exclusion: Try It cannot start while Training is running (and vice versa)
    warnings_shown: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda _p, title, msg: warnings_shown.append(f"{title}: {msg}"))

    monkeypatch.setattr(win.train_page, "is_running", lambda: True)
    win.test_page.dry_run_check.setChecked(True)
    win.test_page.run_test()
    assert win.test_page.is_running() is False
    assert any("GPU Busy" in w and "Training" in w for w in warnings_shown)

    warnings_shown.clear()
    monkeypatch.setattr(win.train_page, "is_running", lambda: False)
    monkeypatch.setattr(win.test_page, "is_running", lambda: True)
    win.train_page.start_training()
    assert any("GPU Busy" in w and "Try Your LoRA" in w for w in warnings_shown)

    win.close()


def test_clicking_guided_dataset_builder_button_opens_dialog(monkeypatch):
    """Regression test: QPushButton.clicked(bool) must not pass False as resume_session_path."""
    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    opened_modalities: list[Modality] = []

    def _fake_exec(self_dlg: DatasetBuilderDialog) -> int:
        opened_modalities.append(self_dlg.modality)
        return int(DatasetBuilderDialog.DialogCode.Rejected)

    monkeypatch.setattr(DatasetBuilderDialog, "exec", _fake_exec)

    win.select_page(2)
    win.dataset_page.builder_btn.click()
    app.processEvents()

    assert opened_modalities == [Modality.IMAGE]
    win.close()


def test_scroll_wheel_over_settings_controls_scrolls_page_without_changing_values():
    """Regression test: Mouse-wheel scrolling over spinboxes, dropdowns, or sliders must NOT mutate settings."""
    from PySide6.QtCore import QCoreApplication, QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QScrollArea

    app = _get_app()
    win = MainWindow()
    win.show()
    win.select_page(3)  # Step 3 — Tuning & Advanced Settings
    sp = win.settings_page
    sp.toggle_adv_btn.setChecked(True)
    app.processEvents()

    def _wheel(target, dy: int = -120) -> None:
        ev = QWheelEvent(
            QPointF(5.0, 5.0),
            QPointF(5.0, 5.0),
            QPoint(0, 0),
            QPoint(0, dy),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QCoreApplication.sendEvent(target, ev)
        app.processEvents()

    orig_rank = sp.rank_spin.value()
    orig_epochs = sp.epochs_spin.value()
    orig_lr = sp.lr_spin.value()
    orig_prec = sp.precision_combo.currentIndex()

    # Scroll over spinbox directly, over its inner QLineEdit, over double spinbox, and over combo box
    _wheel(sp.rank_spin, -120)
    _wheel(sp.rank_spin.lineEdit(), 120)
    _wheel(sp.epochs_spin, 120)
    _wheel(sp.lr_spin, 120)
    _wheel(sp.precision_combo, -120)

    assert sp.rank_spin.value() == orig_rank
    assert sp.epochs_spin.value() == orig_epochs
    assert sp.lr_spin.value() == orig_lr
    assert sp.precision_combo.currentIndex() == orig_prec

    # Confirm the scroll area itself still scrolls smoothly when wheeling over a hovered control
    scroll_area = sp.findChild(QScrollArea)
    assert scroll_area is not None
    vbar = scroll_area.verticalScrollBar()
    if vbar.maximum() > 0:
        vbar.setValue(0)
        _wheel(sp.rank_spin, -240)
        assert vbar.value() > 0

    # Also verify Step 5 strength slider is protected from accidental wheel scrolling
    orig_strength = win.test_page.strength_slider.value()
    _wheel(win.test_page.strength_slider, 120)
    assert win.test_page.strength_slider.value() == orig_strength

    win.close()
    app.processEvents()


def test_advanced_settings_default_hints_single_field_reset_and_reset_all():
    """Step 3 Advanced Settings must display live preset defaults, highlight modifications, and support single/full reset."""
    app = _get_app()
    win = MainWindow()
    win.show()
    win.select_page(3)
    sp = win.settings_page
    sp.toggle_adv_btn.setChecked(True)
    app.processEvents()

    defaults = sp.get_preset_defaults()

    # Initially at preset defaults: 0 modified, Reset All disabled, per-field default hints visible
    assert sp.modified_advanced_fields() == []
    assert sp.reset_adv_btn.isEnabled() is False
    rank_badge, rank_rst = sp._default_hints["lora_rank"]
    assert f"Default: {defaults.lora_rank}" in rank_badge.text()
    assert "Modified" not in rank_badge.text()
    assert rank_rst.isVisible() is False

    # Customize a basic field (must NOT be wiped by Reset Advanced!) + modify 3 advanced settings
    custom_out = "C:/custom_keep_me"
    sp.output_dir_edit.setText(custom_out)
    new_rank = defaults.lora_rank + 8
    new_epochs = defaults.epochs + 4
    sp.rank_spin.setValue(new_rank)
    sp.epochs_spin.setValue(new_epochs)
    sp.grad_ckpt_check.setChecked(not defaults.gradient_checkpointing)
    app.processEvents()

    assert set(sp.modified_advanced_fields()) == {"lora_rank", "epochs", "gradient_checkpointing"}
    assert "Modified" in rank_badge.text()
    assert f"Default: {defaults.lora_rank}" in rank_badge.text()
    assert rank_rst.isVisible() is True
    assert "(3 modified)" in sp.toggle_adv_btn.text()
    assert sp.reset_adv_btn.isEnabled() is True

    # Single-field reset reverts ONLY lora_rank
    rank_rst.click()
    app.processEvents()
    assert sp.rank_spin.value() == defaults.lora_rank
    assert sp.epochs_spin.value() == new_epochs
    assert set(sp.modified_advanced_fields()) == {"epochs", "gradient_checkpointing"}
    assert rank_rst.isVisible() is False

    # Reset All restores remaining advanced settings while keeping basic project fields intact
    sp.reset_adv_btn.click()
    app.processEvents()
    assert sp.modified_advanced_fields() == []
    assert sp.epochs_spin.value() == defaults.epochs
    assert sp.grad_ckpt_check.isChecked() == defaults.gradient_checkpointing
    assert sp.reset_adv_btn.isEnabled() is False
    assert "modified" not in sp.toggle_adv_btn.text().lower()
    assert sp.output_dir_edit.text() == custom_out

    win.close()
    app.processEvents()
