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
    win.select_page(1)
    win.dataset_page._set_folder(str(ds_dir))
    win.select_page(3)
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


def test_try_your_lora_tab_dry_run_comparison():
    """End-to-end GUI test for the new Step 5 'Try Your LoRA' playground."""
    app = _get_app()
    win = MainWindow()
    win.show()
    win.select_page(4)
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

    for idx in range(6):
        win.select_page(idx)
        assert win.stack.currentIndex() == idx

    # Text mode
    win.select_page(0)
    win.setup_page._on_modality_clicked(Modality.TEXT.value)
    assert win.config.modality == Modality.TEXT.value
    txt_file = create_starter_text_dataset(tmp_path / "train.jsonl")
    win.select_page(1)
    win.dataset_page._set_text_file(str(txt_file))
    assert win.dataset_page.mode_stack.currentIndex() == 1
    assert win.dataset_page.text_summary.example_count == 5

    # Step 3 shows Text controls + HF token field
    win.select_page(2)
    assert win.settings_page.system_prompt_block.isVisible()
    assert not win.settings_page.trigger_block.isVisible()
    win.settings_page.hf_token_edit.setText("hf_test_secret_token")
    assert win.train_page._hf_token == "hf_test_secret_token"

    # Voice mode
    win.select_page(0)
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

    win.select_page(1)
    win.dataset_page._set_voice_folder(str(voice_dir))
    assert win.dataset_page.mode_stack.currentIndex() == 2
    assert win.dataset_page.voice_summary.clip_count == 1

    win.close()
