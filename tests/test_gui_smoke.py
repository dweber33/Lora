"""Offscreen PySide6 GUI smoke tests across Image, Text (LLM), and Voice modalities."""

from __future__ import annotations

import os
import struct
import wave
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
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


def test_main_window_multimodal_navigation_and_sync(tmp_path: Path):
    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    # Visit all 5 pages
    for idx in range(5):
        win.select_page(idx)
        assert win.stack.currentIndex() == idx

    # 1. Image mode
    win.select_page(0)
    win.setup_page._on_model_clicked(ModelFamily.FLUX.value)
    win.setup_page._on_preset_clicked(QualityPreset.HIGH_QUALITY.value)
    assert win.config.modality == Modality.IMAGE.value
    assert win.config.lora_rank == 32

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (1024, 1024), color=(50 * i, 120, 200)).save(img_dir / f"portrait_{i}.png")
    win.select_page(1)
    win.dataset_page._set_folder(str(img_dir))
    assert win.dataset_page.mode_stack.currentIndex() == 0
    assert win.dataset_page.summary.image_count == 4

    # 2. Switch to Text / LLM mode
    win.select_page(0)
    win.setup_page._on_modality_clicked(Modality.TEXT.value)
    assert win.config.modality == Modality.TEXT.value
    assert win.config.model_family == ModelFamily.QWEN25_3B.value

    txt_file = create_starter_text_dataset(tmp_path / "train.jsonl")
    win.select_page(1)
    win.dataset_page._set_text_file(str(txt_file))
    assert win.dataset_page.mode_stack.currentIndex() == 1
    assert win.dataset_page.text_summary.example_count == 5

    # Step 3 shows Text controls (System Prompt visible, Trigger Word hidden)
    win.select_page(2)
    assert win.settings_page.system_prompt_block.isVisible()
    assert not win.settings_page.trigger_block.isVisible()
    win.settings_page.toggle_adv_btn.setChecked(True)
    assert win.settings_page.adv_card.isVisible()
    assert win.settings_page.seq_len_block.isVisible()

    # 3. Switch to Voice / Audio mode
    win.select_page(0)
    win.setup_page._on_modality_clicked(Modality.VOICE.value)
    assert win.config.modality == Modality.VOICE.value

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

    # Step 4 preflight ready in dry-run mode
    win.select_page(3)
    win.train_page.dry_run_check.setChecked(True)
    assert win.train_page.start_btn.isEnabled()

    win.close()
