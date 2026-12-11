"""Tests for the Guided Dataset Builder blueprints, prep engines, and wizard GUI."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from lora_studio.core.dataset import read_caption, scan_dataset
from lora_studio.core.dataset_builder import (
    GOAL_BLUEPRINTS,
    build_text_scaffold,
    compose_guided_caption,
    create_voice_workspace,
    generate_voice_recording_script,
    get_blueprints_for_modality,
    prepare_image_dataset,
    suggest_trigger_word,
)
from lora_studio.core.presets import Modality
from lora_studio.core.text_dataset import scan_text_dataset
from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog
from lora_studio.ui.theme import STYLESHEET


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(STYLESHEET)
    return app


def test_blueprints_exist_for_all_modalities():
    assert len(get_blueprints_for_modality(Modality.IMAGE)) == 4
    assert len(get_blueprints_for_modality(Modality.TEXT)) == 3
    assert len(get_blueprints_for_modality(Modality.VOICE)) == 2
    for bp in GOAL_BLUEPRINTS.values():
        assert len(bp.checklist) >= 3
        assert len(bp.dos) >= 2
        assert len(bp.donts) >= 1


def test_trigger_word_and_caption_composition():
    assert suggest_trigger_word("Baxter") == "ohwx_baxter"
    assert suggest_trigger_word("sks_style") == "sks_style"
    cap = compose_guided_caption("ohwx_baxter", class_word="dog", tags=["close-up portrait", "natural daylight"])
    assert cap == "ohwx_baxter dog, close-up portrait, natural daylight"


def test_prepare_image_dataset_rotates_resizes_dedups_and_captions(tmp_path: Path):
    src = tmp_path / "raw_photos"
    src.mkdir()

    # 1. Oversized photo (2400x1600 -> should resize to max 1536)
    big = Image.new("RGB", (2400, 1600), color=(40, 120, 200))
    big.save(src / "big.jpg")

    # 2. Exact byte duplicate of big.jpg -> should be skipped
    (src / "big_copy.jpg").write_bytes((src / "big.jpg").read_bytes())

    # 3. Portrait phone photo with EXIF Orientation=6 (800x400 raw -> 400x800 upright)
    phone = Image.new("RGB", (800, 400), color=(200, 90, 90))
    exif = phone.getexif()
    exif[274] = 6
    phone.save(src / "phone.jpg", exif=exif)

    # 4. Tiny blurry thumbnail (128x128 -> should be skipped)
    Image.new("RGB", (128, 128), color=(10, 10, 10)).save(src / "tiny.png")

    dest = tmp_path / "prepared"
    report = prepare_image_dataset(
        [src],
        dest,
        trigger_word="ohwx_baxter",
        class_word="dog",
        default_tags=["natural daylight"],
        max_long_edge=1536,
        min_short_edge=256,
        skip_duplicates=True,
    )
    assert report.copied_count == 2
    assert report.skipped_duplicates == 1
    assert report.skipped_tiny == 1
    assert report.rotated_exif_count == 1
    assert report.resized_count == 1
    assert report.captions_written == 2

    summary = scan_dataset(dest, target_resolution=1024, trigger_word="ohwx_baxter")
    assert summary.image_count == 2
    assert summary.captioned_count == 2
    dims = sorted((i.width, i.height) for i in summary.items)
    assert (400, 800) in dims  # EXIF rotated upright
    assert (1536, 1024) in dims  # Downscaled preserving 3:2 aspect ratio
    assert "ohwx_baxter dog, natural daylight" == read_caption(summary.items[0].image_path)


def test_text_scaffold_and_voice_workspace_generation(tmp_path: Path):
    cards = build_text_scaffold("text_style", persona_or_tone="warm coach", topic_domain="espresso")
    assert len(cards) >= 6
    assert "espresso" in cards[0].system.lower()
    # Fresh scaffold cards must have EMPTY response so placeholder text is never trained on!
    assert all(c.response == "" for c in cards)
    assert all(not c.is_valid for c in cards)

    lines = generate_voice_recording_script(num_lines=80, custom_terms=["RTX 5070 Ti", "PyTorch"])
    assert len(lines) == 80
    assert any("RTX 5070 Ti" in ln for ln in lines)
    assert any("PyTorch" in ln for ln in lines)

    voice_dir = tmp_path / "voice_ws"
    script_file, count = create_voice_workspace(voice_dir, lines[:12], speaker_name="daniel")
    assert count == 12
    assert script_file.exists()
    assert (voice_dir / "metadata.csv").exists()
    assert (voice_dir / "daniel_001.txt").exists()


def test_placeholder_responses_are_rejected_by_scanner(tmp_path: Path):
    ds = tmp_path / "bad.jsonl"
    ds.write_text(
        '{"prompt": "Q1", "response": "[Write your ideal friendly answer about coffee here]"}\n'
        '{"prompt": "Q2", "response": "Grind fresh beans just before brewing."}\n',
        encoding="utf-8",
    )
    summary = scan_text_dataset(ds)
    assert summary.example_count == 2
    assert summary.items[0].is_valid is False
    assert summary.items[1].is_valid is True


def test_dataset_builder_dialog_gui_all_three_modalities(tmp_path: Path):
    app = _get_app()

    # 1. Image wizard flow
    img_raw = tmp_path / "raw_imgs"
    img_raw.mkdir()
    Image.new("RGB", (600, 600), color=(90, 160, 210)).save(img_raw / "shot1.png")

    dlg_img = DatasetBuilderDialog(Modality.IMAGE)
    dlg_img.show()
    app.processEvents()
    dlg_img.go_to_stage(1)
    dlg_img.go_to_stage(2)
    dlg_img.img_subject_edit.setText("Baxter")
    dlg_img._generate_trigger()
    dlg_img.img_out_edit.setText(str(tmp_path / "out_imgs"))
    dlg_img._selected_photo_sources = [img_raw]
    dlg_img._run_image_prep()
    assert dlg_img.finish_btn.isEnabled()
    dlg_img._on_finish()
    assert dlg_img.result_data is not None
    assert dlg_img.result_data.trigger_word == "ohwx_baxter"
    dlg_img.close()

    # 2. Text flashcard flow — filling 1 of 8 cards must save ONLY that 1 answered card!
    dlg_txt = DatasetBuilderDialog(Modality.TEXT)
    dlg_txt.go_to_stage(2)
    dlg_txt.txt_topic_edit.setText("woodworking")
    dlg_txt.txt_out_edit.setText(str(tmp_path / "wood.jsonl"))
    dlg_txt._generate_text_cards()
    dlg_txt.fc_response_edit.setPlainText("Start with sharp chisels and measure twice.")
    dlg_txt._save_built_text_dataset()
    loaded_txt = scan_text_dataset(tmp_path / "wood.jsonl")
    assert loaded_txt.example_count == 1
    assert loaded_txt.items[0].response == "Start with sharp chisels and measure twice."
    dlg_txt.close()

    # 3. Voice teleprompter flow
    dlg_v = DatasetBuilderDialog(Modality.VOICE)
    dlg_v.go_to_stage(2)
    dlg_v.v_speaker_edit.setText("daniel")
    dlg_v.v_count_spin.setValue(8)
    dlg_v.v_out_edit.setText(str(tmp_path / "voice_out"))
    dlg_v._run_voice_workspace_build()
    assert dlg_v.finish_btn.isEnabled()
    assert (tmp_path / "voice_out" / "RECORDING_SCRIPT.txt").exists()
    dlg_v.close()
