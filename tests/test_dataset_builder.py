"""Tests for Shot-by-Shot Coach blueprints, per-photo quality checks, top-crop alignment, coverage, and GUI."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw
from PySide6.QtWidgets import QApplication

from lora_studio.core.dataset import read_caption, scan_dataset
from lora_studio.core.dataset_builder import (
    GOAL_BLUEPRINTS,
    analyze_photo_drafts,
    apply_base_caption_to_unedited,
    build_text_scaffold,
    compose_guided_caption,
    compute_coverage_progress,
    compute_square_crop_box,
    create_voice_workspace,
    crop_image_aligned,
    generate_voice_recording_script,
    get_blueprint,
    get_blueprints_for_modality,
    prepare_image_dataset,
    prepare_image_dataset_from_drafts,
    suggest_trigger_word,
)
from lora_studio.core.presets import Modality, ModelFamily
from lora_studio.core.text_dataset import scan_text_dataset
from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog
from lora_studio.ui.theme import STYLESHEET


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(STYLESHEET)
    return app


def _make_sharp_image(size: tuple[int, int] = (900, 900), dark_rgb: tuple[int, int, int] = (55, 80, 120)) -> Image.Image:
    """Create a crisp high-contrast patterned image that passes sharpness and brightness checks."""
    im = Image.new("RGB", size, color=(150, 165, 180))
    draw = ImageDraw.Draw(im)
    step = 40
    for y in range(0, size[1], step):
        for x in range(0, size[0], step):
            if ((x // step) + (y // step)) % 2 == 0:
                draw.rectangle([x, y, x + step - 1, y + step - 1], fill=dark_rgb)
    return im


def test_shot_by_shot_blueprints_golden_rules_and_caption_examples():
    assert len(get_blueprints_for_modality(Modality.IMAGE)) == 4
    assert len(get_blueprints_for_modality(Modality.TEXT)) == 3
    assert len(get_blueprints_for_modality(Modality.VOICE)) == 2

    person_bp = get_blueprint("image_person")
    cats = {c.key: c for c in person_bp.shot_categories}
    assert set(cats.keys()) == {"close_up", "medium", "full_body", "side_profile"}
    assert cats["close_up"].target_count == 8
    assert len(cats["close_up"].concrete_shots) == 8
    assert cats["medium"].target_count == 6
    assert len(cats["medium"].concrete_shots) == 6
    assert cats["full_body"].target_count == 4
    assert len(cats["full_body"].concrete_shots) == 4
    assert cats["side_profile"].target_count == 2
    assert len(cats["side_profile"].concrete_shots) == 2

    # Golden rules cover variety, caption rule, lens/authenticity, and hair/beard consistency
    rules_joined = " ".join(person_bp.golden_rules).lower()
    assert "vary everything except your face" in rules_joined
    assert "do not over-describe permanent facial traits" in rules_joined
    assert "ai-swapped backgrounds" in rules_joined
    assert "2× portrait lens" in rules_joined or "portrait lens" in rules_joined
    assert "hairstyle" in rules_joined and "facial hair" in rules_joined

    # Every image blueprint has concrete shot categories + Good vs Weak caption examples
    for bp in get_blueprints_for_modality(Modality.IMAGE):
        assert len(bp.shot_categories) >= 3
        assert bp.caption_example is not None
        assert len(bp.caption_example.good_caption) > 15
        assert len(bp.caption_example.weak_caption) > 5


def test_portrait_top_center_bottom_crop_alignment():
    # 600x1000 tall portrait: red top (head), blue middle, green bottom
    im = Image.new("RGB", (600, 1000), color=(0, 0, 220))
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, 599, 199], fill=(230, 30, 30))      # Top head band
    draw.rectangle([0, 800, 599, 999], fill=(30, 210, 40))    # Bottom feet band

    assert compute_square_crop_box(600, 1000, "top") == (0, 0, 600, 600)
    assert compute_square_crop_box(600, 1000, "center") == (0, 200, 600, 800)
    assert compute_square_crop_box(600, 1000, "bottom") == (0, 400, 600, 1000)

    top_crop = crop_image_aligned(im, "top")
    assert top_crop.size == (600, 600)
    assert top_crop.getpixel((300, 50)) == (230, 30, 30)   # Head preserved!
    assert top_crop.getpixel((300, 550)) == (0, 0, 220)

    center_crop = crop_image_aligned(im, "center")
    assert center_crop.getpixel((300, 50)) == (0, 0, 220)  # Top red head would have been cropped off!

    bottom_crop = crop_image_aligned(im, "bottom")
    assert bottom_crop.getpixel((300, 550)) == (30, 210, 40)


def test_analyze_photo_drafts_flags_blur_dark_lowres_tall_and_duplicates(tmp_path: Path):
    # 1. Sharp tall vertical portrait (800x1200) -> auto top-crop, no blur/dark/low-res
    tall_sharp = _make_sharp_image((800, 1200))
    tall_sharp.save(tmp_path / "01_tall_sharp.png")

    # 2. Exact byte duplicate of 01 -> flagged duplicate & auto-excluded
    (tmp_path / "02_duplicate.png").write_bytes((tmp_path / "01_tall_sharp.png").read_bytes())

    # 3. Blurry dark low-res image (500x500 flat near-black)
    Image.new("RGB", (500, 500), color=(15, 15, 15)).save(tmp_path / "03_blurry_dark_lowres.png")

    # 4. Tiny <256px thumbnail -> auto-excluded
    Image.new("RGB", (180, 180), color=(120, 120, 120)).save(tmp_path / "04_tiny.png")

    drafts = analyze_photo_drafts(
        [tmp_path],
        trigger_word="ohwx_alex",
        class_word="person",
        prefer_top_crop_for_portraits=True,
    )
    by_name = {d.filename: d for d in drafts}

    d1 = by_name["01_tall_sharp.png"]
    assert d1.include is True
    assert d1.is_tall_portrait is True
    assert d1.crop_align == "top"
    assert d1.is_blurry is False
    assert d1.is_dark is False
    assert d1.is_low_res is False

    d2 = by_name["02_duplicate.png"]
    assert d2.is_duplicate is True
    assert d2.include is False

    d3 = by_name["03_blurry_dark_lowres.png"]
    assert d3.is_blurry is True
    assert d3.is_dark is True
    assert d3.is_low_res is True

    d4 = by_name["04_tiny.png"]
    assert d4.is_tiny is True
    assert d4.include is False


def test_per_photo_captions_fallback_coverage_and_export(tmp_path: Path):
    src = tmp_path / "raw"
    src.mkdir()
    _make_sharp_image((800, 1200), (55, 80, 120)).save(src / "a_portrait.png")
    _make_sharp_image((1000, 1000), (60, 110, 80)).save(src / "b_medium.png")
    _make_sharp_image((1000, 1000), (120, 65, 95)).save(src / "c_full.png")

    drafts = analyze_photo_drafts([src], trigger_word="ohwx_sam", class_word="person")
    # Customize photo 0 uniquely; leave photo 1 unedited; assign shot categories
    drafts[0].shot_category = "close_up"
    drafts[0].caption = "ohwx_sam person, close-up portrait, soft window light"
    drafts[0].caption_edited = True
    drafts[0].crop_align = "top"

    drafts[1].shot_category = "medium"
    drafts[2].shot_category = "full_body"
    drafts[2].caption = "ohwx_sam person, full body shot, wearing a red jacket"
    drafts[2].caption_edited = True

    # Apply fallback to unedited photos only (photo 1 gets updated, photos 0 & 2 keep unique captions!)
    updated = apply_base_caption_to_unedited(drafts, "ohwx_sam_v2", "person")
    assert updated == 1
    assert drafts[0].caption == "ohwx_sam person, close-up portrait, soft window light"
    assert drafts[1].caption == "ohwx_sam_v2 person"
    assert drafts[2].caption == "ohwx_sam person, full body shot, wearing a red jacket"

    # Verify live coverage calculation
    person_bp = get_blueprint("image_person")
    cov = {c.key: c for c in compute_coverage_progress(person_bp, drafts)}
    assert cov["close_up"].current == 1 and cov["close_up"].remaining == 7
    assert cov["medium"].current == 1 and cov["medium"].remaining == 5
    assert cov["full_body"].current == 1 and cov["full_body"].remaining == 3
    assert cov["side_profile"].current == 0 and cov["side_profile"].remaining == 2

    # Export with square crop alignment ON -> tall 800x1200 becomes 800x800 square!
    out_dir = tmp_path / "prepared"
    report = prepare_image_dataset_from_drafts(
        drafts,
        out_dir,
        trigger_word="ohwx_sam_v2",
        class_word="person",
        apply_square_crop=True,
    )
    assert report.copied_count == 3
    assert report.cropped_count == 1  # Only the 800x1200 portrait needed cropping

    summary = scan_dataset(out_dir, target_resolution=1024)
    assert summary.image_count == 3
    assert summary.items[0].width == summary.items[0].height == 800
    assert read_caption(summary.items[0].image_path) == "ohwx_sam person, close-up portrait, soft window light"
    assert read_caption(summary.items[1].image_path) == "ohwx_sam_v2 person"
    assert read_caption(summary.items[2].image_path) == "ohwx_sam person, full body shot, wearing a red jacket"


def test_trigger_word_and_caption_composition():
    assert suggest_trigger_word("Baxter") == "ohwx_baxter"
    assert suggest_trigger_word("sks_style") == "sks_style"
    cap = compose_guided_caption("ohwx_baxter", class_word="dog", tags=["close-up portrait", "natural daylight"])
    assert cap == "ohwx_baxter dog, close-up portrait, natural daylight"


def test_prepare_image_dataset_rotates_resizes_dedups_and_captions(tmp_path: Path):
    src = tmp_path / "raw_photos"
    src.mkdir()
    Image.new("RGB", (2400, 1600), color=(40, 120, 200)).save(src / "big.jpg")
    (src / "big_copy.jpg").write_bytes((src / "big.jpg").read_bytes())

    phone = Image.new("RGB", (800, 400), color=(200, 90, 90))
    exif = phone.getexif()
    exif[274] = 6
    phone.save(src / "phone.jpg", exif=exif)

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


def test_text_scaffold_and_voice_workspace_generation(tmp_path: Path):
    cards = build_text_scaffold("text_style", persona_or_tone="warm coach", topic_domain="espresso")
    assert len(cards) >= 6
    assert "espresso" in cards[0].system.lower()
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


def test_dataset_builder_preserves_existing_model_and_runs_per_photo_coach(tmp_path: Path):
    app = _get_app()

    # 1. Image wizard with Flux already selected -> must NOT overwrite Flux by default!
    img_raw = tmp_path / "raw_imgs"
    img_raw.mkdir()
    _make_sharp_image((800, 1200)).save(img_raw / "shot_01_tall.png")
    _make_sharp_image((1000, 1000)).save(img_raw / "shot_02_square.png")

    dlg_img = DatasetBuilderDialog(Modality.IMAGE, current_model=ModelFamily.FLUX)
    dlg_img.show()
    app.processEvents()
    assert dlg_img.apply_preset_check.isChecked() is False  # Preserves Flux.1!

    dlg_img.go_to_stage(1)
    assert dlg_img.caption_cmp_row.isVisible()

    dlg_img.go_to_stage(2)
    dlg_img.img_subject_edit.setText("Baxter")
    dlg_img._generate_trigger()
    dlg_img.img_out_edit.setText(str(tmp_path / "out_imgs"))
    dlg_img.load_photo_sources([img_raw])

    # Photo 0 (tall portrait) auto-selected top crop; assign close_up + click 1 caption chip
    assert dlg_img._photo_drafts[0].crop_align == "top"
    dlg_img._shot_cat_buttons["close_up"].click()
    assert dlg_img._photo_drafts[0].shot_category == "close_up"
    dlg_img._tag_buttons[0].click()
    photo0_cap = dlg_img._photo_drafts[0].caption
    assert dlg_img._tag_buttons[0].text() in photo0_cap

    # Step to Photo 1 -> verify its caption was NOT overwritten by Photo 0's chips!
    dlg_img._step_photo(1)
    assert dlg_img._current_photo_idx == 1
    assert dlg_img._photo_drafts[1].caption != photo0_cap
    dlg_img._shot_cat_buttons["medium"].click()

    dlg_img._run_image_prep()
    assert dlg_img.finish_btn.isEnabled()
    dlg_img._on_finish()
    assert dlg_img.result_data is not None
    assert dlg_img.result_data.trigger_word == "ohwx_baxter"
    assert dlg_img.result_data.apply_recommended_preset is False  # Flux preserved!
    dlg_img.close()

    # 2. Text flashcard flow — filling 1 of 8 cards saves ONLY that 1 answered card
    dlg_txt = DatasetBuilderDialog(Modality.TEXT, current_model=ModelFamily.QWEN25_3B)
    assert dlg_txt.apply_preset_check.isChecked() is False
    dlg_txt.go_to_stage(2)
    dlg_txt.txt_topic_edit.setText("woodworking")
    dlg_txt.txt_out_edit.setText(str(tmp_path / "wood.jsonl"))
    dlg_txt._generate_text_cards()
    dlg_txt.fc_response_edit.setPlainText("Start with sharp chisels and measure twice.")
    dlg_txt._save_built_text_dataset()
    loaded_txt = scan_text_dataset(tmp_path / "wood.jsonl")
    assert loaded_txt.example_count == 1
    dlg_txt.close()

    # 3. Voice teleprompter flow
    dlg_v = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.WHISPER_SMALL)
    dlg_v.go_to_stage(2)
    dlg_v.v_speaker_edit.setText("daniel")
    dlg_v.v_count_spin.setValue(8)
    dlg_v.v_out_edit.setText(str(tmp_path / "voice_out"))
    dlg_v._run_voice_workspace_build()
    assert dlg_v.finish_btn.isEnabled()
    assert (tmp_path / "voice_out" / "RECORDING_SCRIPT.txt").exists()
    dlg_v.close()
