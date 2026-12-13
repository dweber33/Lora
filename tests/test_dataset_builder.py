"""Tests for Shot-by-Shot Coach blueprints, per-photo quality checks, top-crop alignment, coverage, and GUI."""

from __future__ import annotations

import math
import os
import wave
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image, ImageDraw, ImageFilter
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import QApplication

from lora_studio.core.dataset import read_caption, scan_dataset
from lora_studio.core.dataset_builder import (
    GOAL_BLUEPRINTS,
    VOICE_SCRIPT_BANK,
    VOICE_SCRIPT_CATEGORIES,
    analyze_photo_drafts,
    apply_base_caption_to_unedited,
    build_text_scaffold,
    classify_mic_meter_zone,
    compose_guided_caption,
    compute_audio_levels_dbfs,
    compute_coverage_progress,
    compute_square_crop_box,
    compute_voice_progress,
    create_voice_workspace,
    crop_image_aligned,
    generate_categorized_voice_script,
    generate_voice_recording_script,
    get_blueprint,
    get_blueprints_for_modality,
    inspect_voice_clip_wav,
    mono_floats_to_pcm16_bytes,
    normalize_peak_dbfs,
    normalize_rms_loudness,
    pcm_bytes_to_mono_floats,
    prepare_image_dataset,
    prepare_image_dataset_from_drafts,
    resample_mono_floats,
    save_recorded_wav,
    suggest_trigger_word,
    trim_silence_mono,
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


def _make_sine(freq_hz: float, duration_sec: float, sample_rate: int = 16000, amplitude: float = 0.25) -> list[float]:
    n = int(round(duration_sec * sample_rate))
    return [amplitude * math.sin(2.0 * math.pi * freq_hz * i / float(sample_rate)) for i in range(n)]


def test_categorized_phonetic_voice_script_and_stage2_plan():
    expected_keys = {
        "phonetic_core",
        "questions",
        "pauses_cadence",
        "numbers_acronyms",
        "expressive_tone",
    }
    assert {c.key for c in VOICE_SCRIPT_CATEGORIES} == expected_keys
    assert len(VOICE_SCRIPT_BANK) == 80
    assert len(set(VOICE_SCRIPT_BANK)) == 80

    # Both voice blueprints expose structured 5-category plans for Stage 2
    asr_bp = get_blueprint("voice_asr")
    tts_bp = get_blueprint("voice_tts")
    assert {c.key for c in asr_bp.shot_categories} == expected_keys
    assert sum(c.target_count for c in asr_bp.shot_categories) == 30
    assert {c.key for c in tts_bp.shot_categories} == expected_keys
    assert sum(c.target_count for c in tts_bp.shot_categories) == 60
    assert all(len(c.concrete_shots) >= 3 for c in tts_bp.shot_categories)

    # Proportional balanced script allocation across all 5 categories
    lines_60 = generate_categorized_voice_script(num_lines=60, filename_prefix="clip")
    assert len(lines_60) == 60
    assert lines_60[0].clip_filename == "clip_001.wav"
    counts_60: dict[str, int] = {}
    for ln in lines_60:
        counts_60[ln.category_key] = counts_60.get(ln.category_key, 0) + 1
    assert counts_60 == {
        "phonetic_core": 20,
        "questions": 10,
        "pauses_cadence": 10,
        "numbers_acronyms": 10,
        "expressive_tone": 10,
    }

    # Custom jargon lines weave cleanly alongside all 5 phonetic categories
    lines_custom = generate_categorized_voice_script(num_lines=20, custom_terms=["LoRA Studio", "RTX 5070 Ti"])
    assert len(lines_custom) == 20
    assert sum(1 for ln in lines_custom if ln.category_key == "custom_terms") == 2
    assert expected_keys.issubset({ln.category_key for ln in lines_custom})


def test_wav_silence_trimming_peak_normalization_resampling_and_warnings(tmp_path: Path):
    # 1. Decode 48 kHz stereo PCM16 with 0.8s leading silence + 1.6s clean tone (-12 dBFS peak) + 0.8s trailing silence
    sr_in = 48000
    tone_amp = 10.0 ** (-12.0 / 20.0)
    mono_48k = [0.0] * int(0.8 * sr_in) + _make_sine(440.0, 1.6, sample_rate=sr_in, amplitude=tone_amp) + [0.0] * int(0.8 * sr_in)
    mono_pcm16 = mono_floats_to_pcm16_bytes(mono_48k)
    stereo_pcm16 = b"".join(mono_pcm16[i : i + 2] * 2 for i in range(0, len(mono_pcm16), 2))
    decoded = pcm_bytes_to_mono_floats(stereo_pcm16, sample_format="int16", channels=2)
    assert len(decoded) == len(mono_48k)

    # Default save preserves mic's NATIVE 48 kHz sample rate (zero lossy downsampling) + trims silence + RMS loudness matching (-18 dBFS)
    dest_native = tmp_path / "clip_native_48k.wav"
    metrics_native = save_recorded_wav(
        decoded,
        sr_in,
        dest_native,
        auto_trim_silence=True,
        normalize_audio=True,
        max_duration_sec=15.0,
    )
    assert dest_native.exists()
    with wave.open(str(dest_native), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 48000  # Preserved mic native rate!

    # Raw 3.2s audio should be trimmed to ~1.84s (1.6s speech + 2 * 0.12s natural padding)
    assert 1.65 <= metrics_native.duration_sec <= 2.05
    assert metrics_native.clipped is False
    assert metrics_native.too_quiet is False
    assert metrics_native.too_long is False

    # RMS average-loudness matching normalizes two differently loud clips to consistent RMS (~ -18 dBFS) without clipping
    soft_clip = normalize_rms_loudness(_make_sine(440.0, 1.0, 16000, amplitude=0.05), target_rms_dbfs=-18.0)
    loud_clip = normalize_rms_loudness(_make_sine(440.0, 1.0, 16000, amplitude=0.60), target_rms_dbfs=-18.0)
    soft_rms, soft_peak = compute_audio_levels_dbfs(soft_clip)
    loud_rms, loud_peak = compute_audio_levels_dbfs(loud_clip)
    assert abs(soft_rms - (-18.0)) < 0.5
    assert abs(loud_rms - (-18.0)) < 0.5
    assert soft_peak <= -1.0 and loud_peak <= -1.0

    # Explicit peak mode still normalizes cleanly to -3.0 dBFS when requested
    dest_peak = tmp_path / "clip_peak_16k.wav"
    metrics_peak = save_recorded_wav(
        _make_sine(440.0, 1.5, 16000, amplitude=0.25),
        16000,
        dest_peak,
        target_sample_rate=16000,
        auto_trim_silence=False,
        normalize_audio=True,
        normalize_mode="peak",
        target_peak_dbfs=-3.0,
    )
    assert -3.2 <= metrics_peak.final_peak_dbfs <= -2.8

    # Short silence (<0.25s) must NOT be trimmed aggressively
    short_edge = [0.0] * int(0.15 * 16000) + _make_sine(330.0, 1.0, sample_rate=16000, amplitude=0.25) + [0.0] * int(0.15 * 16000)
    untrimmed = trim_silence_mono(short_edge, sample_rate=16000, max_edge_silence_sec=0.25)
    assert len(untrimmed) == len(short_edge)

    # Clipping detection (raw peak 0.0 dBFS), too-quiet detection (-30 dBFS), and >15s warning
    clipped_samples = _make_sine(440.0, 1.5, sample_rate=16000, amplitude=1.0)
    m_clip = save_recorded_wav(clipped_samples, 16000, tmp_path / "clip_hot.wav")
    assert m_clip.clipped is True

    quiet_samples = _make_sine(440.0, 1.5, sample_rate=16000, amplitude=0.025)
    m_quiet = save_recorded_wav(quiet_samples, 16000, tmp_path / "clip_quiet.wav")
    assert m_quiet.too_quiet is True

    long_samples = _make_sine(440.0, 16.0, sample_rate=16000, amplitude=0.25)
    m_long = save_recorded_wav(long_samples, 16000, tmp_path / "clip_long.wav", auto_trim_silence=False)
    assert m_long.too_long is True

    # Live mic meter zone classification (green ideal, red clip, amber room noise)
    assert classify_mic_meter_zone(-16.0, -12.0, is_recording=True)[0] == "ideal"
    assert classify_mic_meter_zone(-4.0, -0.2, is_recording=True)[0] == "clip"
    assert classify_mic_meter_zone(-34.0, -24.0, is_recording=False)[0] == "noisy"
    assert classify_mic_meter_zone(-56.0, -48.0, is_recording=False)[0] == "quiet"

    # Disk WAV inspector matches written native 48 kHz WAV cleanly
    inspected = inspect_voice_clip_wav(dest_native)
    assert inspected is not None
    assert inspected.sample_rate == 48000
    assert inspected.channels == 1
    assert 1.65 <= inspected.duration_sec <= 2.05


def test_full_body_shot_skips_square_crop_preserving_legs(tmp_path: Path):
    # Tall 600x1000 full-body standing photo with green feet/legs band at y=850..999
    src = tmp_path / "raw"
    src.mkdir()
    im = Image.new("RGB", (600, 1000), color=(40, 70, 120))
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, 599, 199], fill=(220, 50, 50))      # Head
    draw.rectangle([0, 820, 599, 999], fill=(30, 200, 60))    # Legs / feet
    im.save(src / "standing.png")

    app = _get_app()
    dlg = DatasetBuilderDialog(Modality.IMAGE, current_model=ModelFamily.FLUX)
    dlg.go_to_stage(2)
    dlg.load_photo_sources([src])

    # Initially tall portrait defaults to top-weighted crop
    assert dlg._photo_drafts[0].crop_align == "top"
    # Clicking Full-body shot category automatically switches to Full Frame (no crop) so legs aren't cut off!
    dlg._shot_cat_buttons["full_body"].click()
    assert dlg._photo_drafts[0].shot_category == "full_body"
    assert dlg._photo_drafts[0].crop_align == "none"

    out_dir = tmp_path / "out_fullbody"
    dlg.img_out_edit.setText(str(out_dir))
    dlg._run_image_prep()

    exported = list(out_dir.glob("*.png"))
    assert len(exported) == 1
    with Image.open(exported[0]) as out_im:
        assert out_im.size == (600, 1000)  # Uncropped full frame!
        assert out_im.getpixel((300, 900)) == (30, 200, 60)  # Legs/feet preserved!
    dlg.close()


def test_moderate_6px_blur_flagged_via_1024px_and_median_comparison(tmp_path: Path):
    src = tmp_path / "jpegs"
    src.mkdir()
    for i, rgb in enumerate(((40, 60, 90), (50, 85, 65), (95, 50, 75)), start=1):
        sharp = _make_sharp_image((1400, 1400), dark_rgb=rgb)
        sharp.save(src / f"0{i}_sharp.jpg", format="JPEG", quality=92)

    blurred = _make_sharp_image((1400, 1400), dark_rgb=(45, 70, 95)).filter(ImageFilter.GaussianBlur(6))
    blurred.save(src / "04_blur6.jpg", format="JPEG", quality=92)

    drafts = analyze_photo_drafts([src], trigger_word="ohwx_test", class_word="person")
    by_name = {d.filename: d for d in drafts}
    assert by_name["01_sharp.jpg"].is_blurry is False
    assert by_name["02_sharp.jpg"].is_blurry is False
    assert by_name["03_sharp.jpg"].is_blurry is False
    assert by_name["04_blur6.jpg"].is_blurry is True
    assert by_name["04_blur6.jpg"].set_median_blur > 100.0
    assert by_name["04_blur6.jpg"].blur_score < 0.25 * by_name["04_blur6.jpg"].set_median_blur


def test_voice_teleprompter_recording_ui_states_and_progress(tmp_path: Path):
    app = _get_app()
    dlg = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.SPEECHT5_TTS)
    dlg.show()
    app.processEvents()

    # Step 1 model preserved (SpeechT5 not overwritten)
    assert dlg.apply_preset_check.isChecked() is False

    # Stage 2 shows redesigned Plan & Script Setup
    dlg.go_to_stage(1)
    assert "Plan & Script Setup" in dlg.coach_title.text()

    # Stage 3: Build a 12-clip voice workspace
    dlg.go_to_stage(2)
    out_dir = tmp_path / "voice_studio"
    dlg.v_speaker_edit.setText("clip")
    dlg.v_count_spin.setValue(12)
    dlg.v_out_edit.setText(str(out_dir))
    dlg._run_voice_workspace_build()

    assert len(dlg._voice_drafts) == 12
    assert dlg.voice_clip_list.count() == 12
    assert dlg.v_play_btn.isEnabled() is False
    assert dlg.v_rerecord_btn.isEnabled() is False
    script_text = (out_dir / "RECORDING_SCRIPT.txt").read_text(encoding="utf-8")
    assert "--- Everyday Stories & Moments ---" in script_text
    assert (out_dir / "metadata.csv").exists()
    assert (out_dir / "clip_easy_001.txt").exists()

    # Live meter updates react cleanly to ideal, clipped, and loud room noise signals
    ideal_chunk = _make_sine(440.0, 0.05, sample_rate=16000, amplitude=0.25)  # ~ -12 dBFS
    dlg._audio_ctrl.inject_test_audio_chunk(ideal_chunk, 16000)
    assert "Ideal recording level" in dlg.mic_meter_lbl.text()

    clip_chunk = _make_sine(440.0, 0.05, sample_rate=16000, amplitude=0.99)
    dlg._audio_ctrl.inject_test_audio_chunk(clip_chunk, 16000)
    assert "CLIPPING" in dlg.mic_meter_lbl.text()

    # Record line 1 -> inject audio with silence edges -> stop & save -> verify WAV, checkmark, playback/rerecord & progress
    dlg.v_record_btn.click()
    assert dlg._audio_ctrl.is_recording is True
    assert "Stop" in dlg.v_record_btn.text()
    assert dlg.v_play_btn.isEnabled() is False

    take1 = [0.0] * 12000 + _make_sine(440.0, 2.0, sample_rate=16000, amplitude=0.22) + [0.0] * 12000
    dlg._audio_ctrl.inject_test_audio_chunk(take1, 16000)
    assert "REC" in dlg.tp_state_badge.text()

    # Stop & save via Spacebar while focus is on clip list
    dlg.voice_clip_list.setFocus()
    app.processEvents()
    space_ev = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ")
    QApplication.sendEvent(dlg.voice_clip_list, space_ev)

    assert dlg._audio_ctrl.is_recording is False
    assert (out_dir / "clip_easy_001.wav").exists()
    assert dlg._voice_drafts[0].recorded is True
    assert dlg._voice_drafts[0].warnings == []
    assert dlg.v_play_btn.isEnabled() is True
    assert dlg.v_rerecord_btn.isEnabled() is True
    assert dlg.voice_clip_list.item(0).text().startswith("✓ clip_easy_001.wav")
    assert "Recorded: 1 / 12 clips" in dlg.voice_progress_summary_lbl.text()

    # Spacebar while focused in QLineEdit must NOT trigger recording
    dlg.v_terms_edit.setFocus()
    app.processEvents()
    space_ev2 = QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier, " ")
    QApplication.sendEvent(dlg.v_terms_edit, space_ev2)
    assert dlg._audio_ctrl.is_recording is False

    # Re-record clip 1 with a clipped take -> flags amber warning in clip list & diagnostics
    dlg.v_rerecord_btn.click()
    assert dlg._audio_ctrl.is_recording is True
    dlg._audio_ctrl.inject_test_audio_chunk(_make_sine(440.0, 1.5, sample_rate=16000, amplitude=1.0), 16000)
    dlg.v_record_btn.click()
    assert dlg._voice_drafts[0].clipped is True
    assert dlg.voice_clip_list.item(0).text().startswith("⚠ clip_easy_001.wav")
    assert "Clipped audio" in dlg.v_clip_diag_lbl.text()

    # External Audacity drop-in workflow: save clip_easy_002.wav externally and click Scan WAVs
    save_recorded_wav(_make_sine(330.0, 2.5, sample_rate=16000, amplitude=0.25), 16000, out_dir / "clip_easy_002.wav")
    dlg.v_scan_btn.click()
    assert dlg._voice_drafts[1].recorded is True
    assert "Recorded: 2 / 12 clips" in dlg.voice_progress_summary_lbl.text()

    prog = compute_voice_progress(dlg._voice_drafts)
    assert prog.recorded_count == 2
    assert prog.total_duration_sec > 3.5

    dlg.close()


def test_choose_input_format_prefers_native_studio_rate_over_16khz():
    """Recorder must prefer native preferredFormat() / 48k / 44.1k / 24k instead of letting WASAPI downsample to 16 kHz."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtMultimedia import QAudioFormat
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import VoiceAudioController

    _ = QApplication.instance() or QApplication([])
    ctrl = VoiceAudioController()

    class _FakeAudioDevice:
        def __init__(self, pref_rate: int, pref_ch: int, pref_sf, supported_rates: set[int], mono_ok: bool = True):
            self._pref = QAudioFormat()
            self._pref.setSampleRate(pref_rate)
            self._pref.setChannelCount(pref_ch)
            self._pref.setSampleFormat(pref_sf)
            self._supported_rates = supported_rates
            self._mono_ok = mono_ok

        def preferredFormat(self):  # noqa: N802
            return self._pref

        def isFormatSupported(self, fmt) -> bool:  # noqa: N802
            if fmt.sampleRate() not in self._supported_rates:
                return False
            if fmt.channelCount() == 1 and not self._mono_ok:
                return False
            return True

    # 1. Windows WASAPI mic that accepts BOTH 16 kHz and 48 kHz -> MUST pick 48 kHz (never silently downsample to 16 kHz!)
    wasapi_48k = _FakeAudioDevice(48000, 2, QAudioFormat.SampleFormat.Float, {16000, 44100, 48000}, mono_ok=True)
    chosen = ctrl._choose_input_format(wasapi_48k)
    assert chosen.sampleRate() == 48000
    assert chosen.channelCount() == 1
    assert chosen.sampleFormat() == QAudioFormat.SampleFormat.Int16

    # 2. Studio mic whose WASAPI shared mode only allows native stereo Float32 at 48 kHz -> returns preferredFormat() at 48 kHz
    stereo_only_48k = _FakeAudioDevice(48000, 2, QAudioFormat.SampleFormat.Float, {48000}, mono_ok=False)
    chosen_s = ctrl._choose_input_format(stereo_only_48k)
    assert chosen_s.sampleRate() == 48000
    assert chosen_s.channelCount() == 2
    assert chosen_s.sampleFormat() == QAudioFormat.SampleFormat.Float

    # 3. 44.1 kHz mic that also accepts 16 kHz -> picks 44.1 kHz
    mic_44k = _FakeAudioDevice(44100, 1, QAudioFormat.SampleFormat.Int16, {16000, 44100}, mono_ok=True)
    assert ctrl._choose_input_format(mic_44k).sampleRate() == 44100

    # 4. Device with empty/invalid preferredFormat() supporting 24 kHz & 16 kHz -> picks 24 kHz over 16 kHz
    mic_24k = _FakeAudioDevice(0, 0, QAudioFormat.SampleFormat.Unknown, {16000, 24000}, mono_ok=True)
    assert ctrl._choose_input_format(mic_24k).sampleRate() == 24000

    # 5. True 16 kHz-only headset (no higher rate supported) -> cleanly falls back to 16 kHz
    headset_16k = _FakeAudioDevice(16000, 1, QAudioFormat.SampleFormat.Int16, {16000}, mono_ok=True)
    assert ctrl._choose_input_format(headset_16k).sampleRate() == 16000
