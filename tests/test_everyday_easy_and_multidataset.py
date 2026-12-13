"""Tests for v0.23.0: Everyday Easy 1,000-line Voice Pack, Redesigned Tab 2, and Multi-Dataset Voice Training."""

from __future__ import annotations

import json
import math
import os
import struct
import wave
from pathlib import Path

from lora_studio.core.config import TrainingConfig
from lora_studio.core.dataset_builder import (
    VOICE_CLIP_TARGET_PRESETS,
    VOICE_SCRIPT_BANK,
    VOICE_SESSION_FILENAME,
    VoiceDatasetTier,
    VoiceScriptPack,
    build_voice_clip_drafts,
    default_include_expressive_tags_for_model,
    generate_categorized_voice_script,
    generate_tiered_voice_script,
    load_voice_session,
    save_voice_session,
    suggest_voice_dataset_dir,
)
from lora_studio.core.phonetics import compute_phonetic_coverage
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.trainer import run_training
from lora_studio.core.voice_dataset import (
    has_inline_expressive_tags,
    pick_best_reference_voice_clip,
    scan_voice_dataset,
)


def _write_wav(path: Path, seconds: float = 5.5, sr: int = 48000) -> Path:
    n = int(seconds * sr)
    samples = [int(6000 * math.sin(2.0 * math.pi * 240.0 * i / sr)) for i in range(n)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *samples))
    return path


def test_everyday_easy_pack_has_1000_unique_clean_sentences_and_zero_tags_when_disabled():
    lines = generate_tiered_voice_script(
        VoiceDatasetTier.PRO,
        num_lines=1000,
        filename_prefix="easy",
        script_pack_id=VoiceScriptPack.EVERYDAY_EASY,
        include_expressive_tags=False,
    )
    assert len(lines) == 1000
    norm_set = {ln.text.strip().lower() for ln in lines}
    assert len(norm_set) == 1000, "Everyday Easy pack must have 0 duplicate lines across all 1,000 sentences!"
    assert not any(has_inline_expressive_tags(ln.text) for ln in lines), "Expected 0 expressive tags when disabled!"

    # Natural spoken length (~10-24 words -> 4-9 seconds) and full 8/8 English sound-group coverage
    for ln in lines:
        wc = len(ln.text.split())
        assert 9 <= wc <= 26, f"Unexpected word length ({wc}): {ln.text}"
        assert ln.delivery_cue

    cov = compute_phonetic_coverage([ln.text for ln in lines])
    assert len(cov.covered_groups) == cov.total_groups == 8

    # When include_expressive_tags=True, mixes in easy <gasp>/<laugh>/<sigh>/<chuckle> lines with 0 duplicates
    lines_with_tags = generate_tiered_voice_script(
        VoiceDatasetTier.PRO,
        num_lines=1000,
        filename_prefix="easy",
        script_pack_id=VoiceScriptPack.EVERYDAY_EASY,
        include_expressive_tags=True,
    )
    assert len(lines_with_tags) == 1000
    assert len({ln.text.strip().lower() for ln in lines_with_tags}) == 1000
    tagged_cnt = sum(1 for ln in lines_with_tags if has_inline_expressive_tags(ln.text))
    assert tagged_cnt >= 40
    all_txt = "\n".join(ln.text for ln in lines_with_tags)
    for tag in ("<laugh>", "<chuckle>", "<sigh>", "<gasp>"):
        assert tag in all_txt


def test_classic_pack_stays_byte_for_byte_compatible_and_session_roundtrips_pack_fields(tmp_path: Path):
    # Classic Base 60 matches legacy generate_categorized_voice_script byte-for-byte
    assert len(VOICE_SCRIPT_BANK) == 80
    legacy_60 = generate_categorized_voice_script(num_lines=60, filename_prefix="clip")
    classic_60 = generate_tiered_voice_script(VoiceDatasetTier.BASE, num_lines=60, filename_prefix="clip")
    assert [ln.text for ln in legacy_60] == [ln.text for ln in classic_60]

    # Classic Medium/Pro with include_expressive_tags=False omits tags cleanly without breaking defaults
    classic_no_tags = generate_tiered_voice_script(
        VoiceDatasetTier.MEDIUM,
        num_lines=120,
        filename_prefix="clip",
        script_pack_id=VoiceScriptPack.CLASSIC,
        include_expressive_tags=False,
    )
    assert len(classic_no_tags) == 120
    assert not any(has_inline_expressive_tags(ln.text) for ln in classic_no_tags)

    # Save & reload Everyday Easy session roundtrips script_pack_id & include_expressive_tags
    easy_dir = tmp_path / "my_easy_voice"
    easy_lines = generate_tiered_voice_script(
        VoiceDatasetTier.MEDIUM,
        num_lines=20,
        filename_prefix="dan",
        script_pack_id=VoiceScriptPack.EVERYDAY_EASY,
        include_expressive_tags=False,
    )
    drafts = build_voice_clip_drafts(easy_dir, easy_lines)
    save_voice_session(
        easy_dir,
        blueprint_id="voice_tts",
        speaker_name="dan",
        custom_terms=[],
        drafts=drafts,
        current_index=3,
        dataset_tier=VoiceDatasetTier.MEDIUM,
        script_pack_id=VoiceScriptPack.EVERYDAY_EASY,
        include_expressive_tags=False,
    )
    reloaded = load_voice_session(easy_dir)
    assert reloaded is not None
    assert reloaded.script_pack_id == "everyday_easy"
    assert reloaded.include_expressive_tags is False

    # Legacy voice_session.json missing script_pack_id & include_expressive_tags defaults safely to classic + True
    legacy_dir = tmp_path / "legacy_classic"
    legacy_dir.mkdir()
    legacy_payload = {
        "schema_version": 1,
        "modality": "voice",
        "blueprint_id": "voice_tts",
        "dataset_tier": "pro",
        "speaker_name": "daniel",
        "custom_terms": [],
        "current_index": 0,
        "updated_at": "2026-12-12T10:00:00",
        "script_lines": [
            {
                "index": 1,
                "clip_filename": "daniel_001.wav",
                "category_key": "phonetic_core",
                "category_label": "Phonetically Balanced Core",
                "text": "Legacy line from classic pack.",
                "recorded": False,
            }
        ],
    }
    (legacy_dir / VOICE_SESSION_FILENAME).write_text(json.dumps(legacy_payload), encoding="utf-8")
    loaded_legacy = load_voice_session(legacy_dir)
    assert loaded_legacy is not None
    assert loaded_legacy.script_pack_id == "classic"
    assert loaded_legacy.include_expressive_tags is True


def test_tab2_autodetects_expressive_tags_from_model_and_switches_packs_safely(tmp_path: Path):
    # Pure helper check across all voice models
    assert default_include_expressive_tags_for_model(ModelFamily.ORPHEUS_3B) is True
    assert default_include_expressive_tags_for_model(ModelFamily.VOXCPM2) is False
    assert default_include_expressive_tags_for_model(ModelFamily.SPEECHT5_TTS) is False
    assert default_include_expressive_tags_for_model(ModelFamily.WHISPER_SMALL) is False
    assert default_include_expressive_tags_for_model(ModelFamily.WHISPER_MEDIUM) is False

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    app = QApplication.instance() or QApplication([])

    # 1. Orpheus 3B -> expressive tags checked by default
    dlg_orpheus = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.ORPHEUS_3B, project_name="OrpheusTest")
    assert dlg_orpheus.voice_expressive_tags_check.isChecked() is True
    assert dlg_orpheus._voice_script_pack == VoiceScriptPack.EVERYDAY_EASY
    assert dlg_orpheus.voice_clip_table.rowCount() == len(VOICE_CLIP_TARGET_PRESETS)

    # Clicking row 0 (60 clips) updates spinbox & Stage 3 drafts
    dlg_orpheus._on_voice_clip_table_row_clicked(0, 0)
    assert dlg_orpheus.voice_plan_count_spin.value() == 60
    assert dlg_orpheus.v_count_spin.value() == 60
    assert len(dlg_orpheus._voice_drafts) == 60
    dlg_orpheus.close()

    # 2. VoxCPM2 -> expressive tags unchecked by default, 0 inline tags in Stage 3 drafts
    dlg_vox = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.VOXCPM2, project_name="VoxTest")
    assert dlg_vox.voice_expressive_tags_check.isChecked() is False
    assert not any(has_inline_expressive_tags(d.line.text) for d in dlg_vox._voice_drafts)

    # Build Everyday Easy workspace with 1 recorded wav, then switch to Classic -> suggests clean sibling folder!
    easy_ws = tmp_path / "VoxTest"
    dlg_vox.v_out_edit.setText(str(easy_ws))
    dlg_vox.set_voice_clip_target(25)
    dlg_vox._run_voice_workspace_build()
    assert dlg_vox._voice_drafts[0].line.clip_filename == "voxtest_easy_001.wav"
    assert (easy_ws / "voxtest_easy_001.txt").is_file()
    assert "voxtest_easy_001.wav" in (easy_ws / "metadata.csv").read_text(encoding="utf-8")
    _write_wav(easy_ws / "voxtest_easy_001.wav", seconds=2.0)
    orig_txt = (easy_ws / "voxtest_easy_001.txt").read_text(encoding="utf-8")

    dlg_vox.select_voice_script_pack(VoiceScriptPack.CLASSIC)
    new_dir = Path(dlg_vox.v_out_edit.text().strip())
    assert new_dir != easy_ws
    assert new_dir.name.endswith("_classic")
    assert (easy_ws / "voxtest_easy_001.txt").read_text(encoding="utf-8") == orig_txt

    dlg_vox.close()
    app.processEvents()


def test_opening_builder_on_legacy_classic_folder_syncs_tab2_and_roundtrips_easy_back_to_classic(tmp_path: Path):
    """Regression: opening on legacy Classic folder must default Tab 2 to Classic, switch to _easy, and switch BACK to Classic!"""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.core.dataset_builder import create_voice_workspace
    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    app = QApplication.instance() or QApplication([])

    # Build a legacy Studio Classic folder (60 clips, 5 recorded, voice_session.json WITHOUT script_pack_id)
    classic_dir = tmp_path / "DanielVoice"
    classic_lines = generate_tiered_voice_script(
        VoiceDatasetTier.BASE,
        num_lines=60,
        filename_prefix="DanielVoice",
        script_pack_id=VoiceScriptPack.CLASSIC,
    )
    assert classic_lines[0].clip_filename == "danielvoice_001.wav"
    create_voice_workspace(classic_dir, [ln.text for ln in classic_lines], speaker_name="DanielVoice", categorized_lines=classic_lines)
    for i in range(1, 6):
        _write_wav(classic_dir / f"danielvoice_{i:03d}.wav", seconds=2.0, sr=48000)
    legacy_payload = {
        "schema_version": 1,
        "modality": "voice",
        "blueprint_id": "voice_tts",
        "dataset_tier": "base",
        "speaker_name": "DanielVoice",
        "custom_terms": [],
        "current_index": 5,
        "updated_at": "2026-12-12T08:30:00",
        "script_lines": [
            {
                "index": ln.index,
                "clip_filename": ln.clip_filename,
                "category_key": ln.category_key,
                "category_label": ln.category_label,
                "text": ln.text,
                "delivery_cue": ln.delivery_cue,
                "recorded": ln.index <= 5,
                "duration_sec": 2.0 if ln.index <= 5 else 0.0,
            }
            for ln in classic_lines
        ],
    }
    (classic_dir / VOICE_SESSION_FILENAME).write_text(json.dumps(legacy_payload), encoding="utf-8")
    orig_txt_1 = (classic_dir / "danielvoice_001.txt").read_text(encoding="utf-8")

    # 1. Open Builder pointing at DanielVoice under VoxCPM2 -> MUST sync Tab 2 & Tab 3 to Studio Classic + 5 recorded clips!
    dlg = DatasetBuilderDialog(
        Modality.VOICE,
        current_model=ModelFamily.VOXCPM2,
        project_name="DanielVoice",
        initial_dataset_dir=classic_dir,
    )
    assert dlg._voice_script_pack == VoiceScriptPack.CLASSIC
    assert Path(dlg.v_out_edit.text().strip()) == classic_dir
    assert len(dlg._voice_drafts) == 60
    assert sum(1 for d in dlg._voice_drafts if d.recorded) == 5
    assert "Resuming existing session" in dlg.voice_pack_folder_note.text()
    assert "Studio Classic" in dlg.voice_progress_pills_row.itemAt(0).widget().text()

    # 2. Switch to Everyday Easy -> moves cleanly to DanielVoice_easy with danielvoice_easy_001.wav & 0 recorded!
    dlg.select_voice_script_pack(VoiceScriptPack.EVERYDAY_EASY)
    easy_dir = Path(dlg.v_out_edit.text().strip())
    assert easy_dir == tmp_path / "DanielVoice_easy"
    assert dlg._voice_script_pack == VoiceScriptPack.EVERYDAY_EASY
    assert dlg.voice_expressive_tags_check.isChecked() is False
    assert sum(1 for d in dlg._voice_drafts if d.recorded) == 0
    assert dlg._voice_drafts[0].line.clip_filename == "danielvoice_easy_001.wav"
    assert "New sibling folder" in dlg.voice_pack_folder_note.text()
    assert "Studio Classic" in dlg.voice_pack_folder_note.text()
    assert (classic_dir / "danielvoice_001.txt").read_text(encoding="utf-8") == orig_txt_1

    # 3. Switch RIGHT BACK to Studio Classic -> MUST return to DanielVoice and restore all 5 recorded clips!
    dlg.select_voice_script_pack(VoiceScriptPack.CLASSIC)
    assert Path(dlg.v_out_edit.text().strip()) == classic_dir
    assert dlg._voice_script_pack == VoiceScriptPack.CLASSIC
    assert len(dlg._voice_drafts) == 60
    assert sum(1 for d in dlg._voice_drafts if d.recorded) == 5
    assert dlg._voice_drafts[0].line.clip_filename == "danielvoice_001.wav"
    assert "Resuming existing session" in dlg.voice_pack_folder_note.text()
    assert "Studio Classic" in dlg.voice_progress_pills_row.itemAt(0).widget().text()

    dlg.close()
    app.processEvents()


def test_classic_untagged_hits_exact_300_550_1000_targets_and_pack_unique_filenames():
    from lora_studio.core.dataset_builder import tier_for_clip_target

    for target in (300, 550, 1000):
        tier = tier_for_clip_target(target)
        lines = generate_tiered_voice_script(
            tier,
            num_lines=target,
            filename_prefix="DanielVoice",
            script_pack_id=VoiceScriptPack.CLASSIC,
            include_expressive_tags=False,
        )
        assert len(lines) == target, f"Classic untagged expected {target} lines, got {len(lines)}"
        assert len({ln.text.strip().lower() for ln in lines}) == target
        assert not any(has_inline_expressive_tags(ln.text) for ln in lines)
        assert lines[0].clip_filename == "danielvoice_001.wav"

    easy_lines = generate_tiered_voice_script(
        tier_for_clip_target(300),
        num_lines=300,
        filename_prefix="DanielVoice",
        script_pack_id=VoiceScriptPack.EVERYDAY_EASY,
        include_expressive_tags=False,
    )
    assert len(easy_lines) == 300
    assert easy_lines[0].clip_filename == "danielvoice_easy_001.wav"
    assert easy_lines[299].clip_filename == "danielvoice_easy_300.wav"


def test_suggest_voice_dataset_dir_keeps_both_packs_side_by_side(tmp_path: Path):
    classic_dir = tmp_path / "DanielVoice"
    classic_dir.mkdir()
    _write_wav(classic_dir / "daniel_001.wav", seconds=2.0)
    (classic_dir / VOICE_SESSION_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "modality": "voice",
                "script_pack_id": "classic",
                "script_lines": [
                    {
                        "index": 1,
                        "clip_filename": "daniel_001.wav",
                        "text": "Classic clip one.",
                        "recorded": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    suggested_easy = suggest_voice_dataset_dir("DanielVoice", VoiceScriptPack.EVERYDAY_EASY, current_dir=classic_dir)
    assert suggested_easy == tmp_path / "DanielVoice_easy"
    suggested_classic = suggest_voice_dataset_dir("DanielVoice", VoiceScriptPack.CLASSIC, current_dir=classic_dir)
    assert suggested_classic == classic_dir


def test_multi_folder_voice_dataset_scan_filters_collision_safety_and_dry_run(tmp_path: Path):
    # Create TWO separate folders that BOTH contain clip_001.wav and clip_002.wav!
    dir_a = tmp_path / "VoiceClassic"
    dir_b = tmp_path / "VoiceEasy"
    dir_a.mkdir()
    dir_b.mkdir()

    # Folder A: 3 clips (clip_001 = 48k clean, clip_002 = 48k tagged <laugh>, clip_003 = 16k clean)
    _write_wav(dir_a / "clip_001.wav", seconds=6.0, sr=48000)
    (dir_a / "clip_001.txt").write_text("Classic clean sentence one.", encoding="utf-8")
    _write_wav(dir_a / "clip_002.wav", seconds=5.5, sr=48000)
    (dir_a / "clip_002.txt").write_text("Wait <laugh> that was hilarious!", encoding="utf-8")
    _write_wav(dir_a / "clip_003.wav", seconds=4.0, sr=16000)
    (dir_a / "clip_003.txt").write_text("Classic bluetooth sentence three.", encoding="utf-8")

    # Folder B: 3 clips with IDENTICAL filenames (clip_001..clip_003, all 48k clean)
    for i in range(1, 4):
        _write_wav(dir_b / f"clip_{i:03d}.wav", seconds=6.2, sr=48000)
        (dir_b / f"clip_{i:03d}.txt").write_text(f"Everyday easy clean sentence number {i}.", encoding="utf-8")

    # 1. Scan combined folders under VoxCPM2 + min 48kHz + manual exclusion of ONLY VoiceClassic/clip_001.wav
    summary = scan_voice_dataset(
        dir_a,
        extra_folders=[dir_b],
        model_family=ModelFamily.VOXCPM2,
        expressive_tag_filter="auto",
        min_sample_rate=48000,
        excluded_clips=["VoiceClassic/clip_001.wav"],
    )
    assert summary.clip_count == 6
    assert summary.enabled_folder_count == 2
    assert len(summary.folder_stats) == 2

    # In VoiceClassic: clip_001 excluded (Manual), clip_002 excluded (Expressive tag auto for VoxCPM2), clip_003 excluded (<48kHz) -> 0 active!
    # In VoiceEasy: clip_001, clip_002, clip_003 MUST ALL stay active (NO filename collision with VoiceClassic/clip_001.wav!)
    assert summary.active_clip_count == 3
    active_keys = [c.clip_key for c in summary.active_items]
    assert active_keys == ["VoiceEasy/clip_001.wav", "VoiceEasy/clip_002.wav", "VoiceEasy/clip_003.wav"]
    assert summary.folder_stats[0].active_clips == 0
    assert summary.folder_stats[1].active_clips == 3

    # 2. Disabling dir_b leaves only dir_a clips in summary.items (while keeping dir_b listed in folder_stats!)
    summary_disabled = scan_voice_dataset(
        dir_a,
        extra_folders=[dir_b],
        disabled_folders=[dir_b],
        model_family=ModelFamily.ORPHEUS_3B,
        expressive_tag_filter="auto",
    )
    assert summary_disabled.clip_count == 3
    assert summary_disabled.active_clip_count == 3
    assert summary_disabled.enabled_folder_count == 1
    assert summary_disabled.folder_stats[1].enabled is False
    assert summary_disabled.folder_stats[1].total_clips == 3

    # 3. Reference clip auto-picker works across combined folders
    best_ref = pick_best_reference_voice_clip(dir_a, extra_folders=[dir_b], excluded_clips=["VoiceClassic/clip_001.wav"])
    assert best_ref is not None
    assert best_ref.source_label == "VoiceEasy"

    # 4. Backwards-compatible TrainingConfig roundtrip + dry-run training + Lab Notebook with multi-folder voice dataset
    cfg = TrainingConfig.from_preset(
        ModelFamily.VOXCPM2,
        QualityPreset.BEGINNER,
        project_name="MultiVoiceDryRun",
        dataset_dir=str(dir_a),
        output_dir=str(tmp_path / "outputs"),
    )
    cfg.extra_voice_dataset_dirs = [str(dir_b)]
    cfg.voice_min_sample_rate = 0
    cfg.epochs = 2
    cfg.dry_run = True

    # Config JSON roundtrip & backward compatibility for legacy dicts without extra_voice_dataset_dirs
    d_round = cfg.to_dict()
    reloaded_cfg = TrainingConfig.from_dict(d_round)
    assert reloaded_cfg.extra_voice_dataset_dirs == [str(dir_b)]
    legacy_dict = {k: v for k, v in d_round.items() if k not in ("extra_voice_dataset_dirs", "disabled_voice_dataset_dirs")}
    legacy_cfg = TrainingConfig.from_dict(legacy_dict)
    assert legacy_cfg.extra_voice_dataset_dirs == []
    assert legacy_cfg.disabled_voice_dataset_dirs == []

    # Run dry-run training end-to-end across BOTH folders!
    run_training(cfg)
    run_dirs = sorted((tmp_path / "outputs" / "MultiVoiceDryRun").glob("run_*"))
    assert len(run_dirs) == 1
    out_dir = run_dirs[0]
    summary_json = json.loads((out_dir / "training_summary.json").read_text(encoding="utf-8"))
    vf = summary_json.get("voice_filter_summary", {})
    assert vf.get("total_clips") == 6
    assert vf.get("active_clips") == 5  # 6 total - 1 tagged clip auto-excluded for VoxCPM2
    assert len(vf.get("dataset_folders", [])) == 2

    nb_md = (out_dir / "lab_notebook.md").read_text(encoding="utf-8")
    assert "Combined Voice Datasets (2)" in nb_md
    assert "VoiceClassic" in nb_md
    assert "VoiceEasy" in nb_md


def test_step2_dataset_page_multi_folder_panel_and_toggling(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.pages.dataset_page import DatasetPage

    app = QApplication.instance() or QApplication([])

    dir_a = tmp_path / "ClassicTake"
    dir_b = tmp_path / "EasyTake"
    dir_a.mkdir()
    dir_b.mkdir()
    for i in range(1, 3):
        _write_wav(dir_a / f"clip_{i:03d}.wav", seconds=4.0, sr=48000)
        (dir_a / f"clip_{i:03d}.txt").write_text(f"Classic line {i}.", encoding="utf-8")
    for i in range(1, 4):
        _write_wav(dir_b / f"clip_{i:03d}.wav", seconds=4.5, sr=48000)
        (dir_b / f"clip_{i:03d}.txt").write_text(f"Easy line {i}.", encoding="utf-8")

    cfg = TrainingConfig.from_preset(ModelFamily.VOXCPM2, QualityPreset.BEGINNER, dataset_dir=str(dir_a))
    page = DatasetPage(cfg)
    page.refresh_voice_dataset()
    assert page.voice_summary.active_clip_count == 2
    assert len(page._voice_folder_checkboxes) == 1

    # Add second folder -> combines to 5 active clips across 2 folders
    assert page.add_extra_voice_folder(str(dir_b)) is True
    assert page.voice_summary.active_clip_count == 5
    assert page.voice_summary.enabled_folder_count == 2
    assert len(page._voice_folder_checkboxes) == 2

    # Uncheck ClassicTake -> only EasyTake's 3 clips active
    page.set_voice_folder_enabled(str(dir_a), False)
    assert page.voice_summary.active_clip_count == 3
    assert page.voice_summary.enabled_folder_count == 1

    # Re-check ClassicTake -> back to 5 active clips
    page.set_voice_folder_enabled(str(dir_a), True)
    assert page.voice_summary.active_clip_count == 5

    # Remove extra folder -> back to 2 clips from primary only
    page.remove_extra_voice_folder(str(dir_b))
    assert page.voice_summary.active_clip_count == 2
    assert cfg.extra_voice_dataset_dirs == []

    page.close()
    app.processEvents()


def test_expanding_folder_with_stale_unrecorded_tagged_txt_strips_tags_when_disabled_and_protects_recorded(tmp_path: Path):
    """Unchecking 'Include expressive cue tags' must never reuse stale unrecorded <sigh>/<gasp> .txt files on disk."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.core.dataset_builder import VoiceScriptLine, upgrade_voice_workspace_tier
    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    app = QApplication.instance() or QApplication([])

    ws = tmp_path / "TagCleanWS"
    ws.mkdir()

    # Existing 4-clip session:
    # - Clips 1 & 2 are RECORDED (clip 2 has <laugh>, MUST stay 100% untouched!)
    # - Clips 3 & 4 are UNRECORDED (clip 4 has <sigh> in base_drafts -> must be replaced when tags OFF!)
    # - Stale pre-written unrecorded files clip 5 & 6 exist on disk with <sigh> and <gasp> (no .wav!)
    initial_lines = [
        VoiceScriptLine(1, "dan_001.wav", "podcast_anchor", "Anchor", "Recorded clean line one.", "Warm"),
        VoiceScriptLine(2, "dan_002.wav", "orpheus_tags", "Tags", "Recorded <laugh> line two stays locked!", "Laugh"),
        VoiceScriptLine(3, "dan_003.wav", "podcast_anchor", "Anchor", "Unrecorded clean line three.", "Warm"),
        VoiceScriptLine(4, "dan_004.wav", "orpheus_tags", "Tags", "Unrecorded <sigh> line four should be replaced.", "Sigh"),
    ]
    drafts = build_voice_clip_drafts(ws, initial_lines)
    for ln in initial_lines:
        (ws / ln.clip_filename).with_suffix(".txt").write_text(ln.text, encoding="utf-8")
    _write_wav(ws / "dan_001.wav", seconds=2.0, sr=48000)
    _write_wav(ws / "dan_002.wav", seconds=2.0, sr=48000)
    drafts[0].recorded = True
    drafts[1].recorded = True

    # Pre-written stale unrecorded .txt files for slots 5 & 6 containing <sigh> and <gasp>
    (ws / "dan_005.txt").write_text("Stale unrecorded <sigh> line five on disk.", encoding="utf-8")
    (ws / "dan_006.txt").write_text("Stale unrecorded <gasp> line six on disk.", encoding="utf-8")

    save_voice_session(
        ws,
        blueprint_id="voice_tts",
        speaker_name="dan",
        custom_terms=[],
        drafts=drafts,
        current_index=2,
        dataset_tier=VoiceDatasetTier.BASE,
        script_pack_id=VoiceScriptPack.CLASSIC,
        include_expressive_tags=True,
    )

    # 1. GUI preview + build test: open on ws, toggle expressive tags OFF, expand to 10 clips -> 0 tags on any unrecorded slot!
    dlg = DatasetBuilderDialog(
        Modality.VOICE,
        current_model=ModelFamily.VOXCPM2,
        project_name="dan",
        initial_dataset_dir=ws,
    )
    assert dlg._voice_include_expressive_tags is True
    dlg.voice_expressive_tags_check.setChecked(False)
    dlg.set_voice_clip_target(10)
    assert len(dlg._voice_drafts) == 10
    # Recorded clip 2 MUST keep its <laugh> transcript untouched!
    assert dlg._voice_drafts[1].recorded is True
    assert dlg._voice_drafts[1].line.text == "Recorded <laugh> line two stays locked!"
    # Every UNRECORDED clip (including slot 4, 5, 6..10) MUST have ZERO inline <tag> markers!
    unrec_preview = [d for d in dlg._voice_drafts if not d.recorded]
    assert len(unrec_preview) == 8
    assert not any(has_inline_expressive_tags(d.line.text) for d in unrec_preview)

    # Also build/update workspace from GUI -> overwrites stale unrecorded .txt files 4, 5, 6 cleanly on disk!
    dlg._run_voice_workspace_build()
    assert (ws / "dan_002.txt").read_text(encoding="utf-8").strip() == "Recorded <laugh> line two stays locked!"
    for d in dlg._voice_drafts:
        if not d.recorded:
            disk_txt = d.wav_path.with_suffix(".txt").read_text(encoding="utf-8").strip()
            assert not has_inline_expressive_tags(disk_txt), f"Tagged unrecorded .txt on disk: {d.line.clip_filename}: {disk_txt}"
    dlg.close()
    app.processEvents()

    # 2. Core upgrade_voice_workspace_tier disk test on a separate folder with stale unrecorded <sigh>/<gasp> .txt files:
    ws2 = tmp_path / "TagCleanWS_Core"
    ws2.mkdir()
    drafts2 = build_voice_clip_drafts(ws2, initial_lines)
    for ln in initial_lines:
        (ws2 / ln.clip_filename).with_suffix(".txt").write_text(ln.text, encoding="utf-8")
    _write_wav(ws2 / "dan_001.wav", seconds=2.0, sr=48000)
    _write_wav(ws2 / "dan_002.wav", seconds=2.0, sr=48000)
    drafts2[0].recorded = True
    drafts2[1].recorded = True
    (ws2 / "dan_005.txt").write_text("Stale unrecorded <sigh> line five on disk.", encoding="utf-8")
    (ws2 / "dan_006.txt").write_text("Stale unrecorded <gasp> line six on disk.", encoding="utf-8")
    save_voice_session(
        ws2,
        blueprint_id="voice_tts",
        speaker_name="dan",
        custom_terms=[],
        drafts=drafts2,
        current_index=2,
        dataset_tier=VoiceDatasetTier.BASE,
        script_pack_id=VoiceScriptPack.CLASSIC,
        include_expressive_tags=True,
    )

    combined, added = upgrade_voice_workspace_tier(
        ws2,
        VoiceDatasetTier.MEDIUM,
        target_total_lines=10,
        speaker_name="dan",
        script_pack_id=VoiceScriptPack.CLASSIC,
        include_expressive_tags=False,
    )
    assert added == 6
    assert len(combined) == 10
    assert (ws2 / "dan_002.txt").read_text(encoding="utf-8").strip() == "Recorded <laugh> line two stays locked!"
    for d in combined:
        if not d.recorded:
            assert not has_inline_expressive_tags(d.line.text), f"Tagged unrecorded draft: {d.line.clip_filename}: {d.line.text}"
            disk_txt = d.wav_path.with_suffix(".txt").read_text(encoding="utf-8").strip()
            assert not has_inline_expressive_tags(disk_txt), f"Tagged unrecorded .txt on disk: {d.line.clip_filename}: {disk_txt}"
