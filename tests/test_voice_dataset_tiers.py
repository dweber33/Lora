"""Tests for Voice Dataset Tiers (Base, Medium Expressive, Pro Ultimate), Delivery Cues, Workspace Upgrade & Smart Epochs."""

from __future__ import annotations

import json
import math
import os
import struct
import wave
from pathlib import Path

from lora_studio.core.dataset_builder import (
    VOICE_SCRIPT_BANK,
    VOICE_SESSION_FILENAME,
    VoiceDatasetTier,
    build_voice_clip_drafts,
    create_voice_workspace,
    generate_categorized_voice_script,
    generate_tiered_voice_script,
    get_voice_tier_spec,
    list_voice_tier_specs,
    load_voice_session,
    refresh_unrecorded_voice_lines,
    save_voice_session,
    split_custom_script_into_lines,
    upgrade_voice_workspace_tier,
)
from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    QualityPreset,
    recommend_voice_training_epochs,
)


def _write_test_wav(path: Path, seconds: float = 1.5, sr: int = 16000) -> bytes:
    n = int(seconds * sr)
    samples = [int(6000 * math.sin(2.0 * math.pi * 240.0 * i / sr)) for i in range(n)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *samples))
    return path.read_bytes()


def test_all_three_voice_tiers_hit_targets_have_zero_duplicates_and_preserve_base_compat():
    specs = list_voice_tier_specs()
    assert [s.id for s in specs] == [VoiceDatasetTier.BASE, VoiceDatasetTier.MEDIUM, VoiceDatasetTier.PRO]

    # Backwards compatibility: existing VOICE_SCRIPT_BANK (80 lines) & generate_categorized_voice_script untouched
    assert len(VOICE_SCRIPT_BANK) == 80
    legacy_60 = generate_categorized_voice_script(num_lines=60, filename_prefix="clip")
    base_60 = generate_tiered_voice_script(VoiceDatasetTier.BASE, num_lines=60, filename_prefix="clip")
    assert [ln.text for ln in legacy_60] == [ln.text for ln in base_60]
    assert all(ln.delivery_cue for ln in base_60)

    # Medium — Expressive & Animated (~200 clips: ~60% Podcast Anchor + ~40% Expressive + Orpheus tags)
    med = generate_tiered_voice_script(VoiceDatasetTier.MEDIUM, filename_prefix="daniel")
    assert 180 <= len(med) <= 220
    assert len({ln.text.lower() for ln in med}) == len(med), "Duplicate lines found in Medium tier!"
    anchor_ratio = sum(1 for ln in med if ln.category_key == "podcast_anchor") / float(len(med))
    assert 0.55 <= anchor_ratio <= 0.65
    # Verify Orpheus expressive tags are naturally present
    all_med_text = "\n".join(ln.text for ln in med)
    for tag in ("<chuckle>", "<laugh>", "<sigh>", "<gasp>"):
        assert tag in all_med_text, f"Missing Orpheus expressive tag {tag} in Medium tier"
    assert all(ln.delivery_cue for ln in med)
    # Check spoken length is natural (roughly 8-40 words -> 5-14 seconds spoken)
    for ln in med:
        wc = len(ln.text.split())
        assert 8 <= wc <= 42, f"Unusual clip word length ({wc}): {ln.text}"

    # Pro — Ultimate Voice Clone (550 default, scalable up to 1,200 unique lines!)
    pro_default = generate_tiered_voice_script(VoiceDatasetTier.PRO, filename_prefix="pro")
    assert 500 <= len(pro_default) <= 600
    assert len({ln.text.lower() for ln in pro_default}) == len(pro_default), "Duplicate lines in Pro default!"

    pro_1200 = generate_tiered_voice_script(VoiceDatasetTier.PRO, num_lines=1200, filename_prefix="pro")
    assert len(pro_1200) == 1200
    assert len({ln.text.lower() for ln in pro_1200}) == 1200, "Duplicate lines in Pro 1,200-clip scale!"
    assert all(ln.delivery_cue for ln in pro_1200)


def test_voice_session_roundtrips_dataset_tier_and_loads_legacy_sessions_safely(tmp_path: Path):
    # 1. Save & reload Medium tier session with delivery cues
    med_dir = tmp_path / "medium_sess"
    lines = generate_tiered_voice_script(VoiceDatasetTier.MEDIUM, num_lines=20, filename_prefix="dan")
    drafts = build_voice_clip_drafts(med_dir, lines)
    med_dir.mkdir(parents=True, exist_ok=True)
    _write_test_wav(drafts[0].wav_path)

    save_voice_session(
        med_dir,
        blueprint_id="voice_tts",
        speaker_name="dan",
        custom_terms=["Orpheus"],
        drafts=drafts,
        current_index=5,
        dataset_tier=VoiceDatasetTier.MEDIUM,
    )
    loaded = load_voice_session(med_dir)
    assert loaded is not None
    assert loaded.dataset_tier == "medium"
    assert loaded.current_index == 5
    assert loaded.drafts[0].recorded is True
    assert loaded.drafts[0].line.delivery_cue == lines[0].delivery_cue

    # 2. Legacy voice_session.json missing dataset_tier and delivery_cue falls back cleanly to "base"
    legacy_dir = tmp_path / "legacy_sess"
    legacy_dir.mkdir()
    _write_test_wav(legacy_dir / "clip_001.wav")
    legacy_payload = {
        "schema_version": 1,
        "modality": "voice",
        "blueprint_id": "voice_tts",
        "speaker_name": "clip",
        "custom_terms": [],
        "current_index": 0,
        "updated_at": "2026-12-10T10:00:00",
        "script_lines": [
            {
                "index": 1,
                "clip_filename": "clip_001.wav",
                "category_key": "phonetic_core",
                "category_label": "Phonetically Balanced Core",
                "text": "Legacy line without tier or delivery cue.",
                "recorded": True,
                "duration_sec": 1.5,
            }
        ],
    }
    (legacy_dir / VOICE_SESSION_FILENAME).write_text(json.dumps(legacy_payload), encoding="utf-8")
    loaded_legacy = load_voice_session(legacy_dir)
    assert loaded_legacy is not None
    assert loaded_legacy.dataset_tier == "base"
    assert loaded_legacy.drafts[0].line.delivery_cue != ""


def test_upgrade_base_workspace_to_medium_and_pro_preserves_existing_clips(tmp_path: Path):
    ws = tmp_path / "daniel_voice"
    base_lines = generate_tiered_voice_script(VoiceDatasetTier.BASE, num_lines=60, filename_prefix="clip")
    create_voice_workspace(ws, [ln.text for ln in base_lines], speaker_name="clip", categorized_lines=base_lines)

    # Simulate user having recorded clip_001.wav..clip_060.wav with custom marker bytes/txt
    wav1_bytes = _write_test_wav(ws / "clip_001.wav", seconds=1.2)
    wav60_bytes = _write_test_wav(ws / "clip_060.wav", seconds=1.4)
    (ws / "clip_001.txt").write_text("My custom edited transcript for clip one.", encoding="utf-8")

    # Upgrade Base (60) -> Medium (200)
    combined_med, added_med = upgrade_voice_workspace_tier(
        ws,
        VoiceDatasetTier.MEDIUM,
        target_total_lines=200,
        speaker_name="clip",
    )
    assert added_med == 140
    assert len(combined_med) == 200
    # Existing clip_001.wav..clip_060.wav and clip_001.txt MUST be 100% untouched!
    assert (ws / "clip_001.wav").read_bytes() == wav1_bytes
    assert (ws / "clip_060.wav").read_bytes() == wav60_bytes
    assert (ws / "clip_001.txt").read_text(encoding="utf-8") == "My custom edited transcript for clip one."
    # Newly appended clip starts cleanly at clip_061.wav with matching .txt
    assert combined_med[60].line.clip_filename == "clip_061.wav"
    assert (ws / "clip_061.txt").is_file()
    assert len({d.line.text.lower() for d in combined_med}) == 200

    sess = load_voice_session(ws)
    assert sess is not None
    assert sess.dataset_tier == "medium"
    assert len(sess.drafts) == 200
    assert sess.current_index == 60  # Jumps straight to first newly appended clip!

    # Upgrade Medium (200) -> Pro (550)
    combined_pro, added_pro = upgrade_voice_workspace_tier(
        ws,
        VoiceDatasetTier.PRO,
        target_total_lines=550,
        speaker_name="clip",
    )
    assert added_pro == 350
    assert len(combined_pro) == 550
    assert (ws / "clip_001.wav").read_bytes() == wav1_bytes
    assert combined_pro[200].line.clip_filename == "clip_201.wav"
    assert len({d.line.text.lower() for d in combined_pro}) == 550


def test_smart_voice_epoch_recommendations_scale_down_for_larger_datasets():
    # Base (~60 clips) -> 6-8 epochs
    r_base = recommend_voice_training_epochs(ModelFamily.ORPHEUS_3B, 60, current_epochs=7, preset=QualityPreset.BALANCED)
    assert 6 <= r_base.recommended_epochs <= 8
    assert r_base.should_adjust is False

    # Medium (~200 clips) -> 4-5 epochs
    r_med = recommend_voice_training_epochs(ModelFamily.ORPHEUS_3B, 200, current_epochs=8, preset=QualityPreset.BALANCED)
    assert 4 <= r_med.recommended_epochs <= 5
    assert r_med.recommended_save_every == 1
    assert r_med.should_adjust is True

    # Pro (~550 / 1000 clips) -> 2-3 epochs with per-epoch checkpoints
    r_pro550 = recommend_voice_training_epochs(ModelFamily.ORPHEUS_3B, 550, current_epochs=7, preset=QualityPreset.BALANCED)
    assert 2 <= r_pro550.recommended_epochs <= 3
    assert r_pro550.recommended_save_every == 1
    assert r_pro550.should_adjust is True

    r_pro1000 = recommend_voice_training_epochs(ModelFamily.ORPHEUS_3B, 1000, current_epochs=7, preset=QualityPreset.HIGH_QUALITY)
    assert r_pro1000.recommended_epochs == 2
    assert r_pro1000.should_adjust is True


def test_voice_builder_dialog_tier_selector_delivery_cue_and_upgrade_ui(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    app = QApplication.instance() or QApplication([])
    dlg = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.ORPHEUS_3B, project_name="DanielStudio")

    # 3 selectable tier cards exist on Stage 2
    assert set(dlg._voice_tier_cards.keys()) == {VoiceDatasetTier.BASE, VoiceDatasetTier.MEDIUM, VoiceDatasetTier.PRO}

    # Switch to Medium -> updates spinbox to 200, shows multi-session badge, populates delivery cue badge
    dlg.select_voice_tier(VoiceDatasetTier.MEDIUM)
    assert dlg.v_count_spin.value() == 200
    assert not dlg.voice_multisession_badge.isHidden()
    assert len(dlg._voice_drafts) == 200
    assert "Delivery Cue" in dlg.tp_cue_badge.text()

    # Build Base workspace (60 clips) and upgrade in-place via dialog helper -> appends 140 Medium clips
    ws = tmp_path / "gui_upgrade_ws"
    dlg.select_voice_tier(VoiceDatasetTier.BASE)
    dlg.v_out_edit.setText(str(ws))
    dlg.v_count_spin.setValue(60)
    dlg._run_voice_workspace_build()
    _write_test_wav(ws / "danielstudio_001.wav")
    assert len(dlg._voice_drafts) == 60

    added = dlg.upgrade_current_voice_tier(VoiceDatasetTier.MEDIUM, target_total_lines=200)
    assert added == 140
    assert len(dlg._voice_drafts) == 200
    assert dlg._voice_tier == VoiceDatasetTier.MEDIUM
    assert dlg._voice_line_idx == 60
    assert (ws / "danielstudio_001.wav").is_file()

    dlg.close()
    app.processEvents()


def test_create_voice_workspace_never_overwrites_recorded_wav_transcripts(tmp_path: Path):
    ws = tmp_path / "protect_ws"
    ws.mkdir()
    _write_test_wav(ws / "clip_001.wav")
    orig_base_txt = "The quick brown fox jumps calmly over the sleeping garden hound."
    (ws / "clip_001.txt").write_text(orig_base_txt, encoding="utf-8")
    (ws / "clip_002.txt").write_text("Old unrecorded line two.", encoding="utf-8")

    # Attempt to rebuild workspace with brand-new Pro lines over the same filenames
    pro_lines = generate_tiered_voice_script(VoiceDatasetTier.PRO, num_lines=5, filename_prefix="clip")
    create_voice_workspace(ws, [ln.text for ln in pro_lines], speaker_name="clip", categorized_lines=pro_lines)

    # Recorded clip_001.wav MUST keep its original .txt AND metadata.csv entry intact!
    assert (ws / "clip_001.txt").read_text(encoding="utf-8").strip() == orig_base_txt
    meta_txt = (ws / "metadata.csv").read_text(encoding="utf-8")
    assert orig_base_txt in meta_txt
    # Unrecorded clip_002.txt (no .wav) can safely update to the new script line
    assert (ws / "clip_002.txt").read_text(encoding="utf-8").strip() == pro_lines[1].text


def test_switching_base_to_pro_and_clicking_build_preserves_recorded_transcripts_and_appends(tmp_path: Path):
    """Regression test for DanielVoice bug: Base (60 recorded) -> switch to Pro -> Build/Update must append, never overwrite."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    app = QApplication.instance() or QApplication([])
    ws = tmp_path / "VoiceTierRepro_ws"
    dlg = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.ORPHEUS_3B, project_name="VoiceTierRepro")

    # 1. Build Base (60 clips) and record clips 1..5
    dlg.v_out_edit.setText(str(ws))
    dlg.select_voice_tier(VoiceDatasetTier.BASE)
    dlg.v_count_spin.setValue(60)
    dlg._run_voice_workspace_build()
    base_texts = [d.line.text for d in dlg._voice_drafts]
    assert len(base_texts) == 60

    for i in range(1, 6):
        _write_test_wav(ws / f"voicetierrepro_easy_{i:03d}.wav")

    # 2. Switch tier card to Pro on Stage 2 -> preview MUST keep Base lines 0..59 locked and append Pro at 60..549
    dlg.select_voice_tier(VoiceDatasetTier.PRO)
    assert len(dlg._voice_drafts) == 550
    assert [d.line.text for d in dlg._voice_drafts[:60]] == base_texts
    assert dlg._voice_drafts[60].line.clip_filename == "voicetierrepro_easy_061.wav"

    # 3. Click 'Build / Update Script' -> routes through upgrade_voice_workspace_tier, preserving 1..60 and writing 61..550!
    dlg._run_voice_workspace_build()
    for i in range(1, 61):
        assert (ws / f"voicetierrepro_easy_{i:03d}.txt").read_text(encoding="utf-8").strip() == base_texts[i - 1]
    assert (ws / "voicetierrepro_easy_061.txt").is_file()
    assert (ws / "voicetierrepro_easy_550.txt").is_file()

    sess = load_voice_session(ws)
    assert sess is not None
    assert sess.dataset_tier == "pro"
    assert len(sess.drafts) == 550
    assert [d.line.text for d in sess.drafts[:60]] == base_texts
    assert len({d.line.text.lower() for d in sess.drafts}) == 550

    dlg.close()
    app.processEvents()


def test_load_voice_session_uses_disk_txt_as_source_of_truth_for_recorded_clips(tmp_path: Path):
    """When both .wav and .txt exist on disk, load_voice_session() MUST use the .txt transcript over stale JSON text."""
    ws = tmp_path / "truth_ws"
    ws.mkdir()

    # Build a stale voice_session.json whose entries disagree with the actual .txt files on disk
    stale_lines = generate_tiered_voice_script(VoiceDatasetTier.PRO, num_lines=3, filename_prefix="spk")
    drafts = build_voice_clip_drafts(ws, stale_lines)
    save_voice_session(
        ws,
        blueprint_id="voice_tts",
        speaker_name="spk",
        custom_terms=[],
        drafts=drafts,
        current_index=2,
        dataset_tier=VoiceDatasetTier.PRO,
    )

    # Clip 1: BOTH .wav and .txt exist -> .txt on disk MUST win over stale JSON text
    real_recorded_txt = "The quick brown fox jumps calmly over the sleeping garden hound."
    _write_test_wav(ws / "spk_001.wav")
    (ws / "spk_001.txt").write_text(real_recorded_txt, encoding="utf-8")

    # Clip 2: .wav exists, NO .txt -> falls back to session JSON text
    _write_test_wav(ws / "spk_002.wav")

    # Clip 3: unrecorded (no .wav), .txt exists -> keeps session JSON text
    (ws / "spk_003.txt").write_text("Different unrecorded draft text", encoding="utf-8")

    loaded = load_voice_session(ws)
    assert loaded is not None
    assert loaded.drafts[0].recorded is True
    assert loaded.drafts[0].line.text == real_recorded_txt
    assert loaded.drafts[1].recorded is True
    assert loaded.drafts[1].line.text == stale_lines[1].text
    assert loaded.drafts[2].recorded is False
    assert loaded.drafts[2].line.text == stale_lines[2].text


def test_switching_tier_up_and_back_down_adjusts_clip_count_without_losing_recordings(tmp_path: Path):
    """Base (60) -> Pro (550) -> Base (60) -> Pro (550) must adjust counts cleanly, preserve all recordings, and restore texts."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    app = QApplication.instance() or QApplication([])
    ws = tmp_path / "tier_roundtrip_ws"
    dlg = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.ORPHEUS_3B, project_name="TierRoundtrip")
    dlg._select_goal("voice_tts")
    dlg.v_out_edit.setText(str(ws))

    # 1. Start on Base (60), build, and record 5 clips
    dlg.select_voice_tier(VoiceDatasetTier.BASE)
    assert dlg.v_count_spin.value() == 60
    dlg._run_voice_workspace_build()
    for i in range(1, 6):
        _write_test_wav(ws / f"tierroundtrip_easy_{i:03d}.wav")

    # 2. Switch UP to Pro (550) and build
    dlg.select_voice_tier(VoiceDatasetTier.PRO)
    dlg._run_voice_workspace_build()
    assert len(dlg._voice_drafts) == 550
    pro_texts_first = [d.line.text for d in dlg._voice_drafts]

    # 3. Switch BACK DOWN to Base (60): preview immediately shrinks back to 60 clips (keeping all 5 recordings!)
    dlg.select_voice_tier(VoiceDatasetTier.BASE)
    assert len(dlg._voice_drafts) == 60
    assert sum(1 for d in dlg._voice_drafts if d.recorded) == 5
    dlg._run_voice_workspace_build()
    assert len(dlg._voice_drafts) == 60
    for i in range(1, 6):
        assert (ws / f"tierroundtrip_easy_{i:03d}.wav").is_file()

    # 4. Switch UP to Pro (550) again: all 550 texts restore identically (lossless round-trip!)
    dlg.select_voice_tier(VoiceDatasetTier.PRO)
    dlg._run_voice_workspace_build()
    assert len(dlg._voice_drafts) == 550
    assert [d.line.text for d in dlg._voice_drafts] == pro_texts_first
    assert sum(1 for d in dlg._voice_drafts if d.recorded) == 5

    # 5. Record past Base's 60-clip target (clips 6..75) -> stepping down to Medium (200) and Base (60)
    # MUST keep all 75 recordings safe while hiding only unrecorded lines!
    for i in range(6, 76):
        _write_test_wav(ws / f"tierroundtrip_easy_{i:03d}.wav")

    dlg.select_voice_tier(VoiceDatasetTier.MEDIUM)
    assert len(dlg._voice_drafts) == 200
    assert sum(1 for d in dlg._voice_drafts if d.recorded) == 75

    dlg.select_voice_tier(VoiceDatasetTier.BASE)
    assert len(dlg._voice_drafts) == 75  # Never hides or drops recorded clips 61..75!
    assert sum(1 for d in dlg._voice_drafts if d.recorded) == 75
    assert "kept safe" in dlg.v_status_lbl.text().lower()

    # Switching back to Pro restores all 550 clips with all 75 takes intact
    dlg.select_voice_tier(VoiceDatasetTier.PRO)
    assert len(dlg._voice_drafts) == 550
    assert sum(1 for d in dlg._voice_drafts if d.recorded) == 75
    assert [d.line.text for d in dlg._voice_drafts] == pro_texts_first

    dlg.close()
    app.processEvents()


def test_pro_1200_corpus_is_non_repetitive_natural_length_and_jargon_free():
    """Pro tier up to 1,200 clips must be 100% unique, conversational length, non-repetitive, and free of tech tongue-twisters."""
    from collections import Counter
    import re

    pro_all = generate_tiered_voice_script(VoiceDatasetTier.PRO, num_lines=1200, filename_prefix="spk")
    assert len(pro_all) == 1200
    texts = [ln.text for ln in pro_all]
    assert len({t.strip().lower() for t in texts}) == 1200

    # Natural spoken length (~4-8s per clip)
    wcs = [len(t.split()) for t in texts]
    avg_wc = sum(wcs) / len(wcs)
    assert 12.0 <= avg_wc <= 18.5, f"Unexpected avg word count: {avg_wc:.2f}"
    assert max(wcs) <= 28

    # No Mad-Libs starter repetition across 1,200 lines
    starters = Counter(" ".join(t.lower().split()[:3]) for t in texts)
    most_common_starter, top_cnt = starters.most_common(1)[0]
    assert top_cnt <= 12, f"Starter {most_common_starter!r} repeated {top_cnt} times (too repetitive)"

    # Zero dense AI/developer tongue-twisters
    banned_re = re.compile(r"\b(?:snac|codebooks|nf4|nvme|jsonl|http\s*200)\b", re.IGNORECASE)
    for txt in texts:
        assert not banned_re.search(txt), f"Unexpected dense tech jargon in line: {txt!r}"


def test_custom_script_splitter_and_append_ui_preserves_recorded_clips(tmp_path: Path):
    """Import/Paste Custom Script must split prose into 10-18 word lines and append without altering existing recordings."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    prose = (
        "Dr. Evans stepped onto the wooden ferry deck at 7:30 a.m. while pale fog drifted across the quiet bay. "
        "The breeze was cool. He smiled softly. "
        "Far beyond the old stone breakwater, fishing boats bobbed gently along the tide, their lanterns glowing warm amber against the misty morning horizon, "
        "reminding everyone aboard why early coastal departures always feel worth the sleep."
    )
    split_lines = split_custom_script_into_lines(prose, min_words=10, max_words=18)
    assert len(split_lines) >= 3
    for ln in split_lines:
        wc = len(ln.split())
        assert 4 <= wc <= 20, f"Unexpected split line length ({wc}): {ln!r}"
    # Abbreviation "Dr." must stay intact inside its sentence (never split right after "Dr.")
    assert any("Dr. Evans" in ln for ln in split_lines)

    app = QApplication.instance() or QApplication([])
    ws = tmp_path / "custom_import_ws"
    dlg = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.ORPHEUS_3B, project_name="CustomScriptTest")
    dlg._select_goal("voice_tts")
    dlg.v_out_edit.setText(str(ws))
    dlg.v_count_spin.setValue(10)
    dlg._run_voice_workspace_build()
    assert hasattr(dlg, "v_import_script_btn")

    # Record clip 1 with a custom transcript and verify import leaves it untouched
    _write_test_wav(ws / "customscripttest_easy_001.wav")
    orig_txt_1 = (ws / "customscripttest_easy_001.txt").read_text(encoding="utf-8")

    added = dlg.import_custom_script_text(prose)
    assert added == len(split_lines)
    assert len(dlg._voice_drafts) == 10 + added
    assert (ws / "customscripttest_easy_001.txt").read_text(encoding="utf-8") == orig_txt_1
    assert (ws / "customscripttest_easy_011.txt").read_text(encoding="utf-8").strip() == split_lines[0]

    dlg.close()
    app.processEvents()


def test_refresh_unrecorded_voice_lines_never_alters_recorded_clips(tmp_path: Path):
    """Refreshing unrecorded lines up to target_total_lines must leave every recorded .wav and .txt byte-for-byte intact."""
    import hashlib

    ws = tmp_path / "refresh_unrec_ws"
    base_lines = generate_categorized_voice_script(num_lines=20, filename_prefix="spk")
    create_voice_workspace(ws, [ln.text for ln in base_lines], speaker_name="spk", categorized_lines=base_lines)
    drafts = build_voice_clip_drafts(ws, base_lines)

    # Mark clips 1..5 as recorded with real .wav files on disk
    recorded_snap = {}
    for i in range(1, 6):
        wav_p = ws / f"spk_{i:03d}.wav"
        txt_p = ws / f"spk_{i:03d}.txt"
        _write_test_wav(wav_p)
        recorded_snap[wav_p.name] = (hashlib.sha256(wav_p.read_bytes()).hexdigest(), wav_p.stat().st_mtime_ns)
        recorded_snap[txt_p.name] = (hashlib.sha256(txt_p.read_bytes()).hexdigest(), txt_p.stat().st_mtime_ns)

    save_voice_session(
        ws,
        blueprint_id="voice_tts",
        speaker_name="spk",
        custom_terms=[],
        drafts=drafts,
        current_index=5,
        dataset_tier=VoiceDatasetTier.BASE,
    )

    # Refresh unrecorded clips 6..100 with Pro natural lines
    combined, rec_cnt, refreshed_cnt = refresh_unrecorded_voice_lines(
        ws,
        target_total_lines=100,
        dataset_tier=VoiceDatasetTier.PRO,
        speaker_name="spk",
    )
    assert rec_cnt == 5
    assert refreshed_cnt == 95
    assert len(combined) == 100
    assert len({d.line.text.strip().lower() for d in combined}) == 100

    # Every recorded .wav and .txt (1..5) must be 100% byte-for-byte & timestamp untouched!
    for i in range(1, 6):
        for ext in (".wav", ".txt"):
            p = ws / f"spk_{i:03d}{ext}"
            assert (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns) == recorded_snap[p.name]

    sess = load_voice_session(ws)
    assert sess is not None
    assert len(sess.drafts) == 100
    assert sess.current_index == 5
    assert sum(1 for d in sess.drafts if d.recorded) == 5
    assert (ws / "spk_100.txt").is_file()
