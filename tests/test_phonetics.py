"""Unit and GUI smoke tests for the offline Voice Teleprompter Phonetic Helper."""

from __future__ import annotations

import os
from pathlib import Path

from lora_studio.core.dataset_builder import (
    VoiceDatasetTier,
    create_voice_workspace,
    generate_categorized_voice_script,
    generate_tiered_voice_script,
)
from lora_studio.core.phonetics import (
    SOUND_GROUPS,
    analyze_line_phonetics,
    clean_text_for_tts,
    compute_phonetic_coverage,
    detect_sound_groups,
    parse_custom_terms,
)
from lora_studio.core.presets import Modality, ModelFamily


def test_tricky_word_pronunciation_callouts():
    sample = (
        "At the café, we paired biscotti and sourdough while reviewing LoRA, QLoRA, Orpheus, "
        "WAV cadence, GPU acoustics, dBFS nuance."
    )
    analysis = analyze_line_phonetics(sample, max_hints=20)
    by_word = {h.word.lower(): h.respelling for h in analysis.hints}

    expected = {
        "biscotti": "bis-KOT-ee",
        "sourdough": "SOW-er-doh",
        "café": "ka-FAY",
        "cadence": "KAY-dens",
        "acoustics": "uh-KOO-stiks",
        "nuance": "NOO-ahns",
        "lora": "LOH-rah",
        "qlora": "Q-LOH-rah",
        "orpheus": "OR-fee-us",
        "wav": "wave",
        "dbfs": "D-B-F-S",
        "gpu": "G-P-U",
    }
    for word, respelling in expected.items():
        assert by_word.get(word) == respelling, f"Expected {word} -> {respelling}, got {by_word.get(word)!r}"


def test_numbers_times_currency_and_acronyms():
    sample = (
        "At 9:30 on the 14th, the $42 ticket and $48.75 cable rose 12.5% for 16-bit HDMI audio in 2026 at -18 dBFS."
    )
    analysis = analyze_line_phonetics(sample, max_hints=20)
    by_word = {h.word: h.respelling for h in analysis.hints}

    assert by_word["9:30"] == "nine thirty"
    assert by_word["$42"] == "forty-two dollars"
    assert by_word["$48.75"] == "forty-eight dollars and seventy-five cents"
    assert by_word["12.5%"] == "twelve point five percent"
    assert by_word["14th"] == "fourteenth"
    assert by_word["16-bit"] == "sixteen-bit"
    assert by_word["2026"] == "twenty twenty-six"
    assert by_word["-18"] == "minus eighteen"
    assert by_word["HDMI"] == "H-D-M-I"
    assert by_word["dBFS"] == "D-B-F-S"


def test_pacing_guide_and_expressive_tag_tips():
    line = "Wait—<gasp> did you hear that, <chuckle> or was it just the café espresso machine... <sigh> honestly, <laugh> what timing!"
    analysis = analyze_line_phonetics(line, max_hints=12)

    assert analysis.has_pauses is True
    assert "/" in analysis.pacing_guide
    assert "—" in analysis.pacing_guide
    assert len(analysis.tag_tips) == 4
    joined_tips = " ".join(analysis.tag_tips)
    for tag in ("<gasp>", "<chuckle>", "<sigh>", "<laugh>"):
        assert tag in joined_tips

    # TTS clean text must strip tags cleanly without leaking angle brackets
    tts_txt = clean_text_for_tts(line)
    assert "<" not in tts_txt and ">" not in tts_txt
    assert "café espresso machine" in tts_txt
    assert analysis.tts_clean_text == tts_txt

    # Inline spoken reading guide rewrites tricky words + tags cleanly for speaking aloud
    assert "ka-FAY" in analysis.spoken_guide
    assert "es-PRES-oh" in analysis.spoken_guide
    assert "(quick gasp)" in analysis.spoken_guide
    assert "(soft chuckle)" in analysis.spoken_guide
    assert analysis.rhythm_and_style_tip != ""

    # Trivial standalone 2-digit numbers (like 12 or 80) shouldn't clutter the helper
    tech_line = "Introduced in 2021, low-rank adaptation lets you save an 80 MB adapter instead of duplicating a full 12 GB fine-tuned model."
    tech_an = analyze_line_phonetics(tech_line, delivery_cue="Clear Tech Narration — clean contrast")
    hint_words = {h.word for h in tech_an.hints}
    assert "2021" in hint_words and "MB" in hint_words and "GB" in hint_words
    assert "12" not in hint_words and "80" not in hint_words
    assert "twenty twenty-one" in tech_an.spoken_guide
    assert "MEG-uh-bytes" in tech_an.spoken_guide
    assert "Clear Tech Narration" in tech_an.rhythm_and_style_tip


def test_custom_term_hint_parsing_and_transcripts_stay_unmodified(tmp_path: Path):
    raw_input = "Zyphra = ZY-fruh, LoRA Studio = LOH-rah STOO-dee-oh, PlainBrand"
    clean_terms, custom_hints = parse_custom_terms(raw_input)

    assert clean_terms == ["Zyphra", "LoRA Studio", "PlainBrand"]
    assert custom_hints == {
        "zyphra": "ZY-fruh",
        "lora studio": "LOH-rah STOO-dee-oh",
    }

    # Generate BOTH Base and Medium scripts with raw `Term = Hint` input
    base_lines = generate_categorized_voice_script(num_lines=8, custom_terms=raw_input.split(","), filename_prefix="spk")
    med_lines = generate_tiered_voice_script(
        VoiceDatasetTier.MEDIUM,
        num_lines=8,
        custom_terms=raw_input.split(","),
        filename_prefix="spk",
    )

    for lines in (base_lines, med_lines):
        assert any("Zyphra" in ln.text for ln in lines)
        assert any("LoRA Studio" in ln.text for ln in lines)
        assert any("PlainBrand" in ln.text for ln in lines)
        for ln in lines:
            assert "=" not in ln.text
            assert "ZY-fruh" not in ln.text
            assert "STOO-dee-oh" not in ln.text

    # Write workspace to disk and confirm .txt, metadata.csv, and RECORDING_SCRIPT.txt stay 100% pure
    ws = tmp_path / "custom_terms_ws"
    script_file, count = create_voice_workspace(
        ws,
        [ln.text for ln in med_lines],
        speaker_name="spk",
        categorized_lines=med_lines,
    )
    assert count == 8
    meta_text = (ws / "metadata.csv").read_text(encoding="utf-8")
    script_text = script_file.read_text(encoding="utf-8")
    for blob in (meta_text, script_text):
        assert "Zyphra" in blob
        assert "ZY-fruh" not in blob
        assert "STOO-dee-oh" not in blob
    for idx in range(1, 9):
        clip_txt = (ws / f"spk_{idx:03d}.txt").read_text(encoding="utf-8")
        assert "=" not in clip_txt
        assert "ZY-fruh" not in clip_txt
        assert " / " not in clip_txt

    # Phonetic helper DOES show the custom pronunciation chip for display!
    zyphra_line = next(ln.text for ln in med_lines if "Zyphra" in ln.text)
    analysis = analyze_line_phonetics(zyphra_line, custom_pronunciations=custom_hints)
    custom_found = [h for h in analysis.hints if h.source == "custom"]
    assert len(custom_found) == 1
    assert custom_found[0].word == "Zyphra"
    assert custom_found[0].respelling == "ZY-fruh"


def test_sound_group_detection_and_coverage_tracking():
    empty_cov = compute_phonetic_coverage([])
    assert empty_cov.total_groups == len(SOUND_GROUPS)
    assert empty_cov.covered_total == 0
    assert len(empty_cov.missing_groups) == len(SOUND_GROUPS)

    partial = compute_phonetic_coverage(["The crisp brown stream flowed swiftly past the shore."])
    assert "plosives" in [g.key for g in partial.covered_groups]
    assert "fricatives" in [g.key for g in partial.covered_groups]
    assert "clusters" in [g.key for g in partial.covered_groups]
    assert "questions" in [g.key for g in partial.missing_groups]
    assert "numbers" in [g.key for g in partial.missing_groups]

    rich_lines = [
        "The bright crisp stream rolled freshly over smooth stones with genuine warmth.",
        "Wait—<chuckle> did you check the 9:30 schedule for $42 on our GPU?",
    ]
    full_cov = compute_phonetic_coverage(rich_lines)
    assert full_cov.recorded_clip_count == 2
    assert full_cov.covered_total == full_cov.total_groups
    assert full_cov.missing_groups == []
    assert "questions" in detect_sound_groups(rich_lines[1])
    assert "numbers" in detect_sound_groups(rich_lines[1])
    assert "expressive" in detect_sound_groups(rich_lines[1])


def test_gui_teleprompter_phonetic_helper_hear_line_and_coverage_pill(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    app = QApplication.instance() or QApplication([])
    ws = tmp_path / "phonetic_gui_ws"
    dlg = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.ORPHEUS_3B, project_name="PhoneticSmoke")
    dlg.v_out_edit.setText(str(ws))
    dlg.go_to_stage(2)

    # 1. "Show Phonetic Helper" checkbox is ON by default and toggles the card cleanly
    assert dlg.v_phonetic_check.isChecked() is True
    assert not dlg.tp_phonetic_card.isHidden()
    dlg.v_phonetic_check.setChecked(False)
    assert dlg.tp_phonetic_card.isHidden()
    dlg.v_phonetic_check.setChecked(True)
    assert not dlg.tp_phonetic_card.isHidden()

    # 2. Custom Term = Hint live-updates phonetic helper while keeping saved .txt completely clean
    dlg.v_terms_edit.setText("Zyphra = ZY-fruh")
    dlg.v_count_spin.setValue(10)
    dlg._run_voice_workspace_build()
    assert dlg._current_phonetic_analysis is not None
    assert any(h.word == "Zyphra" and h.respelling == "ZY-fruh" for h in dlg._current_phonetic_analysis.hints)
    assert "Say it:" in dlg.tp_phonetic_chips_lbl.text()
    assert "ZY-fruh" in dlg.tp_phonetic_chips_lbl.text()
    assert "Rhythm &amp; Style:" in dlg.tp_pacing_lbl.text()
    assert dlg.tp_sounds_lbl.isHidden()
    # Saved .txt must NOT contain '= ZY-fruh' or phonetic markup
    saved_txt = (ws / "phoneticsmoke_easy_001.txt").read_text(encoding="utf-8")
    assert "Zyphra" in saved_txt
    assert "ZY-fruh" not in saved_txt
    assert "=" not in saved_txt

    # 3. Phonetic coverage pill starts at 0/8 before recording and increases after recording a clip
    assert "0/8" in dlg.voice_phonetic_cov_pill.text()
    assert "Still unrecorded" in dlg.voice_phonetic_cov_pill.toolTip()

    # 4. "Hear Line" button exists and automatically stops TTS before recording starts
    if dlg._tts_available:
        assert dlg.v_hear_line_btn.isEnabled()
        dlg._toggle_hear_line()
        assert dlg._tts_speaking is True
        assert "Stop Preview" in dlg.v_hear_line_btn.text()
    else:
        assert not dlg.v_hear_line_btn.isEnabled()

    # Starting a recording MUST stop any active TTS preview and disable Hear Line during recording
    dlg._start_recording_current_line()
    assert dlg._tts_speaking is False
    assert not dlg.v_hear_line_btn.isEnabled()
    dlg._audio_ctrl._recorded_samples = [0.25 if (i % 40) < 20 else -0.25 for i in range(16000)]
    dlg._stop_and_save_recording()

    assert dlg._last_phonetic_coverage is not None
    assert dlg._last_phonetic_coverage.covered_total > 0
    assert f"{dlg._last_phonetic_coverage.covered_total}/8" in dlg.voice_phonetic_cov_pill.text()

    dlg.close()
    app.processEvents()


def test_full_sentence_word_by_word_phonetic_respelling():
    from lora_studio.core.phonetics import respell_english_word

    # Daniel's exact example: every word converted phonetically, especially unfamiliar words like "lilac"
    sentence = "Wait—<gasp> look at that baby fawn peeking right out from behind the lilac bushes!"
    an = analyze_line_phonetics(sentence)
    guide = an.spoken_guide

    for expected_piece in (
        "wayt",
        "(quick gasp)",
        "BAY-bee",
        "fawn",
        "PEEK-ing",
        "ryte",
        "owt",
        "frum",
        "bih-HYND",
        "thuh",
        "LIE-lak",
        "BUSH-iz",
    ):
        assert expected_piece in guide, f"Expected {expected_piece!r} in full phonetic guide: {guide!r}"

    # Verify broad CMUdict + override + compound coverage across everyday & tricky words
    checks = {
        "lilac": "LIE-lak",
        "peony": "PEE-uh-nee",
        "pesto": "PES-toh",
        "walnuts": "WAWL-nuts",
        "eucalyptus": "yoo-kuh-LIP-tus",
        "brioche": "bree-OHSH",
        "orchestra": "OR-kuh-struh",
        "dramatic": "druh-MAT-ik",
        "lavender": "LAV-un-der",
        "double-check": "DUH-bul-chek",
    }
    for word, expected in checks.items():
        got, _ = respell_english_word(word)
        assert got == expected, f"{word}: expected {expected!r}, got {got!r}"

    # Unknown coined word still falls back cleanly without crashing
    fb, _ = respell_english_word("Zylophrax")
    assert fb and "z" in fb.lower() and "f" in fb.lower()
