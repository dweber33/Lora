"""Unit and GUI tests for microphone native-rate visibility, upsampling guard, mixed-rate warning, and Mic Guide."""

from __future__ import annotations

import math
import os
from pathlib import Path

from lora_studio.core.dataset_builder import save_recorded_wav
from lora_studio.core.presets import Modality, ModelFamily
from lora_studio.core.voice_dataset import scan_voice_dataset
from lora_studio.ui.mic_guide_dialog import (
    MicGuideDialog,
    format_mic_dropdown_label,
    format_mic_quality_badge,
    inspect_audio_input_device,
)


def _make_fake_audio_device(desc: str, pref_rate: int, pref_ch: int, pref_sf, supported_rates: set[int], mono_ok: bool = True):
    from PySide6.QtMultimedia import QAudioFormat

    class _FakeAudioDevice:
        def __init__(self):
            self._desc = desc
            self._pref = QAudioFormat()
            self._pref.setSampleRate(pref_rate)
            self._pref.setChannelCount(pref_ch)
            self._pref.setSampleFormat(pref_sf)
            self._supported_rates = supported_rates
            self._mono_ok = mono_ok

        def description(self) -> str:
            return self._desc

        def preferredFormat(self):  # noqa: N802
            return self._pref

        def isFormatSupported(self, fmt) -> bool:  # noqa: N802
            if fmt.sampleRate() not in self._supported_rates:
                return False
            if fmt.channelCount() == 1 and not self._mono_ok:
                return False
            return True

    return _FakeAudioDevice()


def _make_tone(sr: int, seconds: float = 2.0) -> list[float]:
    return [0.25 * math.sin(2.0 * math.pi * 440.0 * i / sr) for i in range(int(sr * seconds))]


def test_mic_native_rate_detection_bluetooth_16k_vs_wired_48k():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtMultimedia import QAudioFormat
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import VoiceAudioController

    _ = QApplication.instance() or QApplication([])
    ctrl = VoiceAudioController()

    wired_48k = _make_fake_audio_device(
        "Headset Microphone (Jabra Evolve2 55)",
        48000,
        2,
        QAudioFormat.SampleFormat.Float,
        {16000, 24000, 44100, 48000},
    )
    bt_16k = _make_fake_audio_device(
        "Headset (Jabra Evolve2 55 Dweb)",
        16000,
        1,
        QAudioFormat.SampleFormat.Int16,
        {16000, 48000},  # Windows WASAPI may accept software-upsampled 48 kHz on a 16 kHz BT headset!
    )

    # 1. Wired 48 kHz mic: Studio HD green badge, dropdown shows 48.0 kHz
    prof_w = inspect_audio_input_device(wired_48k)
    assert prof_w.native_rate == 48000
    assert prof_w.effective_capture_rate == 48000
    assert prof_w.is_studio_hd is True
    assert prof_w.is_upsampled is False
    assert format_mic_dropdown_label(prof_w) == "Headset Microphone (Jabra Evolve2 55) — 48.0 kHz"
    badge_w, _note_w, tone_w, _tip_w = format_mic_quality_badge(prof_w)
    assert tone_w == "good"
    assert "48.0 kHz Native — Studio HD" in badge_w

    # 2. 16 kHz Bluetooth headset: Auto (Native) stays at 16 kHz (never silently upsampled to 48 kHz!)
    prof_bt = inspect_audio_input_device(bt_16k)
    assert prof_bt.native_rate == 16000
    assert prof_bt.effective_capture_rate == 16000
    assert prof_bt.is_studio_hd is False
    assert prof_bt.is_upsampled is False
    assert format_mic_dropdown_label(prof_bt) == "Headset (Jabra Evolve2 55 Dweb) — 16.0 kHz"
    badge_bt, note_bt, tone_bt, _tip_bt = format_mic_quality_badge(prof_bt)
    assert tone_bt == "warn"
    assert "16.0 kHz Native — Headset/Bluetooth Cap" in badge_bt
    assert "USB" in note_bt
    # Controller Auto (Native) also stays at 16 kHz rather than silently software-upsampling!
    assert ctrl._choose_input_format(bt_16k).sampleRate() == 16000
    assert ctrl._choose_input_format(wired_48k).sampleRate() == 48000

    # 3. Manually forcing 48 kHz on a 16 kHz native mic clearly warns about upsampling
    prof_up = inspect_audio_input_device(bt_16k, preferred_capture_rate=48000)
    assert prof_up.is_upsampled is True
    badge_up, _note_up, tone_up, _tip_up = format_mic_quality_badge(prof_up)
    assert tone_up == "warn"
    assert "upsampled from 16.0 kHz — no extra highs added" in badge_up


def test_mixed_sample_rates_flagged_in_voice_readiness_checklist(tmp_path: Path):
    mixed_dir = tmp_path / "mixed_voice"
    mixed_dir.mkdir()
    save_recorded_wav(_make_tone(16000), 16000, mixed_dir / "clip_001.wav")
    (mixed_dir / "clip_001.txt").write_text("First clip recorded at sixteen kilohertz.", encoding="utf-8")
    save_recorded_wav(_make_tone(48000), 48000, mixed_dir / "clip_002.wav")
    (mixed_dir / "clip_002.txt").write_text("Second clip recorded at forty-eight kilohertz.", encoding="utf-8")

    summary = scan_voice_dataset(mixed_dir, target_sample_rate=24000)
    mixed_checks = [c for c in summary.checks if "Mixed sample rates" in c.title]
    assert len(mixed_checks) == 1
    assert mixed_checks[0].status == "warn"
    assert "16.0 kHz + 48.0 kHz mixed" in mixed_checks[0].title

    # Uniform 48 kHz dataset should NOT raise a mixed sample-rate warning
    uniform_dir = tmp_path / "uniform_voice"
    uniform_dir.mkdir()
    for i in (1, 2):
        save_recorded_wav(_make_tone(48000), 48000, uniform_dir / f"clip_{i:03d}.wav")
        (uniform_dir / f"clip_{i:03d}.txt").write_text(f"Clean studio clip number {i}.", encoding="utf-8")
    uni_summary = scan_voice_dataset(uniform_dir, target_sample_rate=24000)
    assert not any("Mixed sample rates" in c.title for c in uni_summary.checks)


def test_gui_voice_teleprompter_mic_picker_capture_rate_badge_and_mic_help_dialog(monkeypatch):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtMultimedia import QAudioFormat
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog
    from lora_studio.ui.pages.guide_page import GuidePage

    app = QApplication.instance() or QApplication([])
    wired_48k = _make_fake_audio_device(
        "Headset Microphone (Jabra Evolve2 55)",
        48000,
        2,
        QAudioFormat.SampleFormat.Float,
        {16000, 24000, 44100, 48000},
    )
    bt_16k = _make_fake_audio_device(
        "Headset (Jabra Evolve2 55 Dweb)",
        16000,
        1,
        QAudioFormat.SampleFormat.Int16,
        {16000, 48000},
    )

    dlg = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.ORPHEUS_3B, project_name="MicTest")
    dlg.go_to_stage(2)
    dlg._refresh_mic_devices(
        devices_override=[
            (wired_48k.description(), wired_48k),
            (bt_16k.description(), bt_16k),
        ]
    )

    # Dropdown shows each device's true native rate
    assert dlg.v_mic_combo.itemText(0) == "Headset Microphone (Jabra Evolve2 55) — 48.0 kHz"
    assert dlg.v_mic_combo.itemText(1) == "Headset (Jabra Evolve2 55 Dweb) — 16.0 kHz"
    dlg.v_mic_combo.setCurrentIndex(0)
    assert "48.0 kHz Native — Studio HD" in dlg.v_mic_quality_badge.text()

    # Switch to 16 kHz Bluetooth headset -> amber badge + USB note + Auto stays at 16 kHz
    dlg.v_mic_combo.setCurrentIndex(1)
    assert "16.0 kHz Native — Headset/Bluetooth Cap" in dlg.v_mic_quality_badge.text()
    assert "Bluetooth headsets cap at 16 kHz" in dlg.v_mic_quality_note.text()
    assert "Auto (Native — 16.0 kHz)" in dlg.v_capture_rate_combo.itemText(0)

    # Manually choose 48 kHz on 16 kHz BT mic -> clearly labeled upsampled
    idx_48 = dlg.v_capture_rate_combo.findData(48000)
    assert idx_48 >= 0
    assert "upsampled from 16.0 kHz" in dlg.v_capture_rate_combo.itemText(idx_48)
    dlg.v_capture_rate_combo.setCurrentIndex(idx_48)
    assert "upsampled from 16.0 kHz — no extra highs added" in dlg.v_mic_quality_badge.text()

    # Pop-out MicGuideDialog renders live diagnostics & compatibility for the selected mic
    opened_profiles = []
    monkeypatch.setattr(MicGuideDialog, "exec", lambda self_md: (opened_profiles.append(self_md.profile), 0)[1])
    dlg.v_mic_help_btn.click()
    assert len(opened_profiles) == 1
    assert opened_profiles[0].device_name == "Headset (Jabra Evolve2 55 Dweb)"
    assert opened_profiles[0].native_rate == 16000

    # Direct instantiation check of MicGuideDialog content (both 48 kHz HD and 16 kHz BT)
    gd_hd = MicGuideDialog(inspect_audio_input_device(wired_48k))
    assert "Studio HD Ready" in gd_hd.orpheus_compat_lbl.text()
    assert "Ready" in gd_hd.whisper_compat_lbl.text()
    gd_hd.close()

    gd_bt = MicGuideDialog(inspect_audio_input_device(bt_16k))
    assert "Limited by 16.0 kHz" in gd_bt.orpheus_compat_lbl.text()
    gd_bt.close()

    # Verify clicking ↻ Mics button never blanks out the dropdown and preserves the selected mic
    monkeypatch.setattr(
        "lora_studio.ui.dataset_builder_dialog.VoiceAudioController.list_input_devices",
        staticmethod(lambda: [(wired_48k.description(), wired_48k), (bt_16k.description(), bt_16k)]),
    )
    dlg.v_mic_combo.setCurrentIndex(1)
    dlg.v_refresh_mics_btn.click()
    assert dlg.v_mic_combo.count() == 2
    assert dlg.v_mic_combo.currentIndex() == 1
    assert dlg.v_mic_combo.currentText() == "Headset (Jabra Evolve2 55 Dweb) — 16.0 kHz"
    assert dlg.v_mic_quality_note.isHidden() is False

    # Switch back to 48 kHz Studio HD -> inline warning note hides to keep toolbar clean
    dlg.v_mic_combo.setCurrentIndex(0)
    assert dlg.v_mic_quality_note.isHidden() is True

    # Decluttered Stage 3: Studio & Script Setup opens as a pop-out dialog (never smooshing the teleprompter)
    assert dlg.v_setup_dialog.isVisible() is False
    assert "Studio Setup" in dlg.v_setup_toggle_btn.text()
    dlg.v_setup_toggle_btn.click()
    assert dlg.v_setup_dialog.isVisible() is True
    assert "Leave blank for normal voice cloning" in dlg.v_terms_edit.placeholderText()
    dlg.v_setup_done_btn.click()
    assert dlg.v_setup_dialog.isVisible() is False

    # Compact progress pills: never dumps 12+ truncated category pills in one row; full counts live in tooltip
    pill_widgets = [
        dlg.voice_progress_pills_row.itemAt(i).widget()
        for i in range(dlg.voice_progress_pills_row.count())
        if dlg.voice_progress_pills_row.itemAt(i).widget() is not None
    ]
    assert len(pill_widgets) <= 5
    assert "Categories:" in dlg.voice_categories_pill.text()
    assert "Script Category Progress" in dlg.voice_categories_pill.toolTip()

    # Also verify Learn & Setup page has the Mic & Recording Guide button wired
    gp = GuidePage()
    gp.mic_guide_btn.click()
    assert len(opened_profiles) == 2
    gp.close()

    dlg.close()
    app.processEvents()


def test_recording_buffer_helper_lead_in_tail_hold_and_edge_cut_warnings(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.core.dataset_builder import apply_edge_fade_mono, detect_speech_edge_cuts
    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog

    app = QApplication.instance() or QApplication([])

    # 1. Core edge-cut detector & micro-fade unit checks
    sr = 16000
    sil = [0.0] * int(sr * 0.25)
    speech = _make_tone(sr, 1.0)
    assert detect_speech_edge_cuts(sil + speech + sil, sr) == (False, False)
    assert detect_speech_edge_cuts(speech + sil, sr) == (True, False)
    assert detect_speech_edge_cuts(sil + speech, sr) == (False, True)
    assert detect_speech_edge_cuts(speech, sr) == (True, True)

    faded = apply_edge_fade_mono(speech, sr, fade_ms=10.0)
    assert abs(faded[0]) < 1e-6 and abs(faded[-1]) < 1e-6

    # 2. GUI Start/End Buffer Helper state machine: idle -> lead_in -> cancel -> lead_in -> recording -> tail_hold -> saved
    ws = tmp_path / "buffer_helper_ws"
    dlg = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.ORPHEUS_3B, project_name="BufTest")
    dlg.v_out_edit.setText(str(ws))
    dlg.go_to_stage(2)
    dlg._force_buffer_timers_for_test = True

    assert dlg.v_buffer_helper_check.isChecked() is True
    assert dlg._lead_in_ms() == 600
    assert dlg._tail_hold_ms() == 400

    # Click Record -> enters lead_in (NOT recording yet!)
    dlg.v_record_btn.click()
    assert dlg._rec_phase == "lead_in"
    assert dlg._audio_ctrl.is_recording is False
    assert "Get ready" in dlg.tp_state_badge.text()
    assert "Cancel Lead-In" in dlg.v_record_btn.text()

    # Clicking again during lead_in cancels cleanly without saving anything
    dlg.v_record_btn.click()
    assert dlg._rec_phase == "idle"
    assert dlg._audio_ctrl.is_recording is False
    assert not (ws / "buftest_easy_001.wav").exists()

    # Start again and step lead-in timer to 0 -> begins actual capture with SPEAK NOW cue
    dlg.v_record_btn.click()
    assert dlg._rec_phase == "lead_in"
    for _ in range(15):
        if dlg._rec_phase != "lead_in":
            break
        dlg._on_lead_in_tick()
    assert dlg._rec_phase == "recording"
    assert dlg._audio_ctrl.is_recording is True
    assert "SPEAK NOW" in dlg.v_clip_diag_lbl.text()

    # Speak during recording (with clean leading silence), then click Stop -> enters tail_hold while STILL capturing!
    dlg._audio_ctrl.inject_test_audio_chunk(sil + speech, sr)
    dlg.v_record_btn.click()
    assert dlg._rec_phase == "tail_hold"
    assert dlg._audio_ctrl.is_recording is True
    assert dlg.v_record_btn.isEnabled() is False
    assert "Holding tail" in dlg.tp_state_badge.text()

    # Trailing quiet cushion captured during tail_hold -> saves cleanly with zero edge-cut warnings!
    dlg._audio_ctrl.inject_test_audio_chunk(sil, sr)
    for _ in range(12):
        if dlg._rec_phase != "tail_hold":
            break
        dlg._on_tail_hold_tick()

    assert dlg._rec_phase == "idle"
    assert dlg._audio_ctrl.is_recording is False
    assert (ws / "buftest_easy_001.wav").exists()
    assert dlg._voice_drafts[0].recorded is True
    assert dlg._voice_drafts[0].cut_start is False
    assert dlg._voice_drafts[0].cut_end is False
    assert dlg._voice_drafts[0].warnings == []

    # Verify rushed start / cut-off end warning fires if user turns buffer OFF and cuts off speech
    dlg.v_buffer_helper_check.setChecked(False)
    dlg._step_voice_line(1)
    dlg.v_record_btn.click()
    assert dlg._rec_phase == "recording"
    dlg._audio_ctrl.inject_test_audio_chunk(speech, sr)
    dlg.v_record_btn.click()
    assert dlg._voice_drafts[1].cut_start is True
    assert dlg._voice_drafts[1].cut_end is True
    assert any("Rushed start" in w for w in dlg._voice_drafts[1].warnings)
    assert any("Ended too soon" in w for w in dlg._voice_drafts[1].warnings)

    dlg.close()
    app.processEvents()
