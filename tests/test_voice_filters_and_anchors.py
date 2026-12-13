"""Tests for 'Record Once, Adapt per Model' voice dataset filters, tag badges, and VoxCPM2/Orpheus anchors."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import types
import wave
from pathlib import Path

from lora_studio.core.config import TrainingConfig
from lora_studio.core.inference import InferenceRequest, run_inference
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.trainer import run_training
from lora_studio.core.voice_dataset import (
    pick_best_reference_voice_clip,
    resolve_expressive_tag_policy,
    scan_voice_dataset,
)


def _write_wav(path: Path, sample_rate: int, duration_sec: float) -> None:
    nframes = int(round(sample_rate * duration_sec))
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * nframes)


def _make_mixed_voice_folder(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    clips = [
        ("clip_001.wav", 48000, 6.2, "Good morning everyone, welcome back to the studio.", "podcast_anchor", "Podcast Anchor"),
        ("clip_002.wav", 48000, 5.5, "Wait—<gasp> did you see that deer behind the trees?", "orpheus_tags", "Expressive Reactions"),
        ("clip_003.wav", 24000, 6.8, "Could you double-check the schedule before Friday?", "questions", "Questions"),
        ("clip_004.wav", 16000, 5.0, "Here is a sixteen kilohertz Bluetooth recording.", "podcast_anchor", "Podcast Anchor"),
        ("clip_005.wav", 48000, 7.1, "Honestly, <laugh> that was way funnier than expected!", "orpheus_tags", "Expressive Reactions"),
        ("clip_006.wav", 48000, 3.2, "Quick short neutral line at forty-eight kilohertz.", "numbers", "Numbers & Acronyms"),
    ]
    session_lines = []
    for idx, (fname, sr, dur, txt, ckey, clbl) in enumerate(clips, start=1):
        _write_wav(root / fname, sr, dur)
        (root / Path(fname).with_suffix(".txt").name).write_text(txt, encoding="utf-8")
        session_lines.append(
            {
                "index": idx,
                "clip_filename": fname,
                "category_key": ckey,
                "category_label": clbl,
                "text": txt,
                "recorded": True,
                "duration_sec": dur,
            }
        )
    (root / "voice_session.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "blueprint_id": "voice_clone_tts",
                "speaker_name": "clip",
                "script_lines": session_lines,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return root


def _snapshot_folder_hashes(folder: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for p in sorted(folder.iterdir()):
        if p.is_file() and p.suffix.lower() in (".wav", ".txt"):
            hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


def test_model_aware_auto_expressive_tag_filtering_and_non_destructive(tmp_path: Path):
    ds_dir = _make_mixed_voice_folder(tmp_path / "master_voice")
    before = _snapshot_folder_hashes(ds_dir)

    # Orpheus 3B in auto mode INCLUDES expressive-tag clips (keeps <gasp>/<laugh> intact)
    orpheus_ds = scan_voice_dataset(ds_dir, model_family=ModelFamily.ORPHEUS_3B, expressive_tag_filter="auto")
    assert orpheus_ds.clip_count == 6
    assert orpheus_ds.active_clip_count == 6
    assert orpheus_ds.filter_stats is not None
    assert orpheus_ds.filter_stats.effective_tag_action == "include"
    assert any("<gasp>" in c.transcript for c in orpheus_ds.active_items)

    # VoxCPM2, SpeechT5, and Whisper in auto mode EXCLUDE clips containing inline <tag> markers
    for fam in (ModelFamily.VOXCPM2, ModelFamily.SPEECHT5_TTS, ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM):
        ds = scan_voice_dataset(ds_dir, model_family=fam, expressive_tag_filter="auto")
        assert ds.clip_count == 6
        assert ds.active_clip_count == 4, f"{fam} should exclude the 2 tagged clips"
        assert ds.filter_stats is not None
        assert ds.filter_stats.effective_tag_action == "exclude"
        assert ds.filter_stats.excluded_expressive == 2
        excluded_names = {c.filename for c in ds.items if not c.included}
        assert excluded_names == {"clip_002.wav", "clip_005.wav"}
        for c in ds.items:
            if not c.included:
                assert "Expressive tag" in c.exclude_reasons

    # Strict non-destructive guarantee: disk .wav and .txt files are byte-for-byte identical
    assert _snapshot_folder_hashes(ds_dir) == before


def test_manual_voice_filter_overrides_sample_rate_categories_and_per_clip(tmp_path: Path):
    ds_dir = _make_mixed_voice_folder(tmp_path / "manual_filters")
    before = _snapshot_folder_hashes(ds_dir)

    # 1. Manual override: force-include tagged clips even on VoxCPM2
    ds_inc = scan_voice_dataset(ds_dir, model_family=ModelFamily.VOXCPM2, expressive_tag_filter="include")
    assert ds_inc.active_clip_count == 6

    # 2. Manual override: force-exclude tagged clips even on Orpheus 3B
    ds_exc = scan_voice_dataset(ds_dir, model_family=ModelFamily.ORPHEUS_3B, expressive_tag_filter="exclude")
    assert ds_exc.active_clip_count == 4

    # 3. Minimum sample rate >= 24 kHz excludes the 16 kHz clip_004.wav
    ds_24k = scan_voice_dataset(
        ds_dir,
        model_family=ModelFamily.ORPHEUS_3B,
        expressive_tag_filter="include",
        min_sample_rate=24000,
    )
    assert ds_24k.active_clip_count == 5
    clip4 = next(c for c in ds_24k.items if c.filename == "clip_004.wav")
    assert clip4.included is False and "< 24 kHz" in clip4.exclude_reasons

    # 4. 48 kHz only + VoxCPM2 auto tag exclusion -> excludes clip_002, clip_005 (tags) AND clip_003, clip_004 (<48kHz)
    ds_48k = scan_voice_dataset(
        ds_dir,
        model_family=ModelFamily.VOXCPM2,
        expressive_tag_filter="auto",
        min_sample_rate=48000,
    )
    assert {c.filename for c in ds_48k.active_items} == {"clip_001.wav", "clip_006.wav"}
    assert ds_48k.filter_stats is not None
    assert ds_48k.filter_stats.excluded_expressive == 2
    assert ds_48k.filter_stats.excluded_sample_rate == 2

    # 5. Category exclusion + manual per-clip exclusion
    ds_cat_man = scan_voice_dataset(
        ds_dir,
        model_family=ModelFamily.ORPHEUS_3B,
        expressive_tag_filter="include",
        excluded_categories=["questions"],
        excluded_clips=["clip_006.wav"],
    )
    assert {c.filename for c in ds_cat_man.items if not c.included} == {"clip_003.wav", "clip_006.wav"}
    assert ds_cat_man.filter_stats is not None
    assert ds_cat_man.filter_stats.excluded_category == 1
    assert ds_cat_man.filter_stats.excluded_manual == 1

    # 6. Auto-pick cleanest 5-8s reference clip prefers 48 kHz untagged 6.2s clip_001.wav
    best_ref = pick_best_reference_voice_clip(ds_dir)
    assert best_ref is not None
    assert best_ref.filename == "clip_001.wav"

    # Non-destructive check
    assert _snapshot_folder_hashes(ds_dir) == before


def test_training_config_backward_compat_dry_run_and_lab_notebook_record_filters(tmp_path: Path):
    # Legacy JSON missing all new voice filter keys loads cleanly with defaults
    legacy = {
        "project_name": "LegacyVoice",
        "modality": "voice",
        "model_family": "voxcpm2",
        "preset": "beginner",
        "base_model": "openbmb/VoxCPM2",
    }
    loaded = TrainingConfig.from_dict(legacy)
    assert loaded.voice_expressive_tag_filter == "auto"
    assert loaded.voice_min_sample_rate == 0
    assert loaded.voice_excluded_categories == []
    assert loaded.voice_excluded_clips == []

    # Run dry-run training on filtered dataset and verify training_summary.json & lab_notebook.md match
    ds_dir = _make_mixed_voice_folder(tmp_path / "run_ds")
    out_root = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(ModelFamily.VOXCPM2, QualityPreset.BEGINNER)
    cfg.project_name = "FilteredVox"
    cfg.dataset_dir = str(ds_dir)
    cfg.output_dir = str(out_root)
    cfg.epochs = 2
    cfg.dry_run = True
    cfg.voice_expressive_tag_filter = "auto"  # excludes 2 tagged clips
    cfg.voice_min_sample_rate = 24000  # excludes 1 16kHz clip -> 3 active clips
    assert run_training(cfg) == 0

    run_dirs = [p for p in (out_root / "FilteredVox").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    summary = json.loads((run_dirs[0] / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["items"] == 3
    assert summary["voice_filter_summary"]["active_clips"] == 3
    assert summary["voice_filter_summary"]["excluded_expressive"] == 2
    assert summary["voice_filter_summary"]["excluded_sample_rate"] == 1

    nb_md = (run_dirs[0] / "lab_notebook.md").read_text(encoding="utf-8")
    assert "Voice Dataset Filters" in nb_md
    assert "Using 3 / 6 clips" in nb_md


def test_voxcpm2_reference_wav_path_passed_to_generate(tmp_path: Path, monkeypatch):
    # Build fake VoxCPM2 adapter + reference wav and verify inference.py passes reference_wav_path into vox_model.generate()
    import numpy as np

    adapter_dir = tmp_path / "vox_adapter"
    adapter_dir.mkdir()
    (adapter_dir / "lora_weights.safetensors").write_bytes(b"fake")
    (adapter_dir / "lora_config.json").write_text(
        json.dumps({"architecture": "voxcpm2", "lora_config": {"enable_lm": True, "enable_dit": True, "r": 8, "alpha": 8}}),
        encoding="utf-8",
    )
    ref_wav = tmp_path / "my_clean_ref.wav"
    _write_wav(ref_wav, 48000, 6.0)

    captured_calls: list[dict] = []

    class _FakeTTSModel:
        sample_rate = 48000

        def _iter_lora_modules(self):
            return []

    class _FakeVoxCPM:
        def __init__(self):
            self.tts_model = _FakeTTSModel()

        @classmethod
        def from_pretrained(cls, **kwargs):
            return cls()

        def generate(self, **kwargs):
            captured_calls.append(dict(kwargs))
            return np.zeros(4800, dtype=np.float32)

    class _FakeLoRAConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_vox_pkg = types.ModuleType("voxcpm")
    fake_vox_pkg.VoxCPM = _FakeVoxCPM  # type: ignore[attr-defined]
    fake_vox_model_pkg = types.ModuleType("voxcpm.model")
    fake_vox_v2 = types.ModuleType("voxcpm.model.voxcpm2")
    fake_vox_v2.LoRAConfig = _FakeLoRAConfig  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "voxcpm", fake_vox_pkg)
    monkeypatch.setitem(sys.modules, "voxcpm.model", fake_vox_model_pkg)
    monkeypatch.setitem(sys.modules, "voxcpm.model.voxcpm2", fake_vox_v2)

    # Also verify InferenceRequest JSON round-trip preserves reference_wav_path
    out_dir = tmp_path / "infer_out"
    req = InferenceRequest(
        modality=Modality.VOICE.value,
        model_family=ModelFamily.VOXCPM2.value,
        base_model="openbmb/VoxCPM2",
        lora_path=str(adapter_dir),
        prompt="Testing VoxCPM2 reference anchor.",
        reference_wav_path=str(ref_wav),
        compare_base=True,
        output_dir=str(out_dir),
        dry_run=False,
    )
    req_json = tmp_path / "req.json"
    req.save_json(req_json)
    assert InferenceRequest.load_json(req_json).reference_wav_path == str(ref_wav)

    rc = run_inference(req)
    assert rc == 0
    # Fair 3-way comparison when reference_wav_path is set:
    # (0) Base + Ref (zero-shot), (1) Trained LoRA standalone (no ref), (2) Trained LoRA + Ref!
    assert len(captured_calls) == 3
    assert captured_calls[0].get("reference_wav_path") == str(ref_wav)
    assert "reference_wav_path" not in captured_calls[1]
    assert captured_calls[2].get("reference_wav_path") == str(ref_wav)
    assert (out_dir / "speech_base.wav").is_file()
    assert (out_dir / "speech_lora_standalone.wav").is_file()
    assert (out_dir / "speech_with_lora.wav").is_file()


def test_gui_step2_filters_step3_orpheus_anchor_step4_preflight_step5_vox_ref_and_recorder_badge(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog
    from lora_studio.ui.pages.dataset_page import DatasetPage
    from lora_studio.ui.pages.settings_page import SettingsPage
    from lora_studio.ui.pages.test_page import TestLoRAPage
    from lora_studio.ui.pages.train_page import TrainPage

    app = QApplication.instance() or QApplication([])
    ds_dir = _make_mixed_voice_folder(tmp_path / "gui_voice_ds")

    # 1. Step 2 DatasetPage Filter Bar (VoxCPM2 Auto -> excludes 2 tagged clips)
    cfg = TrainingConfig.from_preset(ModelFamily.VOXCPM2, QualityPreset.BALANCED)
    cfg.project_name = "GuiVox"
    cfg.dataset_dir = str(ds_dir)
    ds_pg = DatasetPage(cfg)
    assert "Auto (Exclude for VoxCPM2)" in ds_pg.voice_tag_filter_combo.itemText(0)
    assert "Using 4 / 6 clips" in ds_pg.voice_filter_summary_lbl.text()
    assert not ds_pg.voice_cat_filter_btn.isHidden()

    # Manually uncheck clip_001.wav -> active drops to 3 / 6
    item0 = ds_pg.voice_list.item(0)
    assert item0 is not None
    item0.setCheckState(Qt.CheckState.Unchecked)
    assert "clip_001.wav" in cfg.voice_excluded_clips
    assert "Using 3 / 6 clips" in ds_pg.voice_filter_summary_lbl.text()

    # Step 4 TrainPage preflight uses the exact same filtered clip count (3/6)
    train_pg = TrainPage(cfg)
    cnt, lbl = train_pg._active_item_count_and_label()
    assert cnt == 3
    assert "3/6" in lbl

    # Reset to Model Default restores manual clip checkbox -> back to 4 / 6 for VoxCPM2
    ds_pg.voice_filter_reset_btn.click()
    assert cfg.voice_excluded_clips == []
    assert "Using 4 / 6 clips" in ds_pg.voice_filter_summary_lbl.text()

    # 2. Step 5 TestLoRAPage VoxCPM2 Reference Voice Clip selector
    test_pg = TestLoRAPage(cfg)
    test_pg.refresh_from_config()
    assert not test_pg.vox_ref_row_widget.isHidden()
    assert test_pg.vox_ref_mode_combo.currentData() == "auto"
    assert Path(test_pg.vox_ref_edit.text()).name == "clip_001.wav"
    req_auto = test_pg.build_inference_request(tmp_path / "req_out")
    assert Path(req_auto.reference_wav_path).name == "clip_001.wav"

    idx_none = test_pg.vox_ref_mode_combo.findData("none")
    test_pg.vox_ref_mode_combo.setCurrentIndex(idx_none)
    req_none = test_pg.build_inference_request(tmp_path / "req_out2")
    assert req_none.reference_wav_path == ""

    # 3. Step 3 SettingsPage Orpheus Base Speaker Anchor helper
    cfg_orph = TrainingConfig.from_preset(ModelFamily.ORPHEUS_3B, QualityPreset.BALANCED)
    cfg_orph.dataset_dir = str(ds_dir)
    settings_pg = SettingsPage(cfg_orph)
    settings_pg.refresh_from_config()
    assert not settings_pg.orpheus_anchor_widget.isHidden()
    idx_dan = settings_pg.orpheus_anchor_combo.findData("dan")
    assert idx_dan > 0
    settings_pg.orpheus_anchor_combo.setCurrentIndex(idx_dan)
    assert settings_pg.speaker_name_edit.text() == "dan"
    assert cfg_orph.speaker_name == "dan"

    # Switching to VoxCPM2 hides Orpheus anchor widget
    cfg_orph.apply_preset(ModelFamily.VOXCPM2, QualityPreset.BALANCED)
    settings_pg.refresh_from_config()
    assert settings_pg.orpheus_anchor_widget.isHidden()

    # 4. Guided Voice Recorder shows subtle 'Orpheus Expressive Tag' badge ONLY on tagged lines
    dlg = DatasetBuilderDialog(Modality.VOICE, current_model=ModelFamily.ORPHEUS_3B, project_name="TagBadgeTest")
    dlg.go_to_stage(2)
    assert dlg.resume_voice_session(ds_dir) is True
    dlg._show_voice_line(0, save_session=False)  # plain line
    assert dlg.tp_orpheus_tag_badge.isHidden() is True
    dlg._show_voice_line(1, save_session=False)  # <gasp> line
    assert dlg.tp_orpheus_tag_badge.isHidden() is False
    assert "Orpheus Expressive Tag" in dlg.tp_orpheus_tag_badge.text()
    assert "VoxCPM2" in dlg.tp_orpheus_tag_badge.toolTip()

    for w in (ds_pg, train_pg, test_pg, settings_pg, dlg):
        w.close()
    app.processEvents()
