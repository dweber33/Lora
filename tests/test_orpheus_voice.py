"""Unit, codec, dry-run, export, and GUI tests for Orpheus 3B (24 kHz SNAC) and upgraded SpeechT5."""

from __future__ import annotations

import json
import math
import os
import struct
import wave
from pathlib import Path

import pytest

from lora_studio.core.config import TrainingConfig
from lora_studio.core.export_tools import export_lora_package
from lora_studio.core.inference import InferenceRequest, run_inference
from lora_studio.core.orpheus_codec import (
    ORPHEUS_AUDIO_OFFSET,
    ORPHEUS_CODEBOOK_SIZE,
    ORPHEUS_END_OF_AI,
    ORPHEUS_END_OF_HUMAN,
    ORPHEUS_END_OF_SPEECH,
    ORPHEUS_END_OF_TEXT,
    ORPHEUS_SAMPLE_RATE,
    ORPHEUS_START_OF_AI,
    ORPHEUS_START_OF_HUMAN,
    ORPHEUS_START_OF_SPEECH,
    ORPHEUS_START_OF_TEXT,
    ORPHEUS_TOKENS_PER_FRAME,
    build_orpheus_inference_prompt,
    build_orpheus_training_sequence,
    deinterleave_orpheus_tokens,
    format_orpheus_prompt_text,
    interleave_snac_codes,
    normalize_text_for_speecht5,
    remove_duplicate_frames,
)
from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    QualityPreset,
    default_model_for_modality,
    estimate_effective_vram_gb,
    get_model_spec,
    get_preset_params,
)
from lora_studio.core.system_info import EnvironmentStatus, GpuInfo
from lora_studio.core.trainer import run_training


def _write_wav(path: Path, seconds: float = 1.0, sr: int = 24000, freq: float = 220.0) -> None:
    n = int(seconds * sr)
    samples = [int(8000 * math.sin(2.0 * math.pi * freq * i / sr)) for i in range(n)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *samples))


def test_snac_interleave_and_deinterleave_exact_roundtrip():
    l0 = [10, 200, 4095]
    l1 = [1, 2, 300, 400, 500, 600]
    l2 = [11, 12, 13, 14, 21, 22, 23, 24, 31, 32, 33, 34]

    interleaved = interleave_snac_codes(l0, l1, l2)
    assert len(interleaved) == 3 * ORPHEUS_TOKENS_PER_FRAME
    assert all(
        ORPHEUS_AUDIO_OFFSET <= t < ORPHEUS_AUDIO_OFFSET + 7 * ORPHEUS_CODEBOOK_SIZE
        for t in interleaved
    )

    # Wrap in START_OF_SPEECH ... END_OF_SPEECH + trailing EOS to verify extraction
    generated = [999, ORPHEUS_START_OF_SPEECH, *interleaved, ORPHEUS_END_OF_SPEECH, ORPHEUS_END_OF_AI]
    out_l0, out_l1, out_l2 = deinterleave_orpheus_tokens(generated)
    assert out_l0 == l0
    assert out_l1 == l1
    assert out_l2 == l2


def test_remove_duplicate_frames_drops_adjacent_repeats_only():
    frame_a = [ORPHEUS_AUDIO_OFFSET + i * ORPHEUS_CODEBOOK_SIZE + 5 for i in range(7)]
    frame_b = [ORPHEUS_AUDIO_OFFSET + i * ORPHEUS_CODEBOOK_SIZE + 9 for i in range(7)]
    seq = frame_a + frame_a + frame_b + frame_a
    dedup = remove_duplicate_frames(seq)
    assert len(dedup) == 3 * 7
    assert dedup[:7] == frame_a
    assert dedup[7:14] == frame_b
    assert dedup[14:21] == frame_a


def test_orpheus_prompt_and_masked_training_sequence():
    assert format_orpheus_prompt_text("Hello world.", "daniel") == "daniel: Hello world."
    assert format_orpheus_prompt_text("Hello world.", "") == "Hello world."

    prompt = build_orpheus_inference_prompt([ORPHEUS_START_OF_TEXT, 42, 43])
    assert prompt == [
        ORPHEUS_START_OF_HUMAN,
        ORPHEUS_START_OF_TEXT,
        42,
        43,
        ORPHEUS_END_OF_TEXT,
        ORPHEUS_END_OF_HUMAN,
        ORPHEUS_START_OF_AI,
        ORPHEUS_START_OF_SPEECH,
    ]

    audio_toks = [ORPHEUS_AUDIO_OFFSET + i * ORPHEUS_CODEBOOK_SIZE for i in range(7)]
    input_ids, labels = build_orpheus_training_sequence([42, 43], audio_toks)
    assert len(input_ids) == len(labels)
    assert labels[: len(prompt)] == [-100] * len(prompt)
    assert labels[len(prompt) :] == [*audio_toks, ORPHEUS_END_OF_SPEECH, ORPHEUS_END_OF_AI]


def test_normalize_text_for_speecht5():
    assert normalize_text_for_speecht5("That costs $42.50 — about 15% off & tax!") == (
        "That costs forty two dollars and fifty cents, about fifteen percent off and tax!"
    )
    assert normalize_text_for_speecht5("Year 2026: 1 dollar ($1).") == (
        "Year two thousand twenty six: one dollar (one dollar)."
    )


def test_orpheus_and_upgraded_speecht5_presets_and_requirements():
    orpheus_spec = get_model_spec(ModelFamily.ORPHEUS_3B)
    assert orpheus_spec.sample_rate == ORPHEUS_SAMPLE_RATE
    assert orpheus_spec.supports_qlora is True
    assert orpheus_spec.requires_hf_token is False
    assert "gate_proj" in orpheus_spec.lora_target_modules

    t5_spec = get_model_spec(ModelFamily.SPEECHT5_TTS)
    assert "fc1" in t5_spec.lora_target_modules
    assert "fc2" in t5_spec.lora_target_modules
    t5_bal = get_preset_params(ModelFamily.SPEECHT5_TTS, QualityPreset.BALANCED)
    assert t5_bal.epochs >= 30
    assert t5_bal.batch_size == 1

    assert default_model_for_modality(Modality.VOICE, 16.0) == ModelFamily.ORPHEUS_3B
    assert default_model_for_modality(Modality.VOICE, 8.0) == ModelFamily.SPEECHT5_TTS
    assert estimate_effective_vram_gb(ModelFamily.ORPHEUS_3B, QualityPreset.BALANCED, True) < 10.0
    assert estimate_effective_vram_gb(ModelFamily.ORPHEUS_3B, QualityPreset.BALANCED, False) >= 12.0

    env = EnvironmentStatus(
        python_version="3.12.0",
        os_name="Windows 11",
        ram_total_gb=32.0,
        disk_free_gb=100.0,
        gpu=GpuInfo(available=True, name="RTX 5070 Ti", vram_total_mb=16384),
        packages={"torch": "2.6", "peft": "0.14", "transformers": "4.48", "accelerate": "1.0", "safetensors": "0.5", "bitsandbytes": "0.45", "snac": None},
    )
    assert env.missing_packages_for(Modality.VOICE, require_qlora=True, require_snac=True) == ["snac"]


def test_orpheus_dry_run_training_inference_and_export(tmp_path: Path):
    ds = tmp_path / "voice_ds"
    ds.mkdir()
    _write_wav(ds / "clip_001.wav")
    (ds / "clip_001.txt").write_text("Hello world, this is my studio voice.", encoding="utf-8")

    cfg = TrainingConfig.from_preset(ModelFamily.ORPHEUS_3B, QualityPreset.BEGINNER)
    cfg.project_name = "DanielOrpheus"
    cfg.speaker_name = "daniel"
    cfg.dataset_dir = str(ds)
    cfg.output_dir = str(tmp_path / "out")
    cfg.epochs = 1
    cfg.dry_run = True

    rc = run_training(cfg)
    assert rc == 0
    runs = list((tmp_path / "out" / "danielorpheus").glob("run_*"))
    assert len(runs) == 1
    run_dir = runs[0]
    assert (run_dir / "config.json").is_file()

    # Dry-run inference writes 24 kHz WAVs
    infer_dir = tmp_path / "infer"
    req = InferenceRequest(
        modality=Modality.VOICE.value,
        model_family=ModelFamily.ORPHEUS_3B.value,
        base_model=cfg.base_model,
        lora_path=str(run_dir),
        prompt="Testing twenty-four kilohertz voice cloning.",
        speaker_name="daniel",
        use_4bit=True,
        output_dir=str(infer_dir),
        dry_run=True,
    )
    assert run_inference(req) == 0
    with wave.open(str(infer_dir / "speech_with_lora.wav"), "rb") as wf:
        assert wf.getframerate() == 24000

    # Export generates Orpheus 24 kHz SNAC script
    export_res = export_lora_package(run_dir, tmp_path / "exported", config=cfg)
    script = Path(export_res["primary_output"]) / "use_my_voice.py"
    assert script.is_file()
    txt = script.read_text(encoding="utf-8")
    assert "ORPHEUS_SNAC_REPO" in txt
    assert '"daniel"' in txt


def test_setup_page_voice_renders_4_models_in_2x2_grid_and_test_page_passes_speaker(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.core.presets import get_models_for_modality
    from lora_studio.ui.pages.setup_page import SetupPage
    from lora_studio.ui.pages.test_page import TestLoRAPage

    app = QApplication.instance() or QApplication([])
    cfg = TrainingConfig.from_preset(ModelFamily.ORPHEUS_3B, QualityPreset.BALANCED)
    cfg.project_name = "DanielStudio"
    cfg.speaker_name = "daniel"

    setup = SetupPage(cfg, GpuInfo(available=True, name="RTX 5070 Ti", vram_total_mb=16384))
    assert len(setup._model_cards) == len(get_models_for_modality(Modality.VOICE))
    assert ModelFamily.VOXCPM2 in setup._model_cards
    assert ModelFamily.ORPHEUS_3B in setup._model_cards
    assert setup.model_grid.itemAtPosition(0, 0) is not None
    assert setup.model_grid.itemAtPosition(0, 1) is not None
    assert setup.model_grid.itemAtPosition(1, 0) is not None
    assert setup.model_grid.itemAtPosition(1, 1) is not None
    assert setup.model_grid.itemAtPosition(0, 2) is None

    test_page = TestLoRAPage(cfg)
    req = test_page.build_inference_request(tmp_path / "tmp_infer")
    assert req.model_family == ModelFamily.ORPHEUS_3B.value
    assert req.speaker_name == "daniel"
    assert req.use_4bit is True
    assert "Orpheus 3B" in test_page.base_voice_hdr.text()

    test_page.shutdown()
    setup.close()
    test_page.close()
    app.processEvents()
