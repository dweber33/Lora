"""End-to-end subprocess tests for Image, Text, and Voice dry-run training + cancellation."""

import struct
import subprocess
import sys
import wave
from pathlib import Path

from PIL import Image

from lora_studio.core.config import TrainingConfig
from lora_studio.core.presets import ModelFamily, QualityPreset
from lora_studio.core.text_dataset import create_starter_text_dataset
from lora_studio.core.trainer import parse_event_line
from lora_studio.core.voice_dataset import write_transcript


def _run_worker(cfg_path: Path, cancel_flag: Path | None = None):
    worker = Path(__file__).resolve().parents[1] / "scripts" / "run_trainer_cli.py"
    cmd = [sys.executable, "-u", str(worker), "--config", str(cfg_path)]
    if cancel_flag is not None:
        cmd.extend(["--cancel-flag", str(cancel_flag)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    events = [parse_event_line(line) for line in proc.stdout.splitlines()]
    return proc, [e for e in events if e is not None]


def test_trainer_cli_image_dry_run(tmp_path: Path):
    ds_dir = tmp_path / "img_dataset"
    ds_dir.mkdir()
    for i in range(5):
        Image.new("RGB", (512, 512), color=(40 * i, 100, 180)).save(ds_dir / f"sample_{i}.png")
        (ds_dir / f"sample_{i}.txt").write_text(f"ohwx_test sample {i}", encoding="utf-8")

    out_dir = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(
        ModelFamily.SD15,
        QualityPreset.BEGINNER,
        project_name="unit_img_lora",
        trigger_word="ohwx_test",
        dataset_dir=str(ds_dir),
        output_dir=str(out_dir),
    )
    cfg.dry_run = True
    cfg.epochs = 4
    cfg.save_every_n_epochs = 2
    proc, events = _run_worker(cfg.save_json(tmp_path / "img_cfg.json"))
    assert proc.returncode == 0, proc.stderr
    assert "completed" in [e["event"] for e in events]
    assert (out_dir / "unit_img_lora" / "training_summary.json").exists()


def test_trainer_cli_text_dry_run(tmp_path: Path):
    ds_file = create_starter_text_dataset(tmp_path / "text.jsonl")
    out_dir = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(
        ModelFamily.QWEN25_3B,
        QualityPreset.BEGINNER,
        project_name="unit_text_lora",
        dataset_dir=str(ds_file),
        output_dir=str(out_dir),
    )
    cfg.dry_run = True
    proc, events = _run_worker(cfg.save_json(tmp_path / "text_cfg.json"))
    assert proc.returncode == 0, proc.stderr
    assert "completed" in [e["event"] for e in events]
    assert (out_dir / "unit_text_lora" / "config.json").exists()


def test_trainer_cli_voice_dry_run(tmp_path: Path):
    voice_dir = tmp_path / "voice_ds"
    voice_dir.mkdir()
    for i in range(3):
        wav_path = voice_dir / f"clip_{i}.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<16000h", *([0] * 16000)))
        write_transcript(wav_path, f"Sample voice line number {i}.")

    out_dir = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(
        ModelFamily.WHISPER_SMALL,
        QualityPreset.BEGINNER,
        project_name="unit_voice_lora",
        dataset_dir=str(voice_dir),
        output_dir=str(out_dir),
    )
    cfg.dry_run = True
    proc, events = _run_worker(cfg.save_json(tmp_path / "voice_cfg.json"))
    assert proc.returncode == 0, proc.stderr
    assert "completed" in [e["event"] for e in events]
    assert (out_dir / "unit_voice_lora" / "training_summary.json").exists()


def test_trainer_cli_respects_cancel_flag(tmp_path: Path):
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    Image.new("RGB", (512, 512), color=(90, 90, 90)).save(ds_dir / "only.png")

    cfg = TrainingConfig.from_preset(
        ModelFamily.SD15,
        QualityPreset.BEGINNER,
        project_name="cancel_test",
        dataset_dir=str(ds_dir),
        output_dir=str(tmp_path / "outputs"),
    )
    cfg.dry_run = True
    cancel_flag = tmp_path / "cancel.flag"
    cancel_flag.write_text("stop", encoding="utf-8")

    proc, events = _run_worker(cfg.save_json(tmp_path / "cancel_cfg.json"), cancel_flag=cancel_flag)
    assert proc.returncode == 0
    assert "cancelled" in [e["event"] for e in events]
