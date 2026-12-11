"""End-to-end subprocess test for the isolated trainer worker in Practice Dry-Run mode."""

import subprocess
import sys
from pathlib import Path

from PIL import Image

from lora_studio.core.config import TrainingConfig
from lora_studio.core.presets import ModelFamily, QualityPreset
from lora_studio.core.trainer import parse_event_line


def test_trainer_cli_dry_run_end_to_end(tmp_path: Path):
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    for i in range(5):
        Image.new("RGB", (512, 512), color=(40 * i, 100, 180)).save(ds_dir / f"sample_{i}.png")
        (ds_dir / f"sample_{i}.txt").write_text(f"ohwx_test sample {i}", encoding="utf-8")

    out_dir = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(
        ModelFamily.SD15,
        QualityPreset.BEGINNER,
        project_name="unit_test_lora",
        trigger_word="ohwx_test",
        dataset_dir=str(ds_dir),
        output_dir=str(out_dir),
    )
    cfg.dry_run = True
    cfg.epochs = 4
    cfg.save_every_n_epochs = 2
    cfg_path = cfg.save_json(tmp_path / "run_cfg.json")

    worker = Path(__file__).resolve().parents[1] / "scripts" / "run_trainer_cli.py"
    proc = subprocess.run(
        [sys.executable, "-u", str(worker), "--config", str(cfg_path)],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"

    events = [parse_event_line(line) for line in proc.stdout.splitlines()]
    events = [e for e in events if e is not None]
    types = [e["event"] for e in events]

    assert "stage" in types
    assert "progress" in types
    assert "completed" in types

    project_out = out_dir / "unit_test_lora"
    assert (project_out / "config.json").exists()
    assert (project_out / "training_summary.json").exists()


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
    cfg_path = cfg.save_json(tmp_path / "cancel_cfg.json")

    cancel_flag = tmp_path / "cancel.flag"
    cancel_flag.write_text("stop", encoding="utf-8")

    worker = Path(__file__).resolve().parents[1] / "scripts" / "run_trainer_cli.py"
    proc = subprocess.run(
        [sys.executable, "-u", str(worker), "--config", str(cfg_path), "--cancel-flag", str(cancel_flag)],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0
    events = [parse_event_line(line) for line in proc.stdout.splitlines()]
    event_types = [e["event"] for e in events if e is not None]
    assert "cancelled" in event_types
