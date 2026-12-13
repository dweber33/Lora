"""Tests for v0.25.0: unique checkpoint naming & BEST export, full run logs, 4 ML telemetry charts & Step 5 audio cards."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from lora_studio.core.config import TrainingConfig
from lora_studio.core.dataset_builder import save_recorded_wav
from lora_studio.core.export_tools import discover_run_checkpoints
from lora_studio.core.lab_notebook import generate_lab_notebook
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.project_state import save_project_file
from lora_studio.core.project_tracker import scan_dashboard_snapshot
from lora_studio.core.trainer import (
    format_checkpoint_dir_name,
    parse_checkpoint_epoch_from_name,
    run_training,
    select_and_export_best_checkpoint,
)
from lora_studio.ui.pages.test_page import TestLoRAPage as EvalLoRAPage
from lora_studio.ui.pages.train_page import TrainPage
from lora_studio.ui.theme import STYLESHEET
from lora_studio.ui.widgets import (
    EpochSummaryChartWidget,
    GradNormChartWidget,
    LossChartWidget,
    LRScheduleChartWidget,
)


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(STYLESHEET)
    return app


def _write_wav(path: Path, seconds: float = 1.2, sr: int = 48000) -> Path:
    n = int(round(seconds * sr))
    samples = [0.25 * math.sin(2.0 * math.pi * 440.0 * i / float(sr)) for i in range(n)]
    save_recorded_wav(samples, sr, path, auto_trim_silence=False, normalize_audio=False)
    return path


def _paint_widget_offscreen(widget) -> None:
    widget.resize(620, 220)
    img = QImage(620, 220, QImage.Format.Format_ARGB32)
    widget.render(img)


def test_unique_checkpoint_naming_best_export_and_legacy_compat(tmp_path: Path):
    """Verify <slug>_<model>_<stamp>_ep<NN> naming, BEST_... copy, project.json tracking & legacy checkpoint_epoch_NN compat."""
    out_root = tmp_path / "outputs"
    proj_dir = out_root / "DanielVoice"
    run_dir = proj_dir / "run_20261213_121924"
    run_dir.mkdir(parents=True)

    cfg = TrainingConfig.from_preset(
        ModelFamily.VOXCPM2,
        QualityPreset.BALANCED,
        project_name="DanielVoice",
        output_dir=str(out_root),
    )
    cfg.epochs = 6
    cfg.save_every_n_epochs = 2
    save_project_file(cfg, project_file=proj_dir / "project.json")

    # 1. Verify unique checkpoint naming helper
    ep2_name = format_checkpoint_dir_name(cfg, run_dir, 2)
    ep4_name = format_checkpoint_dir_name(cfg, run_dir, 4)
    assert ep2_name == "DanielVoice_voxcpm2_20261213_121924_ep02"
    assert ep4_name == "DanielVoice_voxcpm2_20261213_121924_ep04"
    assert parse_checkpoint_epoch_from_name(ep4_name) == 4
    assert parse_checkpoint_epoch_from_name("checkpoint_epoch_04") == 4
    assert parse_checkpoint_epoch_from_name("BEST_DanielVoice_voxcpm2_20261213_121924_ep04_val0.7641") is None

    # Create simulated VoxCPM2 checkpoints + final adapter
    for name, marker in ((ep2_name, b"ep2"), (ep4_name, b"ep4_winner")):
        cdir = run_dir / name
        cdir.mkdir()
        (cdir / "lora_config.json").write_text(json.dumps({"base_model": "openbmb/VoxCPM2", "lora_config": {"r": 32}}), encoding="utf-8")
        (cdir / "lora_weights.safetensors").write_bytes(marker)
    (run_dir / "lora_config.json").write_text(json.dumps({"base_model": "openbmb/VoxCPM2", "lora_config": {"r": 32}}), encoding="utf-8")
    (run_dir / "lora_weights.safetensors").write_bytes(b"ep6_final")
    cfg.save_json(run_dir / "config.json")

    summary = {
        "schema_version": 1,
        "project_name": "DanielVoice",
        "modality": "voice",
        "model_family": "voxcpm2",
        "epochs": 6,
        "dry_run": False,
        "final_loss": 0.72,
        "best_loss": 0.68,
        "checkpoints": [str(run_dir / ep2_name), str(run_dir / ep4_name)],
        "val_loss_history": [
            {"epoch": 2, "step": 20, "loss": 0.9120},
            {"epoch": 4, "step": 40, "loss": 0.7641},
            {"epoch": 6, "step": 60, "loss": 0.8450},
        ],
    }
    best = select_and_export_best_checkpoint(run_dir, cfg, summary)
    summary.update(best)
    (run_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    assert best["best_epoch"] == 4
    assert best["best_val_loss"] == 0.7641
    assert Path(best["best_checkpoint_path"]) == run_dir / ep4_name
    export_dir = Path(best["best_checkpoint_export"])
    assert export_dir.is_dir()
    assert export_dir.name == "BEST_DanielVoice_voxcpm2_20261213_121924_ep04_val0.7641"
    assert (export_dir / "lora_weights.safetensors").read_bytes() == b"ep4_winner"
    assert (export_dir / "BEST_INFO.json").is_file()

    # 2. discover_run_checkpoints finds unique folders, badges ★ Best on Ep 4, skips duplicate BEST_... folder
    ckpts = discover_run_checkpoints(run_dir)
    assert len(ckpts) == 3
    assert [c.epoch for c in ckpts] == [2, 4, 6]
    assert ckpts[1].is_best is True
    assert "★ Best" in ckpts[1].label and "0.7641" in ckpts[1].label
    assert ckpts[0].is_best is False and ckpts[2].is_best is False

    # Walking up from either unique ep4 folder or BEST_... folder discovers the same 3 sibling checkpoints
    assert len(discover_run_checkpoints(run_dir / ep4_name)) == 3
    assert len(discover_run_checkpoints(export_dir)) == 3

    # 3. Project tracker ignores BEST_... and *_epNN as runs, and surfaces best_epoch/best_val_loss on run & project
    snap = scan_dashboard_snapshot(output_roots=[out_root], dataset_roots=[])
    assert len(snap.runs) == 1
    assert snap.runs[0].best_epoch == 4
    assert snap.runs[0].best_val_loss == 0.7641
    assert snap.projects[0].best_epoch == 4
    assert snap.projects[0].best_val_loss == 0.7641

    # 4. Backward compatibility: legacy checkpoint_epoch_02 / checkpoint_epoch_04 folders still discovered cleanly
    legacy_run = tmp_path / "legacy_run"
    legacy_run.mkdir()
    cfg.save_json(legacy_run / "config.json")
    (legacy_run / "lora_config.json").write_text("{}", encoding="utf-8")
    for ep in (2, 4):
        lc = legacy_run / f"checkpoint_epoch_{ep:02d}"
        lc.mkdir()
        (lc / "lora_config.json").write_text("{}", encoding="utf-8")
    leg_ckpts = discover_run_checkpoints(legacy_run)
    assert [c.epoch for c in leg_ckpts] == [2, 4, 6]
    assert [c.label for c in leg_ckpts] == ["Epoch 2", "Epoch 4", "Final (Ep 6)"]


def test_dry_run_saves_training_log_and_lab_notebook_4_svg_charts_and_vram_fix(tmp_path: Path):
    """Verify training_log.txt creation, Lab Notebook collapsible log + 4 inline SVG charts, and GPU VRAM takeaway fix."""
    ds_dir = tmp_path / "voice_ds"
    ds_dir.mkdir()
    for i in range(1, 13):
        _write_wav(ds_dir / f"clip_{i:03d}.wav", seconds=1.5, sr=48000)
        (ds_dir / f"clip_{i:03d}.txt").write_text(f"Hello number {i}, testing full log and charts.", encoding="utf-8")

    out_root = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(
        ModelFamily.VOXCPM2,
        QualityPreset.BALANCED,
        project_name="LogAndChartVoice",
        dataset_dir=str(ds_dir),
        output_dir=str(out_root),
    )
    cfg.epochs = 4
    cfg.save_every_n_epochs = 1
    cfg.dry_run = True
    rc = run_training(cfg)
    assert rc == 0

    run_dirs = list((out_root / "LogAndChartVoice").glob("run_*"))
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]

    # Unique checkpoint dirs & BEST_... copy created
    ep_dirs = [p for p in run_dir.iterdir() if p.is_dir() and parse_checkpoint_epoch_from_name(p.name) is not None]
    best_dirs = [p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("BEST_LogAndChartVoice_voxcpm2_")]
    assert len(ep_dirs) >= 1
    assert len(best_dirs) == 1

    # Full timestamped training_log.txt written
    log_file = run_dir / "training_log.txt"
    assert log_file.is_file()
    log_text = log_file.read_text(encoding="utf-8")
    assert "[Stage]" in log_text
    assert "Step 1/" in log_text
    assert "grad_norm=" in log_text
    assert "[Validation]" in log_text
    assert "Best Overall Checkpoint" in log_text

    # training_summary.json contains new telemetry fields
    summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["best_epoch"] >= 1
    assert summary["best_val_loss"] is not None
    assert len(summary["lr_history"]) == summary["total_steps"]
    assert len(summary["epoch_summary"]) >= 2
    assert summary["training_log_lines"] >= 10

    # Lab Notebook HTML & MD contain 4+ SVG charts, Best Checkpoint banner, and Full Training Log
    nb_html = (run_dir / "lab_notebook.html").read_text(encoding="utf-8")
    nb_md = (run_dir / "lab_notebook.md").read_text(encoding="utf-8")
    assert nb_html.count("<svg ") >= 5  # Loss + Grad Norm + LR + Epoch Summary + VRAM bar
    assert "Gradient Norm" in nb_html
    assert "Epoch-by-Epoch Train vs. Validation Summary" in nb_html
    assert "★ Best Overall Checkpoint" in nb_html
    assert "<details>" in nb_html and "Full Training Log (" in nb_html and "grad_norm=" in nb_html
    assert "## Full Training Log" in nb_md and "```text" in nb_md and "Best Overall Checkpoint" in nb_md

    # Verify GPU VRAM takeaway fix: when peak_vram_gb > 0, NEVER say "No NVIDIA GPU detected"
    summary["peak_vram_gb"] = 6.07
    summary["gpu_total_gb"] = 15.9
    summary["gpu_name"] = "RTX 5070 Ti"
    html_p2, md_p2 = generate_lab_notebook(run_dir, cfg, summary)
    html_gpu = html_p2.read_text(encoding="utf-8")
    md_gpu = md_p2.read_text(encoding="utf-8")
    assert "No NVIDIA GPU detected" not in html_gpu
    assert "No NVIDIA GPU detected" not in md_gpu
    assert "6.07 GB" in html_gpu and "RTX 5070 Ti" in html_gpu

    # Even without gpu_total_gb (older GPU run summary), measured peak_vram_gb must NOT say "No NVIDIA GPU detected"
    summary_old = dict(summary)
    summary_old.pop("gpu_total_gb", None)
    summary_old.pop("gpu_name", None)
    html_p3, _ = generate_lab_notebook(run_dir, cfg, summary_old)
    assert "No NVIDIA GPU detected" not in html_p3.read_text(encoding="utf-8")
    assert "6.07 GB" in html_p3.read_text(encoding="utf-8")


def test_step4_tabbed_ml_charts_and_step5_best_autoselect_and_audio_cards(tmp_path: Path):
    """Verify Step 4 4-tab ML telemetry widgets and Step 5 Best Checkpoint auto-selection + 3-way card explanations & Save."""
    app = _get_app()

    # 1. All 4 Step 4 chart widgets accept metrics and paint cleanly without error
    loss_w = LossChartWidget()
    gn_w = GradNormChartWidget(max_grad_norm=1.0)
    lr_w = LRScheduleChartWidget()
    ep_w = EpochSummaryChartWidget()
    for step in range(1, 13):
        ep = ((step - 1) // 4) + 1
        lv = 1.2 - 0.05 * step
        gn = 1.35 if step in (2, 7) else 0.45
        lr = 1e-4 * (step / 4.0 if step <= 4 else 1.0 - (step - 4) / 10.0)
        loss_w.add_point(step, lv)
        loss_w.add_metric(step, gn, gn > 1.0)
        gn_w.add_point(step, gn, gn > 1.0)
        lr_w.add_point(step, lr)
        ep_w.add_train_step(ep, lv)
        if step % 4 == 0:
            vl = 0.85 if ep == 1 else (0.72 if ep == 2 else 0.79)
            loss_w.add_val_point(step, ep, vl)
            ep_w.add_val_epoch(ep, vl)

    assert gn_w.clip_count == 2
    assert ep_w.best_epoch() == 2
    assert "Grad clips" not in "" and "clipped" in gn_w.takeaway_text().lower()
    assert "★ Best Epoch" in ep_w.takeaway_text()
    for w in (loss_w, gn_w, lr_w, ep_w):
        _paint_widget_offscreen(w)

    # TrainPage has all 4 tabs wired and feeds them from structured event lines
    cfg = TrainingConfig.from_preset(ModelFamily.VOXCPM2, QualityPreset.BALANCED, project_name="ChartDemo")
    tp = TrainPage(cfg)
    assert tp.telemetry_tabs.count() == 4
    tp._handle_line(
        '__LORA_EVENT__:{"event":"progress","step":1,"total_steps":10,"epoch":1,"total_epochs":2,"loss":0.95,"smoothed_loss":0.95,"lr":0.0001,"eta_seconds":5.0}'
    )
    tp._handle_line(
        '__LORA_EVENT__:{"event":"metrics","step":1,"epoch":1,"loss":0.95,"smoothed_loss":0.95,"grad_norm":1.42,"clipped":true,"vram_gb":6.0,"steps_per_sec":1.0}'
    )
    tp._handle_line(
        '__LORA_EVENT__:{"event":"val_metrics","step":1,"epoch":1,"val_loss":0.88}'
    )
    assert tp.grad_norm_chart.clip_count == 1
    assert tp.epoch_summary_chart.best_epoch() == 1
    tp.close()

    # 2. Step 5 TestLoRAPage auto-selects ★ Best checkpoint on load, allows manual switch, shows card explanations & Standalone Save
    run_dir = tmp_path / "DanielVoice" / "run_20261213_130000"
    run_dir.mkdir(parents=True)
    vox_cfg = TrainingConfig.from_preset(
        ModelFamily.VOXCPM2,
        QualityPreset.BALANCED,
        project_name="DanielVoice",
        output_dir=str(tmp_path),
    )
    vox_cfg.epochs = 6
    vox_cfg.save_json(run_dir / "config.json")
    (run_dir / "lora_config.json").write_text("{}", encoding="utf-8")
    (run_dir / "lora_weights.safetensors").write_bytes(b"final")

    ep2 = run_dir / "DanielVoice_voxcpm2_20261213_130000_ep02"
    ep4 = run_dir / "DanielVoice_voxcpm2_20261213_130000_ep04"
    for ck in (ep2, ep4):
        ck.mkdir()
        (ck / "lora_config.json").write_text("{}", encoding="utf-8")
        (ck / "lora_weights.safetensors").write_bytes(b"ck")

    (run_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "modality": "voice",
                "model_family": "voxcpm2",
                "epochs": 6,
                "best_epoch": 4,
                "best_val_loss": 0.7641,
                "val_loss_history": [
                    {"epoch": 2, "step": 20, "loss": 0.89},
                    {"epoch": 4, "step": 40, "loss": 0.7641},
                    {"epoch": 6, "step": 60, "loss": 0.82},
                ],
                "dry_run": False,
            }
        ),
        encoding="utf-8",
    )

    test_page = EvalLoRAPage(vox_cfg)
    test_page.set_lora_path(str(run_dir))
    app.processEvents()

    # Auto-selected ★ Best (Ep 4 • val 0.7641)!
    assert "★ Best (Ep 4" in test_page.checkpoint_combo.currentText()
    assert Path(test_page.lora_path_edit.text()) == ep4

    # Manual switch to Final works and is NOT snapped back!
    final_idx = test_page.checkpoint_combo.count() - 1
    test_page.checkpoint_combo.setCurrentIndex(final_idx)
    app.processEvents()
    assert Path(test_page.lora_path_edit.text()) == run_dir

    # Plain-English explanations & ? tooltips on all 3 VoxCPM2 audio cards
    assert "before training" in test_page.base_voice_desc.text().lower()
    assert "purely from memory" in test_page.standalone_voice_desc.text().lower()
    assert "steered by" in test_page.lora_voice_desc.text().lower()
    assert test_page.base_voice_help_badge.toolTip()
    assert test_page.standalone_voice_help_badge.toolTip()
    assert test_page.lora_voice_help_badge.toolTip()

    # Simulated 3-way VoxCPM2 infer_result enables Save Clip As… on the Middle (Standalone) card too!
    base_wav = _write_wav(tmp_path / "base.wav", seconds=0.5, sr=48000)
    st_wav = _write_wav(tmp_path / "standalone.wav", seconds=0.5, sr=48000)
    lora_wav = _write_wav(tmp_path / "lora.wav", seconds=0.5, sr=48000)
    ref_wav = _write_wav(tmp_path / "ref.wav", seconds=0.5, sr=48000)

    evt_payload = {
        "event": "infer_result",
        "modality": "voice_tts",
        "engine": "voxcpm2",
        "base_audio": str(base_wav),
        "lora_standalone_audio": str(st_wav),
        "lora_audio": str(lora_wav),
        "reference_audio": str(ref_wav),
        "sample_rate": 48000,
    }
    test_page._handle_line(f"__LORA_EVENT__:{json.dumps(evt_payload)}")
    app.processEvents()

    assert test_page.standalone_v_card.isHidden() is False
    assert test_page.play_standalone_btn.isEnabled() is True
    assert test_page.save_standalone_wav_btn.isEnabled() is True
    assert test_page.save_lora_wav_btn.isEnabled() is True
    test_page.close()
    app.processEvents()
