"""Tests for v0.13.0 Educational Architecture: 3-depth concept library, 200-run noise simulation, validation split, Lab Notebook & live charts."""

from __future__ import annotations

import json
import math
import os
import random
from pathlib import Path

from PIL import Image

from lora_studio.core.concept_library import (
    LearningDepth,
    compute_ema_series,
    compute_lora_anatomy,
    compute_lr_schedule_curve,
    estimate_run_disk_mb,
    estimate_vram_breakdown,
    get_concept,
    list_concepts,
    load_concepts,
    render_concept_tooltip,
)
from lora_studio.core.config import FIELD_EXPLANATIONS, TrainingConfig
from lora_studio.core.export_tools import analyze_training_advice, summarize_loss_takeaway
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.core.project_state import ProjectState
from lora_studio.core.trainer import parse_event_line, run_training, split_train_val


def test_concept_library_covers_all_27_fields_plus_core_concepts_with_citations():
    concepts = load_concepts()
    assert len(concepts) >= 30

    # Every single FieldExplanation key must have a 3-depth concept
    for key in FIELD_EXPLANATIONS:
        assert key in concepts, f"Missing concept in concepts.yaml for field '{key}'"

    for c in list_concepts():
        assert c.title and c.category
        assert len(c.simple) >= 15
        assert len(c.why) >= 30
        assert len(c.under_the_hood) >= 30
        assert c.text_for_depth(LearningDepth.SIMPLE) == c.simple
        assert c.text_for_depth("why") == c.why
        assert c.text_for_depth("under_the_hood") == c.under_the_hood

    # Verify original academic papers are cited in Under the hood sources
    assert any("Hu et al." in s for s in get_concept("lora_rank").sources)
    assert any("Dettmers et al." in s for s in get_concept("use_4bit_qlora").sources)
    assert any("Ruiz et al." in s for s in get_concept("trigger_word").sources)
    assert any("Radford et al." in s for s in get_concept("whisper_language").sources)
    assert "Sources:" in render_concept_tooltip("lora_rank", "under_the_hood")


def test_training_advice_200_simulated_noisy_healthy_runs_eliminates_false_overfitting():
    """Reproduce the exact 200-run mild & moderate noise benchmark: false warnings must stay < 5% (was 94-100%)."""
    for sigma in (0.04, 0.08):
        rng = random.Random(12345 + int(sigma * 1000))
        false_warnings = 0
        n_runs = 200
        for _ in range(n_runs):
            losses = []
            for step in range(80):
                true_loss = 0.21 * math.exp(-2.2 * (step / 79.0)) + 0.14
                noisy = max(0.01, true_loss + rng.gauss(0.0, sigma))
                losses.append(noisy)
            adv = analyze_training_advice(losses=losses, modality="image", model_family="sdxl")
            if adv["status"] == "warn":
                false_warnings += 1
        assert false_warnings <= 8, f"Too many false warnings ({false_warnings}/200) at noise sigma={sigma}"

    # Genuine overfitting measured on held-out validation split MUST be caught accurately
    train_losses = [0.40 * math.exp(-2.5 * (i / 59.0)) + 0.06 for i in range(60)]
    val_losses = [0.28, 0.20, 0.16, 0.19, 0.24]
    val_epochs = [2, 4, 6, 8, 10]
    adv_over = analyze_training_advice(losses=train_losses, val_losses=val_losses, val_epochs=val_epochs, modality="image")
    assert adv_over["status"] == "warn"
    assert adv_over["source_label"] == "Measured from your run"
    assert "Epoch 6" in adv_over["headline"]

    # Legacy scalar-only summary (no history/val) must NOT falsely cry overfitting and must say "Rule of thumb"
    adv_legacy = analyze_training_advice(modality="image")
    assert adv_legacy["source_label"] == "Rule of thumb"
    assert adv_legacy["status"] != "warn"


def test_quantitative_lora_anatomy_vram_breakdown_and_lr_schedule():
    a4 = compute_lora_anatomy(ModelFamily.SDXL, rank=4, alpha=4)
    a32 = compute_lora_anatomy(ModelFamily.SDXL, rank=32, alpha=32)
    assert a4.trainable_params < a32.trainable_params
    assert a4.estimated_file_mb < a32.estimated_file_mb
    assert "MB LoRA" in a32.takeaway

    v_q = estimate_vram_breakdown(
        ModelFamily.FLUX, QualityPreset.BALANCED, use_4bit_qlora=True, gradient_checkpointing=True, rank=16, gpu_vram_gb=16.0
    )
    v_full = estimate_vram_breakdown(
        ModelFamily.FLUX, QualityPreset.BALANCED, use_4bit_qlora=False, gradient_checkpointing=True, rank=16, gpu_vram_gb=16.0
    )
    assert v_q.weights_gb < v_full.weights_gb
    assert v_full.status == "too_low"
    assert v_q.status in ("great", "tight")

    pts, takeaway = compute_lr_schedule_curve(1e-4, "cosine", warmup_steps=20, total_steps=200)
    assert pts[0][1] == 0.0
    assert max(lr for _, lr in pts) > 9.5e-5
    assert pts[-1][1] < 1e-6
    assert "cosine" in takeaway.lower()
    assert estimate_run_disk_mb(ModelFamily.ORPHEUS_3B, 32, 5, 1) > 10.0
    assert len(compute_ema_series([1.0, 0.5, 0.25])) == 3


def test_split_train_val_and_dry_run_emits_metrics_and_generates_lab_notebook(tmp_path: Path, capsys):
    tr_small, va_small = split_train_val(list(range(5)), seed=42)
    assert len(tr_small) == 5 and va_small == []

    tr, va = split_train_val(list(range(20)), val_ratio=0.10, seed=42)
    assert len(tr) == 18 and len(va) == 2
    assert set(tr).isdisjoint(set(va))

    # Build tiny image dataset (10 images) and run dry-run training
    ds = tmp_path / "imgs"
    ds.mkdir()
    for i in range(10):
        Image.new("RGB", (512, 512), color=(40 + i * 10, 80, 120)).save(ds / f"img_{i:02d}.png")
        (ds / f"img_{i:02d}.txt").write_text(f"ohwx_test portrait {i}", encoding="utf-8")

    cfg = TrainingConfig.from_preset(ModelFamily.SD15, QualityPreset.BEGINNER)
    cfg.project_name = "NotebookDemo"
    cfg.dataset_dir = str(ds)
    cfg.output_dir = str(tmp_path / "out")
    cfg.epochs = 4
    cfg.save_every_n_epochs = 2
    cfg.dry_run = True

    rc = run_training(cfg)
    assert rc == 0

    captured = capsys.readouterr().out.splitlines()
    events = [e for ln in captured if (e := parse_event_line(ln)) is not None]
    assert any(e["event"] == "metrics" and "grad_norm" in e and "clipped" in e for e in events)
    assert any(e["event"] == "val_metrics" and "val_loss" in e for e in events)

    runs = list((tmp_path / "out" / "notebookdemo").glob("run_*"))
    assert len(runs) == 1
    run_dir = runs[0]
    summary = json.loads((run_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert len(summary["loss_history"]) >= 12
    assert len(summary["val_loss_history"]) >= 1
    assert "clip_count" in summary

    nb_html = run_dir / "lab_notebook.html"
    nb_md = run_dir / "lab_notebook.md"
    assert nb_html.is_file() and nb_md.is_file()
    html_txt = nb_html.read_text(encoding="utf-8")
    assert "<svg" in html_txt
    assert "Under the hood" in html_txt
    assert "NotebookDemo" in html_txt
    assert "Training Loss &amp; Validation Trend" in html_txt


def test_gui_depth_switch_charts_oom_panel_and_concepts_progress(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.main_window import MainWindow

    app = QApplication.instance() or QApplication([])
    state_file = tmp_path / "app_state.json"

    # Verify depth + explored concept persistence in ProjectState
    cfg = TrainingConfig.from_preset(ModelFamily.SDXL, QualityPreset.BALANCED)
    ps = ProjectState(cfg, app_state_path=state_file)
    assert ps.learning_depth == "simple"
    ps.set_learning_depth("under_the_hood")
    ps.mark_concept_explored("lora_rank", total_concepts=30)

    ps2 = ProjectState(cfg, app_state_path=state_file)
    assert ps2.learning_depth == "under_the_hood"
    assert "lora_rank" in ps2.explored_concepts

    win = MainWindow()
    # Flip global depth switch -> updates Step 1, Step 3, GuidePage
    win.project_state.set_learning_depth("why")
    assert not win.setup_page.vram_breakdown.depth_note_lbl.isHidden()
    assert "Why this matters" in win.setup_page.vram_breakdown.depth_note_lbl.text()

    # Step 3 live LoRA Anatomy updates dynamically when rank changes
    old_takeaway = win.settings_page.lora_anatomy_widget.takeaway_lbl.text()
    win.settings_page.rank_spin.setValue(32)
    new_takeaway = win.settings_page.lora_anatomy_widget.takeaway_lbl.text()
    assert new_takeaway != old_takeaway
    assert "Rank 32" in new_takeaway

    # Step 4 handles metrics + val_metrics + OOM teaching banner
    win.train_page._handle_line(
        '__LORA_EVENT__:{"event":"progress","step":1,"total_steps":10,"epoch":1,"total_epochs":2,"loss":0.30,"smoothed_loss":0.30,"lr":0.0001,"eta_seconds":9}'
    )
    win.train_page._handle_line(
        '__LORA_EVENT__:{"event":"metrics","step":1,"epoch":1,"loss":0.30,"smoothed_loss":0.30,"grad_norm":1.42,"clipped":true,"vram_gb":9.1,"steps_per_sec":2.0}'
    )
    win.train_page._handle_line(
        '__LORA_EVENT__:{"event":"val_metrics","step":1,"epoch":1,"val_loss":0.28}'
    )
    assert len(win.train_page.loss_chart._val_points) == 1
    assert len(win.train_page.loss_chart._clipped_steps) == 1
    win.train_page._handle_line('__LORA_EVENT__:{"event":"error","message":"CUDA out of memory"}')
    assert not win.train_page.oom_teach_card.isHidden()

    # GuidePage tracks explored concepts
    assert len(win.guide_page._concept_cards) >= 30
    win.guide_page._on_card_explored("gradient_clipping")
    assert "concepts explored" in win.guide_page.progress_pill.text()

    win.close()
    app.processEvents()
