"""Automatic per-run Lab Notebook generator (self-contained HTML with 4 inline SVG ML charts + full log + Markdown)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from lora_studio.core.concept_library import (
    compute_ema_series,
    compute_lora_anatomy,
    compute_lr_schedule_curve,
    estimate_vram_breakdown,
    get_concept,
)
from lora_studio.core.config import TrainingConfig
from lora_studio.core.export_tools import analyze_training_advice, summarize_loss_takeaway
from lora_studio.core.presets import Modality, get_modality_spec, get_model_spec, get_preset_spec
from lora_studio.core.safe_io import atomic_write_text


def _svg_line_chart(
    raw_losses: Sequence[float],
    val_points: Sequence[Dict[str, Any]],
    *,
    grad_norms: Sequence[float] = (),
    max_grad_norm: float = 1.0,
    best_epoch: Optional[int] = None,
    width: int = 680,
    height: int = 220,
) -> str:
    """Render inline SVG chart of raw loss, EMA smoothed trend, validation diamonds, best-epoch star & grad-clip ticks."""
    if not raw_losses:
        return (
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
            '<rect width="100%" height="100%" rx="10" fill="#0F172A" stroke="#1E293B"/>'
            '<text x="50%" y="50%" fill="#94A3B8" font-size="13" text-anchor="middle">No loss points recorded</text></svg>'
        )

    smoothed = compute_ema_series([float(x) for x in raw_losses], alpha=0.15)
    val_vals = [float(v["loss"]) for v in val_points if isinstance(v, dict) and v.get("loss") is not None]
    all_y = list(raw_losses) + smoothed + val_vals
    min_y = min(all_y)
    max_y = max(all_y)
    if abs(max_y - min_y) < 1e-6:
        max_y = min_y + 0.1
    pad_y = (max_y - min_y) * 0.14
    lo = max(0.0, min_y - pad_y)
    hi = max_y + pad_y

    ml, mr, mt, mb = 54, 20, 22, 32
    pw = width - ml - mr
    ph = height - mt - mb
    n = len(raw_losses)

    def _x(idx: float) -> float:
        return ml + (idx / max(1.0, float(n - 1))) * pw

    def _y(val: float) -> float:
        return mt + (1.0 - (val - lo) / max(1e-9, hi - lo)) * ph

    raw_pts = " ".join(f"{_x(i):.1f},{_y(float(v)):.1f}" for i, v in enumerate(raw_losses))
    sm_pts = " ".join(f"{_x(i):.1f},{_y(float(v)):.1f}" for i, v in enumerate(smoothed))

    grid_lines: List[str] = []
    for k in range(4):
        frac = k / 3.0
        yv = mt + frac * ph
        lv = hi - frac * (hi - lo)
        grid_lines.append(
            f'<line x1="{ml}" y1="{yv:.1f}" x2="{width - mr}" y2="{yv:.1f}" stroke="#1E293B" stroke-width="1"/>'
            f'<text x="{ml - 8}" y="{yv + 4:.1f}" fill="#94A3B8" font-size="10" text-anchor="end">{lv:.3f}</text>'
        )

    # Red baseline ticks wherever grad norm exceeded max_grad_norm
    clip_ticks: List[str] = []
    for i, gn in enumerate(grad_norms[:n]):
        if float(gn) > max_grad_norm:
            cx = _x(i)
            clip_ticks.append(
                f'<line x1="{cx:.1f}" y1="{mt + ph - 6:.1f}" x2="{cx:.1f}" y2="{mt + ph:.1f}" '
                'stroke="#F87171" stroke-width="1.6"/>'
            )

    val_markers: List[str] = []
    for vp in val_points:
        if not isinstance(vp, dict) or vp.get("loss") is None:
            continue
        step_i = max(0, min(n - 1, int(vp.get("step", n)) - 1))
        ep_i = int(vp.get("epoch", 0) or 0)
        vx, vy = _x(step_i), _y(float(vp["loss"]))
        is_best = best_epoch is not None and ep_i == best_epoch
        fill = "#10B981" if is_best else "#F59E0B"
        val_markers.append(
            f'<polygon points="{vx:.1f},{vy - 6:.1f} {vx + 6:.1f},{vy:.1f} {vx:.1f},{vy + 6:.1f} {vx - 6:.1f},{vy:.1f}" '
            f'fill="{fill}" stroke="#0F172A" stroke-width="1.5"/>'
        )
        if is_best:
            label_x = min(width - mr - 46, max(ml + 46, vx))
            val_markers.append(
                f'<text x="{label_x:.1f}" y="{max(mt + 10, vy - 10):.1f}" fill="#34D399" font-size="10" '
                f'font-weight="700" text-anchor="middle">★ Best Ep {ep_i}</text>'
            )

    legend = (
        f'<text x="{ml}" y="{height - 8}" fill="#94A3B8" font-size="10">'
        '— Raw loss (faint)   •   — Smoothed EMA (blue)   •   ◆ Validation (amber / ★ green best)   •   | Grad clip (red)</text>'
    )
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="100%" height="100%" rx="10" fill="#0F172A" stroke="#1E293B"/>'
        + "".join(grid_lines)
        + "".join(clip_ticks)
        + f'<polyline fill="none" stroke="#60A5FA" stroke-opacity="0.32" stroke-width="1.4" points="{raw_pts}"/>'
        + f'<polyline fill="none" stroke="#3B82F6" stroke-width="2.6" points="{sm_pts}"/>'
        + "".join(val_markers)
        + legend
        + "</svg>"
    )


def _svg_grad_norm_chart(
    grad_norms: Sequence[float],
    max_grad_norm: float = 1.0,
    clip_count: int = 0,
    width: int = 680,
    height: int = 165,
) -> str:
    """Render inline SVG chart of per-step gradient norm ||g||2 with dashed red clipping ceiling line."""
    if not grad_norms:
        return (
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
            '<rect width="100%" height="100%" rx="10" fill="#0F172A" stroke="#1E293B"/>'
            '<text x="50%" y="50%" fill="#94A3B8" font-size="13" text-anchor="middle">No gradient norm samples recorded</text></svg>'
        )

    vals = [float(g) for g in grad_norms]
    n = len(vals)
    hi = max(max(vals), max_grad_norm * 1.15, 0.25) * 1.12
    ml, mr, mt, mb = 54, 20, 20, 28
    pw = width - ml - mr
    ph = height - mt - mb

    def _x(i: int) -> float:
        return ml + (i / max(1.0, float(n - 1))) * pw

    def _y(v: float) -> float:
        return mt + (1.0 - max(0.0, v) / max(1e-9, hi)) * ph

    poly = " ".join(f"{_x(i):.1f},{_y(v):.1f}" for i, v in enumerate(vals))
    ceil_y = _y(max_grad_norm)
    dots: List[str] = []
    for i, v in enumerate(vals):
        if v > max_grad_norm:
            dots.append(f'<circle cx="{_x(i):.1f}" cy="{_y(v):.1f}" r="3.2" fill="#F87171"/>')

    grid_lines: List[str] = []
    for k in range(3):
        frac = k / 2.0
        yv = mt + frac * ph
        lv = hi * (1.0 - frac)
        grid_lines.append(
            f'<line x1="{ml}" y1="{yv:.1f}" x2="{width - mr}" y2="{yv:.1f}" stroke="#1E293B" stroke-width="1"/>'
            f'<text x="{ml - 8}" y="{yv + 4:.1f}" fill="#94A3B8" font-size="10" text-anchor="end">{lv:.2f}</text>'
        )

    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="100%" height="100%" rx="10" fill="#0F172A" stroke="#1E293B"/>'
        + "".join(grid_lines)
        + f'<line x1="{ml}" y1="{ceil_y:.1f}" x2="{width - mr}" y2="{ceil_y:.1f}" '
        'stroke="#F87171" stroke-dasharray="5,4" stroke-width="1.5"/>'
        + f'<text x="{width - mr - 4}" y="{max(mt + 10, ceil_y - 4):.1f}" fill="#FCA5A5" font-size="10" text-anchor="end">'
        f'Clip ceiling ({max_grad_norm:.2f}) • Grad clips: {clip_count}</text>'
        + f'<polyline fill="none" stroke="#A78BFA" stroke-width="2.1" points="{poly}"/>'
        + "".join(dots)
        + f'<text x="{ml}" y="{height - 7}" fill="#94A3B8" font-size="10">'
        f'Step 1 → Step {n}   •   — Gradient norm ||g||₂ (purple)   •   -- Max grad norm ceiling (red)</text>'
        + "</svg>"
    )


def _svg_lr_chart(pts: Sequence[Tuple[int, float]], width: int = 680, height: int = 145) -> str:
    if not pts:
        return ""
    max_step = max(1, max(p[0] for p in pts))
    max_lr = max(1e-9, max(p[1] for p in pts))
    ml, mr, mt, mb = 60, 20, 18, 26
    pw = width - ml - mr
    ph = height - mt - mb

    poly = " ".join(
        f"{ml + (s / max_step) * pw:.1f},{mt + (1.0 - lr / max_lr) * ph:.1f}"
        for s, lr in pts
    )
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="100%" height="100%" rx="10" fill="#0F172A" stroke="#1E293B"/>'
        f'<line x1="{ml}" y1="{mt}" x2="{width - mr}" y2="{mt}" stroke="#1E293B"/>'
        f'<line x1="{ml}" y1="{mt + ph}" x2="{width - mr}" y2="{mt + ph}" stroke="#1E293B"/>'
        f'<text x="{ml - 8}" y="{mt + 4}" fill="#94A3B8" font-size="10" text-anchor="end">{max_lr:.1e}</text>'
        f'<text x="{ml - 8}" y="{mt + ph + 4}" fill="#94A3B8" font-size="10" text-anchor="end">0</text>'
        f'<polyline fill="none" stroke="#10B981" stroke-width="2.4" points="{poly}"/>'
        f'<text x="{ml}" y="{height - 7}" fill="#94A3B8" font-size="10">Step 1 → Step {max_step}   •   — Learning rate (emerald)</text>'
        "</svg>"
    )


def _svg_epoch_summary_chart(
    epoch_rows: Sequence[Dict[str, Any]],
    best_epoch: Optional[int] = None,
    width: int = 680,
    height: int = 185,
) -> str:
    """Render paired epoch-by-epoch Train vs. Held-Out Validation Loss bars highlighting the Best Epoch."""
    valid_rows = [
        r for r in epoch_rows
        if isinstance(r, dict) and (r.get("train_loss") is not None or r.get("val_loss") is not None)
    ]
    if not valid_rows:
        return (
            f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
            '<rect width="100%" height="100%" rx="10" fill="#0F172A" stroke="#1E293B"/>'
            '<text x="50%" y="50%" fill="#94A3B8" font-size="13" text-anchor="middle">Epoch summary unavailable</text></svg>'
        )

    all_vals: List[float] = []
    for r in valid_rows:
        if r.get("train_loss") is not None:
            all_vals.append(float(r["train_loss"]))
        if r.get("val_loss") is not None:
            all_vals.append(float(r["val_loss"]))
    hi = max(all_vals) * 1.18 if all_vals else 1.0
    hi = max(hi, 0.05)

    ml, mr, mt, mb = 54, 20, 26, 36
    pw = width - ml - mr
    ph = height - mt - mb
    n = len(valid_rows)
    group_w = pw / float(max(1, n))
    bar_w = max(8.0, min(26.0, group_w * 0.32))

    def _y(v: float) -> float:
        return mt + (1.0 - max(0.0, v) / max(1e-9, hi)) * ph

    grid_lines: List[str] = []
    for k in range(4):
        frac = k / 3.0
        yv = mt + frac * ph
        lv = hi * (1.0 - frac)
        grid_lines.append(
            f'<line x1="{ml}" y1="{yv:.1f}" x2="{width - mr}" y2="{yv:.1f}" stroke="#1E293B" stroke-width="1"/>'
            f'<text x="{ml - 8}" y="{yv + 4:.1f}" fill="#94A3B8" font-size="10" text-anchor="end">{lv:.3f}</text>'
        )

    bars: List[str] = []
    for idx, r in enumerate(valid_rows):
        ep = int(r.get("epoch", idx + 1))
        cx = ml + (idx + 0.5) * group_w
        tr = r.get("train_loss")
        vl = r.get("val_loss")
        is_best = best_epoch is not None and ep == best_epoch

        if tr is not None:
            ty = _y(float(tr))
            th = max(2.0, (mt + ph) - ty)
            bx = cx - bar_w - 2.0 if vl is not None else cx - bar_w / 2.0
            bars.append(f'<rect x="{bx:.1f}" y="{ty:.1f}" width="{bar_w:.1f}" height="{th:.1f}" rx="3" fill="#3B82F6"/>')
        if vl is not None:
            vy = _y(float(vl))
            vh = max(2.0, (mt + ph) - vy)
            bx = cx + 2.0 if tr is not None else cx - bar_w / 2.0
            vcolor = "#10B981" if is_best else "#F59E0B"
            bars.append(f'<rect x="{bx:.1f}" y="{vy:.1f}" width="{bar_w:.1f}" height="{vh:.1f}" rx="3" fill="{vcolor}"/>')
            if is_best:
                bars.append(
                    f'<text x="{cx:.1f}" y="{max(mt - 4, vy - 5):.1f}" fill="#34D399" font-size="10" '
                    f'font-weight="700" text-anchor="middle">★ Best</text>'
                )
        elif is_best and tr is not None:
            ty = _y(float(tr))
            bars.append(
                f'<text x="{cx:.1f}" y="{max(mt - 4, ty - 5):.1f}" fill="#34D399" font-size="10" '
                f'font-weight="700" text-anchor="middle">★ Best</text>'
            )

        ep_fill = "#34D399" if is_best else "#CBD5E1"
        bars.append(
            f'<text x="{cx:.1f}" y="{mt + ph + 14:.1f}" fill="{ep_fill}" font-size="10" '
            f'font-weight="{"700" if is_best else "400"}" text-anchor="middle">Ep {ep}</text>'
        )

    legend = (
        f'<text x="{ml}" y="{height - 6}" fill="#94A3B8" font-size="10">'
        '■ Avg Train Loss (blue)   •   ■ Held-Out Val Loss (amber)   •   ★ Best Epoch (green)</text>'
    )
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="100%" height="100%" rx="10" fill="#0F172A" stroke="#1E293B"/>'
        + "".join(grid_lines)
        + "".join(bars)
        + legend
        + "</svg>"
    )


def _svg_vram_bar(vram_weights: float, vram_lora: float, vram_opt: float, vram_act: float, width: int = 680) -> str:
    tot = max(0.1, vram_weights + vram_lora + vram_opt + vram_act)
    bar_w = width - 32
    x = 16.0
    segs = [
        ("Base Weights", vram_weights, "#3B82F6"),
        ("LoRA", vram_lora, "#10B981"),
        ("Optimizer", vram_opt, "#8B5CF6"),
        ("Activations", vram_act, "#F59E0B"),
    ]
    rects: List[str] = []
    legend: List[str] = []
    lx = 16
    for label, val, color in segs:
        sw = max(4.0, (val / tot) * bar_w)
        rects.append(f'<rect x="{x:.1f}" y="14" width="{sw:.1f}" height="24" rx="4" fill="{color}"/>')
        x += sw
        legend.append(
            f'<rect x="{lx}" y="48" width="10" height="10" rx="2" fill="{color}"/>'
            f'<text x="{lx + 14}" y="57" fill="#CBD5E1" font-size="11">{label}: {val:.2f} GB</text>'
        )
        lx += 160
    return (
        f'<svg width="{width}" height="70" viewBox="0 0 {width} 70" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="100%" height="100%" rx="10" fill="#0F172A" stroke="#1E293B"/>'
        + "".join(rects)
        + "".join(legend)
        + "</svg>"
    )


def _build_epoch_summary_fallback(
    raw_losses: Sequence[float],
    val_points: Sequence[Dict[str, Any]],
    total_epochs: int,
) -> List[Dict[str, Any]]:
    """Fallback per-epoch aggregation for legacy summaries lacking step_epochs/epoch_summary."""
    val_by_ep: Dict[int, float] = {}
    for vp in val_points:
        if isinstance(vp, dict) and vp.get("epoch") is not None and vp.get("loss") is not None:
            val_by_ep[int(vp["epoch"])] = round(float(vp["loss"]), 5)
    epochs = max(1, int(total_epochs or 1))
    n = len(raw_losses)
    rows: List[Dict[str, Any]] = []
    if n > 0:
        spe = max(1, (n + epochs - 1) // epochs)
        for ep in range(1, epochs + 1):
            chunk = raw_losses[(ep - 1) * spe : ep * spe]
            avg_t = round(sum(chunk) / len(chunk), 5) if chunk else None
            if avg_t is None and ep not in val_by_ep:
                continue
            rows.append({"epoch": ep, "train_loss": avg_t, "val_loss": val_by_ep.get(ep), "steps": len(chunk)})
    elif val_by_ep:
        for ep in sorted(val_by_ep):
            rows.append({"epoch": ep, "train_loss": None, "val_loss": val_by_ep[ep], "steps": 0})
    return rows


def generate_lab_notebook(
    run_dir: Path,
    config: TrainingConfig,
    summary: Dict[str, Any],
    *,
    log_lines: Optional[Sequence[str]] = None,
) -> Tuple[Path, Path]:
    """Generate self-contained lab_notebook.html (with 4 inline SVG charts + collapsible log) and lab_notebook.md."""
    run_dir.mkdir(parents=True, exist_ok=True)
    mod_spec = get_modality_spec(config.get_modality())
    model_fam = config.get_model_family()
    model_spec = get_model_spec(model_fam)
    preset_spec = get_preset_spec(config.get_preset())

    raw_losses: List[float] = [float(x) for x in (summary.get("loss_history") or []) if x is not None]
    val_points: List[Dict[str, Any]] = [
        v for v in (summary.get("val_loss_history") or []) if isinstance(v, dict) and v.get("loss") is not None
    ]
    val_losses = [float(v["loss"]) for v in val_points]
    val_epochs = [int(v.get("epoch", i + 1)) for i, v in enumerate(val_points)]

    best_epoch_raw = summary.get("best_epoch")
    best_epoch: Optional[int] = int(best_epoch_raw) if isinstance(best_epoch_raw, int) and best_epoch_raw > 0 else None
    best_val_loss_raw = summary.get("best_val_loss")
    best_val_loss: Optional[float] = float(best_val_loss_raw) if isinstance(best_val_loss_raw, (int, float)) else None
    if best_epoch is None and val_losses:
        idx_min = val_losses.index(min(val_losses))
        best_epoch = val_epochs[idx_min]
        best_val_loss = val_losses[idx_min]
    best_export_raw = str(summary.get("best_checkpoint_export") or "").strip()
    best_export_name = Path(best_export_raw).name if best_export_raw else ""

    advice = analyze_training_advice(
        losses=raw_losses if raw_losses else None,
        val_losses=val_losses if val_losses else None,
        val_epochs=val_epochs if val_epochs else None,
        modality=config.modality,
        model_family=config.model_family,
    )
    loss_takeaway = summarize_loss_takeaway(raw_losses, val_losses)

    grad_norms = [float(x) for x in (summary.get("grad_norm_history") or []) if x is not None]
    clip_count = int(summary.get("clip_count") or 0)
    max_grad_norm = float(summary.get("max_grad_norm") or config.max_grad_norm or 1.0)
    peak_vram = summary.get("peak_vram_gb")
    gpu_total_gb = summary.get("gpu_total_gb")
    gpu_name = str(summary.get("gpu_name") or "").strip()
    items = int(summary.get("items") or 0)
    val_items = int(summary.get("val_items") or 0)
    elapsed = float(summary.get("elapsed_seconds") or 0.0)
    dry_run = bool(summary.get("dry_run", False))

    anatomy = compute_lora_anatomy(model_fam, config.lora_rank, config.lora_alpha)
    vram = estimate_vram_breakdown(
        model_fam,
        config.get_preset(),
        use_4bit_qlora=config.use_4bit_qlora,
        gradient_checkpointing=config.gradient_checkpointing,
        rank=config.lora_rank,
        batch_size=config.batch_size,
        gpu_vram_gb=float(gpu_total_gb) if isinstance(gpu_total_gb, (int, float)) and gpu_total_gb > 0 else None,
    )

    # Fix: Never say "No NVIDIA GPU detected" when real GPU VRAM was measured during the run!
    if isinstance(peak_vram, (int, float)) and peak_vram > 0:
        if isinstance(gpu_total_gb, (int, float)) and gpu_total_gb > 0:
            spare = max(0.0, float(gpu_total_gb) - float(peak_vram))
            gpu_tag = f" {gpu_name}" if gpu_name else ""
            vram_takeaway = (
                f"Measured peak GPU VRAM: {peak_vram:.2f} GB on your {gpu_total_gb:.1f} GB{gpu_tag} GPU "
                f"({spare:.1f} GB spare; model estimate ~{vram.total_gb:.1f} GB)."
            )
        else:
            vram_takeaway = (
                f"Measured peak GPU VRAM: {peak_vram:.2f} GB during this GPU run "
                f"(estimated breakdown: {vram.weights_gb:.1f} GB base weights + {vram.activations_gb:.1f} GB activations)."
            )
    else:
        vram_takeaway = vram.takeaway

    total_steps = int(summary.get("total_steps") or max(1, len(raw_losses)))
    eff_warmup = int(summary.get("effective_warmup_steps") if summary.get("effective_warmup_steps") is not None else config.lr_warmup_steps)
    logged_lrs = [float(x) for x in (summary.get("lr_history") or []) if x is not None]
    if logged_lrs:
        lr_pts: List[Tuple[int, float]] = [(i + 1, lv) for i, lv in enumerate(logged_lrs)]
        lr_takeaway = (
            f"Actual logged LR across {len(logged_lrs)} steps ({config.lr_scheduler}, {eff_warmup} warmup step(s)): "
            f"peaked at {max(logged_lrs):.2e} and ended at {logged_lrs[-1]:.2e}."
        )
    else:
        lr_pts, lr_takeaway = compute_lr_schedule_curve(
            config.learning_rate,
            config.lr_scheduler,
            eff_warmup,
            total_steps,
        )

    epoch_rows = summary.get("epoch_summary")
    if not isinstance(epoch_rows, list) or not epoch_rows:
        epoch_rows = _build_epoch_summary_fallback(raw_losses, val_points, config.epochs)

    if grad_norms:
        mean_gn = sum(grad_norms) / len(grad_norms)
        max_gn = max(grad_norms)
        pct_clipped = (clip_count / float(len(grad_norms))) * 100.0
        if clip_count == 0:
            grad_takeaway = f"Calm gradients all run — mean ||g||₂ = {mean_gn:.3f}, max = {max_gn:.3f} (0 grad clips above {max_grad_norm:.2f})."
        elif pct_clipped <= 25.0:
            grad_takeaway = f"Healthy gradient control — mean ||g||₂ = {mean_gn:.3f}, max = {max_gn:.3f}; {clip_count} step(s) ({pct_clipped:.0f}%) gently clipped at {max_grad_norm:.2f}."
        else:
            grad_takeaway = f"Frequent gradient clipping ({clip_count}/{len(grad_norms)} steps, {pct_clipped:.0f}% > {max_grad_norm:.2f}; max {max_gn:.2f}) — try a slightly lower learning rate next run."
    else:
        grad_takeaway = "No gradient norm samples recorded for this run."

    if epoch_rows and any(r.get("val_loss") is not None for r in epoch_rows):
        best_r = min(
            (r for r in epoch_rows if r.get("val_loss") is not None),
            key=lambda r: float(r["val_loss"]),
        )
        last_r = epoch_rows[-1]
        gap_txt = ""
        if last_r.get("train_loss") is not None and last_r.get("val_loss") is not None:
            gap = float(last_r["val_loss"]) - float(last_r["train_loss"])
            gap_txt = f" Final train-vs-val gap: {gap:+.4f}."
        epoch_takeaway = (
            f"Best generalization at Epoch {best_r['epoch']} (held-out val_loss {float(best_r['val_loss']):.4f}).{gap_txt}"
        )
    elif epoch_rows:
        first_t = epoch_rows[0].get("train_loss")
        last_t = epoch_rows[-1].get("train_loss")
        if first_t is not None and last_t is not None:
            epoch_takeaway = f"Average epoch training loss moved from {float(first_t):.4f} (Ep {epoch_rows[0]['epoch']}) to {float(last_t):.4f} (Ep {epoch_rows[-1]['epoch']})."
        else:
            epoch_takeaway = "Epoch-by-epoch training summary."
    else:
        epoch_takeaway = "Not enough steps to aggregate per-epoch averages."

    concept_ids = ["lora_rank", "learning_rate", "lr_scheduler", "loss_and_smoothing", "overfitting_and_validation", "gradient_clipping"]
    if config.use_4bit_qlora:
        concept_ids.insert(1, "use_4bit_qlora")
    if config.get_modality() == Modality.IMAGE:
        concept_ids.insert(0, "trigger_word")
    elif config.get_modality() == Modality.VOICE:
        concept_ids.insert(0, "sample_rate")
    else:
        concept_ids.insert(0, "system_prompt")

    concept_blocks_html: List[str] = []
    concept_blocks_md: List[str] = []
    for cid in concept_ids:
        c = get_concept(cid)
        if c is None:
            continue
        src_html = (
            "<p class='src'><strong>Sources:</strong> " + "; ".join(html.escape(s) for s in c.sources) + "</p>"
            if c.sources
            else ""
        )
        concept_blocks_html.append(
            f"<div class='concept'><h4>{html.escape(c.title)}</h4>"
            f"<p><strong>Simple:</strong> {html.escape(c.simple)}</p>"
            f"<p><strong>Why:</strong> {html.escape(c.why)}</p>"
            f"<details><summary>Under the hood (math, code &amp; papers)</summary>"
            f"<p>{html.escape(c.under_the_hood)}</p>{src_html}</details></div>"
        )
        src_md = ("\n  - *Sources:* " + "; ".join(c.sources)) if c.sources else ""
        concept_blocks_md.append(
            f"### {c.title}\n"
            f"- **Simple:** {c.simple}\n"
            f"- **Why:** {c.why}\n"
            f"- **Under the hood:** {c.under_the_hood}{src_md}\n"
        )

    svg_loss = _svg_line_chart(
        raw_losses,
        val_points,
        grad_norms=grad_norms,
        max_grad_norm=max_grad_norm,
        best_epoch=best_epoch,
    )
    svg_grad = _svg_grad_norm_chart(grad_norms, max_grad_norm=max_grad_norm, clip_count=clip_count)
    svg_lr = _svg_lr_chart(lr_pts)
    svg_epoch = _svg_epoch_summary_chart(epoch_rows, best_epoch=best_epoch)
    svg_vram = _svg_vram_bar(vram.weights_gb, vram.lora_gb, vram.optimizer_gb, vram.activations_gb)

    grad_summary = (
        f"Mean gradient norm: {sum(grad_norms) / len(grad_norms):.3f} • "
        f"Max: {max(grad_norms):.3f} • Grad clips: {clip_count}"
        if grad_norms
        else "No gradient norm samples recorded."
    )
    peak_vram_txt = f"{peak_vram:.2f} GB measured" if isinstance(peak_vram, (int, float)) and peak_vram > 0 else f"~{vram.total_gb:.1f} GB estimated"

    badge_color = {"ok": "#10B981", "warn": "#F59E0B", "info": "#3B82F6"}.get(advice["status"], "#3B82F6")
    title_str = f"{config.project_name or 'LoRA Run'} — Training Lab Notebook"

    # Best Overall Checkpoint highlight banner
    best_banner_html = ""
    best_banner_md = ""
    if best_epoch is not None:
        val_part = f"val_loss = {best_val_loss:.4f}" if best_val_loss is not None else "lowest smoothed loss"
        folder_part = f" • Ready-to-use copy: <code>{html.escape(best_export_name)}</code>" if best_export_name else ""
        best_banner_html = (
            '<div class="banner" style="border-left-color:#10B981;">'
            '<div style="font-size:11px; color:#34D399; text-transform:uppercase; font-weight:700;">'
            '★ Best Overall Checkpoint</div>'
            f'<div style="font-size:15px; font-weight:700; margin:4px 0;">Epoch {best_epoch} ({html.escape(val_part)})</div>'
            f'<div style="font-size:13px; color:#CBD5E1;">Auto-selected by LoRA Studio in Step 5 (Evaluate &amp; Export){folder_part}</div>'
            "</div>\n"
        )
        folder_md = f" (`{best_export_name}`)" if best_export_name else ""
        best_banner_md = f"> **★ Best Overall Checkpoint:** Epoch {best_epoch} ({val_part}){folder_md}\n\n"

    # Full Historical Training Log (from passed log_lines or training_log.txt in run_dir)
    resolved_logs: List[str] = [str(ln) for ln in (log_lines or ())]
    if not resolved_logs and (run_dir / "training_log.txt").is_file():
        try:
            resolved_logs = (run_dir / "training_log.txt").read_text(encoding="utf-8").splitlines()
        except Exception:
            resolved_logs = []

    log_section_html = ""
    log_section_md = ""
    if resolved_logs:
        joined_log = "\n".join(resolved_logs)
        log_section_html = (
            f'  <h2>7. Full Historical Run Log</h2>\n'
            f'  <div class="card">\n'
            f'    <details>\n'
            f'      <summary>Full Training Log ({len(resolved_logs)} lines) — click to expand</summary>\n'
            f'      <pre class="run-log">{html.escape(joined_log)}</pre>\n'
            f'    </details>\n'
            f'  </div>\n'
        )
        log_section_md = f"\n## Full Training Log ({len(resolved_logs)} lines)\n\n```text\n{joined_log}\n```\n"

    voice_filter_html = ""
    voice_filter_md = ""
    if config.get_modality() == Modality.VOICE:
        vf = summary.get("voice_filter_summary") if isinstance(summary.get("voice_filter_summary"), dict) else None
        if vf and vf.get("summary_text"):
            vf_text = str(vf["summary_text"])
        else:
            from lora_studio.core.voice_dataset import resolve_expressive_tag_policy

            _eff_act, _auto_lbl, _reason = resolve_expressive_tag_policy(
                config.model_family,
                config.voice_expressive_tag_filter,
            )
            sr_txt = f"≥ {config.voice_min_sample_rate // 1000} kHz" if config.voice_min_sample_rate else "All rates"
            vf_text = (
                f"Expressive tags: {config.voice_expressive_tag_filter} ({_eff_act}) • "
                f"Min Sample Rate: {sr_txt} • "
                f"Excluded categories: {len(config.voice_excluded_categories)} • "
                f"Manually excluded clips: {len(config.voice_excluded_clips)}"
            )
        voice_filter_html = f"      <tr><th>Voice Dataset Filters</th><td>{html.escape(vf_text)}</td></tr>\n"
        voice_filter_md = f"- **Voice Dataset Filters:** {vf_text}\n"
        vf_folders = (vf.get("dataset_folders") if isinstance(vf, dict) else None) or config.enabled_voice_dataset_dirs()
        if isinstance(vf_folders, list) and len(vf_folders) > 1:
            f_joined = ", ".join(Path(str(fp)).name or str(fp) for fp in vf_folders)
            voice_filter_html += (
                f"      <tr><th>Combined Voice Datasets ({len(vf_folders)})</th>"
                f"<td>{html.escape(f_joined)}</td></tr>\n"
            )
            voice_filter_md += f"- **Combined Voice Datasets ({len(vf_folders)}):** {f_joined}\n"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title_str)}</title>
<style>
  body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0B1120; color: #E2E8F0; margin: 0; padding: 28px; line-height: 1.55; }}
  .wrap {{ max-width: 820px; margin: 0 auto; }}
  h1 {{ font-size: 24px; margin-bottom: 4px; color: #F8FAFC; }}
  h2 {{ font-size: 17px; margin-top: 26px; border-bottom: 1px solid #1E293B; padding-bottom: 6px; color: #93C5FD; }}
  h4 {{ margin: 0 0 6px 0; color: #F8FAFC; }}
  .sub {{ color: #94A3B8; font-size: 13px; margin-bottom: 18px; }}
  .card {{ background: #111C33; border: 1px solid #1E293B; border-radius: 12px; padding: 16px 18px; margin: 14px 0; }}
  .banner {{ background: #111C33; border-left: 4px solid {badge_color}; border-radius: 10px; padding: 14px 16px; margin: 14px 0; }}
  .pill {{ display: inline-block; padding: 2px 9px; border-radius: 99px; font-size: 11px; font-weight: 700; background: #1E293B; color: #93C5FD; margin-right: 6px; }}
  .takeaway {{ font-size: 14px; font-weight: 600; color: #F8FAFC; margin: 0 0 10px 0; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  td, th {{ text-align: left; padding: 6px 8px; border-bottom: 1px solid #1E293B; }}
  th {{ color: #94A3B8; font-weight: 600; width: 34%; }}
  .concept {{ background: #0F172A; border: 1px solid #1E293B; border-radius: 10px; padding: 12px 14px; margin: 10px 0; font-size: 13px; }}
  details {{ margin-top: 6px; color: #CBD5E1; }}
  summary {{ cursor: pointer; color: #60A5FA; font-weight: 600; }}
  .src {{ font-size: 12px; color: #94A3B8; }}
  pre.run-log {{ background: #070C18; border: 1px solid #1E293B; border-radius: 8px; padding: 12px; font-family: Consolas, 'Cascadia Mono', monospace; font-size: 11.5px; color: #CBD5E1; overflow-x: auto; max-height: 420px; overflow-y: auto; white-space: pre; line-height: 1.45; }}
  code {{ background: #0F172A; padding: 1px 6px; border-radius: 4px; font-family: Consolas, monospace; font-size: 12px; color: #93C5FD; }}
  svg {{ max-width: 100%; height: auto; display: block; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>{html.escape(title_str)}</h1>
  <div class="sub">
    <span class="pill">{html.escape(mod_spec.name)}</span>
    <span class="pill">{html.escape(model_spec.short_name)}</span>
    <span class="pill">{html.escape(preset_spec.name)}</span>
    {'<span class="pill">Practice Dry-Run</span>' if dry_run else ''}
    Generated automatically by LoRA Studio
  </div>

  {best_banner_html}
  <div class="banner">
    <div style="font-size:11px; color:#94A3B8; text-transform:uppercase; font-weight:700;">
      Next-Step Assessment • {html.escape(advice['source_label'])}
    </div>
    <div style="font-size:15px; font-weight:700; margin:4px 0;">{html.escape(advice['headline'])}</div>
    <div style="font-size:13px; color:#CBD5E1;">{html.escape(advice['advice'])}</div>
  </div>

  <h2>1. What You Chose &amp; Run Summary</h2>
  <div class="card">
    <table>
      <tr><th>Base Model</th><td>{html.escape(config.base_model)}</td></tr>
      <tr><th>Dataset Split</th><td>{items} training item(s){f' • {val_items} held-out validation item(s)' if val_items else ' (too small for hold-out split)'}</td></tr>
{voice_filter_html}      <tr><th>LoRA Anatomy</th><td>{html.escape(anatomy.takeaway)}</td></tr>
      <tr><th>Schedule &amp; Pace</th><td>LR {config.learning_rate:.1e} ({html.escape(config.lr_scheduler)}), {config.epochs} epochs, {total_steps} steps, batch {config.batch_size} × accum {config.gradient_accumulation_steps}</td></tr>
      <tr><th>Memory &amp; Precision</th><td>{config.mixed_precision.upper()} • 4-Bit QLoRA: {'ON' if config.use_4bit_qlora else 'OFF'} • Grad Checkpointing: {'ON' if config.gradient_checkpointing else 'OFF'} • Peak VRAM: {html.escape(peak_vram_txt)}</td></tr>
      <tr><th>Gradient Stability</th><td>{html.escape(grad_summary)}</td></tr>
      <tr><th>Duration</th><td>{elapsed:.1f} seconds</td></tr>
    </table>
  </div>

  <h2>2. Training Loss &amp; Validation Trend</h2>
  <div class="card">
    <p class="takeaway">{html.escape(loss_takeaway)}</p>
    {svg_loss}
  </div>

  <h2>3. Gradient Norm (||g||₂) &amp; Stability</h2>
  <div class="card">
    <p class="takeaway">{html.escape(grad_takeaway)}</p>
    {svg_grad}
  </div>

  <h2>4. Learning Rate Schedule</h2>
  <div class="card">
    <p class="takeaway">{html.escape(lr_takeaway)}</p>
    {svg_lr}
  </div>

  <h2>5. Epoch-by-Epoch Train vs. Validation Summary</h2>
  <div class="card">
    <p class="takeaway">{html.escape(epoch_takeaway)}</p>
    {svg_epoch}
  </div>

  <h2>6. GPU Memory Breakdown</h2>
  <div class="card">
    <p class="takeaway">{html.escape(vram_takeaway)}</p>
    {svg_vram}
  </div>

  <h2>Concepts Behind This Run (3 Depths)</h2>
  {''.join(concept_blocks_html)}
{log_section_html}
</div>
</body>
</html>
"""

    md_doc = (
        f"# {title_str}\n\n"
        + best_banner_md
        + f"- **Modality:** {mod_spec.name}\n"
        f"- **Model & Preset:** `{model_spec.short_name}` (`{config.base_model}`) — {preset_spec.name}\n"
        f"- **Dataset:** {items} training item(s)"
        + (f", {val_items} held-out validation item(s)\n" if val_items else "\n")
        + voice_filter_md
        + f"- **LoRA Anatomy:** {anatomy.takeaway}\n"
        f"- **VRAM:** {peak_vram_txt}\n"
        f"- **Gradient Stability:** {grad_summary}\n"
        f"- **Duration:** {elapsed:.1f}s\n\n"
        f"## Assessment ({advice['source_label']})\n"
        f"**{advice['headline']}** — {advice['advice']}\n\n"
        f"## Chart Takeaways\n"
        f"- **Loss:** {loss_takeaway}\n"
        f"- **Gradient Norm:** {grad_takeaway}\n"
        f"- **LR Schedule:** {lr_takeaway}\n"
        f"- **Epoch Summary:** {epoch_takeaway}\n"
        f"- **Memory:** {vram_takeaway}\n\n"
        f"## Concepts Behind This Run\n\n"
        + "\n".join(concept_blocks_md)
        + log_section_md
    )

    html_path = run_dir / "lab_notebook.html"
    md_path = run_dir / "lab_notebook.md"
    atomic_write_text(html_path, html_doc)
    atomic_write_text(md_path, md_doc)
    return html_path, md_path
