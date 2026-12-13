"""Automatic per-run Lab Notebook generator (self-contained HTML with inline SVG charts + Markdown)."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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


def _svg_line_chart(
    raw_losses: Sequence[float],
    val_points: Sequence[Dict[str, Any]],
    width: int = 680,
    height: int = 210,
) -> str:
    """Render a crisp self-contained inline SVG chart of raw loss, EMA smoothed trend, and held-out validation points."""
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
    pad_y = (max_y - min_y) * 0.12
    lo = max(0.0, min_y - pad_y)
    hi = max_y + pad_y

    ml, mr, mt, mb = 54, 20, 22, 28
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

    val_markers: List[str] = []
    for vp in val_points:
        if not isinstance(vp, dict) or vp.get("loss") is None:
            continue
        step_i = max(0, min(n - 1, int(vp.get("step", n)) - 1))
        vx, vy = _x(step_i), _y(float(vp["loss"]))
        val_markers.append(
            f'<polygon points="{vx:.1f},{vy - 6:.1f} {vx + 6:.1f},{vy:.1f} {vx:.1f},{vy + 6:.1f} {vx - 6:.1f},{vy:.1f}" '
            f'fill="#F59E0B" stroke="#0F172A" stroke-width="1.5"/>'
        )

    legend = (
        f'<text x="{ml}" y="{height - 8}" fill="#94A3B8" font-size="10">'
        '— Raw step loss (faint)   •   — Smoothed EMA trend (blue)   •   ◆ Held-out validation loss (amber)</text>'
    )
    return (
        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
        '<rect width="100%" height="100%" rx="10" fill="#0F172A" stroke="#1E293B"/>'
        + "".join(grid_lines)
        + f'<polyline fill="none" stroke="#60A5FA" stroke-opacity="0.32" stroke-width="1.4" points="{raw_pts}"/>'
        + f'<polyline fill="none" stroke="#3B82F6" stroke-width="2.6" points="{sm_pts}"/>'
        + "".join(val_markers)
        + legend
        + "</svg>"
    )


def _svg_lr_chart(pts: Sequence[Tuple[int, float]], width: int = 680, height: int = 140) -> str:
    if not pts:
        return ""
    max_step = max(1, max(p[0] for p in pts))
    max_lr = max(1e-9, max(p[1] for p in pts))
    ml, mr, mt, mb = 60, 20, 18, 24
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
        f'<text x="{ml}" y="{height - 6}" fill="#94A3B8" font-size="10">Step 0 → Step {max_step}</text>'
        "</svg>"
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


def generate_lab_notebook(
    run_dir: Path,
    config: TrainingConfig,
    summary: Dict[str, Any],
) -> Tuple[Path, Path]:
    """Generate self-contained lab_notebook.html and lab_notebook.md inside run_dir."""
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

    advice = analyze_training_advice(
        losses=raw_losses if raw_losses else None,
        val_losses=val_losses if val_losses else None,
        val_epochs=val_epochs if val_epochs else None,
        modality=config.modality,
        model_family=config.model_family,
    )
    loss_takeaway = summarize_loss_takeaway(raw_losses, val_losses)

    anatomy = compute_lora_anatomy(model_fam, config.lora_rank, config.lora_alpha)
    vram = estimate_vram_breakdown(
        model_fam,
        config.get_preset(),
        use_4bit_qlora=config.use_4bit_qlora,
        gradient_checkpointing=config.gradient_checkpointing,
        rank=config.lora_rank,
        batch_size=config.batch_size,
    )
    total_steps = int(summary.get("total_steps") or max(1, len(raw_losses)))
    lr_pts, lr_takeaway = compute_lr_schedule_curve(
        config.learning_rate,
        config.lr_scheduler,
        config.lr_warmup_steps,
        total_steps,
    )

    grad_norms = [float(x) for x in (summary.get("grad_norm_history") or []) if x is not None]
    clip_count = int(summary.get("clip_count") or 0)
    peak_vram = summary.get("peak_vram_gb")
    items = int(summary.get("items") or 0)
    val_items = int(summary.get("val_items") or 0)
    elapsed = float(summary.get("elapsed_seconds") or 0.0)
    dry_run = bool(summary.get("dry_run", False))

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

    svg_loss = _svg_line_chart(raw_losses, val_points)
    svg_lr = _svg_lr_chart(lr_pts)
    svg_vram = _svg_vram_bar(vram.weights_gb, vram.lora_gb, vram.optimizer_gb, vram.activations_gb)

    grad_summary = (
        f"Mean gradient norm: {sum(grad_norms) / len(grad_norms):.3f} • "
        f"Max: {max(grad_norms):.3f} • Clipped steps: {clip_count}"
        if grad_norms
        else "No gradient norm samples recorded."
    )
    peak_vram_txt = f"{peak_vram:.2f} GB measured" if isinstance(peak_vram, (int, float)) and peak_vram > 0 else f"~{vram.total_gb:.1f} GB estimated"

    badge_color = {"ok": "#10B981", "warn": "#F59E0B", "info": "#3B82F6"}.get(advice["status"], "#3B82F6")
    title_str = f"{config.project_name or 'LoRA Run'} — Training Lab Notebook"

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

  <h2>3. Learning Rate Schedule</h2>
  <div class="card">
    <p class="takeaway">{html.escape(lr_takeaway)}</p>
    {svg_lr}
  </div>

  <h2>4. GPU Memory Breakdown</h2>
  <div class="card">
    <p class="takeaway">{html.escape(vram.takeaway)}</p>
    {svg_vram}
  </div>

  <h2>5. Concepts Behind This Run (3 Depths)</h2>
  {''.join(concept_blocks_html)}
</div>
</body>
</html>
"""

    md_doc = (
        f"# {title_str}\n\n"
        f"- **Modality:** {mod_spec.name}\n"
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
        f"- **LR Schedule:** {lr_takeaway}\n"
        f"- **Memory:** {vram.takeaway}\n\n"
        f"## Concepts Behind This Run\n\n"
        + "\n".join(concept_blocks_md)
    )

    html_path = run_dir / "lab_notebook.html"
    md_path = run_dir / "lab_notebook.md"
    html_path.write_text(html_doc, encoding="utf-8")
    md_path.write_text(md_doc, encoding="utf-8")
    return html_path, md_path
