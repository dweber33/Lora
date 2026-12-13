"""Evaluation helpers (checkpoint discovery, training advice) and 1-click LoRA export to user tools."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from lora_studio.core.concept_library import compute_ema_series
from lora_studio.core.config import TrainingConfig
from lora_studio.core.presets import Modality, ModelFamily, get_model_spec


@dataclass(frozen=True)
class CheckpointEntry:
    label: str
    epoch: int
    path: Path
    is_final: bool = False
    val_loss: Optional[float] = None
    is_best: bool = False


def _is_checkpoint_subdir_name(name: str) -> bool:
    if not name:
        return False
    low = name.lower()
    if low.startswith(("checkpoint-", "checkpoint_", "best_")):
        return True
    return bool(re.match(r"^.+_ep\d+$", name, re.IGNORECASE))


def _parse_epoch_from_subdir_name(name: str) -> Optional[int]:
    if not name or name.upper().startswith("BEST_"):
        return None
    m_leg = re.match(r"^checkpoint[-_]epoch[-_](\d+)$", name, re.IGNORECASE)
    if m_leg:
        return int(m_leg.group(1))
    m_uniq = re.match(r"^.+_ep(\d+)$", name, re.IGNORECASE)
    if m_uniq:
        return int(m_uniq.group(1))
    return None


def discover_run_checkpoints(lora_or_run_path: str | Path) -> List[CheckpointEntry]:
    """Discover all intermediate epoch checkpoints (unique or legacy) and the final adapter inside a run folder."""
    raw = str(lora_or_run_path or "").strip()
    if not raw:
        return []
    p = Path(raw)
    if not p.exists():
        return []

    run_dir = p if p.is_dir() else p.parent
    # If user picked a checkpoint subfolder (legacy, unique *_epNN, or BEST_...) walk up one level to sibling checkpoints
    if _is_checkpoint_subdir_name(run_dir.name) and (
        (run_dir.parent / "config.json").is_file() or (run_dir.parent / "training_summary.json").is_file()
    ):
        run_dir = run_dir.parent

    summary_data: Dict[str, Any] = {}
    summary_p = run_dir / "training_summary.json"
    if summary_p.is_file():
        try:
            loaded = json.loads(summary_p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                summary_data = loaded
        except Exception:
            summary_data = {}

    val_by_epoch: Dict[int, float] = {}
    for item in (summary_data.get("val_loss_history") or []):
        if isinstance(item, dict) and item.get("epoch") is not None and item.get("loss") is not None:
            try:
                val_by_epoch[int(item["epoch"])] = float(item["loss"])
            except Exception:
                continue

    best_epoch: Optional[int] = None
    if isinstance(summary_data.get("best_epoch"), int) and int(summary_data["best_epoch"]) > 0:
        best_epoch = int(summary_data["best_epoch"])
    elif val_by_epoch:
        best_epoch = min(val_by_epoch.keys(), key=lambda e: (val_by_epoch[e], e))

    raw_entries: List[tuple[int, Path]] = []
    seen_epochs: set[int] = set()
    for child in sorted(run_dir.iterdir()):
        if not child.is_dir():
            continue
        ep = _parse_epoch_from_subdir_name(child.name)
        if ep is None or ep in seen_epochs:
            continue
        seen_epochs.add(ep)
        # PEFT adapters (adapter_config.json) and VoxCPM2 LoRAs (lora_config.json) load from their directory
        if (child / "adapter_config.json").is_file() or (child / "lora_config.json").is_file():
            target = child
        else:
            st_files = sorted(child.glob("*.safetensors"))
            target = st_files[0] if st_files else child
        raw_entries.append((ep, target))

    raw_entries.sort(key=lambda item: item[0])

    # Final adapter in run_dir
    final_target: Optional[Path] = None
    if (run_dir / "adapter_config.json").is_file() or (run_dir / "lora_config.json").is_file():
        final_target = run_dir
    elif p.is_file() and p.parent == run_dir:
        final_target = p
    else:
        top_st = sorted(run_dir.glob("*.safetensors"))
        if top_st:
            final_target = top_st[0]
        elif summary_p.is_file():
            final_target = run_dir

    final_ep = 0
    if final_target is not None:
        for meta_name in ("training_summary.json", "config.json"):
            meta_p = run_dir / meta_name
            if meta_p.is_file():
                try:
                    mdata = json.loads(meta_p.read_text(encoding="utf-8"))
                    if isinstance(mdata.get("epochs"), int) and mdata["epochs"] > 0:
                        final_ep = int(mdata["epochs"])
                        break
                except Exception:
                    pass
        if final_ep <= 0 and raw_entries:
            final_ep = raw_entries[-1][0]

    # Resolve best_epoch to an existing entry (if best_epoch has no saved intermediate folder, Final inherits best)
    available_epochs = {ep for ep, _ in raw_entries}
    if final_target is not None and final_ep > 0:
        available_epochs.add(final_ep)
    if best_epoch is not None and best_epoch not in available_epochs:
        best_epoch = final_ep if (final_target is not None and final_ep > 0) else None

    entries: List[CheckpointEntry] = []
    for ep, target in raw_entries:
        vloss = val_by_epoch.get(ep)
        is_best = bool(best_epoch is not None and ep == best_epoch)
        if is_best:
            val_part = f" • val {vloss:.4f}" if vloss is not None else ""
            lbl = f"★ Best (Ep {ep}{val_part})"
        elif vloss is not None:
            lbl = f"Epoch {ep} (val {vloss:.4f})"
        else:
            lbl = f"Epoch {ep}"
        entries.append(CheckpointEntry(label=lbl, epoch=ep, path=target, is_final=False, val_loss=vloss, is_best=is_best))

    if final_target is not None:
        vloss = val_by_epoch.get(final_ep)
        is_best = bool(best_epoch is not None and final_ep > 0 and final_ep == best_epoch)
        if is_best:
            val_part = f" • val {vloss:.4f}" if vloss is not None else ""
            lbl = f"★ Best Final (Ep {final_ep}{val_part})"
        elif final_ep > 0 and vloss is not None:
            lbl = f"Final (Ep {final_ep} • val {vloss:.4f})"
        elif final_ep > 0:
            lbl = f"Final (Ep {final_ep})"
        else:
            lbl = "Final"
        entries.append(CheckpointEntry(label=lbl, epoch=final_ep, path=final_target, is_final=True, val_loss=vloss, is_best=is_best))

    return entries


def _ols_slope_tstat(values: Sequence[float]) -> tuple[float, float]:
    """Compute OLS linear slope and Student-t statistic over evenly spaced points (detects real drift vs noise)."""
    n = len(values)
    if n < 4:
        return 0.0, 0.0
    xs = [float(i) for i in range(n)]
    ys = [float(v) for v in values]
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-12:
        return 0.0, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    slope = sxy / sxx
    intercept = my - slope * mx
    sse = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    dof = max(1, n - 2)
    se_slope = ((sse / dof) / sxx) ** 0.5
    t_stat = slope / se_slope if se_slope > 1e-12 else (999.0 if slope > 0 else (-999.0 if slope < 0 else 0.0))
    return slope, t_stat


def summarize_loss_takeaway(
    losses: Optional[Sequence[float]] = None,
    val_losses: Optional[Sequence[float]] = None,
) -> str:
    """Return a plain-English one-sentence takeaway above the loss chart (readable by beginners & screen readers)."""
    raw = [float(x) for x in (losses or ()) if x is not None]
    vals = [float(x) for x in (val_losses or ()) if x is not None]
    if not raw:
        return "Waiting for training steps — your smoothed loss trend and validation checkpoints will appear here."
    smoothed = compute_ema_series(raw, alpha=0.15)
    start_v = smoothed[0]
    end_v = smoothed[-1]
    if len(raw) < 4:
        return f"Training started — current smoothed loss is {end_v:.4f}."

    pct_drop = ((start_v - end_v) / start_v * 100.0) if start_v > 1e-9 else 0.0
    tail = smoothed[len(smoothed) // 2 :]
    slope, t_stat = _ols_slope_tstat(tail)

    if len(vals) >= 2:
        v_min = min(vals)
        v_last = vals[-1]
        if v_last > v_min * 1.10 and vals.index(v_min) < len(vals) - 1:
            return (
                f"Smoothed training loss fell {max(0.0, pct_drop):.0f}%, but held-out validation loss rose "
                f"({v_min:.4f} → {v_last:.4f}) — earlier checkpoint likely generalizes better."
            )
        return (
            f"Smoothed loss fell {max(0.0, pct_drop):.0f}% ({start_v:.3f} → {end_v:.3f}) "
            f"and held-out validation loss is steady/improving ({v_last:.4f})."
        )

    if pct_drop >= 10.0 and not (slope > 0 and t_stat > 2.8):
        trend = "and is still improving" if slope < 0 else "and has leveled off cleanly"
        return f"Your smoothed loss fell {pct_drop:.0f}% ({start_v:.3f} → {end_v:.3f}) {trend}."
    if slope > 0 and t_stat > 2.8 and end_v > min(smoothed) * 1.15:
        return f"Smoothed loss drifted upward late in the run ({min(smoothed):.3f} → {end_v:.3f}) — try a lower learning rate."
    return f"Smoothed loss moved from {start_v:.3f} to {end_v:.3f} across {len(raw)} steps."


def analyze_training_advice(
    run_dir_or_file: str | Path | None = None,
    *,
    losses: Optional[Sequence[float]] = None,
    val_losses: Optional[Sequence[float]] = None,
    val_epochs: Optional[Sequence[int]] = None,
    modality: str = "",
    model_family: str = "",
) -> Dict[str, str]:
    """Produce scientifically accurate, noise-resistant training advice labeled 'Measured from your run' vs 'Rule of thumb'.

    Never fires false overfitting warnings from single-step noisy min vs final loss (which falsely triggers on 94-100%
    of healthy noisy diffusion runs). Uses held-out validation loss when available, and EMA-smoothed trend + OLS
    drift testing otherwise.
    """
    summary: Dict[str, Any] = {}
    if run_dir_or_file:
        p = Path(run_dir_or_file)
        rdir = p if p.is_dir() else p.parent
        if _is_checkpoint_subdir_name(rdir.name) and (rdir.parent / "training_summary.json").is_file():
            rdir = rdir.parent
        sp = rdir / "training_summary.json"
        if sp.is_file():
            try:
                summary = json.loads(sp.read_text(encoding="utf-8"))
            except Exception:
                summary = {}

    eff_mod = (modality or str(summary.get("modality") or "")).lower()
    eff_fam = (model_family or str(summary.get("model_family") or "")).lower()
    is_voice = eff_mod == Modality.VOICE.value
    is_whisper = eff_fam in (ModelFamily.WHISPER_SMALL.value, ModelFamily.WHISPER_MEDIUM.value)
    is_text = eff_mod == Modality.TEXT.value
    dry_run = bool(summary.get("dry_run", False))

    if dry_run:
        return {
            "status": "info",
            "source_label": "Rule of thumb",
            "headline": "Practice / Dry-Run adapter",
            "advice": "This folder is from Dry-Run mode. Turn off Dry-Run Mode on Step 4 to train real GPU LoRA weights.",
            "takeaway": "Practice Dry-Run completed — ready for a real GPU run.",
        }

    # Resolve loss series and held-out validation points (explicit args win over summary JSON)
    raw_losses: List[float] = [float(x) for x in (losses if losses is not None else (summary.get("loss_history") or ())) if x is not None]
    val_pts_raw = summary.get("val_loss_history") or []
    resolved_val_losses: List[float] = []
    resolved_val_epochs: List[int] = []
    if val_losses is not None:
        resolved_val_losses = [float(x) for x in val_losses if x is not None]
        resolved_val_epochs = [int(e) for e in (val_epochs or range(1, len(resolved_val_losses) + 1))]
    elif isinstance(val_pts_raw, list) and val_pts_raw:
        for item in val_pts_raw:
            if isinstance(item, dict) and item.get("loss") is not None:
                resolved_val_losses.append(float(item["loss"]))
                resolved_val_epochs.append(int(item.get("epoch", len(resolved_val_epochs) + 1)))
            elif isinstance(item, (int, float)):
                resolved_val_losses.append(float(item))
                resolved_val_epochs.append(len(resolved_val_epochs) + 1)

    takeaway = summarize_loss_takeaway(raw_losses, resolved_val_losses)

    # 1. TRUE OVERFITTING CHECK: Held-out validation split (measured directly!)
    if len(resolved_val_losses) >= 2:
        v_min = min(resolved_val_losses)
        v_min_idx = resolved_val_losses.index(v_min)
        v_last = resolved_val_losses[-1]
        best_ep = resolved_val_epochs[v_min_idx] if v_min_idx < len(resolved_val_epochs) else (v_min_idx + 1)

        train_falling = True
        if len(raw_losses) >= 6:
            sm = compute_ema_series(raw_losses, alpha=0.15)
            train_falling = sm[-1] <= sm[0] * 0.98

        if v_min > 0 and v_last > v_min * 1.10 and v_min_idx < len(resolved_val_losses) - 1 and train_falling:
            return {
                "status": "warn",
                "source_label": "Measured from your run",
                "headline": f"Overfitting detected on held-out data (best at Epoch {best_ep})",
                "advice": (
                    f"Held-out validation loss hit its lowest at Epoch {best_ep} ({v_min:.4f}) and rose to {v_last:.4f} "
                    "while training loss kept dropping. Select that earlier checkpoint in Step 5 or retrain with fewer epochs."
                ),
                "takeaway": takeaway,
            }

        return {
            "status": "ok",
            "source_label": "Measured from your run",
            "headline": f"Healthy generalization (Val loss {v_last:.4f} • Best {v_min:.4f} at Ep {best_ep})",
            "advice": (
                "Held-out validation loss stayed steady or improved through the run with no signs of overfitting. "
                "Test your LoRA below — you're in great shape to Export!"
            ),
            "takeaway": takeaway,
        }

    # 2. SMOOTHED TRAINING LOSS TREND (noise-resistant EMA + OLS drift check; never confuses batch noise for overfitting)
    if len(raw_losses) >= 6:
        smoothed = compute_ema_series(raw_losses, alpha=0.15)
        w = max(3, len(smoothed) // 5)
        early_mean = sum(smoothed[:w]) / w
        tail_mean = sum(smoothed[-w:]) / w

        # Check for genuine late upward instability (not noise):
        # Require BOTH a statistically strong positive slope in the second half (t > 3.2)
        # AND the smoothed tail mean rising materially (>20%) above the lowest rolling window.
        half = smoothed[len(smoothed) // 2 :]
        slope, t_stat = _ols_slope_tstat(half)
        win_means = [sum(smoothed[i : i + w]) / w for i in range(0, max(1, len(smoothed) - w + 1))]
        min_win = min(win_means) if win_means else tail_mean
        min_win_idx = win_means.index(min_win) if win_means else 0

        if slope > 0 and t_stat > 3.2 and min_win > 0 and tail_mean > min_win * 1.20 and min_win_idx < len(win_means) - 1:
            return {
                "status": "warn",
                "source_label": "Measured from your run",
                "headline": "Training instability late in the run (smoothed loss rose)",
                "advice": (
                    f"Smoothed training loss rose from {min_win:.4f} to {tail_mean:.4f} late in training. "
                    "That usually means the Learning Rate is slightly too high — try an earlier checkpoint or cut Learning Rate in half."
                ),
                "takeaway": takeaway,
            }

        if early_mean > 0 and (early_mean - tail_mean) / early_mean < 0.05 and len(raw_losses) >= 12:
            return {
                "status": "warn",
                "source_label": "Measured from your run",
                "headline": "Smoothed loss barely changed — model may be undertrained",
                "advice": "Try switching to the Balanced preset, adding a few more epochs, or verifying your dataset captions/transcripts.",
                "takeaway": takeaway,
            }

        if is_voice and not is_whisper:
            return {
                "status": "ok",
                "source_label": "Measured from your run",
                "headline": f"Healthy smoothed trend ({early_mean:.4f} → {tail_mean:.4f})",
                "advice": "Pick a test sentence below and click 'Speak & Compare' to hear your trained voice. Compare checkpoints if you want slightly more or less adaptation.",
                "takeaway": takeaway,
            }
        if is_voice and is_whisper:
            return {
                "status": "ok",
                "source_label": "Measured from your run",
                "headline": f"Healthy smoothed trend ({early_mean:.4f} → {tail_mean:.4f})",
                "advice": "Pick a short .wav recording below and click 'Transcribe & Compare' to check accuracy on your voice or jargon.",
                "takeaway": takeaway,
            }
        if is_text:
            return {
                "status": "ok",
                "source_label": "Measured from your run",
                "headline": f"Healthy smoothed trend ({early_mean:.4f} → {tail_mean:.4f})",
                "advice": "Send a test prompt below to compare Base LLM vs Your LoRA's tone and accuracy, then Export LoRA… for an Ollama Modelfile.",
                "takeaway": takeaway,
            }
        return {
            "status": "ok",
            "source_label": "Measured from your run",
            "headline": f"Healthy smoothed trend ({early_mean:.4f} → {tail_mean:.4f})",
            "advice": "Compare checkpoints at Strength 0.6–1.0 in Base vs LoRA or Epoch Grid mode to confirm visual sharpness on new prompts.",
            "takeaway": takeaway,
        }

    # 3. LEGACY RUNS (only scalar final_loss / best_loss, no history or validation split) — NEVER falsely claim overfitting!
    smoothed_final = summary.get("smoothed_final_loss") or summary.get("final_loss")
    if isinstance(smoothed_final, (int, float)):
        if is_voice and not is_whisper:
            return {
                "status": "ok",
                "source_label": "Rule of thumb",
                "headline": f"Training finished (Smoothed/Final loss {smoothed_final:.4f})",
                "advice": "Single-step loss is noisy, so listen to your voice below across checkpoints to judge real quality.",
                "takeaway": f"Run finished at loss {smoothed_final:.4f} — compare checkpoints below.",
            }
        if is_voice and is_whisper:
            return {
                "status": "ok",
                "source_label": "Rule of thumb",
                "headline": f"Training finished (Loss {smoothed_final:.4f})",
                "advice": "Pick a short .wav recording below to compare Base Whisper vs your fine-tuned LoRA.",
                "takeaway": f"Run finished at loss {smoothed_final:.4f}.",
            }
        if is_text:
            return {
                "status": "ok",
                "source_label": "Rule of thumb",
                "headline": f"Training finished (Loss {smoothed_final:.4f})",
                "advice": "Test brand-new prompts below that weren't in your training file to check generalization.",
                "takeaway": f"Run finished at loss {smoothed_final:.4f}.",
            }
        return {
            "status": "ok",
            "source_label": "Rule of thumb",
            "headline": f"Training finished (Loss {smoothed_final:.4f})",
            "advice": "Compare checkpoints in Epoch Grid mode at Strength 0.6–1.0 — visual tests beat raw single-step loss numbers.",
            "takeaway": f"Run finished at loss {smoothed_final:.4f} — compare checkpoints in Epoch Grid.",
        }

    if is_voice and not is_whisper:
        return {
            "status": "info",
            "source_label": "Rule of thumb",
            "headline": "Ready to listen to your Voice LoRA",
            "advice": "Choose a test sentence below and click 'Speak & Compare' to hear your trained voice right inside LoRA Studio.",
            "takeaway": takeaway,
        }
    if is_voice and is_whisper:
        return {
            "status": "info",
            "source_label": "Rule of thumb",
            "headline": "Ready to test Whisper transcription",
            "advice": "Browse to a short .wav clip below and compare Base Whisper vs your fine-tuned LoRA side-by-side.",
            "takeaway": takeaway,
        }
    if is_text:
        return {
            "status": "info",
            "source_label": "Rule of thumb",
            "headline": "Ready to chat with your Text LoRA",
            "advice": "Type a prompt below to compare Base LLM vs Your LoRA side-by-side.",
            "takeaway": takeaway,
        }
    return {
        "status": "info",
        "source_label": "Rule of thumb",
        "headline": "Ready to evaluate",
        "advice": "Test your LoRA side-by-side against the base model or run an Epoch Grid to find the cleanest checkpoint.",
        "takeaway": takeaway,
    }


def detect_external_lora_dirs() -> List[Dict[str, str]]:
    """Detect common local ComfyUI, Automatic1111, and Forge LoRA directories if installed."""
    home = Path.home()
    candidates = [
        ("ComfyUI", home / "ComfyUI" / "models" / "loras"),
        ("ComfyUI (Desktop)", home / "Documents" / "ComfyUI" / "models" / "loras"),
        ("ComfyUI (C:\\)", Path("C:/ComfyUI/models/loras")),
        ("Automatic1111", home / "stable-diffusion-webui" / "models" / "Lora"),
        ("Forge WebUI", home / "stable-diffusion-webui-forge" / "models" / "Lora"),
        ("Forge WebUI (C:\\)", Path("C:/webui_forge/webui/models/Lora")),
    ]
    found: List[Dict[str, str]] = []
    seen = set()
    for name, path in candidates:
        try:
            if path.is_dir():
                key = str(path.resolve()).lower()
                if key not in seen:
                    seen.add(key)
                    found.append({"tool": name, "path": str(path.resolve())})
        except OSError:
            continue
    return found


def export_lora_package(
    source_path: str | Path,
    dest_dir: str | Path,
    *,
    config: Optional[TrainingConfig] = None,
) -> Dict[str, Any]:
    """Export a trained Image, Text, or Voice LoRA into dest_dir with tool-ready companion files."""
    src = Path(source_path)
    dst = Path(dest_dir)
    if not src.exists():
        raise FileNotFoundError(f"Trained LoRA not found: {src}")
    dst.mkdir(parents=True, exist_ok=True)

    run_dir = src if src.is_dir() else src.parent
    if config is None and (run_dir / "config.json").is_file():
        try:
            config = TrainingConfig.load_json(run_dir / "config.json")
        except Exception:
            config = None

    slug = config.safe_project_slug() if config else src.stem
    modality = config.get_modality() if config else Modality.IMAGE
    model_short = get_model_spec(config.get_model_family()).short_name if config else "LoRA"
    copied: List[str] = []

    if modality == Modality.IMAGE:
        # Copy primary .safetensors directly into target loras folder (ready for ComfyUI / Forge / A1111)
        st_src = src if src.is_file() else next(iter(sorted(run_dir.glob("*.safetensors"))), None)
        if st_src is None or not st_src.is_file():
            raise FileNotFoundError(f"No .safetensors weight file found in {run_dir}")
        out_weights = dst / f"{slug}.safetensors"
        shutil.copy2(st_src, out_weights)
        copied.append(str(out_weights))

        tw = (config.trigger_word if config else "") or "ohwx_subject"
        guide = dst / f"{slug}_USAGE.txt"
        guide.write_text(
            f"LoRA Studio Export — {slug}\n"
            f"Base Model: {model_short} ({config.base_model if config else ''})\n"
            f"Trigger Word: {tw}\n"
            f"Recommended Strength: 0.70 - 0.95\n\n"
            f"ComfyUI: Load via 'Load LoRA' node and include '{tw}' in your prompt.\n"
            f"A1111 / Forge: Use <lora:{slug}:0.85> {tw}, ...\n",
            encoding="utf-8",
        )
        copied.append(str(guide))
        return {"modality": modality.value, "primary_output": str(out_weights), "files": copied}

    # Text or Voice PEFT adapter folder export
    export_folder = dst / slug
    export_folder.mkdir(parents=True, exist_ok=True)
    for item in run_dir.iterdir():
        if item.is_file() and item.name not in {"training_summary.json"}:
            shutil.copy2(item, export_folder / item.name)
            copied.append(str(export_folder / item.name))

    if modality == Modality.TEXT:
        sys_prompt = (config.system_prompt if config else "") or "You are a helpful assistant."
        base_id = config.base_model if config else "Qwen/Qwen2.5-3B-Instruct"
        ollama_base = "qwen2.5:7b" if "7B" in base_id else ("llama3.2:3b" if "Llama" in base_id else "qwen2.5:3b")
        modelfile = export_folder / "Modelfile"
        modelfile.write_text(
            f"# Generated by LoRA Studio — use with: ollama create {slug} -f Modelfile\n"
            f"FROM {ollama_base}\n"
            f"ADAPTER .\n"
            f'SYSTEM """{sys_prompt}"""\n',
            encoding="utf-8",
        )
        copied.append(str(modelfile))

        card = export_folder / "README_MODEL_CARD.md"
        card.write_text(
            f"# {slug} (Text / LLM LoRA)\n\n"
            f"- **Base Model:** `{base_id}`\n"
            f"- **System Prompt:** `{sys_prompt}`\n\n"
            f"## Load with Transformers + PEFT\n"
            f"```python\n"
            f"from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            f"from peft import PeftModel\n\n"
            f'base = AutoModelForCausalLM.from_pretrained("{base_id}", device_map="auto")\n'
            f'model = PeftModel.from_pretrained(base, r"{export_folder}")\n'
            f'tok = AutoTokenizer.from_pretrained(r"{export_folder}")\n'
            f"```\n",
            encoding="utf-8",
        )
        copied.append(str(card))
    else:
        fam = config.get_model_family() if config is not None else ModelFamily.SPEECHT5_TTS
        base_id = config.base_model if config else "microsoft/speecht5_tts"
        script = export_folder / "use_my_voice.py"
        if fam == ModelFamily.VOXCPM2:
            script.write_text(
                f'"""Quick-start script to speak with your 48 kHz VoxCPM2 Voice LoRA ({slug})."""\n\n'
                f"import json\n"
                f"from pathlib import Path\n"
                f"import soundfile as sf\n"
                f"from voxcpm import VoxCPM\n"
                f"from voxcpm.model.voxcpm2 import LoRAConfig\n\n"
                f"ADAPTER_DIR = Path(__file__).parent\n"
                f'meta_path = ADAPTER_DIR / "lora_config.json"\n'
                f"meta = json.loads(meta_path.read_text(encoding='utf-8')) if meta_path.is_file() else {{}}\n"
                f'lc = meta.get("lora_config", {{"enable_lm": True, "enable_dit": True, "r": 32, "alpha": 32}})\n'
                f"lora_cfg = LoRAConfig(**lc)\n"
                f"model = VoxCPM.from_pretrained(\n"
                f'    "{base_id}",\n'
                f"    load_denoiser=False,\n"
                f"    optimize=False,\n"
                f"    lora_config=lora_cfg,\n"
                f"    lora_weights_path=str(ADAPTER_DIR),\n"
                f")\n"
                f'wav = model.generate(text="Hello! This is my custom 48 kHz VoxCPM2 studio voice.", cfg_value=2.0, inference_timesteps=10)\n'
                f'sf.write("sample_output_48k.wav", wav, model.tts_model.sample_rate)\n'
                f'print(f"Saved sample_output_48k.wav ({{model.tts_model.sample_rate}} Hz)")\n',
                encoding="utf-8",
            )
        elif fam == ModelFamily.ORPHEUS_3B:
            speaker_lbl = (config.speaker_name if config else "") or slug
            script.write_text(
                f'"""Quick-start script to speak with your 24 kHz Orpheus 3B Voice LoRA ({slug})."""\n\n'
                f"from pathlib import Path\n"
                f"import soundfile as sf\n"
                f"import torch\n"
                f"from peft import PeftModel\n"
                f"from snac import SNAC\n"
                f"from transformers import AutoModelForCausalLM, AutoTokenizer\n"
                f"from lora_studio.core.orpheus_codec import (\n"
                f"    ORPHEUS_END_OF_SPEECH, ORPHEUS_PAD_TOKEN, ORPHEUS_SAMPLE_RATE, ORPHEUS_SNAC_REPO,\n"
                f"    build_orpheus_inference_prompt, decode_orpheus_tokens_to_waveform, format_orpheus_prompt_text,\n"
                f")\n\n"
                f"ADAPTER_DIR = Path(__file__).parent\n"
                f'device = "cuda" if torch.cuda.is_available() else "cpu"\n'
                f'tokenizer = AutoTokenizer.from_pretrained("{base_id}")\n'
                f'base = AutoModelForCausalLM.from_pretrained("{base_id}", torch_dtype=torch.bfloat16).to(device)\n'
                f"model = PeftModel.from_pretrained(base, ADAPTER_DIR).to(device)\n"
                f"snac = SNAC.from_pretrained(ORPHEUS_SNAC_REPO).eval().to(device)\n"
                f'prompt_str = format_orpheus_prompt_text("Hello! This is my custom 24 kHz studio voice.", "{speaker_lbl}")\n'
                f"prompt_ids = build_orpheus_inference_prompt(tokenizer(prompt_str, add_special_tokens=False).input_ids)\n"
                f"inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)\n"
                f"with torch.no_grad():\n"
                f"    out = model.generate(\n"
                f"        input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=1600,\n"
                f"        do_sample=True, temperature=0.6, top_p=0.95, repetition_penalty=1.1,\n"
                f"        eos_token_id=ORPHEUS_END_OF_SPEECH, pad_token_id=ORPHEUS_PAD_TOKEN,\n"
                f"    )\n"
                f"wav = decode_orpheus_tokens_to_waveform(out[0][len(prompt_ids):].cpu().tolist(), snac, device)\n"
                f'sf.write("sample_output_24k.wav", wav, ORPHEUS_SAMPLE_RATE)\n'
                f'print("Saved sample_output_24k.wav")\n',
                encoding="utf-8",
            )
        elif fam == ModelFamily.SPEECHT5_TTS:
            script.write_text(
                f'"""Quick-start script to speak with your trained SpeechT5 LoRA ({slug})."""\n\n'
                f"import soundfile as sf\n"
                f"import torch\n"
                f"from pathlib import Path\n"
                f"from peft import PeftModel\n"
                f"from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor\n\n"
                f'ADAPTER_DIR = Path(__file__).parent\n'
                f'processor = SpeechT5Processor.from_pretrained(ADAPTER_DIR)\n'
                f'base = SpeechT5ForTextToSpeech.from_pretrained("{base_id}")\n'
                f'model = PeftModel.from_pretrained(base, ADAPTER_DIR)\n'
                f'vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan")\n'
                f'speaker = torch.load(ADAPTER_DIR / "speaker_embedding.pt", map_location="cpu")\n'
                f'inputs = processor(text="Hello from my custom LoRA Studio voice!", return_tensors="pt")\n'
                f"with torch.no_grad():\n"
                f"    speech = model.generate_speech(inputs['input_ids'], speaker, vocoder=vocoder)\n"
                f'sf.write("sample_output.wav", speech.numpy(), 16000)\n'
                f'print("Saved sample_output.wav")\n',
                encoding="utf-8",
            )
        else:
            lang = (config.whisper_language if config else "en") or "en"
            script.write_text(
                f'"""Quick-start script to transcribe audio with your Whisper LoRA ({slug})."""\n\n'
                f"import sys\n"
                f"import soundfile as sf\n"
                f"from pathlib import Path\n"
                f"from peft import PeftModel\n"
                f"from transformers import WhisperForConditionalGeneration, WhisperProcessor\n\n"
                f'ADAPTER_DIR = Path(__file__).parent\n'
                f'wav_path = sys.argv[1] if len(sys.argv) > 1 else "test.wav"\n'
                f"audio, sr = sf.read(wav_path)\n"
                f"processor = WhisperProcessor.from_pretrained(ADAPTER_DIR)\n"
                f'base = WhisperForConditionalGeneration.from_pretrained("{base_id}")\n'
                f"model = PeftModel.from_pretrained(base, ADAPTER_DIR)\n"
                f"feats = processor(audio, sampling_rate=sr, return_tensors='pt').input_features\n"
                f'ids = model.generate(feats, language="{lang}", task="transcribe")\n'
                f'print(processor.batch_decode(ids, skip_special_tokens=True)[0])\n',
                encoding="utf-8",
            )
        copied.append(str(script))

    return {"modality": modality.value, "primary_output": str(export_folder), "files": copied}
