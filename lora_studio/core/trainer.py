"""Multi-modal LoRA training engine for Image (SD1.5/SDXL/Flux), Text (LLM/QLoRA), and Voice (Whisper/SpeechT5)."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import random
import re
import shutil
import struct
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageOps

from lora_studio.core.config import TrainingConfig
from lora_studio.core.dataset import scan_dataset
from lora_studio.core.orpheus_codec import (
    ORPHEUS_END_OF_AI,
    ORPHEUS_END_OF_SPEECH,
    ORPHEUS_PAD_TOKEN,
    ORPHEUS_SAMPLE_RATE,
    ORPHEUS_SNAC_REPO,
    ORPHEUS_TOKENS_PER_FRAME,
    build_orpheus_training_sequence,
    encode_waveform_to_orpheus_tokens,
    format_orpheus_prompt_text,
    normalize_text_for_speecht5,
)
from lora_studio.core.presets import Modality, ModelFamily, get_model_spec
from lora_studio.core.safe_io import atomic_write_json, atomic_write_text
from lora_studio.core.text_dataset import TextExample, scan_text_dataset
from lora_studio.core.voice_dataset import scan_voice_dataset

EVENT_PREFIX = "__LORA_EVENT__:"
_ACTIVE_RUN_LOG: Optional[List[str]] = None


def start_run_log() -> List[str]:
    """Start capturing formatted timestamped run log lines for the current training run."""
    global _ACTIVE_RUN_LOG
    _ACTIVE_RUN_LOG = []
    return _ACTIVE_RUN_LOG


def get_active_run_log() -> List[str]:
    return list(_ACTIVE_RUN_LOG) if _ACTIVE_RUN_LOG is not None else []


def stop_run_log() -> List[str]:
    global _ACTIVE_RUN_LOG
    lines = list(_ACTIVE_RUN_LOG) if _ACTIVE_RUN_LOG is not None else []
    _ACTIVE_RUN_LOG = None
    return lines


def _record_event_to_run_log(event_type: str, payload: Dict[str, Any]) -> None:
    """Record every structured training event into the in-memory run log for training_log.txt & Lab Notebook."""
    if _ACTIVE_RUN_LOG is None:
        return
    ts = datetime.now().strftime("%H:%M:%S")
    if event_type == "stage":
        _ACTIVE_RUN_LOG.append(f"[{ts}] [Stage] {payload.get('stage', '')}")
    elif event_type == "log":
        _ACTIVE_RUN_LOG.append(f"[{ts}] [Info] {payload.get('message', '')}")
    elif event_type == "progress":
        step = payload.get("step", 0)
        tot = payload.get("total_steps", 0)
        ep = payload.get("epoch", 0)
        tot_ep = payload.get("total_epochs", 0)
        loss = float(payload.get("loss", 0.0))
        sm = float(payload.get("smoothed_loss", loss))
        lr = float(payload.get("lr", 0.0))
        _ACTIVE_RUN_LOG.append(
            f"[{ts}] Step {step}/{tot} (Epoch {ep}/{tot_ep}) | loss={loss:.4f} (trend {sm:.4f}) | lr={lr:.2e}"
        )
    elif event_type == "metrics":
        step = payload.get("step", 0)
        gn = float(payload.get("grad_norm", 0.0))
        clipped = bool(payload.get("clipped", False))
        vram = float(payload.get("vram_gb", 0.0))
        suffix = f" | grad_norm={gn:.4f}" + (" [CLIPPED]" if clipped else "")
        if vram > 0:
            suffix += f" | vram={vram:.2f}GB"
        if _ACTIVE_RUN_LOG and f"Step {step}/" in _ACTIVE_RUN_LOG[-1] and "grad_norm=" not in _ACTIVE_RUN_LOG[-1]:
            _ACTIVE_RUN_LOG[-1] += suffix
        else:
            _ACTIVE_RUN_LOG.append(f"[{ts}] [Metrics] Step {step}{suffix}")
    elif event_type == "val_metrics":
        ep = payload.get("epoch", 0)
        step = payload.get("step", 0)
        vl = float(payload.get("val_loss", 0.0))
        _ACTIVE_RUN_LOG.append(f"[{ts}] [Validation] Epoch {ep} (Step {step}) | held-out val_loss={vl:.4f}")
    elif event_type == "checkpoint":
        _ACTIVE_RUN_LOG.append(f"[{ts}] [Checkpoint Saved] Epoch {payload.get('epoch', '?')} -> {payload.get('path', '')}")
    elif event_type == "sample":
        _ACTIVE_RUN_LOG.append(f"[{ts}] [Sample Preview] Epoch {payload.get('epoch', '?')} -> {payload.get('path', '')}")
    elif event_type == "completed":
        _ACTIVE_RUN_LOG.append(f"[{ts}] [Completed] Saved to: {payload.get('output_file') or payload.get('output_dir', '')}")
    elif event_type == "cancelled":
        _ACTIVE_RUN_LOG.append(f"[{ts}] [Stopped] {payload.get('message', '')}")
    elif event_type == "error":
        _ACTIVE_RUN_LOG.append(f"[{ts}] [Error] {payload.get('message', '')}")


def emit_event(event_type: str, **payload: Any) -> None:
    """Emit a single structured JSON event line to stdout for the GUI."""
    _record_event_to_run_log(event_type, payload)
    record = {
        "event": event_type,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        **payload,
    }
    sys.stdout.write(f"{EVENT_PREFIX}{json.dumps(record)}\n")
    sys.stdout.flush()


def parse_event_line(line: str) -> Optional[Dict[str, Any]]:
    """Parse a structured event line emitted by the trainer subprocess."""
    stripped = line.strip()
    if not stripped.startswith(EVENT_PREFIX):
        return None
    raw = stripped[len(EVENT_PREFIX):]
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def _flag_set(flag: Optional[Path]) -> bool:
    return bool(flag and flag.exists())


def split_train_val(items: List[Any], val_ratio: float = 0.10, seed: int = 42) -> Tuple[List[Any], List[Any]]:
    """Deterministically hold back ~10% of items for validation when dataset has >= 8 items."""
    if len(items) < 8:
        return list(items), []
    n_val = max(1, min(len(items) // 5, int(round(len(items) * val_ratio))))
    indices = list(range(len(items)))
    random.Random(seed).shuffle(indices)
    val_set = set(indices[:n_val])
    train_items = [item for i, item in enumerate(items) if i not in val_set]
    val_items = [item for i, item in enumerate(items) if i in val_set]
    return train_items, val_items


def extract_run_stamp(out_dir: Path) -> str:
    """Extract YYYYMMDD_HHMMSS stamp from a run folder name (e.g. run_20261213_121924 -> 20261213_121924)."""
    name = out_dir.name.strip()
    if name.lower().startswith("run_") and len(name) > 4:
        return name[4:]
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def format_checkpoint_dir_name(config: TrainingConfig, out_dir: Path, epoch: int) -> str:
    """Return a globally unmistakable epoch checkpoint folder name: <slug>_<model_family>_<run_stamp>_ep<NN>."""
    slug = config.safe_project_slug()
    fam = str(config.model_family or "lora").strip().lower()
    stamp = extract_run_stamp(out_dir)
    return f"{slug}_{fam}_{stamp}_ep{int(epoch):02d}"


def parse_checkpoint_epoch_from_name(name: str) -> Optional[int]:
    """Parse epoch number from either unique (<slug>_<model>_<stamp>_ep04) or legacy (checkpoint_epoch_04) folder names."""
    if not name or name.startswith("BEST_"):
        return None
    m_legacy = re.match(r"^checkpoint[-_]epoch[-_](\d+)$", name, re.IGNORECASE)
    if m_legacy:
        return int(m_legacy.group(1))
    m_unique = re.match(r"^.+_ep(\d+)$", name, re.IGNORECASE)
    if m_unique:
        return int(m_unique.group(1))
    return None


def compute_epoch_summary(
    loss_history: Sequence[float],
    step_epochs: Sequence[int],
    val_loss_history: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Aggregate per-epoch average training loss paired with held-out validation loss (for Epoch Summary chart)."""
    by_ep: Dict[int, List[float]] = {}
    for loss_val, ep in zip(loss_history, step_epochs):
        try:
            lv = float(loss_val)
            ep_i = int(ep)
        except Exception:
            continue
        if math.isfinite(lv) and ep_i >= 1:
            by_ep.setdefault(ep_i, []).append(lv)

    val_by_ep: Dict[int, float] = {}
    for vp in val_loss_history:
        if isinstance(vp, dict) and vp.get("loss") is not None and vp.get("epoch") is not None:
            try:
                val_by_ep[int(vp["epoch"])] = round(float(vp["loss"]), 5)
            except Exception:
                continue

    all_epochs = sorted(set(by_ep.keys()) | set(val_by_ep.keys()))
    rows: List[Dict[str, Any]] = []
    for ep in all_epochs:
        vals = by_ep.get(ep, [])
        avg_train = round(sum(vals) / len(vals), 5) if vals else None
        rows.append(
            {
                "epoch": ep,
                "train_loss": avg_train,
                "val_loss": val_by_ep.get(ep),
                "steps": len(vals),
            }
        )
    return rows


_NON_ADAPTER_TOP_FILES = {
    "config.json",
    "training_summary.json",
    "training_log.txt",
    "lab_notebook.html",
    "lab_notebook.md",
}


def select_and_export_best_checkpoint(
    out_dir: Path,
    config: TrainingConfig,
    summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Identify the Best Overall Checkpoint (lowest val_loss, or lowest smoothed train loss) and copy it to BEST_.../."""
    val_hist = [
        v for v in (summary.get("val_loss_history") or [])
        if isinstance(v, dict) and v.get("loss") is not None and math.isfinite(float(v["loss"]))
    ]
    smoothed = [float(x) for x in (summary.get("smoothed_loss_history") or []) if x is not None and math.isfinite(float(x))]
    step_epochs = [int(e) for e in (summary.get("step_epochs") or []) if e is not None]
    total_epochs = max(1, int(config.epochs or 1))

    best_epoch: int = total_epochs
    best_val_loss: Optional[float] = None
    best_metric_value: Optional[float] = None
    best_metric_source: str = "smoothed_loss"

    if val_hist:
        win = min(val_hist, key=lambda v: (float(v["loss"]), int(v.get("epoch", total_epochs))))
        best_epoch = int(win.get("epoch", total_epochs))
        best_val_loss = round(float(win["loss"]), 5)
        best_metric_value = best_val_loss
        best_metric_source = "val_loss"
    elif smoothed and len(step_epochs) == len(smoothed):
        # Pick epoch whose final smoothed loss was lowest
        ep_last_sm: Dict[int, float] = {}
        for ep_i, sm_v in zip(step_epochs, smoothed):
            ep_last_sm[ep_i] = sm_v
        if ep_last_sm:
            best_epoch = min(ep_last_sm.keys(), key=lambda e: ep_last_sm[e])
            best_metric_value = round(ep_last_sm[best_epoch], 5)
    elif smoothed:
        best_metric_value = round(min(smoothed), 5)
    elif isinstance(summary.get("best_loss"), (int, float)):
        best_metric_value = round(float(summary["best_loss"]), 5)

    # Locate the saved checkpoint matching best_epoch (prefer intermediate folder if best_epoch < total_epochs)
    source_path: Path = out_dir
    ckpt_candidates: List[Path] = []
    for raw_c in (summary.get("checkpoints") or []):
        cp = Path(str(raw_c))
        if cp.exists():
            ckpt_candidates.append(cp)
    if out_dir.is_dir():
        for child in sorted(out_dir.iterdir()):
            if child.is_dir() and parse_checkpoint_epoch_from_name(child.name) is not None and child not in ckpt_candidates:
                ckpt_candidates.append(child)

    matched_ckpt: Optional[Path] = None
    if best_epoch < total_epochs:
        for cand in ckpt_candidates:
            ep_num = parse_checkpoint_epoch_from_name(cand.name)
            if ep_num == best_epoch:
                matched_ckpt = cand
                break
    if matched_ckpt is not None:
        source_path = matched_ckpt
    elif config.get_modality() == Modality.IMAGE and not summary.get("dry_run", False):
        friendly = out_dir / f"{config.safe_project_slug()}.safetensors"
        if friendly.is_file():
            source_path = friendly

    score_tag = (
        f"val{best_val_loss:.4f}"
        if best_val_loss is not None
        else (f"loss{best_metric_value:.4f}" if best_metric_value is not None else "best")
    )
    slug = config.safe_project_slug()
    fam = str(config.model_family or "lora").strip().lower()
    stamp = extract_run_stamp(out_dir)
    best_dir_name = f"BEST_{slug}_{fam}_{stamp}_ep{best_epoch:02d}_{score_tag}"
    best_dir = out_dir / best_dir_name
    best_dir.mkdir(parents=True, exist_ok=True)

    # Copy ONLY the winning adapter's files (never recurse into sibling checkpoints / samples / BEST_ folders)
    try:
        if source_path.is_file():
            shutil.copy2(source_path, best_dir / source_path.name)
        elif source_path.is_dir():
            for item in source_path.iterdir():
                if not item.is_file():
                    continue
                if source_path == out_dir and item.name in _NON_ADAPTER_TOP_FILES:
                    continue
                shutil.copy2(item, best_dir / item.name)
    except Exception as exc:
        emit_event("log", message=f"Note: Best checkpoint copy partial ({exc}).")

    atomic_write_json(
        best_dir / "BEST_INFO.json",
        {
            "project_name": config.project_name,
            "model_family": config.model_family,
            "run_dir": str(out_dir),
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_metric_value": best_metric_value,
            "best_metric_source": best_metric_source,
            "source_checkpoint": str(source_path),
        },
        indent=2,
        keep_backup=False,
    )

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_metric_source": best_metric_source,
        "best_checkpoint_path": str(source_path),
        "best_checkpoint_export": str(best_dir),
    }


def _save_run_metadata(
    out_dir: Path,
    config: TrainingConfig,
    summary_extra: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")
    summary: Dict[str, Any] = {
        "schema_version": 1,
        "project_name": config.project_name,
        "modality": config.modality,
        "model_family": config.model_family,
        "preset": config.preset,
        "base_model": config.base_model,
        "trigger_word": config.trigger_word if config.get_modality() == Modality.IMAGE else "",
        "epochs": config.epochs,
        "max_grad_norm": float(config.max_grad_norm),
        "completed_at": datetime.now(timezone.utc).isoformat(),
        **summary_extra,
    }

    # Compute per-epoch Train vs. Val summary table when step_epochs is present
    if "epoch_summary" not in summary:
        summary["epoch_summary"] = compute_epoch_summary(
            summary.get("loss_history") or [],
            summary.get("step_epochs") or [],
            summary.get("val_loss_history") or [],
        )

    # Identify and export the Best Overall Checkpoint into a clearly named BEST_... folder
    try:
        best_info = select_and_export_best_checkpoint(out_dir, config, summary)
        summary.update(best_info)
        b_ep = best_info.get("best_epoch")
        b_val = best_info.get("best_val_loss")
        b_exp = Path(str(best_info.get("best_checkpoint_export") or "")).name
        score_desc = f"val_loss={b_val:.4f}" if isinstance(b_val, (int, float)) else "lowest smoothed loss"
        emit_event(
            "log",
            message=f"Best Overall Checkpoint: Epoch {b_ep} ({score_desc}) -> {b_exp}",
        )
    except Exception as exc:
        emit_event("log", message=f"Note: Best checkpoint export skipped ({exc}).")

    # Persist full historical timestamped training log to training_log.txt
    log_lines = get_active_run_log()
    if not log_lines:
        ts = datetime.now().strftime("%H:%M:%S")
        log_lines = [
            f"[{ts}] [Info] {config.project_name} ({config.model_family}) finished in {summary.get('elapsed_seconds', 0)}s."
        ]
    log_path = out_dir / "training_log.txt"
    try:
        atomic_write_text(log_path, "\n".join(log_lines) + "\n")
        summary["training_log_file"] = str(log_path)
        summary["training_log_lines"] = len(log_lines)
    except Exception as exc:
        emit_event("log", message=f"Note: training_log.txt write skipped ({exc}).")

    try:
        from lora_studio.core.lab_notebook import generate_lab_notebook

        nb_html, nb_md = generate_lab_notebook(out_dir, config, summary, log_lines=log_lines)
        summary["lab_notebook_html"] = str(nb_html)
        summary["lab_notebook_md"] = str(nb_md)
    except Exception as exc:
        emit_event("log", message=f"Note: Lab Notebook generation skipped ({exc}).")

    atomic_write_json(out_dir / "training_summary.json", summary, indent=2, keep_backup=False)

    # Track best checkpoint per project+model in parent project.json (for real non-dry-run runs)
    if not bool(summary.get("dry_run", False)):
        try:
            from lora_studio.core.project_state import record_best_checkpoint_in_project_file

            record_best_checkpoint_in_project_file(
                out_dir.parent,
                model_family=config.model_family,
                run_dir=out_dir,
                best_epoch=summary.get("best_epoch"),
                best_val_loss=summary.get("best_val_loss"),
                best_loss=summary.get("best_loss"),
                best_checkpoint_path=str(summary.get("best_checkpoint_path") or ""),
                best_checkpoint_export=str(summary.get("best_checkpoint_export") or ""),
            )
        except Exception:
            pass


def _scan_voice_with_config_filters(config: TrainingConfig, *, max_audio_seconds: Optional[int] = None):
    return scan_voice_dataset(
        config.dataset_dir,
        target_sample_rate=config.sample_rate,
        max_audio_seconds=max_audio_seconds if max_audio_seconds is not None else config.max_audio_seconds,
        model_family=config.model_family,
        expressive_tag_filter=config.voice_expressive_tag_filter,
        min_sample_rate=config.voice_min_sample_rate,
        excluded_categories=config.voice_excluded_categories,
        excluded_clips=config.voice_excluded_clips,
        extra_folders=config.extra_voice_dataset_dirs,
        disabled_folders=config.disabled_voice_dataset_dirs,
    )


def _count_dataset_items(config: TrainingConfig) -> Tuple[int, str]:
    modality = config.get_modality()
    if modality == Modality.IMAGE:
        ds = scan_dataset(config.dataset_dir, target_resolution=config.resolution, trigger_word=config.trigger_word)
        return ds.image_count, f"{ds.image_count} image(s) ({ds.captioned_count} captioned)"
    if modality == Modality.TEXT:
        ds = scan_text_dataset(config.dataset_dir, max_seq_length=config.max_seq_length)
        return ds.example_count, f"{ds.example_count} text example(s) (~{ds.avg_tokens} avg tokens)"
    ds = _scan_voice_with_config_filters(config)
    excl_note = f", {ds.clip_count - ds.active_clip_count} filtered out" if ds.active_clip_count < ds.clip_count else ""
    folder_note = f" across {ds.enabled_folder_count} folders" if ds.enabled_folder_count > 1 else ""
    return (
        ds.active_clip_count,
        f"{ds.active_clip_count} audio clip(s){folder_note} ({ds.active_transcribed_count} transcribed, {ds.active_duration_sec:.1f}s{excl_note})",
    )


def extract_diffusers_lora_state_dict(model: Any) -> Dict[str, Any]:
    """Extract PEFT LoRA weights and convert keys to Diffusers/ComfyUI/A1111 format (no `.default.`)."""
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    peft_state = get_peft_model_state_dict(model)
    return convert_state_dict_to_diffusers(peft_state)


def encode_multiturn_example(
    tokenizer: Any,
    messages: List[Dict[str, str]],
    max_seq_length: int,
) -> Optional[Dict[str, List[int]]]:
    """Tokenize single- or multi-turn chats masking every non-assistant token with -100.

    Returns None if no assistant target tokens remain within `max_seq_length` (drops overlong prompts).
    """
    use_chat_tpl = hasattr(tokenizer, "apply_chat_template") and bool(getattr(tokenizer, "chat_template", None))
    eos = getattr(tokenizer, "eos_token", "") or ""

    def _render_prefix(turns: List[Dict[str, str]], add_gen_prompt: bool) -> str:
        if use_chat_tpl:
            return tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=add_gen_prompt)
        parts: List[str] = []
        for msg in turns:
            role = msg["role"].capitalize()
            parts.append(f"{role}: {msg['content']}")
        rendered = "\n".join(parts)
        if add_gen_prompt:
            return f"{rendered}\nAssistant: " if rendered else "Assistant: "
        return f"{rendered}{eos}"

    full_text = _render_prefix(messages, add_gen_prompt=False)
    full_ids: List[int] = list(tokenizer(full_text, add_special_tokens=False).input_ids)
    if len(full_ids) > max_seq_length:
        full_ids = full_ids[:max_seq_length]

    if len(full_ids) < 2:
        return None

    labels = [-100] * len(full_ids)
    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        before_str = _render_prefix(messages[:idx], add_gen_prompt=True)
        after_str = _render_prefix(messages[: idx + 1], add_gen_prompt=False)
        start = len(tokenizer(before_str, add_special_tokens=False).input_ids)
        end = len(tokenizer(after_str, add_special_tokens=False).input_ids)
        if start >= len(full_ids):
            break
        clamped_end = min(end, len(full_ids))
        for pos in range(start, clamped_end):
            labels[pos] = full_ids[pos]

    # Drop overlong examples where no real assistant tokens fit inside the window
    supervised = sum(1 for tok in labels if tok != -100)
    if supervised < 2:
        return None

    return {"input_ids": full_ids, "labels": labels}


# =============================================================================
# SHARED UNIFIED TRAINING LOOP
# =============================================================================

def effective_warmup_steps(requested_warmup: int, total_steps: int) -> int:
    """Cap LR warmup at ~10% of total optimizer steps so short runs never spend most of training in warmup."""
    req = max(0, int(requested_warmup or 0))
    if req == 0 or total_steps <= 0:
        return 0
    return min(req, max(1, int(round(0.10 * total_steps))))


def _build_lr_lambda(scheduler_name: str, warmup_steps: int, total_steps: int) -> Callable[[int], float]:
    warmup = max(0, warmup_steps)
    total = max(1, total_steps)

    def lr_lambda(current_step: int) -> float:
        if warmup > 0 and current_step < warmup:
            return float(current_step + 1) / float(max(1, warmup))
        if scheduler_name in ("constant", "constant_with_warmup"):
            return 1.0
        progress = min(1.0, max(0.0, float(current_step - warmup) / float(max(1, total - warmup))))
        if scheduler_name == "linear":
            return max(0.05, 1.0 - progress)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return lr_lambda


def prepare_whisper_labels(token_ids: List[int], decoder_start_token_id: Optional[int]) -> List[int]:
    """Strip duplicate leading <|startoftranscript|> BOS token per Hugging Face Whisper fine-tuning spec."""
    if decoder_start_token_id is not None and token_ids and token_ids[0] == decoder_start_token_id:
        return list(token_ids[1:])
    return list(token_ids)


def resolve_cuda_precision_name(requested_precision: str, cuda_available: bool, bf16_supported: bool) -> str:
    """Resolve effective precision; falls back bf16 -> fp16 (with GradScaler) on older GPUs (e.g. RTX 20-series)."""
    if not cuda_available:
        return "fp32"
    if requested_precision == "bf16":
        return "bf16" if bf16_supported else "fp16"
    if requested_precision == "fp16":
        return "fp16"
    return "fp32"


def _select_device_and_dtype(config: TrainingConfig):
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        emit_event(
            "log",
            message=(
                "Warning: CUDA GPU not active in PyTorch — falling back to CPU. "
                "Install the CUDA build of PyTorch for fast GPU training."
            ),
        )

    bf16_ok = device.type == "cuda" and torch.cuda.is_bf16_supported()
    resolved = resolve_cuda_precision_name(config.mixed_precision, device.type == "cuda", bf16_ok)
    if config.mixed_precision == "bf16" and resolved == "fp16":
        emit_event(
            "log",
            message="GPU does not support bf16 (e.g. RTX 20-series) — automatically using fp16 with GradScaler to save VRAM.",
        )

    weight_dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[resolved]

    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    return device, weight_dtype


def _run_training_loop(
    *,
    config: TrainingConfig,
    out_dir: Path,
    dataloader: Any,
    trainable_params: List[Any],
    forward_step: Callable[[Any], Any],
    save_fn: Callable[[Path], None],
    use_grad_scaler: bool,
    cancel_flag: Optional[Path] = None,
    save_cancel_flag: Optional[Path] = None,
    sample_fn: Optional[Callable[[Path, int], None]] = None,
    val_fn: Optional[Callable[[int], Optional[float]]] = None,
    run_metrics: Optional[Dict[str, Any]] = None,
) -> Tuple[str, int, float, Optional[float], float, List[str]]:
    """Shared gradient-accumulation loop for Image, Text, and Voice LoRA training.

    Returns (status: 'completed'|'cancelled'|'saved_and_stopped', global_step, final_loss, best_loss, elapsed_seconds, checkpoints).
    Populates `run_metrics` (when provided) with full smoothed/raw loss, validation, and gradient histories.
    """
    import torch

    steps_per_epoch = max(1, math.ceil(len(dataloader) / max(1, config.gradient_accumulation_steps)))
    total_steps = steps_per_epoch * config.epochs
    eff_warmup = effective_warmup_steps(config.lr_warmup_steps, total_steps)
    if eff_warmup < config.lr_warmup_steps:
        emit_event(
            "log",
            message=f"Capped LR warmup from {config.lr_warmup_steps} → {eff_warmup} step(s) (~10% of {total_steps} total steps).",
        )

    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=1e-2)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_build_lr_lambda(config.lr_scheduler, eff_warmup, total_steps),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    global_step = 0
    accum_loss = 0.0
    accum_count = 0
    checkpoints: List[str] = []
    final_loss = 0.0
    best_loss: Optional[float] = None
    ema_loss: Optional[float] = None
    ema_alpha = 0.15
    loss_history: List[float] = []
    smoothed_history: List[float] = []
    lr_history: List[float] = []
    step_epochs: List[int] = []
    grad_norm_history: List[float] = []
    val_loss_history: List[Dict[str, Any]] = []
    clip_count = 0
    peak_vram_gb = 0.0
    gpu_total_gb: Optional[float] = None
    gpu_name = ""
    if torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(0)
            gpu_total_gb = round(props.total_memory / (1024.0**3), 2)
            gpu_name = str(props.name or "")
        except Exception:
            pass
    start_time = time.monotonic()

    def _flush_metrics() -> None:
        if run_metrics is None:
            return
        run_metrics.clear()
        run_metrics.update(
            {
                "loss_history": [round(x, 5) for x in loss_history],
                "smoothed_loss_history": [round(x, 5) for x in smoothed_history],
                "lr_history": [float(f"{x:.6e}") for x in lr_history],
                "step_epochs": list(step_epochs),
                "smoothed_final_loss": round(smoothed_history[-1], 5) if smoothed_history else None,
                "smoothed_best_loss": round(min(smoothed_history), 5) if smoothed_history else None,
                "val_loss_history": list(val_loss_history),
                "grad_norm_history": [round(x, 4) for x in grad_norm_history],
                "clip_count": clip_count,
                "peak_vram_gb": round(peak_vram_gb, 2),
                "gpu_total_gb": gpu_total_gb,
                "gpu_name": gpu_name,
                "effective_warmup_steps": eff_warmup,
                "epoch_summary": compute_epoch_summary(loss_history, step_epochs, val_loss_history),
            }
        )

    def _eval_validation(ep: int) -> None:
        if val_fn is None:
            return
        try:
            vloss = val_fn(ep)
            if vloss is not None and math.isfinite(float(vloss)):
                vval = round(float(vloss), 5)
                val_loss_history.append({"epoch": ep, "step": global_step, "loss": vval})
                emit_event("val_metrics", epoch=ep, step=global_step, val_loss=vval)
        except Exception as exc:
            emit_event("log", message=f"Warning: validation pass at epoch {ep} skipped: {exc}")

    for epoch in range(1, config.epochs + 1):
        for batch_idx, batch in enumerate(dataloader):
            if _flag_set(save_cancel_flag):
                emit_event("stage", stage=f"Stopping & saving LoRA at epoch {epoch}, step {global_step}...")
                save_fn(out_dir)
                _flush_metrics()
                return ("saved_and_stopped", global_step, final_loss, best_loss, round(time.monotonic() - start_time, 2), checkpoints)
            if _flag_set(cancel_flag):
                emit_event("cancelled", message=f"Training stopped by user at epoch {epoch}, step {global_step}.")
                _flush_metrics()
                return ("cancelled", global_step, final_loss, best_loss, round(time.monotonic() - start_time, 2), checkpoints)

            loss = forward_step(batch)
            scaled_loss = loss / max(1, config.gradient_accumulation_steps)
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += float(loss.detach().item())
            accum_count += 1

            should_step = (
                (batch_idx + 1) % max(1, config.gradient_accumulation_steps) == 0
                or (batch_idx + 1) == len(dataloader)
            )
            if should_step:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                    gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm))
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    gn = float(torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm))
                    optimizer.step()

                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                final_loss = accum_loss / max(1, accum_count)
                cur_lr = float(optimizer.param_groups[0]["lr"])
                if math.isfinite(final_loss):
                    best_loss = final_loss if best_loss is None else min(best_loss, final_loss)
                    ema_loss = final_loss if ema_loss is None else (ema_alpha * final_loss + (1.0 - ema_alpha) * ema_loss)
                    loss_history.append(final_loss)
                    smoothed_history.append(ema_loss)
                    lr_history.append(cur_lr)
                    step_epochs.append(epoch)
                clipped = bool(math.isfinite(gn) and gn > config.max_grad_norm)
                if math.isfinite(gn):
                    grad_norm_history.append(gn)
                if clipped:
                    clip_count += 1
                if torch.cuda.is_available():
                    try:
                        peak_vram_gb = max(peak_vram_gb, torch.cuda.max_memory_allocated() / (1024.0**3))
                    except Exception:
                        pass

                accum_loss, accum_count = 0.0, 0
                elapsed = max(1e-6, time.monotonic() - start_time)
                steps_per_sec = global_step / elapsed
                eta = max(0.0, (elapsed / global_step) * max(0, total_steps - global_step))

                emit_event(
                    "progress",
                    step=global_step,
                    total_steps=total_steps,
                    epoch=epoch,
                    total_epochs=config.epochs,
                    loss=round(final_loss, 5),
                    smoothed_loss=round(ema_loss if ema_loss is not None else final_loss, 5),
                    lr=optimizer.param_groups[0]["lr"],
                    eta_seconds=round(eta, 1),
                )
                emit_event(
                    "metrics",
                    step=global_step,
                    epoch=epoch,
                    loss=round(final_loss, 5),
                    smoothed_loss=round(ema_loss if ema_loss is not None else final_loss, 5),
                    grad_norm=round(gn, 4) if math.isfinite(gn) else 0.0,
                    clipped=clipped,
                    vram_gb=round(peak_vram_gb, 2),
                    steps_per_sec=round(steps_per_sec, 3),
                )

        is_ckpt_ep = config.save_every_n_epochs > 0 and epoch % config.save_every_n_epochs == 0 and epoch < config.epochs
        if is_ckpt_ep:
            ckpt_dir = out_dir / format_checkpoint_dir_name(config, out_dir, epoch)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            save_fn(ckpt_dir)
            checkpoints.append(str(ckpt_dir))
            emit_event("checkpoint", path=str(ckpt_dir), epoch=epoch, step=global_step)
            _eval_validation(epoch)
            if sample_fn is not None:
                try:
                    sample_fn(out_dir / "samples", epoch)
                except Exception as exc:
                    emit_event("log", message=f"Warning: checkpoint sample preview failed: {exc}")

    # Final epoch validation & preview samples
    _eval_validation(config.epochs)
    if sample_fn is not None:
        try:
            sample_fn(out_dir / "samples", config.epochs)
        except Exception as exc:
            emit_event("log", message=f"Warning: final sample preview failed: {exc}")

    _flush_metrics()
    return ("completed", global_step, final_loss, best_loss, round(time.monotonic() - start_time, 2), checkpoints)


# =============================================================================
# PRACTICE / DRY-RUN MODE (ALL MODALITIES)
# =============================================================================

def _run_dry_run(
    config: TrainingConfig,
    cancel_flag: Optional[Path] = None,
    save_cancel_flag: Optional[Path] = None,
) -> int:
    modality = config.get_modality()
    emit_event("stage", stage=f"Scanning {modality.value} dataset (Practice Dry-Run)...")
    item_count, desc = _count_dataset_items(config)
    if item_count == 0:
        emit_event("error", message=f"No readable {modality.value} training items found in '{config.dataset_dir}'.")
        return 1

    out_dir = config.create_run_output_path()

    total_steps = max(12, min(40, config.estimate_total_steps(item_count)))
    epochs = max(1, config.epochs)
    steps_per_epoch = max(1, math.ceil(total_steps / epochs))

    emit_event("log", message=f"Practice Dry-Run started ({modality.value.upper()}) on {desc}. Output: {out_dir}")
    emit_event("stage", stage=f"Training {modality.value.title()} LoRA (Practice Dry-Run)")

    if modality == Modality.IMAGE:
        start_loss, floor_loss, jitter = 0.28, 0.045, 0.012
    elif modality == Modality.TEXT:
        start_loss, floor_loss, jitter = 1.95, 0.58, 0.055
    else:
        start_loss, floor_loss, jitter = 1.45, 0.34, 0.045

    rng = random.Random(config.seed)
    start_time = time.monotonic()
    eff_warmup = effective_warmup_steps(config.lr_warmup_steps, total_steps)
    lr_fn = _build_lr_lambda(config.lr_scheduler, eff_warmup, total_steps)
    losses: List[float] = []
    smoothed_losses: List[float] = []
    lr_history: List[float] = []
    step_epochs: List[int] = []
    grad_norms: List[float] = []
    val_loss_history: List[Dict[str, Any]] = []
    clip_count = 0
    ema_val: Optional[float] = None
    checkpoints: List[str] = []
    stopped_and_saved = False

    for step in range(1, total_steps + 1):
        if _flag_set(save_cancel_flag):
            stopped_and_saved = True
            emit_event("stage", stage="Stopping & saving dry-run snapshot...")
            break
        if _flag_set(cancel_flag):
            emit_event("cancelled", message="Training stopped by user during Practice Dry-Run.")
            return 0

        time.sleep(0.04)
        progress_ratio = step / total_steps
        epoch = min(epochs, ((step - 1) // steps_per_epoch) + 1)

        base_loss = (start_loss - floor_loss) * math.exp(-2.1 * progress_ratio) + floor_loss
        loss = max(0.02, base_loss + rng.uniform(-jitter, jitter))
        ema_val = loss if ema_val is None else (0.15 * loss + 0.85 * ema_val)
        losses.append(loss)
        smoothed_losses.append(ema_val)
        step_epochs.append(epoch)
        gn = round(max(0.12, rng.gauss(0.55, 0.25)), 4)
        clipped = gn > config.max_grad_norm
        grad_norms.append(gn)
        if clipped:
            clip_count += 1

        lr = config.learning_rate * lr_fn(step - 1)
        lr_history.append(float(f"{lr:.6e}"))
        elapsed = max(1e-6, time.monotonic() - start_time)
        eta = max(0.0, (elapsed / step) * (total_steps - step))

        emit_event(
            "progress",
            step=step,
            total_steps=total_steps,
            epoch=epoch,
            total_epochs=epochs,
            loss=round(loss, 5),
            smoothed_loss=round(ema_val, 5),
            lr=lr,
            eta_seconds=round(eta, 1),
        )
        emit_event(
            "metrics",
            step=step,
            epoch=epoch,
            loss=round(loss, 5),
            smoothed_loss=round(ema_val, 5),
            grad_norm=gn,
            clipped=clipped,
            vram_gb=0.0,
            steps_per_sec=round(step / elapsed, 2),
        )

        if step % steps_per_epoch == 0 and config.save_every_n_epochs > 0:
            if epoch % config.save_every_n_epochs == 0 and epoch < epochs:
                v_loss = round(max(0.02, base_loss * 1.04 + rng.uniform(-jitter * 0.3, jitter * 0.3)), 5)
                val_loss_history.append({"epoch": epoch, "step": step, "loss": v_loss})
                emit_event("val_metrics", epoch=epoch, step=step, val_loss=v_loss)
                ckpt_dir = out_dir / format_checkpoint_dir_name(config, out_dir, epoch)
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                ckpt_file = ckpt_dir / f"{config.safe_project_slug()}_epoch{epoch:02d}_dryrun.txt"
                ckpt_file.write_text(
                    f"Dry-run {modality.value} checkpoint at epoch {epoch}, step {step}, loss {loss:.5f}\n",
                    encoding="utf-8",
                )
                checkpoints.append(str(ckpt_dir))
                emit_event("checkpoint", path=str(ckpt_dir), epoch=epoch, step=step)

                if modality == Modality.IMAGE and config.sample_prompts:
                    samples_dir = out_dir / "samples"
                    samples_dir.mkdir(parents=True, exist_ok=True)
                    sample_img = samples_dir / f"epoch_{epoch:02d}_sample_01.png"
                    im = Image.new("RGB", (384, 384), color=(24, 38, 66))
                    draw = ImageDraw.Draw(im)
                    draw.text((18, 24), f"Dry-Run Preview (Epoch {epoch})", fill=(241, 245, 249))
                    draw.text((18, 56), config.sample_prompts[0][:44], fill=(147, 197, 253))
                    im.save(sample_img)
                    emit_event("sample", path=str(sample_img), epoch=epoch, prompt=config.sample_prompts[0])

    if losses and not stopped_and_saved:
        final_v = round(max(0.02, smoothed_losses[-1] * 1.03), 5)
        val_loss_history.append({"epoch": epochs, "step": len(losses), "loss": final_v})
        emit_event("val_metrics", epoch=epochs, step=len(losses), val_loss=final_v)

    if modality == Modality.IMAGE and config.sample_prompts and not stopped_and_saved:
        samples_dir = out_dir / "samples"
        samples_dir.mkdir(parents=True, exist_ok=True)
        final_sample = samples_dir / f"epoch_{epochs:02d}_final_sample_01.png"
        im = Image.new("RGB", (384, 384), color=(24, 38, 66))
        draw = ImageDraw.Draw(im)
        draw.text((18, 24), f"Dry-Run Final Preview (Epoch {epochs})", fill=(241, 245, 249))
        draw.text((18, 56), config.sample_prompts[0][:44], fill=(147, 197, 253))
        im.save(final_sample)
        emit_event("sample", path=str(final_sample), epoch=epochs, prompt=config.sample_prompts[0])

    final_note = out_dir / f"{config.safe_project_slug()}_DRY_RUN_README.txt"
    final_note.write_text(
        f"This run folder was created by LoRA Studio's Practice / Dry-Run Mode ({modality.value.upper()}).\n"
        "Turn off 'Practice / Dry-Run Mode' to train a real GPU LoRA adapter.\n",
        encoding="utf-8",
    )
    elapsed_seconds = round(time.monotonic() - start_time, 2)
    best_loss = round(min(losses), 5) if losses else None
    voice_filter_meta: Dict[str, Any] = {}
    if modality == Modality.VOICE:
        v_ds = _scan_voice_with_config_filters(config)
        if v_ds.filter_stats is not None:
            voice_filter_meta = {"voice_filter_summary": v_ds.filter_stats.to_metadata_dict()}

    _save_run_metadata(
        out_dir,
        config,
        {
            "dry_run": True,
            "stopped_early_saved": stopped_and_saved,
            "items": item_count,
            "val_items": max(1, int(round(item_count * 0.1))) if item_count >= 8 else 0,
            "total_steps": len(losses),
            "final_loss": round(losses[-1], 5) if losses else None,
            "best_loss": best_loss,
            "smoothed_final_loss": round(smoothed_losses[-1], 5) if smoothed_losses else None,
            "smoothed_best_loss": round(min(smoothed_losses), 5) if smoothed_losses else None,
            "loss_history": [round(x, 5) for x in losses],
            "smoothed_loss_history": [round(x, 5) for x in smoothed_losses],
            "lr_history": lr_history,
            "step_epochs": step_epochs,
            "effective_warmup_steps": eff_warmup,
            "val_loss_history": val_loss_history,
            "epoch_summary": compute_epoch_summary(losses, step_epochs, val_loss_history),
            "grad_norm_history": grad_norms,
            "clip_count": clip_count,
            "peak_vram_gb": 0.0,
            "elapsed_seconds": elapsed_seconds,
            "checkpoints": checkpoints,
            "output_file": str(final_note),
            **voice_filter_meta,
        },
    )
    emit_event(
        "completed",
        output_dir=str(out_dir),
        output_file=str(final_note),
        final_loss=round(losses[-1], 5) if losses else 0.0,
        dry_run=True,
        stopped_early_saved=stopped_and_saved,
    )
    return 0


def _check_ml_imports(config: TrainingConfig) -> Tuple[bool, List[str]]:
    modality = config.get_modality()
    required = ["torch", "peft", "transformers", "safetensors"]
    if modality == Modality.IMAGE:
        required.extend(["torchvision", "diffusers"])
    if config.use_4bit_qlora:
        required.append("bitsandbytes")
    if config.get_model_family() == ModelFamily.ORPHEUS_3B:
        required.append("snac")
    if config.get_model_family() == ModelFamily.VOXCPM2:
        required.append("voxcpm")
    missing: List[str] = []
    for mod in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    return (len(missing) == 0, missing)


# =============================================================================
# 1. IMAGE LORA TRAINER (SD 1.5, SDXL, FLUX)
# =============================================================================

def _pack_flux_latents(latents, batch_size: int, channels: int, height: int, width: int):
    """Self-contained 2x2 patch packing for Flux latents (avoids private Diffusers APIs)."""
    latents = latents.view(batch_size, channels, height // 2, 2, width // 2, 2)
    latents = latents.permute(0, 2, 4, 1, 3, 5)
    return latents.reshape(batch_size, (height // 2) * (width // 2), channels * 4)


def _unpack_flux_latents(latents, height: int, width: int, channels: int):
    batch_size = latents.shape[0]
    latents = latents.view(batch_size, height // 2, width // 2, channels, 2, 2)
    latents = latents.permute(0, 3, 1, 4, 2, 5)
    return latents.reshape(batch_size, channels, height, width)


def _prepare_flux_img_ids(height_patches: int, width_patches: int, device, dtype):
    import torch

    ids = torch.zeros(height_patches, width_patches, 3, device=device, dtype=dtype)
    ids[..., 1] = torch.arange(height_patches, device=device, dtype=dtype)[:, None]
    ids[..., 2] = torch.arange(width_patches, device=device, dtype=dtype)[None, :]
    return ids.reshape(height_patches * width_patches, 3)


def _run_image_training(
    config: TrainingConfig,
    cancel_flag: Optional[Path] = None,
    save_cancel_flag: Optional[Path] = None,
) -> int:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms

    ds_summary = scan_dataset(
        config.dataset_dir,
        target_resolution=config.resolution,
        trigger_word=config.trigger_word,
    )
    if ds_summary.image_count == 0:
        emit_event("error", message="No readable images found in the selected dataset folder.")
        return 1

    device, weight_dtype = _select_device_and_dtype(config)
    use_grad_scaler = device.type == "cuda" and weight_dtype == torch.float16
    model_family = config.get_model_family()
    model_spec = get_model_spec(model_family)
    out_dir = config.create_run_output_path()

    emit_event(
        "log",
        message=(
            f"Starting {model_spec.name} Image LoRA training on {device} "
            f"(dtype={weight_dtype}, grad_scaler={use_grad_scaler}, rank={config.lora_rank}, "
            f"res={config.resolution}px, images={ds_summary.image_count}, out={out_dir})."
        ),
    )

    class ImageCaptionDataset(Dataset):
        def __init__(self, items, resolution: int, default_caption: str, center_crop: bool, random_flip: bool):
            self.items = items
            self.default_caption = default_caption or "photo"
            tf_list = [
                transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.CenterCrop(resolution) if center_crop else transforms.RandomCrop(resolution),
            ]
            if random_flip:
                tf_list.append(transforms.RandomHorizontalFlip())
            tf_list.extend(
                [
                    transforms.ToTensor(),
                    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
                ]
            )
            self.transform = transforms.Compose(tf_list)

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> Dict[str, Any]:
            item = self.items[idx]
            with Image.open(item.image_path) as im:
                # Fix EXIF orientation on phone portrait photos before cropping/training!
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                pixel_values = self.transform(rgb)
            return {
                "idx": idx,
                "pixel_values": pixel_values,
                "caption": item.caption.strip() or self.default_caption,
            }

    train_img_items, val_img_items = split_train_val(ds_summary.items, val_ratio=0.10, seed=config.seed)
    if val_img_items:
        emit_event(
            "log",
            message=f"Held back {len(val_img_items)} image(s) ({len(train_img_items)} train / {len(val_img_items)} val) for low-variance fixed-seed validation.",
        )

    dataset = ImageCaptionDataset(
        train_img_items,
        resolution=config.resolution,
        default_caption=config.trigger_word,
        center_crop=config.center_crop,
        random_flip=config.random_flip,
    )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=False)
    val_img_loader = (
        DataLoader(
            ImageCaptionDataset(
                val_img_items,
                resolution=config.resolution,
                default_caption=config.trigger_word,
                center_crop=True,
                random_flip=False,
            ),
            batch_size=1,
            shuffle=False,
        )
        if val_img_items and model_family != ModelFamily.FLUX
        else None
    )

    emit_event("stage", stage=f"Loading {model_spec.short_name} base model...")
    base_source = config.base_model.strip()
    is_single_file = Path(base_source).is_file() and base_source.lower().endswith((".safetensors", ".ckpt"))
    sample_fn: Optional[Callable[[Path, int], None]] = None

    if model_family == ModelFamily.SD15:
        from diffusers import DDPMScheduler, StableDiffusionPipeline

        pipe = (
            StableDiffusionPipeline.from_single_file(base_source, torch_dtype=weight_dtype)
            if is_single_file
            else StableDiffusionPipeline.from_pretrained(base_source, torch_dtype=weight_dtype)
        )
        vae = pipe.vae.to(device, dtype=weight_dtype)
        text_encoder = pipe.text_encoder.to(device, dtype=weight_dtype)
        tokenizer = pipe.tokenizer
        unet = pipe.unet.to(device, dtype=weight_dtype)
        noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        vae.requires_grad_(False)
        text_encoder.requires_grad_(False)
        unet.requires_grad_(False)
        if config.gradient_checkpointing:
            unet.enable_gradient_checkpointing()

        unet.add_adapter(
            LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                init_lora_weights="gaussian",
                target_modules=list(model_spec.lora_target_modules),
            )
        )
        trainable_model = unet

        def save_fn(path: Path) -> None:
            StableDiffusionPipeline.save_lora_weights(
                save_directory=str(path),
                unet_lora_layers=extract_diffusers_lora_state_dict(unet),
                safe_serialization=True,
            )

        def forward_step(batch: Dict[str, Any]):
            pixel_values = batch["pixel_values"].to(device, dtype=vae.dtype)
            captions = list(batch["caption"])
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                scaling = getattr(vae.config, "scaling_factor", 0.18215)
                latents = (latents * scaling).to(dtype=weight_dtype)
                tokens = tokenizer(
                    captions, padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt"
                ).input_ids.to(device)
                encoder_hidden_states = text_encoder(tokens)[0].to(dtype=weight_dtype)
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (latents.shape[0],), device=device, dtype=torch.long)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            model_pred = unet(noisy_latents, timesteps, encoder_hidden_states).sample
            return F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

        if config.sample_prompts:
            # Avoid moving safety_checker onto GPU during previews!
            if hasattr(pipe, "safety_checker"):
                pipe.safety_checker = None

            def _sample_sd15(samples_dir: Path, epoch: int) -> None:
                samples_dir.mkdir(parents=True, exist_ok=True)
                unet.eval()
                with torch.no_grad():
                    for idx, prompt in enumerate(config.sample_prompts[:3], start=1):
                        img = pipe(
                            prompt,
                            num_inference_steps=20,
                            generator=torch.Generator(device=device).manual_seed(config.seed),
                        ).images[0]
                        p = samples_dir / f"epoch_{epoch:02d}_sample_{idx:02d}.png"
                        img.save(p)
                        emit_event("sample", path=str(p), epoch=epoch, prompt=prompt)
                unet.train()
            sample_fn = _sample_sd15

    elif model_family == ModelFamily.SDXL:
        from diffusers import DDPMScheduler, StableDiffusionXLPipeline

        pipe = (
            StableDiffusionXLPipeline.from_single_file(base_source, torch_dtype=weight_dtype)
            if is_single_file
            else StableDiffusionXLPipeline.from_pretrained(base_source, torch_dtype=weight_dtype)
        )
        vae = pipe.vae.to(device, dtype=torch.float32 if weight_dtype == torch.float16 else weight_dtype)
        text_encoder = pipe.text_encoder.to(device, dtype=weight_dtype)
        text_encoder_2 = pipe.text_encoder_2.to(device, dtype=weight_dtype)
        tokenizer = pipe.tokenizer
        tokenizer_2 = pipe.tokenizer_2
        unet = pipe.unet.to(device, dtype=weight_dtype)
        noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)
        vae.requires_grad_(False)
        text_encoder.requires_grad_(False)
        text_encoder_2.requires_grad_(False)
        unet.requires_grad_(False)
        if config.gradient_checkpointing:
            unet.enable_gradient_checkpointing()

        unet.add_adapter(
            LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                init_lora_weights="gaussian",
                target_modules=list(model_spec.lora_target_modules),
            )
        )
        trainable_model = unet

        def save_fn(path: Path) -> None:
            StableDiffusionXLPipeline.save_lora_weights(
                save_directory=str(path),
                unet_lora_layers=extract_diffusers_lora_state_dict(unet),
                safe_serialization=True,
            )

        def forward_step(batch: Dict[str, Any]):
            pixel_values = batch["pixel_values"].to(device, dtype=vae.dtype)
            captions = list(batch["caption"])
            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                scaling = getattr(vae.config, "scaling_factor", 0.13025)
                latents = (latents * scaling).to(dtype=weight_dtype)
                t1 = tokenizer(captions, padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt").input_ids.to(device)
                t2 = tokenizer_2(captions, padding="max_length", truncation=True, max_length=tokenizer_2.model_max_length, return_tensors="pt").input_ids.to(device)
                enc1 = text_encoder(t1, output_hidden_states=True).hidden_states[-2]
                enc2_out = text_encoder_2(t2, output_hidden_states=True)
                prompt_embeds = torch.cat([enc1, enc2_out.hidden_states[-2]], dim=-1).to(dtype=weight_dtype)
                pooled = enc2_out[0]
            bsz = latents.shape[0]
            noise = torch.randn_like(latents)
            timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device, dtype=torch.long)
            noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
            time_ids = torch.tensor(
                [[config.resolution, config.resolution, 0, 0, config.resolution, config.resolution]] * bsz,
                device=device,
                dtype=weight_dtype,
            )
            model_pred = unet(
                noisy_latents,
                timesteps,
                prompt_embeds,
                added_cond_kwargs={"text_embeds": pooled.to(dtype=weight_dtype), "time_ids": time_ids},
            ).sample
            return F.mse_loss(model_pred.float(), noise.float(), reduction="mean")

        if config.sample_prompts:
            def _sample_sdxl(samples_dir: Path, epoch: int) -> None:
                samples_dir.mkdir(parents=True, exist_ok=True)
                unet.eval()
                with torch.no_grad():
                    for idx, prompt in enumerate(config.sample_prompts[:3], start=1):
                        img = pipe(prompt, num_inference_steps=20, generator=torch.Generator(device=device).manual_seed(config.seed)).images[0]
                        p = samples_dir / f"epoch_{epoch:02d}_sample_{idx:02d}.png"
                        img.save(p)
                        emit_event("sample", path=str(p), epoch=epoch, prompt=prompt)
                unet.train()
            sample_fn = _sample_sdxl

    elif model_family == ModelFamily.FLUX:
        from diffusers import AutoencoderKL, FluxPipeline, FluxTransformer2DModel
        from transformers import CLIPTextModel, CLIPTokenizer, T5EncoderModel, T5TokenizerFast

        if config.use_4bit_qlora and device.type != "cuda":
            emit_event(
                "error",
                message="4-Bit NF4 Flux quantization requires an NVIDIA CUDA GPU.",
            )
            return 2

        # --- Stage 1/3: Pre-cache VAE latents, then unload VAE completely ---
        emit_event("stage", stage="Flux Stage 1/3: Pre-caching VAE image latents...")
        vae = AutoencoderKL.from_pretrained(base_source, subfolder="vae", torch_dtype=weight_dtype).to(device)
        vae.requires_grad_(False)
        scaling = getattr(vae.config, "scaling_factor", 0.3611)
        shift = getattr(vae.config, "shift_factor", 0.1159) or 0.0
        cached_latents: Dict[int, Any] = {}
        cached_latents_flipped: Dict[int, Any] = {}
        with torch.no_grad():
            for idx in range(len(dataset)):
                pv = dataset[idx]["pixel_values"].unsqueeze(0).to(device, dtype=vae.dtype)
                lat = ((vae.encode(pv).latent_dist.sample() - shift) * scaling).to(dtype=weight_dtype).cpu()
                cached_latents[idx] = lat
                if config.random_flip:
                    pv_f = torch.flip(pv, dims=[-1])
                    lat_f = ((vae.encode(pv_f).latent_dist.sample() - shift) * scaling).to(dtype=weight_dtype).cpu()
                    cached_latents_flipped[idx] = lat_f
        del vae
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # --- Stage 2/3: Pre-cache CLIP + T5-XXL embeddings (4-bit T5 when QLoRA ON), then unload ---
        emit_event("stage", stage="Flux Stage 2/3: Pre-caching CLIP & T5-XXL text embeddings...")
        clip_tok = CLIPTokenizer.from_pretrained(base_source, subfolder="tokenizer")
        clip_enc = CLIPTextModel.from_pretrained(base_source, subfolder="text_encoder", torch_dtype=weight_dtype).to(device)
        clip_enc.requires_grad_(False)

        t5_tok = T5TokenizerFast.from_pretrained(base_source, subfolder="tokenizer_2")
        t5_kwargs: Dict[str, Any] = {"torch_dtype": weight_dtype}
        if config.use_4bit_qlora:
            from transformers import BitsAndBytesConfig as TransformersBnBConfig

            __import__("bitsandbytes")
            t5_kwargs["quantization_config"] = TransformersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=weight_dtype,
            )
            t5_kwargs["device_map"] = "auto"
        t5_enc = T5EncoderModel.from_pretrained(base_source, subfolder="text_encoder_2", **t5_kwargs)
        if not config.use_4bit_qlora:
            t5_enc = t5_enc.to(device)
        t5_enc.requires_grad_(False)

        t5_max_len = min(512, max(128, config.max_seq_length or 256))
        cached_prompts: Dict[int, Tuple[Any, Any, Any]] = {}
        with torch.no_grad():
            for idx, item in enumerate(ds_summary.items):
                cap = item.caption.strip() or config.trigger_word or "photo"
                c_ids = clip_tok(
                    [cap], padding="max_length", truncation=True, max_length=clip_tok.model_max_length, return_tensors="pt"
                ).input_ids.to(device)
                pooled = clip_enc(c_ids, output_hidden_states=False).pooler_output.to(dtype=weight_dtype).cpu()

                t_ids_in = t5_tok(
                    [cap], padding="max_length", truncation=True, max_length=t5_max_len, return_tensors="pt"
                ).input_ids.to(t5_enc.device)
                p_emb = t5_enc(t_ids_in)[0].to(dtype=weight_dtype).cpu()
                txt_ids = torch.zeros(p_emb.shape[1], 3, dtype=weight_dtype)
                cached_prompts[idx] = (p_emb, pooled, txt_ids)

        del clip_enc, clip_tok, t5_enc, t5_tok
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # --- Stage 3/3: Load Flux Transformer (4-bit NF4 when QLoRA ON -> ~7 GB VRAM!) ---
        if config.use_4bit_qlora:
            from diffusers import BitsAndBytesConfig as DiffusersBnBConfig

            emit_event("stage", stage="Flux Stage 3/3: Loading 4-bit NF4 quantized Flux transformer...")
            flux_qcfg = DiffusersBnBConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=weight_dtype,
            )
            transformer = FluxTransformer2DModel.from_pretrained(
                base_source,
                subfolder="transformer",
                quantization_config=flux_qcfg,
                torch_dtype=weight_dtype,
            )
            emit_event("log", message="4-bit NF4 Flux transformer loaded via bitsandbytes (~7 GB weights).")
        else:
            emit_event("stage", stage="Flux Stage 3/3: Loading full bf16 Flux transformer (24+ GB VRAM)...")
            transformer = FluxTransformer2DModel.from_pretrained(
                base_source, subfolder="transformer", torch_dtype=weight_dtype
            ).to(device)

        transformer.requires_grad_(False)
        if config.gradient_checkpointing:
            transformer.enable_gradient_checkpointing()

        transformer.add_adapter(
            LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                init_lora_weights="gaussian",
                target_modules=list(model_spec.lora_target_modules),
            )
        )
        trainable_model = transformer

        # Lightweight index-only dataloader since latents & text embeddings are already pre-cached!
        class _CachedIndexDataset(Dataset):
            def __len__(self) -> int:
                return len(ds_summary.items)

            def __getitem__(self, idx: int) -> Dict[str, int]:
                return {"idx": idx}

        dataloader = DataLoader(_CachedIndexDataset(), batch_size=config.batch_size, shuffle=True, drop_last=False)

        def save_fn(path: Path) -> None:
            FluxPipeline.save_lora_weights(
                save_directory=str(path),
                transformer_lora_layers=extract_diffusers_lora_state_dict(transformer),
                safe_serialization=True,
            )

        def forward_step(batch: Dict[str, Any]):
            idxs = [int(i) for i in batch["idx"]]
            lat_list = []
            for i in idxs:
                if config.random_flip and cached_latents_flipped and random.random() < 0.5:
                    lat_list.append(cached_latents_flipped[i])
                else:
                    lat_list.append(cached_latents[i])
            latents = torch.cat(lat_list, dim=0).to(device, dtype=weight_dtype)
            prompt_embeds = torch.cat([cached_prompts[i][0] for i in idxs], dim=0).to(device, dtype=weight_dtype)
            pooled_embeds = torch.cat([cached_prompts[i][1] for i in idxs], dim=0).to(device, dtype=weight_dtype)
            text_ids = cached_prompts[idxs[0]][2].to(device, dtype=weight_dtype)

            bsz, ch, h, w = latents.shape
            noise = torch.randn_like(latents)
            sigmas = torch.rand((bsz, 1, 1, 1), device=device, dtype=weight_dtype)
            noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
            packed = _pack_flux_latents(noisy_latents, bsz, ch, h, w)
            img_ids = _prepare_flux_img_ids(h // 2, w // 2, device, weight_dtype)
            guidance = (
                torch.full((bsz,), 3.5, device=device, dtype=weight_dtype)
                if getattr(transformer.config, "guidance_embeds", False)
                else None
            )
            pred = transformer(
                hidden_states=packed,
                timestep=sigmas.view(bsz),
                guidance=guidance,
                pooled_projections=pooled_embeds,
                encoder_hidden_states=prompt_embeds,
                txt_ids=text_ids,
                img_ids=img_ids,
            ).sample
            unpacked = _unpack_flux_latents(pred, h, w, ch)
            target = noise - latents
            return F.mse_loss(unpacked.float(), target.float(), reduction="mean")
    else:
        emit_event("error", message=f"Unsupported image model family: {config.model_family}")
        return 1

    lora_params = [p for p in trainable_model.parameters() if p.requires_grad]
    for p in lora_params:
        p.data = p.data.to(torch.float32)

    emit_event("stage", stage=f"Training {model_spec.short_name} LoRA...")
    trainable_model.train()

    img_run_metrics: Dict[str, Any] = {}

    def _image_val_fn(_ep: int) -> Optional[float]:
        if val_img_loader is None:
            return None
        # Save/restore RNG so validation evaluates identical deterministic noise levels every epoch (eliminating Monte Carlo jitter)
        cpu_state = torch.get_rng_state()
        cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
        try:
            torch.manual_seed(config.seed + 1337)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(config.seed + 1337)
            vals: List[float] = []
            with torch.no_grad():
                for vb in val_img_loader:
                    vloss = forward_step(vb)
                    vals.append(float(vloss.detach().item()))
            return (sum(vals) / len(vals)) if vals else None
        finally:
            torch.set_rng_state(cpu_state)
            if cuda_state is not None:
                torch.cuda.set_rng_state_all(cuda_state)

    status, global_step, final_loss, best_loss, elapsed_seconds, checkpoints = _run_training_loop(
        config=config,
        out_dir=out_dir,
        dataloader=dataloader,
        trainable_params=lora_params,
        forward_step=forward_step,
        save_fn=save_fn,
        use_grad_scaler=use_grad_scaler,
        cancel_flag=cancel_flag,
        save_cancel_flag=save_cancel_flag,
        sample_fn=sample_fn,
        val_fn=_image_val_fn if val_img_loader is not None else None,
        run_metrics=img_run_metrics,
    )
    if status == "cancelled":
        return 0

    if status == "completed":
        emit_event("stage", stage="Saving final Image LoRA (.safetensors)...")
        save_fn(out_dir)

    final_weights = out_dir / "pytorch_lora_weights.safetensors"
    friendly_weights = out_dir / f"{config.safe_project_slug()}.safetensors"
    if final_weights.exists():
        final_weights.replace(friendly_weights)

    _save_run_metadata(
        out_dir,
        config,
        {
            "dry_run": False,
            "stopped_early_saved": status == "saved_and_stopped",
            "items": len(train_img_items),
            "val_items": len(val_img_items) if val_img_loader is not None else 0,
            "total_steps": global_step,
            "final_loss": round(final_loss, 5),
            "best_loss": round(best_loss, 5) if best_loss is not None else None,
            "elapsed_seconds": elapsed_seconds,
            "checkpoints": checkpoints,
            "output_file": str(friendly_weights if friendly_weights.exists() else out_dir),
            **img_run_metrics,
        },
    )
    emit_event(
        "completed",
        output_dir=str(out_dir),
        output_file=str(friendly_weights if friendly_weights.exists() else out_dir),
        final_loss=round(final_loss, 5),
        dry_run=False,
        stopped_early_saved=status == "saved_and_stopped",
    )
    return 0


# =============================================================================
# 2. TEXT / LLM LORA & HARD-REQUIREMENT 4-BIT QLORA TRAINER
# =============================================================================

def _run_text_training(
    config: TrainingConfig,
    cancel_flag: Optional[Path] = None,
    save_cancel_flag: Optional[Path] = None,
) -> int:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ds_summary = scan_text_dataset(config.dataset_dir, max_seq_length=config.max_seq_length)
    valid_items = [ex for ex in ds_summary.items if ex.is_valid]
    if not valid_items:
        emit_event("error", message="No valid Prompt -> Response examples found in the selected text dataset.")
        return 1

    device, weight_dtype = _select_device_and_dtype(config)
    use_grad_scaler = device.type == "cuda" and weight_dtype == torch.float16 and not config.use_4bit_qlora
    model_spec = get_model_spec(config.get_model_family())
    out_dir = config.create_run_output_path()

    # Hard requirement check for 4-bit QLoRA (never silently OOM in bf16!)
    quant_config = None
    if config.use_4bit_qlora:
        if device.type != "cuda":
            emit_event(
                "error",
                message="4-Bit QLoRA requires an NVIDIA CUDA GPU. Disable 4-Bit QLoRA or install CUDA PyTorch.",
            )
            return 2
        try:
            from transformers import BitsAndBytesConfig

            __import__("bitsandbytes")
            quant_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=weight_dtype,
            )
            emit_event("log", message="4-bit QLoRA enabled via bitsandbytes (NF4).")
        except Exception as exc:
            emit_event(
                "error",
                message=(
                    f"4-Bit QLoRA is enabled, but 'bitsandbytes' could not be loaded ({exc}). "
                    "Install bitsandbytes via Learn & Setup (or uncheck 4-Bit QLoRA if your GPU has 24+ GB VRAM)."
                ),
            )
            return 2

    emit_event("stage", stage=f"Loading {model_spec.short_name} tokenizer & model...")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model.strip(), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: Dict[str, Any] = {"torch_dtype": weight_dtype}
    if quant_config is not None:
        load_kwargs["quantization_config"] = quant_config
        load_kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(config.base_model.strip(), **load_kwargs)
    if quant_config is not None:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=config.gradient_checkpointing)
    else:
        model = model.to(device)
        if config.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable()

    if hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            lora_dropout=0.05,
            bias="none",
            target_modules=list(model_spec.lora_target_modules),
        ),
    )

    encoded_rows: List[Dict[str, List[int]]] = []
    dropped_overlong = 0
    for ex in valid_items:
        msgs = ex.to_messages(default_system=config.system_prompt)
        enc = encode_multiturn_example(tokenizer, msgs, max_seq_length=config.max_seq_length)
        if enc is None:
            dropped_overlong += 1
        else:
            encoded_rows.append(enc)

    if dropped_overlong > 0:
        emit_event(
            "log",
            message=(
                f"Skipped {dropped_overlong} overlong example(s) whose prompt exceeded "
                f"max_seq_length ({config.max_seq_length} tokens)."
            ),
        )
    if not encoded_rows:
        emit_event(
            "error",
            message=(
                f"All examples exceeded max_seq_length ({config.max_seq_length} tokens) or had empty responses. "
                "Increase Max Sequence Length on Step 3."
            ),
        )
        return 1

    train_rows, val_rows = split_train_val(encoded_rows, val_ratio=0.10, seed=config.seed)
    if val_rows:
        emit_event("log", message=f"Held back {len(val_rows)} text example(s) ({len(train_rows)} train / {len(val_rows)} val) for validation.")

    class EncodedTextDataset(Dataset):
        def __init__(self, rows: List[Dict[str, List[int]]]) -> None:
            self._rows = rows

        def __len__(self) -> int:
            return len(self._rows)

        def __getitem__(self, idx: int) -> Dict[str, List[int]]:
            return self._rows[idx]

    pad_id = tokenizer.pad_token_id or 0

    def _collate(batch: List[Dict[str, List[int]]]) -> Dict[str, Any]:
        max_len = max(len(b["input_ids"]) for b in batch)
        input_ids, attn_mask, labels = [], [], []
        for b in batch:
            pad = max_len - len(b["input_ids"])
            input_ids.append(b["input_ids"] + [pad_id] * pad)
            attn_mask.append([1] * len(b["input_ids"]) + [0] * pad)
            labels.append(b["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    dataloader = DataLoader(EncodedTextDataset(train_rows), batch_size=config.batch_size, shuffle=True, collate_fn=_collate)
    val_loader = DataLoader(EncodedTextDataset(val_rows), batch_size=1, shuffle=False, collate_fn=_collate) if val_rows else None
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    def save_fn(path: Path) -> None:
        model.save_pretrained(str(path))
        tokenizer.save_pretrained(str(path))

    def forward_step(batch: Dict[str, Any]):
        moved = {k: v.to(device) for k, v in batch.items()}
        return model(**moved).loss

    def _text_val_fn(_ep: int) -> Optional[float]:
        if val_loader is None:
            return None
        model.eval()
        vals: List[float] = []
        try:
            with torch.no_grad():
                for vb in val_loader:
                    vals.append(float(forward_step(vb).detach().item()))
        finally:
            model.train()
        return (sum(vals) / len(vals)) if vals else None

    emit_event(
        "log",
        message=(
            f"Starting {model_spec.name} Text LoRA training on {device} "
            f"(examples={len(train_rows)}, val={len(val_rows)}, rank={config.lora_rank}, max_seq={config.max_seq_length}, out={out_dir})."
        ),
    )
    emit_event("stage", stage=f"Training {model_spec.short_name} Text LoRA...")
    model.train()

    txt_run_metrics: Dict[str, Any] = {}
    status, global_step, final_loss, best_loss, elapsed_seconds, checkpoints = _run_training_loop(
        config=config,
        out_dir=out_dir,
        dataloader=dataloader,
        trainable_params=trainable_params,
        forward_step=forward_step,
        save_fn=save_fn,
        use_grad_scaler=use_grad_scaler,
        cancel_flag=cancel_flag,
        save_cancel_flag=save_cancel_flag,
        val_fn=_text_val_fn if val_loader is not None else None,
        run_metrics=txt_run_metrics,
    )
    if status == "cancelled":
        return 0

    if status == "completed":
        emit_event("stage", stage="Saving final Text LoRA adapter...")
        save_fn(out_dir)

    adapter_file = out_dir / "adapter_model.safetensors"
    _save_run_metadata(
        out_dir,
        config,
        {
            "dry_run": False,
            "stopped_early_saved": status == "saved_and_stopped",
            "items": len(train_rows),
            "val_items": len(val_rows),
            "dropped_overlong": dropped_overlong,
            "total_steps": global_step,
            "final_loss": round(final_loss, 5),
            "best_loss": round(best_loss, 5) if best_loss is not None else None,
            "elapsed_seconds": elapsed_seconds,
            "checkpoints": checkpoints,
            "output_file": str(out_dir),
            **txt_run_metrics,
        },
    )
    emit_event(
        "completed",
        output_dir=str(out_dir),
        output_file=str(out_dir),
        final_loss=round(final_loss, 5),
        dry_run=False,
        stopped_early_saved=status == "saved_and_stopped",
    )
    return 0


# =============================================================================
# 3. VOICE / AUDIO LORA TRAINER (WHISPER SMALL/MEDIUM, SPEECHT5 TTS)
# =============================================================================

_RESAMPLE_FALLBACK_LOGGED = False


def _resample_waveform(samples, orig_sr: int, target_sr: int):
    """Band-limited anti-aliased resampling via torchaudio -> scipy.resample_poly -> windowed sinc."""
    global _RESAMPLE_FALLBACK_LOGGED
    if orig_sr == target_sr or samples.numel() <= 1:
        return samples

    try:
        import torchaudio  # type: ignore

        return torchaudio.functional.resample(samples, orig_freq=orig_sr, new_freq=target_sr)
    except Exception:
        pass

    try:
        import torch
        from scipy.signal import resample_poly  # type: ignore

        g = math.gcd(orig_sr, target_sr)
        up, down = target_sr // g, orig_sr // g
        resampled = resample_poly(samples.cpu().numpy(), up, down).astype("float32")
        return torch.from_numpy(resampled)
    except Exception:
        pass

    if not _RESAMPLE_FALLBACK_LOGGED:
        _RESAMPLE_FALLBACK_LOGGED = True
        emit_event(
            "log",
            message=(
                f"Note: torchaudio/scipy unavailable for {orig_sr} Hz → {target_sr} Hz resampling; "
                "using built-in PyTorch 25-tap windowed-sinc anti-aliased resampler."
            ),
        )

    # Pure-PyTorch Hann-windowed sinc fallback (anti-aliased, never bare linear interpolation)
    import torch

    ratio = target_sr / float(orig_sr)
    new_len = max(1, int(round(samples.numel() * ratio)))
    cutoff = min(1.0, ratio)
    t = torch.arange(new_len, dtype=torch.float32) / ratio
    half_width = 12
    idx_center = torch.floor(t).long()
    offsets = torch.arange(-half_width, half_width + 1, dtype=torch.long)
    idx = (idx_center[:, None] + offsets[None, :]).clamp(0, samples.numel() - 1)
    delta = t[:, None] - idx.float()
    sinc_val = torch.sinc(delta * cutoff) * cutoff
    window = 0.5 * (1.0 + torch.cos(math.pi * (delta / float(half_width + 1)).clamp(-1.0, 1.0)))
    weights = sinc_val * window
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return (samples[idx] * weights).sum(dim=-1)


def _load_audio_mono(audio_path: Path, target_sr: int, max_seconds: int):
    """Load mono float32 waveform with anti-aliased resampling to target_sr."""
    import torch

    orig_sr = target_sr
    try:
        import soundfile as sf  # type: ignore

        data, orig_sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        samples = torch.from_numpy(data.mean(axis=1))
    except Exception:
        if audio_path.suffix.lower() != ".wav":
            raise RuntimeError(
                f"Install 'soundfile' to read {audio_path.suffix} files, or convert clips to 16-bit PCM .wav."
            )
        with wave.open(str(audio_path), "rb") as wf:
            orig_sr = wf.getframerate()
            channels = wf.getnchannels()
            width = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if width != 2:
            raise RuntimeError("Built-in WAV reader supports 16-bit PCM .wav; install 'soundfile' for other bit depths.")
        ints = struct.unpack(f"<{len(raw) // 2}h", raw)
        tensor = torch.tensor(ints, dtype=torch.float32) / 32768.0
        if channels > 1:
            tensor = tensor.view(-1, channels).mean(dim=1)
        samples = tensor

    samples = _resample_waveform(samples, orig_sr, target_sr)
    max_samples = max(1, int(target_sr * max_seconds))
    if samples.numel() > max_samples:
        samples = samples[:max_samples]
    return samples.numpy()


def _compute_and_save_speaker_embedding(clips: List[Any], speaker_name: str, sample_rate: int, out_dir: Path, device):
    """Extract a real SpeechBrain x-vector if available, else a deterministic SHA-256 embedding, and save it."""
    import torch

    method = "deterministic_sha256_fallback"
    embed = None

    try:
        from speechbrain.inference.classifiers import EncoderClassifier  # type: ignore

        classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-xvect-voxceleb",
            run_opts={"device": str(device)},
        )
        vecs = []
        for clip in clips[:8]:
            wav = _load_audio_mono(clip.audio_path, 16000, 15)
            wav_t = torch.tensor(wav, dtype=torch.float32).unsqueeze(0).to(device)
            with torch.no_grad():
                v = classifier.encode_batch(wav_t).squeeze(0).squeeze(0)
                vecs.append(torch.nn.functional.normalize(v, dim=-1))
        if vecs:
            embed = torch.nn.functional.normalize(torch.stack(vecs).mean(dim=0, keepdim=True), dim=-1)
            method = "speechbrain_xvector"
    except Exception as exc:
        emit_event(
            "log",
            message=(
                f"WARNING: SpeechBrain speaker x-vector extractor unavailable ({type(exc).__name__}: {exc}). "
                "Using a deterministic SHA-256 placeholder speaker vector instead of extracting your real voice timbre. "
                "Install 'speechbrain' via Learn & Setup for true speaker-matched SpeechT5 embeddings."
            ),
        )

    if embed is None:
        # Stable across Python runs (SHA-256 of speaker_name, never randomized hash())
        digest = hashlib.sha256((speaker_name or "default_speaker").encode("utf-8")).digest()
        seed = int.from_bytes(digest[:4], "little")
        gen = torch.Generator().manual_seed(seed)
        embed = torch.nn.functional.normalize(torch.randn(1, 512, generator=gen), dim=-1).to(device)

    out_dir.mkdir(parents=True, exist_ok=True)
    embed_cpu = embed.detach().cpu()
    torch.save(embed_cpu, out_dir / "speaker_embedding.pt")
    (out_dir / "speaker_embedding.json").write_text(
        json.dumps(
            {
                "speaker_name": speaker_name,
                "method": method,
                "shape": list(embed_cpu.shape),
                "sample_rate": sample_rate,
                "values": embed_cpu.squeeze(0).tolist(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    emit_event("log", message=f"Saved reusable SpeechT5 speaker embedding ({method}) → {out_dir / 'speaker_embedding.pt'}")
    return embed.to(device)


def _run_voice_training(
    config: TrainingConfig,
    cancel_flag: Optional[Path] = None,
    save_cancel_flag: Optional[Path] = None,
) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import DataLoader, Dataset

    model_family = config.get_model_family()
    is_whisper = model_family in (ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM)
    effective_max_sec = min(config.max_audio_seconds, 30) if is_whisper else config.max_audio_seconds

    ds_summary = _scan_voice_with_config_filters(config, max_audio_seconds=effective_max_sec)
    if ds_summary.filter_stats is not None:
        emit_event("log", message=f"Voice dataset filters: {ds_summary.filter_stats.format_summary_banner()}")
    transcribed_all = [c for c in ds_summary.active_items if c.has_transcript]
    if not transcribed_all:
        emit_event(
            "error",
            message=(
                "No transcribed audio clips remain after active dataset filters. "
                "Adjust your Step 2 Voice Filters or add .txt transcripts / metadata.csv first."
            ),
        )
        return 1

    # Skip overlong clips instead of truncating audio under a full transcript (prevents hallucinations!)
    transcribed = [c for c in transcribed_all if c.duration_sec <= 0 or c.duration_sec <= effective_max_sec]
    skipped_long = len(transcribed_all) - len(transcribed)
    if skipped_long > 0:
        emit_event(
            "log",
            message=(
                f"Skipped {skipped_long} clip(s) longer than {effective_max_sec}s instead of truncating audio "
                "under a full transcript. Split long recordings into 3–15s sentences to include them."
            ),
        )
    if not transcribed:
        emit_event(
            "error",
            message=(
                f"All {len(transcribed_all)} audio clip(s) exceed the {effective_max_sec}s limit. "
                "Split clips into 3–15s sentences or raise Max Clip Length on Step 3."
            ),
        )
        return 1

    transcribed, val_voice_clips = split_train_val(transcribed, val_ratio=0.10, seed=config.seed)
    if val_voice_clips:
        emit_event(
            "log",
            message=f"Held back {len(val_voice_clips)} voice clip(s) ({len(transcribed)} train / {len(val_voice_clips)} val) for validation.",
        )

    device, weight_dtype = _select_device_and_dtype(config)
    use_grad_scaler = device.type == "cuda" and weight_dtype == torch.float16
    model_spec = get_model_spec(model_family)
    out_dir = config.create_run_output_path()
    val_voice_loader = None

    emit_event("stage", stage=f"Loading {model_spec.short_name} voice model...")

    if is_whisper:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        whisper_lang = (config.whisper_language or "").strip() or None
        proc_kwargs: Dict[str, Any] = {"task": "transcribe"}
        if whisper_lang:
            proc_kwargs["language"] = whisper_lang
        processor = WhisperProcessor.from_pretrained(config.base_model.strip(), **proc_kwargs)
        base_model = WhisperForConditionalGeneration.from_pretrained(
            config.base_model.strip(), torch_dtype=weight_dtype
        ).to(device)
        if config.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            # use_reentrant=False + enable_input_require_grads ensures Whisper encoder LoRAs receive gradients!
            base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            if hasattr(base_model, "enable_input_require_grads"):
                base_model.enable_input_require_grads()
        base_model.config.use_cache = False
        if hasattr(base_model, "generation_config"):
            base_model.generation_config.language = whisper_lang
            base_model.generation_config.task = "transcribe"

        model = get_peft_model(
            base_model,
            LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=0.05,
                bias="none",
                target_modules=list(model_spec.lora_target_modules),
            ),
        )
        bos_id = getattr(base_model.config, "decoder_start_token_id", None)

        class WhisperDataset(Dataset):
            def __init__(self, clips_list) -> None:
                self._clips = clips_list

            def __len__(self) -> int:
                return len(self._clips)

            def __getitem__(self, idx: int):
                clip = self._clips[idx]
                wav = _load_audio_mono(clip.audio_path, config.sample_rate, effective_max_sec)
                feats = processor.feature_extractor(wav, sampling_rate=config.sample_rate, return_tensors="pt").input_features[0]
                raw_ids = processor.tokenizer(clip.transcript, truncation=True, max_length=256).input_ids
                label_ids = prepare_whisper_labels(raw_ids, bos_id)
                return {"input_features": feats, "labels": label_ids}

        def _collate_whisper(batch):
            feats = torch.stack([b["input_features"] for b in batch])
            max_l = max(len(b["labels"]) for b in batch)
            labels = [b["labels"] + [-100] * (max_l - len(b["labels"])) for b in batch]
            return {"input_features": feats, "labels": torch.tensor(labels, dtype=torch.long)}

        dataloader = DataLoader(WhisperDataset(transcribed), batch_size=config.batch_size, shuffle=True, collate_fn=_collate_whisper)
        if val_voice_clips:
            val_voice_loader = DataLoader(WhisperDataset(val_voice_clips), batch_size=1, shuffle=False, collate_fn=_collate_whisper)

        def forward_step(b):
            return model(
                input_features=b["input_features"].to(device, dtype=weight_dtype),
                labels=b["labels"].to(device),
            ).loss

        def save_fn(path: Path) -> None:
            model.save_pretrained(str(path))
            processor.save_pretrained(str(path))

    elif model_family == ModelFamily.SPEECHT5_TTS:
        from transformers import SpeechT5ForTextToSpeech, SpeechT5Processor

        processor = SpeechT5Processor.from_pretrained(config.base_model.strip())
        base_model = SpeechT5ForTextToSpeech.from_pretrained(config.base_model.strip()).to(device)
        base_model.config.use_cache = False
        use_grad_scaler = False  # SpeechT5 runs fp32 cleanly

        model = get_peft_model(
            base_model,
            LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=0.05,
                bias="none",
                target_modules=list(model_spec.lora_target_modules),
            ),
        )

        speaker_embed = _compute_and_save_speaker_embedding(
            transcribed, config.speaker_name, config.sample_rate, out_dir, device
        )

        class SpeechT5Dataset(Dataset):
            def __init__(self, clips_list) -> None:
                self._clips = clips_list

            def __len__(self) -> int:
                return len(self._clips)

            def __getitem__(self, idx: int):
                clip = self._clips[idx]
                wav = _load_audio_mono(clip.audio_path, config.sample_rate, config.max_audio_seconds)
                norm_text = normalize_text_for_speecht5(clip.transcript) or clip.transcript
                enc = processor(text=norm_text, audio_target=wav, sampling_rate=config.sample_rate, return_tensors="pt")
                return {"input_ids": enc["input_ids"][0], "labels": enc["labels"][0]}

        def _collate_t5(batch):
            pad_id = processor.tokenizer.pad_token_id or 0
            max_txt = max(b["input_ids"].shape[0] for b in batch)
            max_mel = max(b["labels"].shape[0] for b in batch)
            rf = getattr(base_model.config, "reduction_factor", 2)
            if max_mel % rf != 0:
                max_mel += rf - (max_mel % rf)
            in_ids, attn, mels = [], [], []
            for b in batch:
                t_pad = max_txt - b["input_ids"].shape[0]
                in_ids.append(torch.nn.functional.pad(b["input_ids"], (0, t_pad), value=pad_id))
                attn.append(torch.cat([torch.ones(b["input_ids"].shape[0], dtype=torch.long), torch.zeros(t_pad, dtype=torch.long)]))
                m_pad = max_mel - b["labels"].shape[0]
                mels.append(torch.nn.functional.pad(b["labels"], (0, 0, 0, m_pad), value=-100.0))
            return {"input_ids": torch.stack(in_ids), "attention_mask": torch.stack(attn), "labels": torch.stack(mels)}

        dataloader = DataLoader(SpeechT5Dataset(transcribed), batch_size=config.batch_size, shuffle=True, collate_fn=_collate_t5)
        if val_voice_clips:
            val_voice_loader = DataLoader(SpeechT5Dataset(val_voice_clips), batch_size=1, shuffle=False, collate_fn=_collate_t5)

        def forward_step(b):
            return model(
                input_ids=b["input_ids"].to(device),
                attention_mask=b["attention_mask"].to(device),
                speaker_embeddings=speaker_embed.expand(b["input_ids"].shape[0], -1),
                labels=b["labels"].to(device),
            ).loss

        def save_fn(path: Path) -> None:
            model.save_pretrained(str(path))
            processor.save_pretrained(str(path))
            if (out_dir / "speaker_embedding.pt").exists() and path != out_dir:
                (path / "speaker_embedding.pt").write_bytes((out_dir / "speaker_embedding.pt").read_bytes())

    elif model_family == ModelFamily.ORPHEUS_3B:
        from snac import SNAC  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer

        emit_event("stage", stage="Pre-encoding voice clips to 24 kHz SNAC audio tokens...")
        snac_model = SNAC.from_pretrained(ORPHEUS_SNAC_REPO).eval().to(device)
        encoded_audio: List[Tuple[str, List[int]]] = []
        skipped_empty = 0
        for idx, clip in enumerate(transcribed):
            if _flag_set(cancel_flag):
                emit_event("cancelled", message="Training cancelled during SNAC audio encoding.")
                return 0
            wav_24k = _load_audio_mono(clip.audio_path, ORPHEUS_SAMPLE_RATE, effective_max_sec)
            audio_tokens = encode_waveform_to_orpheus_tokens(wav_24k, snac_model, device)
            if len(audio_tokens) < ORPHEUS_TOKENS_PER_FRAME:
                skipped_empty += 1
                continue
            encoded_audio.append((clip.transcript, audio_tokens))
            if (idx + 1) % 10 == 0 or (idx + 1) == len(transcribed):
                emit_event("log", message=f"Encoded {idx + 1}/{len(transcribed)} voice clips into 24 kHz SNAC tokens.")

        encoded_audio_val: List[Tuple[str, List[int]]] = []
        for clip in val_voice_clips:
            wav_24k = _load_audio_mono(clip.audio_path, ORPHEUS_SAMPLE_RATE, effective_max_sec)
            audio_tokens = encode_waveform_to_orpheus_tokens(wav_24k, snac_model, device)
            if len(audio_tokens) >= ORPHEUS_TOKENS_PER_FRAME:
                encoded_audio_val.append((clip.transcript, audio_tokens))

        del snac_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if not encoded_audio:
            emit_event("error", message="No audio clips produced valid 24 kHz SNAC tokens. Verify your .wav files contain audible speech.")
            return 1
        if skipped_empty:
            emit_event("log", message=f"Skipped {skipped_empty} near-silent clip(s) with insufficient audio tokens.")

        emit_event("stage", stage=f"Loading {model_spec.short_name} base model...")
        tokenizer = AutoTokenizer.from_pretrained(config.base_model.strip())
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = ORPHEUS_PAD_TOKEN

        use_qlora = bool(config.use_4bit_qlora)
        if use_qlora:
            if device.type != "cuda":
                emit_event(
                    "error",
                    message="4-Bit QLoRA requires an NVIDIA CUDA GPU. Turn off 4-Bit QLoRA on Step 3 or enable Dry-Run Mode.",
                )
                return 1
            from peft import prepare_model_for_kbit_training
            from transformers import BitsAndBytesConfig

            __import__("bitsandbytes")
            emit_event("log", message="Loading Orpheus 3B in 4-bit NF4 QLoRA mode via bitsandbytes...")
            qcfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=weight_dtype,
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                config.base_model.strip(),
                quantization_config=qcfg,
                device_map="auto",
            )
            base_model = prepare_model_for_kbit_training(
                base_model,
                use_gradient_checkpointing=config.gradient_checkpointing,
                gradient_checkpointing_kwargs={"use_reentrant": False},
            )
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                config.base_model.strip(),
                torch_dtype=weight_dtype,
            ).to(device)
            if config.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
                base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

        base_model.config.use_cache = False
        model = get_peft_model(
            base_model,
            LoraConfig(
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=0.05,
                bias="none",
                task_type="CAUSAL_LM",
                target_modules=list(model_spec.lora_target_modules),
            ),
        )

        max_seq = max(512, int(config.max_seq_length or 2048))
        speaker_label = (config.speaker_name or config.safe_project_slug()).strip()
        def _build_orpheus_rows(pairs: List[Tuple[str, List[int]]]) -> List[Tuple[List[int], List[int]]]:
            rows: List[Tuple[List[int], List[int]]] = []
            for transcript, audio_tokens in pairs:
                prompt_str = format_orpheus_prompt_text(transcript, speaker_label)
                text_ids = list(tokenizer(prompt_str, add_special_tokens=False).input_ids)
                in_ids, lbls = build_orpheus_training_sequence(text_ids, audio_tokens)
                if len(in_ids) > max_seq:
                    prompt_len = len(in_ids) - len(audio_tokens) - 2
                    avail_audio = max(0, max_seq - prompt_len - 2)
                    avail_audio -= avail_audio % ORPHEUS_TOKENS_PER_FRAME
                    if avail_audio < ORPHEUS_TOKENS_PER_FRAME:
                        continue
                    in_ids, lbls = build_orpheus_training_sequence(text_ids, audio_tokens[:avail_audio])
                rows.append((in_ids, lbls))
            return rows

        orpheus_rows = _build_orpheus_rows(encoded_audio)
        orpheus_val_rows = _build_orpheus_rows(encoded_audio_val)

        if not orpheus_rows:
            emit_event("error", message="All Orpheus training examples exceeded max sequence length. Raise Max Sequence Length or shorten clips.")
            return 1

        class OrpheusDataset(Dataset):
            def __init__(self, rows: List[Tuple[List[int], List[int]]]) -> None:
                self._rows = rows

            def __len__(self) -> int:
                return len(self._rows)

            def __getitem__(self, idx: int):
                ids, lbls = self._rows[idx]
                return {"input_ids": ids, "labels": lbls}

        def _collate_orpheus(batch):
            max_l = max(len(b["input_ids"]) for b in batch)
            in_ids, attn, lbls = [], [], []
            for b in batch:
                pad_n = max_l - len(b["input_ids"])
                in_ids.append(b["input_ids"] + [ORPHEUS_PAD_TOKEN] * pad_n)
                attn.append([1] * len(b["input_ids"]) + [0] * pad_n)
                lbls.append(b["labels"] + [-100] * pad_n)
            return {
                "input_ids": torch.tensor(in_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn, dtype=torch.long),
                "labels": torch.tensor(lbls, dtype=torch.long),
            }

        dataloader = DataLoader(OrpheusDataset(orpheus_rows), batch_size=config.batch_size, shuffle=True, collate_fn=_collate_orpheus)
        if orpheus_val_rows:
            val_voice_loader = DataLoader(OrpheusDataset(orpheus_val_rows), batch_size=1, shuffle=False, collate_fn=_collate_orpheus)
        target_dev = next(model.parameters()).device

        def forward_step(b):
            return model(
                input_ids=b["input_ids"].to(target_dev),
                attention_mask=b["attention_mask"].to(target_dev),
                labels=b["labels"].to(target_dev),
            ).loss

        def save_fn(path: Path) -> None:
            model.save_pretrained(str(path))
            tokenizer.save_pretrained(str(path))

    elif model_family == ModelFamily.VOXCPM2:
        from huggingface_hub import snapshot_download
        from voxcpm.model.voxcpm2 import LoRAConfig as VoxCPMLoRAConfig  # type: ignore
        from voxcpm.model.voxcpm2 import VoxCPM2Model  # type: ignore

        from lora_studio.core.phonetics import clean_text_for_tts
        from lora_studio.core.voxcpm_bridge import (
            VOXCPM2_ENCODE_SAMPLE_RATE,
            collate_voxcpm_batch,
            enable_voxcpm_gradient_checkpointing,
            pack_voxcpm_tts_sample,
            save_voxcpm_lora_checkpoint,
        )

        repo_or_dir = config.base_model.strip()
        if Path(repo_or_dir).is_dir():
            local_vox_dir = repo_or_dir
        else:
            emit_event("stage", stage=f"Downloading {model_spec.short_name} snapshot ({repo_or_dir})...")
            local_vox_dir = snapshot_download(repo_id=repo_or_dir)

        emit_event("stage", stage=f"Loading {model_spec.short_name} (2B 48 kHz TTS) with native LoRA layers...")
        vox_lora_cfg = VoxCPMLoRAConfig(
            enable_lm=True,
            enable_dit=True,
            enable_proj=False,
            r=int(config.lora_rank),
            alpha=int(config.lora_alpha),
            dropout=0.05,
        )
        model = VoxCPM2Model.from_local(
            local_vox_dir,
            optimize=False,
            training=True,
            device=str(device),
            lora_config=vox_lora_cfg,
        )
        encode_sr = int(getattr(model.audio_vae, "sample_rate", VOXCPM2_ENCODE_SAMPLE_RATE))
        patch_size = int(getattr(model, "patch_size", 4))
        max_seq = max(512, int(config.max_seq_length or 2048))

        # Pre-encode all training & validation clips once through AudioVAEV2, then offload VAE to CPU to save VRAM!
        emit_event("stage", stage=f"Pre-encoding voice clips with VoxCPM2 AudioVAE V2 ({encode_sr} Hz -> 48 kHz latents)...")
        model.audio_vae = model.audio_vae.to(device, dtype=torch.float32).eval()

        def _pack_vox_clips(clip_list):
            packed_rows: List[Dict[str, Any]] = []
            skipped = 0
            for idx_c, clip in enumerate(clip_list):
                if _flag_set(cancel_flag):
                    return None, skipped
                clean_tx = clean_text_for_tts(clip.transcript).strip()
                if not clean_tx:
                    skipped += 1
                    continue
                wav_enc = _load_audio_mono(clip.audio_path, encode_sr, effective_max_sec)
                text_ids = list(model.text_tokenizer(clean_tx))
                sample = pack_voxcpm_tts_sample(
                    text_ids,
                    wav_enc,
                    model.audio_vae,
                    patch_size=patch_size,
                    encode_sample_rate=encode_sr,
                    max_len=max_seq,
                )
                if sample is None:
                    skipped += 1
                    continue
                packed_rows.append(sample)
                if (idx_c + 1) % 10 == 0 or (idx_c + 1) == len(clip_list):
                    emit_event("log", message=f"Encoded {idx_c + 1}/{len(clip_list)} voice clips with AudioVAE V2.")
            return packed_rows, skipped

        vox_train_rows, vox_skipped = _pack_vox_clips(transcribed)
        if vox_train_rows is None:
            emit_event("cancelled", message="Training cancelled during VoxCPM2 AudioVAE encoding.")
            return 0
        vox_val_rows: List[Dict[str, Any]] = []
        if val_voice_clips:
            vr, _ = _pack_vox_clips(val_voice_clips)
            if vr is None:
                emit_event("cancelled", message="Training cancelled during VoxCPM2 validation encoding.")
                return 0
            vox_val_rows = vr

        if not vox_train_rows:
            emit_event("error", message="No audio clips produced valid VoxCPM2 AudioVAE features. Verify your .wav files contain audible speech.")
            return 1
        if vox_skipped:
            emit_event("log", message=f"Skipped {vox_skipped} short or empty clip(s) during VoxCPM2 AudioVAE encoding.")

        # Offload frozen AudioVAE to CPU and drop unused inference KV caches (~2.5 GB VRAM saved for 16 GB GPUs!)
        model.audio_vae = model.audio_vae.to("cpu")
        if hasattr(model, "base_lm"):
            model.base_lm.kv_cache = None
        if hasattr(model, "residual_lm"):
            model.residual_lm.kv_cache = None

        # Cast frozen base model weights to BF16/FP16 on GPU, keeping trainable LoRA A/B weights in FP32
        dtype_name = "bfloat16" if weight_dtype == torch.bfloat16 else ("float16" if weight_dtype == torch.float16 else "float32")
        model.config.dtype = dtype_name
        for name, param in model.named_parameters():
            if name.startswith("audio_vae."):
                param.requires_grad = False
                continue
            if "lora_" in name:
                param.data = param.data.to(device=device, dtype=torch.float32)
                param.requires_grad = True
            else:
                param.data = param.data.to(device=device, dtype=weight_dtype)
                param.requires_grad = False
        for name, buf in model.named_buffers():
            if name.startswith("audio_vae."):
                continue
            if buf.is_floating_point():
                buf.data = buf.data.to(device=device, dtype=weight_dtype)
            else:
                buf.data = buf.data.to(device=device)

        if config.gradient_checkpointing:
            enable_voxcpm_gradient_checkpointing(model)
            emit_event("log", message="Enabled non-reentrant gradient checkpointing on VoxCPM2 MiniCPM blocks.")

        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        class VoxCPMDataset(Dataset):
            def __init__(self, rows: List[Dict[str, Any]]) -> None:
                self._rows = rows

            def __len__(self) -> int:
                return len(self._rows)

            def __getitem__(self, idx: int):
                return self._rows[idx]

        dataloader = DataLoader(
            VoxCPMDataset(vox_train_rows),
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=collate_voxcpm_batch,
        )
        if vox_val_rows:
            val_voice_loader = DataLoader(
                VoxCPMDataset(vox_val_rows),
                batch_size=1,
                shuffle=False,
                collate_fn=collate_voxcpm_batch,
            )

        amp_enabled = device.type == "cuda" and weight_dtype in (torch.bfloat16, torch.float16)

        def forward_step(b):
            with torch.amp.autocast(device_type=device.type, dtype=weight_dtype, enabled=amp_enabled):
                outputs = model(
                    text_tokens=b["text_tokens"],
                    text_mask=b["text_mask"],
                    audio_feats=b["audio_feats"],
                    audio_mask=b["audio_mask"],
                    loss_mask=b["loss_mask"],
                    position_ids=b["position_ids"],
                    labels=b["labels"],
                )
                return outputs["loss/diff"] + outputs["loss/stop"]

        def save_fn(path: Path) -> None:
            save_voxcpm_lora_checkpoint(
                model,
                path,
                base_model=config.base_model.strip(),
                r=int(config.lora_rank),
                alpha=int(config.lora_alpha),
                dropout=0.05,
                enable_lm=True,
                enable_dit=True,
                enable_proj=False,
            )
    else:
        emit_event("error", message=f"Unsupported voice model family: {config.model_family}")
        return 1

    def _voice_val_fn(_ep: int) -> Optional[float]:
        if val_voice_loader is None:
            return None
        model.eval()
        vals: List[float] = []
        val_seed = int(config.seed) + 1000
        rng_devices = (
            [device.index if device.index is not None else 0]
            if device.type == "cuda"
            else []
        )
        try:
            # Seed the held-out check deterministically so stochastic diffusion noise stays identical across epochs!
            with torch.random.fork_rng(devices=rng_devices, enabled=True):
                torch.manual_seed(val_seed)
                if device.type == "cuda":
                    torch.cuda.manual_seed_all(val_seed)
                with torch.no_grad():
                    for vb in val_voice_loader:
                        vals.append(float(forward_step(vb).detach().item()))
        finally:
            model.train()
        return (sum(vals) / len(vals)) if vals else None

    voice_val_fn = _voice_val_fn if val_voice_loader is not None else None

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    emit_event(
        "log",
        message=(
            f"Starting {model_spec.name} Voice LoRA training on {device} "
            f"(clips={len(transcribed)}, rank={config.lora_rank}, sample_rate={config.sample_rate}Hz, out={out_dir})."
        ),
    )
    emit_event("stage", stage=f"Training {model_spec.short_name} Voice LoRA...")
    model.train()

    voice_run_metrics: Dict[str, Any] = {}
    status, global_step, final_loss, best_loss, elapsed_seconds, checkpoints = _run_training_loop(
        config=config,
        out_dir=out_dir,
        dataloader=dataloader,
        trainable_params=trainable_params,
        forward_step=forward_step,
        save_fn=save_fn,
        use_grad_scaler=use_grad_scaler,
        cancel_flag=cancel_flag,
        save_cancel_flag=save_cancel_flag,
        val_fn=voice_val_fn,
        run_metrics=voice_run_metrics,
    )
    if status == "cancelled":
        return 0

    if status == "completed":
        emit_event("stage", stage="Saving final Voice LoRA adapter...")
        save_fn(out_dir)

    adapter_file = out_dir / "adapter_model.safetensors"
    _save_run_metadata(
        out_dir,
        config,
        {
            "dry_run": False,
            "stopped_early_saved": status == "saved_and_stopped",
            "items": len(transcribed),
            "val_items": len(val_voice_clips),
            "total_steps": global_step,
            "final_loss": round(final_loss, 5),
            "best_loss": round(best_loss, 5) if best_loss is not None else None,
            "elapsed_seconds": elapsed_seconds,
            "checkpoints": checkpoints,
            "output_file": str(out_dir),
            **(
                {"voice_filter_summary": ds_summary.filter_stats.to_metadata_dict()}
                if ds_summary.filter_stats is not None
                else {}
            ),
            **voice_run_metrics,
        },
    )
    emit_event(
        "completed",
        output_dir=str(out_dir),
        output_file=str(out_dir),
        final_loss=round(final_loss, 5),
        dry_run=False,
        stopped_early_saved=status == "saved_and_stopped",
    )
    return 0


def run_training(
    config: TrainingConfig,
    cancel_flag: Optional[Path] = None,
    save_cancel_flag: Optional[Path] = None,
) -> int:
    """Entry point routing to Dry-Run or real Image / Text / Voice LoRA training."""
    start_run_log()
    try:
        if config.dry_run:
            return _run_dry_run(config, cancel_flag=cancel_flag, save_cancel_flag=save_cancel_flag)

        ok, missing = _check_ml_imports(config)
        if not ok:
            emit_event(
                "error",
                message=(
                    f"Required training packages are missing: {', '.join(missing)}. "
                    "Open 'Learn & Setup' and click 'Install / Update GPU Training Engine' (or run Setup_Training_Engine.bat)."
                ),
            )
            return 2

        modality = config.get_modality()
        if modality == Modality.IMAGE:
            return _run_image_training(config, cancel_flag=cancel_flag, save_cancel_flag=save_cancel_flag)
        if modality == Modality.TEXT:
            return _run_text_training(config, cancel_flag=cancel_flag, save_cancel_flag=save_cancel_flag)
        if modality == Modality.VOICE:
            return _run_voice_training(config, cancel_flag=cancel_flag, save_cancel_flag=save_cancel_flag)

        emit_event("error", message=f"Unsupported modality: {config.modality}")
        return 1
    except Exception as exc:
        emit_event("error", message=f"{type(exc).__name__}: {exc}")
        return 1
    finally:
        stop_run_log()
