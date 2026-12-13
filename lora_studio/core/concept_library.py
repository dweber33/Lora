"""3-Depth Concept Library loader and quantitative educational calculators (VRAM, LoRA Anatomy, LR Curve)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    QualityPreset,
    get_model_spec,
    get_preset_params,
)


class LearningDepth(str, Enum):
    SIMPLE = "simple"
    WHY = "why"
    UNDER_THE_HOOD = "under_the_hood"

    @property
    def label(self) -> str:
        return {
            LearningDepth.SIMPLE: "Simple",
            LearningDepth.WHY: "Why",
            LearningDepth.UNDER_THE_HOOD: "Under the hood",
        }[self]


@dataclass(frozen=True)
class Concept:
    id: str
    title: str
    category: str
    simple: str
    why: str
    under_the_hood: str
    graph_id: str = ""
    related: Tuple[str, ...] = ()
    sources: Tuple[str, ...] = ()

    def text_for_depth(self, depth: LearningDepth | str) -> str:
        d = LearningDepth(depth) if isinstance(depth, str) else depth
        if d == LearningDepth.SIMPLE:
            return self.simple
        if d == LearningDepth.WHY:
            return self.why
        return self.under_the_hood


CONCEPTS_YAML_PATH = Path(__file__).with_name("concepts.yaml")


@lru_cache(maxsize=1)
def load_concepts() -> Dict[str, Concept]:
    """Load the 3-depth YAML concept library once and cache it in memory."""
    raw = yaml.safe_load(CONCEPTS_YAML_PATH.read_text(encoding="utf-8")) or {}
    out: Dict[str, Concept] = {}
    for entry in raw.get("concepts", []):
        cid = str(entry["id"]).strip()
        out[cid] = Concept(
            id=cid,
            title=str(entry.get("title", cid)),
            category=str(entry.get("category", "General")),
            simple=str(entry.get("simple", "")).strip(),
            why=str(entry.get("why", "")).strip(),
            under_the_hood=str(entry.get("under_the_hood", "")).strip(),
            graph_id=str(entry.get("graph_id", "") or "").strip(),
            related=tuple(str(x) for x in (entry.get("related") or ())),
            sources=tuple(str(x) for x in (entry.get("sources") or ())),
        )
    return out


def list_concepts() -> List[Concept]:
    return list(load_concepts().values())


def get_concept(concept_id: str) -> Optional[Concept]:
    return load_concepts().get(concept_id)


def render_concept_tooltip(concept_id: str, depth: LearningDepth | str = LearningDepth.SIMPLE) -> str:
    """Format a plain-text tooltip respecting the user's chosen learning depth."""
    c = get_concept(concept_id)
    if c is None:
        return ""
    d = LearningDepth(depth) if isinstance(depth, str) else depth
    if d == LearningDepth.SIMPLE:
        return f"{c.title}\n{c.simple}"
    if d == LearningDepth.WHY:
        return f"{c.title}\n{c.simple}\n\nWhy: {c.why}"
    src_block = ("\n\nSources:\n• " + "\n• ".join(c.sources)) if c.sources else ""
    return f"{c.title}\n{c.simple}\n\nWhy: {c.why}\n\nUnder the hood: {c.under_the_hood}{src_block}"


# ---------------------------------------------------------------------------
# Quantitative educational models driven by the user's real settings & GPU
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LoRAAnatomyStats:
    model_short_name: str
    rank: int
    alpha: int
    base_params_m: float
    trainable_params: int
    trainable_pct: float
    estimated_file_mb: float
    example_layer_in: int
    example_layer_out: int
    num_adapted_layers: int
    takeaway: str


# Representative model architectures for honest parameter & file-size calculations
_MODEL_ARCH_PARAMS: Dict[ModelFamily, Dict[str, float | int]] = {
    ModelFamily.SD15: {"base_m": 860.0, "d_in": 768, "d_out": 768, "layers": 128},
    ModelFamily.SDXL: {"base_m": 2560.0, "d_in": 1280, "d_out": 1280, "layers": 280},
    ModelFamily.FLUX: {"base_m": 11900.0, "d_in": 3072, "d_out": 3072, "layers": 228},
    ModelFamily.QWEN25_3B: {"base_m": 3090.0, "d_in": 2048, "d_out": 2048, "layers": 252},
    ModelFamily.LLAMA32_3B: {"base_m": 3210.0, "d_in": 3072, "d_out": 3072, "layers": 196},
    ModelFamily.QWEN25_7B: {"base_m": 7610.0, "d_in": 3584, "d_out": 3584, "layers": 196},
    ModelFamily.VOXCPM2: {"base_m": 2000.0, "d_in": 1536, "d_out": 1536, "layers": 144},
    ModelFamily.ORPHEUS_3B: {"base_m": 3300.0, "d_in": 3072, "d_out": 3072, "layers": 196},
    ModelFamily.SPEECHT5_TTS: {"base_m": 144.0, "d_in": 768, "d_out": 768, "layers": 108},
    ModelFamily.WHISPER_SMALL: {"base_m": 244.0, "d_in": 768, "d_out": 768, "layers": 72},
    ModelFamily.WHISPER_MEDIUM: {"base_m": 769.0, "d_in": 1024, "d_out": 1024, "layers": 144},
}


def compute_lora_anatomy(model_family: ModelFamily, rank: int, alpha: int) -> LoRAAnatomyStats:
    """Compute real low-rank trainable parameter count, % of base model, and .safetensors file size."""
    spec = get_model_spec(model_family)
    arch = _MODEL_ARCH_PARAMS[model_family]
    r = max(1, int(rank))
    a = max(1, int(alpha))
    d_in = int(arch["d_in"])
    d_out = int(arch["d_out"])
    layers = int(arch["layers"])
    base_m = float(arch["base_m"])

    # Each LoRA adapter adds A (r × d_in) + B (d_out × r)
    trainable = layers * r * (d_in + d_out)
    pct = (trainable / (base_m * 1_000_000.0)) * 100.0
    # Saved in bf16/fp16 (2 bytes/param) + small safetensors header overhead
    file_mb = max(0.5, (trainable * 2.0) / (1024.0 * 1024.0) + 0.15)
    scale = a / float(r)

    takeaway = (
        f"Rank {r} trains {trainable / 1e6:.2f}M parameters ({pct:.2f}% of {spec.short_name}'s "
        f"{base_m / 1000.0:.2f}B weights) — saving as a tiny ~{file_mb:.1f} MB LoRA (scale α/r = {scale:.2f}×)."
    )
    return LoRAAnatomyStats(
        model_short_name=spec.short_name,
        rank=r,
        alpha=a,
        base_params_m=base_m,
        trainable_params=trainable,
        trainable_pct=pct,
        estimated_file_mb=file_mb,
        example_layer_in=d_in,
        example_layer_out=d_out,
        num_adapted_layers=layers,
        takeaway=takeaway,
    )


@dataclass(frozen=True)
class VRAMBreakdown:
    weights_gb: float
    lora_gb: float
    optimizer_gb: float
    activations_gb: float
    total_gb: float
    gpu_total_gb: float
    status: str  # "great" | "tight" | "too_low" | "unknown"
    takeaway: str


def estimate_vram_breakdown(
    model_family: ModelFamily,
    preset: QualityPreset,
    *,
    use_4bit_qlora: bool,
    gradient_checkpointing: bool,
    rank: int,
    batch_size: int = 1,
    gpu_vram_gb: Optional[float] = None,
) -> VRAMBreakdown:
    """Estimate realistic VRAM split across Base Weights, LoRA, AdamW Optimizer, and Activations."""
    arch = _MODEL_ARCH_PARAMS[model_family]
    base_b = float(arch["base_m"]) / 1000.0  # billions of params
    anatomy = compute_lora_anatomy(model_family, rank, rank)

    # Bytes per frozen base parameter
    if use_4bit_qlora and get_model_spec(model_family).supports_qlora:
        bytes_per_param = 0.62  # 4-bit NF4 + double quant scales + unquantized norms/lm_head
    elif model_family == ModelFamily.SPEECHT5_TTS:
        bytes_per_param = 4.0  # fp32
    else:
        bytes_per_param = 2.0  # bf16 / fp16

    weights_gb = max(0.4, base_b * bytes_per_param * 1.08)
    # Trainable LoRA weights (fp32 master copy = 4 bytes) + gradients (4 bytes)
    lora_gb = max(0.05, (anatomy.trainable_params * 8.0) / (1024**3))
    # AdamW stores 2 fp32 moments (m, v) per trainable parameter = 8 bytes
    optimizer_gb = max(0.05, (anatomy.trainable_params * 8.0) / (1024**3))

    hp = get_preset_params(model_family, preset)
    # Activations + CUDA workspace overhead
    base_act = max(1.0, hp.estimated_vram_gb - (weights_gb + lora_gb + optimizer_gb))
    if not gradient_checkpointing:
        base_act *= 1.65
    if batch_size > 1:
        base_act *= 1.0 + 0.55 * (batch_size - 1)
    activations_gb = round(max(0.8, base_act), 2)

    weights_gb = round(weights_gb, 2)
    lora_gb = round(lora_gb, 2)
    optimizer_gb = round(optimizer_gb, 2)
    total_gb = round(weights_gb + lora_gb + optimizer_gb + activations_gb, 2)
    gpu_gb = float(gpu_vram_gb or 0.0)

    if gpu_gb <= 0:
        status = "unknown"
        takeaway = (
            f"Estimated peak VRAM: ~{total_gb:.1f} GB ({weights_gb:.1f} GB base weights + {activations_gb:.1f} GB activations). "
            "No NVIDIA GPU detected — Dry-Run mode works on CPU."
        )
    elif gpu_gb - total_gb >= 2.0:
        status = "great"
        takeaway = (
            f"Uses ~{total_gb:.1f} GB of your {gpu_gb:.1f} GB GPU ({gpu_gb - total_gb:.1f} GB spare). "
            + ("4-bit NF4 keeps base weights tiny!" if use_4bit_qlora else "Fits comfortably in bf16.")
        )
    elif gpu_gb - total_gb >= 0.0:
        status = "tight"
        takeaway = (
            f"Tight fit (~{total_gb:.1f} GB / {gpu_gb:.1f} GB VRAM) — keep Gradient Checkpointing ON and close GPU-heavy apps."
        )
    else:
        status = "too_low"
        tip = (
            "Enable 4-Bit NF4 QLoRA"
            if (get_model_spec(model_family).supports_qlora and not use_4bit_qlora)
            else ("Enable Gradient Checkpointing" if not gradient_checkpointing else "Lower batch size or pick a lighter model")
        )
        takeaway = f"Likely Out of Memory (~{total_gb:.1f} GB needed vs {gpu_gb:.1f} GB available). Fix: {tip}."

    return VRAMBreakdown(
        weights_gb=weights_gb,
        lora_gb=lora_gb,
        optimizer_gb=optimizer_gb,
        activations_gb=activations_gb,
        total_gb=total_gb,
        gpu_total_gb=gpu_gb,
        status=status,
        takeaway=takeaway,
    )


def compute_lr_schedule_curve(
    peak_lr: float,
    scheduler_name: str,
    warmup_steps: int,
    total_steps: int,
    num_samples: int = 80,
) -> Tuple[List[Tuple[int, float]], str]:
    """Compute (step, lr) points and a one-sentence plain-English takeaway for the LR schedule preview."""
    tot = max(1, int(total_steps))
    warm = max(0, min(int(warmup_steps), tot))
    n = max(10, min(num_samples, tot + 1))

    def _mult(step: int) -> float:
        if warm > 0 and step < warm:
            return float(step) / float(max(1, warm))
        if scheduler_name == "constant_with_warmup":
            return 1.0
        progress = float(step - warm) / float(max(1, tot - warm))
        progress = min(1.0, max(0.0, progress))
        if scheduler_name == "linear":
            return max(0.0, 1.0 - progress)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    pts: List[Tuple[int, float]] = []
    for i in range(n):
        step = int(round((i / float(max(1, n - 1))) * tot))
        pts.append((step, peak_lr * _mult(step)))

    warm_pct = int(round((warm / float(tot)) * 100)) if tot > 0 else 0
    if scheduler_name == "constant_with_warmup":
        takeaway = f"Ramps up for {warm} warmup steps ({warm_pct}%), then holds steady at {peak_lr:.1e} across {tot} steps."
    elif scheduler_name == "linear":
        takeaway = f"Ramps up for {warm} steps ({warm_pct}%), then drops in a straight line from {peak_lr:.1e} to 0 over {tot} steps."
    else:
        takeaway = f"Ramps up for {warm} steps ({warm_pct}%), then glides smoothly along a cosine curve from {peak_lr:.1e} to 0."
    return pts, takeaway


def estimate_run_disk_mb(
    model_family: ModelFamily,
    rank: int,
    epochs: int,
    save_every_n_epochs: int,
) -> float:
    """Estimate disk space needed for final weights + intermediate checkpoints in MB."""
    anatomy = compute_lora_anatomy(model_family, rank, rank)
    n_ckpts = 0
    if save_every_n_epochs > 0 and epochs > 1:
        n_ckpts = sum(1 for ep in range(1, epochs) if ep % save_every_n_epochs == 0)
    # Final adapter + checkpoints + metadata/samples/notebook (~3 MB)
    return round(anatomy.estimated_file_mb * (1 + n_ckpts) + 3.0, 1)


def compute_ema_series(values: List[float], alpha: float = 0.15) -> List[float]:
    """Compute an Exponential Moving Average (EMA) smoothing series over raw noisy training losses."""
    if not values:
        return []
    a = min(1.0, max(0.01, float(alpha)))
    out: List[float] = [float(values[0])]
    for v in values[1:]:
        out.append(a * float(v) + (1.0 - a) * out[-1])
    return out
