"""Guided model definitions and training presets with plain-English explanations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple


class ModelFamily(str, Enum):
    SD15 = "sd15"
    SDXL = "sdxl"
    FLUX = "flux"


class QualityPreset(str, Enum):
    BEGINNER = "beginner"
    BALANCED = "balanced"
    HIGH_QUALITY = "high_quality"


@dataclass(frozen=True)
class ModelSpec:
    id: ModelFamily
    name: str
    short_name: str
    default_repo_id: str
    resolution: int
    min_vram_gb: float
    recommended_vram_gb: float
    summary: str
    best_for: str
    beginner_note: str
    default_precision: str
    lora_target_modules: Tuple[str, ...]


@dataclass(frozen=True)
class PresetHyperparams:
    lora_rank: int
    lora_alpha: int
    learning_rate: float
    epochs: int
    batch_size: int
    gradient_accumulation_steps: int
    lr_scheduler: str
    lr_warmup_steps: int
    mixed_precision: str
    gradient_checkpointing: bool
    resolution: int
    save_every_n_epochs: int
    estimated_vram_gb: float
    estimated_time_hint: str


@dataclass(frozen=True)
class PresetSpec:
    id: QualityPreset
    name: str
    badge: str
    tagline: str
    plain_english: str
    when_to_use: str
    accent_hex: str
    per_model: Dict[ModelFamily, PresetHyperparams]


MODEL_SPECS: Dict[ModelFamily, ModelSpec] = {
    ModelFamily.SD15: ModelSpec(
        id=ModelFamily.SD15,
        name="Stable Diffusion 1.5",
        short_name="SD 1.5",
        default_repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        resolution=512,
        min_vram_gb=6.0,
        recommended_vram_gb=8.0,
        summary="Fast, lightweight, and forgiving — the easiest way to learn LoRA training.",
        best_for="Quick experiments, stylized art, learning how captions and trigger words behave.",
        beginner_note="Trains at 512x512 in just a few minutes on modern GPUs and uses very little VRAM.",
        default_precision="fp16",
        lora_target_modules=("to_k", "to_q", "to_v", "to_out.0"),
    ),
    ModelFamily.SDXL: ModelSpec(
        id=ModelFamily.SDXL,
        name="Stable Diffusion XL (SDXL 1.0)",
        short_name="SDXL",
        default_repo_id="stabilityai/stable-diffusion-xl-base-1.0",
        resolution=1024,
        min_vram_gb=10.0,
        recommended_vram_gb=12.0,
        summary="Sharp 1024x1024 images with a huge ecosystem of community checkpoints.",
        best_for="Characters, products, portraits, and art styles with crisp detail.",
        beginner_note="Great sweet spot on a 12-16 GB GPU. Gives noticeably higher detail than SD 1.5.",
        default_precision="bf16",
        lora_target_modules=("to_k", "to_q", "to_v", "to_out.0"),
    ),
    ModelFamily.FLUX: ModelSpec(
        id=ModelFamily.FLUX,
        name="Flux.1 (Dev / Schnell)",
        short_name="Flux.1",
        default_repo_id="black-forest-labs/FLUX.1-dev",
        resolution=1024,
        min_vram_gb=12.0,
        recommended_vram_gb=16.0,
        summary="Next-generation photorealism, anatomy, and prompt following.",
        best_for="Photorealistic subjects, text rendering, and natural-language captions.",
        beginner_note=(
            "Uses the most VRAM. Gradient checkpointing + bf16 are enabled automatically so it can "
            "fit on 16 GB cards. Note: FLUX.1-dev requires accepting its Hugging Face license."
        ),
        default_precision="bf16",
        lora_target_modules=("to_k", "to_q", "to_v", "to_out.0"),
    ),
}


PRESET_SPECS: Dict[QualityPreset, PresetSpec] = {
    QualityPreset.BEGINNER: PresetSpec(
        id=QualityPreset.BEGINNER,
        name="Beginner — Fast & Safe",
        badge="Recommended First Run",
        tagline="Quick results with gentle settings that avoid ruining your model.",
        plain_english=(
            "Uses a compact LoRA size and a safe learning pace so you can test your images and "
            "captions quickly without overfitting (memorizing the exact training photos)."
        ),
        when_to_use="Your first test run, small datasets (10-20 images), or checking if your captions work.",
        accent_hex="#10B981",
        per_model={
            ModelFamily.SD15: PresetHyperparams(
                lora_rank=8,
                lora_alpha=8,
                learning_rate=1e-4,
                epochs=8,
                batch_size=1,
                gradient_accumulation_steps=2,
                lr_scheduler="cosine",
                lr_warmup_steps=20,
                mixed_precision="fp16",
                gradient_checkpointing=True,
                resolution=512,
                save_every_n_epochs=4,
                estimated_vram_gb=5.5,
                estimated_time_hint="~3-6 min (15 images)",
            ),
            ModelFamily.SDXL: PresetHyperparams(
                lora_rank=8,
                lora_alpha=8,
                learning_rate=8e-5,
                epochs=8,
                batch_size=1,
                gradient_accumulation_steps=2,
                lr_scheduler="cosine",
                lr_warmup_steps=20,
                mixed_precision="bf16",
                gradient_checkpointing=True,
                resolution=1024,
                save_every_n_epochs=4,
                estimated_vram_gb=10.5,
                estimated_time_hint="~8-15 min (15 images)",
            ),
            ModelFamily.FLUX: PresetHyperparams(
                lora_rank=8,
                lora_alpha=8,
                learning_rate=1e-4,
                epochs=6,
                batch_size=1,
                gradient_accumulation_steps=4,
                lr_scheduler="constant_with_warmup",
                lr_warmup_steps=20,
                mixed_precision="bf16",
                gradient_checkpointing=True,
                resolution=768,
                save_every_n_epochs=3,
                estimated_vram_gb=13.5,
                estimated_time_hint="~15-25 min (15 images)",
            ),
        },
    ),
    QualityPreset.BALANCED: PresetSpec(
        id=QualityPreset.BALANCED,
        name="Balanced — Everyday Sweet Spot",
        badge="Best All-Rounder",
        tagline="Great likeness and flexibility without slow training times.",
        plain_english=(
            "Doubles the LoRA capacity so it captures faces, outfits, and art styles cleanly while "
            "still letting you mix your LoRA into new scenes and prompts."
        ),
        when_to_use="Most real projects with 15-40 well-captioned images (characters, products, styles).",
        accent_hex="#3B82F6",
        per_model={
            ModelFamily.SD15: PresetHyperparams(
                lora_rank=16,
                lora_alpha=16,
                learning_rate=1e-4,
                epochs=12,
                batch_size=1,
                gradient_accumulation_steps=4,
                lr_scheduler="cosine",
                lr_warmup_steps=40,
                mixed_precision="fp16",
                gradient_checkpointing=True,
                resolution=512,
                save_every_n_epochs=3,
                estimated_vram_gb=6.5,
                estimated_time_hint="~6-12 min (20 images)",
            ),
            ModelFamily.SDXL: PresetHyperparams(
                lora_rank=16,
                lora_alpha=16,
                learning_rate=1e-4,
                epochs=12,
                batch_size=1,
                gradient_accumulation_steps=4,
                lr_scheduler="cosine",
                lr_warmup_steps=40,
                mixed_precision="bf16",
                gradient_checkpointing=True,
                resolution=1024,
                save_every_n_epochs=3,
                estimated_vram_gb=12.0,
                estimated_time_hint="~15-25 min (20 images)",
            ),
            ModelFamily.FLUX: PresetHyperparams(
                lora_rank=16,
                lora_alpha=16,
                learning_rate=1e-4,
                epochs=10,
                batch_size=1,
                gradient_accumulation_steps=4,
                lr_scheduler="cosine",
                lr_warmup_steps=40,
                mixed_precision="bf16",
                gradient_checkpointing=True,
                resolution=1024,
                save_every_n_epochs=2,
                estimated_vram_gb=15.0,
                estimated_time_hint="~25-45 min (20 images)",
            ),
        },
    ),
    QualityPreset.HIGH_QUALITY: PresetSpec(
        id=QualityPreset.HIGH_QUALITY,
        name="High Quality — Maximum Detail",
        badge="Deep & Detailed",
        tagline="Higher LoRA capacity and slower, finer learning for crisp results.",
        plain_english=(
            "Uses a larger LoRA rank with a gentler learning rate and more passes over your dataset. "
            "Captures intricate textures, fine art styles, and subtle details — takes longer to train."
        ),
        when_to_use="Larger, clean datasets (25-100 images) when you want maximum fidelity.",
        accent_hex="#8B5CF6",
        per_model={
            ModelFamily.SD15: PresetHyperparams(
                lora_rank=32,
                lora_alpha=16,
                learning_rate=6e-5,
                epochs=16,
                batch_size=1,
                gradient_accumulation_steps=4,
                lr_scheduler="cosine",
                lr_warmup_steps=60,
                mixed_precision="fp16",
                gradient_checkpointing=True,
                resolution=512,
                save_every_n_epochs=4,
                estimated_vram_gb=7.5,
                estimated_time_hint="~12-20 min (30 images)",
            ),
            ModelFamily.SDXL: PresetHyperparams(
                lora_rank=32,
                lora_alpha=16,
                learning_rate=6e-5,
                epochs=16,
                batch_size=1,
                gradient_accumulation_steps=4,
                lr_scheduler="cosine",
                lr_warmup_steps=60,
                mixed_precision="bf16",
                gradient_checkpointing=True,
                resolution=1024,
                save_every_n_epochs=4,
                estimated_vram_gb=13.5,
                estimated_time_hint="~25-45 min (30 images)",
            ),
            ModelFamily.FLUX: PresetHyperparams(
                lora_rank=32,
                lora_alpha=16,
                learning_rate=8e-5,
                epochs=14,
                batch_size=1,
                gradient_accumulation_steps=4,
                lr_scheduler="cosine",
                lr_warmup_steps=60,
                mixed_precision="bf16",
                gradient_checkpointing=True,
                resolution=1024,
                save_every_n_epochs=2,
                estimated_vram_gb=15.5,
                estimated_time_hint="~45-80 min (30 images)",
            ),
        },
    ),
}


def get_model_spec(model: ModelFamily) -> ModelSpec:
    return MODEL_SPECS[model]


def get_preset_spec(preset: QualityPreset) -> PresetSpec:
    return PRESET_SPECS[preset]


def get_preset_params(model: ModelFamily, preset: QualityPreset) -> PresetHyperparams:
    return PRESET_SPECS[preset].per_model[model]


def evaluate_vram_fit(
    gpu_vram_gb: float | None,
    estimated_vram_gb: float,
) -> Tuple[str, str, str]:
    """Return (status, headline, plain_english_advice) comparing GPU VRAM to preset needs."""
    if gpu_vram_gb is None or gpu_vram_gb <= 0:
        return (
            "unknown",
            f"Estimated need: ~{estimated_vram_gb:.1f} GB VRAM",
            "No NVIDIA GPU was detected. You can still preview the app or run Practice Dry-Run mode.",
        )

    headroom = gpu_vram_gb - estimated_vram_gb
    if headroom >= 2.0:
        return (
            "great",
            f"Fits comfortably ({estimated_vram_gb:.1f} GB / {gpu_vram_gb:.1f} GB VRAM)",
            "Your GPU has plenty of headroom for this model and preset.",
        )
    if headroom >= 0.0:
        return (
            "tight",
            f"Fits tightly ({estimated_vram_gb:.1f} GB / {gpu_vram_gb:.1f} GB VRAM)",
            "Should work with Gradient Checkpointing on. Close games or browsers using GPU memory first.",
        )
    return (
        "too_low",
        f"May exceed VRAM ({estimated_vram_gb:.1f} GB needed vs {gpu_vram_gb:.1f} GB available)",
        "Consider switching to the Beginner preset, lowering Resolution, or choosing SDXL / SD 1.5.",
    )
