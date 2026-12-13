"""Guided modality, model, and preset definitions with honest VRAM requirements."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Tuple


class Modality(str, Enum):
    IMAGE = "image"
    TEXT = "text"
    VOICE = "voice"


class ModelFamily(str, Enum):
    # Image generation models
    SD15 = "sd15"
    SDXL = "sdxl"
    FLUX = "flux"
    # Text / LLM models
    QWEN25_3B = "qwen25_3b"
    LLAMA32_3B = "llama32_3b"
    QWEN25_7B = "qwen25_7b"
    # Voice / Audio models (real audio-grounded models only)
    VOXCPM2 = "voxcpm2"
    ORPHEUS_3B = "orpheus_3b"
    SPEECHT5_TTS = "speecht5_tts"
    WHISPER_SMALL = "whisper_small"
    WHISPER_MEDIUM = "whisper_medium"


class QualityPreset(str, Enum):
    BEGINNER = "beginner"
    BALANCED = "balanced"
    HIGH_QUALITY = "high_quality"


@dataclass(frozen=True)
class ModalitySpec:
    id: Modality
    name: str
    short_name: str
    tagline: str
    dataset_hint: str
    output_hint: str
    accent_hex: str


@dataclass(frozen=True)
class ModelSpec:
    id: ModelFamily
    modality: Modality
    name: str
    short_name: str
    default_repo_id: str
    badge_meta: str
    resolution: int  # Image px; 0 for non-image
    max_seq_length: int  # Text tokens; 0 for non-text
    sample_rate: int  # Voice Hz; 0 for non-voice
    min_vram_gb: float
    recommended_vram_gb: float
    summary: str
    best_for: str
    beginner_note: str
    default_precision: str
    lora_target_modules: Tuple[str, ...]
    supports_qlora: bool = False
    requires_hf_token: bool = False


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
    max_seq_length: int
    sample_rate: int
    use_4bit_qlora: bool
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


MODALITY_SPECS: Dict[Modality, ModalitySpec] = {
    Modality.IMAGE: ModalitySpec(
        id=Modality.IMAGE,
        name="Image LoRA",
        short_name="Images",
        tagline="Teach an image generator a new face, pet, product, or art style.",
        dataset_hint="Folder of 10–30 sharp photos + matching .txt captions",
        output_hint=".safetensors LoRA for ComfyUI, Automatic1111, Forge, or Diffusers",
        accent_hex="#3B82F6",
    ),
    Modality.TEXT: ModalitySpec(
        id=Modality.TEXT,
        name="Text / LLM LoRA",
        short_name="Text / LLM",
        tagline="Teach a language model your writing voice, workflows, or domain Q&A.",
        dataset_hint="JSONL / CSV file of Prompt → Ideal Response or multi-turn chat examples",
        output_hint="PEFT LoRA adapter for Transformers, vLLM, LM Studio, or Ollama",
        accent_hex="#10B981",
    ),
    Modality.VOICE: ModalitySpec(
        id=Modality.VOICE,
        name="Voice / Audio LoRA",
        short_name="Voice / Audio",
        tagline="Clone a realistic 24 kHz studio voice (Orpheus 3B), train SpeechT5 TTS, or adapt Whisper ASR.",
        dataset_hint="Folder of short 3–15s .wav clips + matching transcripts (.txt or metadata.csv)",
        output_hint="PEFT Voice/Audio LoRA adapter (24 kHz Orpheus SNAC, SpeechT5, or Whisper)",
        accent_hex="#8B5CF6",
    ),
}


MODEL_SPECS: Dict[ModelFamily, ModelSpec] = {
    # --- IMAGE MODELS ---
    ModelFamily.SD15: ModelSpec(
        id=ModelFamily.SD15,
        modality=Modality.IMAGE,
        name="Stable Diffusion 1.5",
        short_name="SD 1.5",
        default_repo_id="stable-diffusion-v1-5/stable-diffusion-v1-5",
        badge_meta="512px • 6+ GB VRAM",
        resolution=512,
        max_seq_length=77,
        sample_rate=0,
        min_vram_gb=6.0,
        recommended_vram_gb=8.0,
        summary="Fast, lightweight, and forgiving — the easiest way to learn image LoRA training.",
        best_for="Quick experiments, stylized art, learning how captions and trigger words behave.",
        beginner_note="Trains at 512x512 in bf16 (or fp16 with GradScaler) in minutes on modern GPUs.",
        default_precision="bf16",
        lora_target_modules=("to_k", "to_q", "to_v", "to_out.0"),
    ),
    ModelFamily.SDXL: ModelSpec(
        id=ModelFamily.SDXL,
        modality=Modality.IMAGE,
        name="Stable Diffusion XL (SDXL 1.0)",
        short_name="SDXL",
        default_repo_id="stabilityai/stable-diffusion-xl-base-1.0",
        badge_meta="1024px • 10+ GB VRAM",
        resolution=1024,
        max_seq_length=77,
        sample_rate=0,
        min_vram_gb=10.0,
        recommended_vram_gb=12.0,
        summary="Sharp 1024x1024 images with a huge ecosystem of community checkpoints.",
        best_for="Characters, products, portraits, and art styles with crisp detail.",
        beginner_note="Great sweet spot on a 12–16 GB GPU. Gives noticeably higher detail than SD 1.5.",
        default_precision="bf16",
        lora_target_modules=("to_k", "to_q", "to_v", "to_out.0"),
    ),
    ModelFamily.FLUX: ModelSpec(
        id=ModelFamily.FLUX,
        modality=Modality.IMAGE,
        name="Flux.1 (Dev / Schnell)",
        short_name="Flux.1",
        default_repo_id="black-forest-labs/FLUX.1-dev",
        badge_meta="1024px • 12+ GB VRAM • 4-Bit NF4",
        resolution=1024,
        max_seq_length=256,
        sample_rate=0,
        min_vram_gb=12.0,
        recommended_vram_gb=16.0,
        summary="Next-generation photorealism, anatomy, and prompt following — quantized to fit 12–16 GB GPUs.",
        best_for="Photorealistic subjects, text rendering, and natural-language captions.",
        beginner_note=(
            "Uses 4-bit NF4 quantization (bitsandbytes) plus pre-cached VAE latents & text embeddings so it fits "
            "cleanly on 12–16 GB GPUs while exporting standard full-precision .safetensors LoRAs. "
            "Requires a Hugging Face token for FLUX.1-dev."
        ),
        default_precision="bf16",
        lora_target_modules=("to_k", "to_q", "to_v", "to_out.0"),
        supports_qlora=True,
        requires_hf_token=True,
    ),
    # --- TEXT / LLM MODELS ---
    ModelFamily.QWEN25_3B: ModelSpec(
        id=ModelFamily.QWEN25_3B,
        modality=Modality.TEXT,
        name="Qwen 2.5 (3B Instruct)",
        short_name="Qwen 2.5 3B",
        default_repo_id="Qwen/Qwen2.5-3B-Instruct",
        badge_meta="3B • 10+ GB VRAM • Open",
        resolution=0,
        max_seq_length=1024,
        sample_rate=0,
        min_vram_gb=8.0,
        recommended_vram_gb=12.0,
        summary="Fast, open-license 3B language model — downloads without a gated HF token.",
        best_for="Assistant personas, writing tone, JSON formatting, and fast local experiments.",
        beginner_note="Great first LLM to fine-tune! Fits cleanly on 12–16 GB GPUs in bf16.",
        default_precision="bf16",
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        supports_qlora=True,
    ),
    ModelFamily.LLAMA32_3B: ModelSpec(
        id=ModelFamily.LLAMA32_3B,
        modality=Modality.TEXT,
        name="Llama 3.2 (3B Instruct)",
        short_name="Llama 3.2 3B",
        default_repo_id="meta-llama/Llama-3.2-3B-Instruct",
        badge_meta="3B • 10+ GB VRAM • HF Token",
        resolution=0,
        max_seq_length=1024,
        sample_rate=0,
        min_vram_gb=8.0,
        recommended_vram_gb=12.0,
        summary="Meta's compact instruction model with wide support in Ollama and LM Studio.",
        best_for="Chatbots, personal knowledge helpers, and lightweight local deployment.",
        beginner_note="Gated model: accept Meta's license on Hugging Face and paste your HF token in Settings.",
        default_precision="bf16",
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        supports_qlora=True,
        requires_hf_token=True,
    ),
    ModelFamily.QWEN25_7B: ModelSpec(
        id=ModelFamily.QWEN25_7B,
        modality=Modality.TEXT,
        name="Qwen 2.5 (7B Instruct • QLoRA)",
        short_name="Qwen 2.5 7B",
        default_repo_id="Qwen/Qwen2.5-7B-Instruct",
        badge_meta="7B • 12+ GB VRAM • 4-bit",
        resolution=0,
        max_seq_length=1024,
        sample_rate=0,
        min_vram_gb=10.5,
        recommended_vram_gb=16.0,
        summary="Smarter 7B reasoning & writing model trained in 4-bit QLoRA (requires bitsandbytes).",
        best_for="Complex domain Q&A, coding helpers, and nuanced writing style adaptation.",
        beginner_note="Requires bitsandbytes for 4-bit NF4 QLoRA so it fits safely in 12–16 GB VRAM.",
        default_precision="bf16",
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        supports_qlora=True,
    ),
    # --- VOICE / AUDIO MODELS ---
    ModelFamily.VOXCPM2: ModelSpec(
        id=ModelFamily.VOXCPM2,
        modality=Modality.VOICE,
        name="VoxCPM2 (48 kHz Studio Voice Cloning)",
        short_name="VoxCPM2",
        default_repo_id="openbmb/VoxCPM2",
        badge_meta="48 kHz • 10+ GB VRAM • Ultra HD",
        resolution=0,
        max_seq_length=2048,
        sample_rate=48000,
        min_vram_gb=10.0,
        recommended_vram_gb=14.0,
        summary="OpenBMB's 2B tokenizer-free diffusion-autoregressive TTS with native 48 kHz studio output and official LoRA support (no HF token needed).",
        best_for="Studio-grade 48 kHz voice cloning, expressive narration, and ultra-crisp vocal timbre from 5+ minutes of clean speech.",
        beginner_note=(
            "Pre-caches AudioVAE V2 features, unloads the VAE to CPU, and trains native LoRA layers across VoxCPM2's LM + DiT "
            "in BF16 with gradient checkpointing (~10–13 GB VRAM — fits comfortably on 16 GB GPUs like RTX 5070 Ti!)."
        ),
        default_precision="bf16",
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        supports_qlora=False,
        requires_hf_token=False,
    ),
    ModelFamily.ORPHEUS_3B: ModelSpec(
        id=ModelFamily.ORPHEUS_3B,
        modality=Modality.VOICE,
        name="Orpheus 3B (Studio Voice Cloning)",
        short_name="Orpheus 3B",
        default_repo_id="unsloth/orpheus-3b-0.1-ft",
        badge_meta="24 kHz • 8+ GB VRAM • Best Realism",
        resolution=0,
        max_seq_length=2048,
        sample_rate=24000,
        min_vram_gb=8.0,
        recommended_vram_gb=12.0,
        summary="Human-grade 24 kHz neural voice cloning with natural cadence, breath, and emotion (no HF token needed).",
        best_for="Realistic custom speaking voices, narration, podcasts, and lifelike voice clones from 30–80 clean clips.",
        beginner_note=(
            "Encodes your .wav clips into 24 kHz SNAC neural audio tokens and fine-tunes Llama-3B Orpheus in 4-bit QLoRA "
            "(~8–10 GB VRAM). Far more natural and expressive than SpeechT5!"
        ),
        default_precision="bf16",
        lora_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        supports_qlora=True,
        requires_hf_token=False,
    ),
    ModelFamily.SPEECHT5_TTS: ModelSpec(
        id=ModelFamily.SPEECHT5_TTS,
        modality=Modality.VOICE,
        name="SpeechT5 (Lightweight TTS)",
        short_name="SpeechT5 TTS",
        default_repo_id="microsoft/speecht5_tts",
        badge_meta="16 kHz • 6+ GB VRAM • Fast",
        resolution=0,
        max_seq_length=256,
        sample_rate=16000,
        min_vram_gb=6.0,
        recommended_vram_gb=8.0,
        summary="Compact 16 kHz text-to-speech model for smaller GPUs or ultra-fast voice experiments.",
        best_for="Low-VRAM GPUs (6–8 GB) or quick TTS tests. For maximum voice realism, pick Orpheus 3B instead.",
        beginner_note=(
            "Unlocks attention + feed-forward vocal timbre layers (fc1/fc2), normalizes numbers/currency, and saves "
            "a SpeechBrain x-vector speaker_embedding.pt right alongside your LoRA."
        ),
        default_precision="fp32",
        lora_target_modules=("q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"),
    ),
    ModelFamily.WHISPER_SMALL: ModelSpec(
        id=ModelFamily.WHISPER_SMALL,
        modality=Modality.VOICE,
        name="Whisper Small (Voice & Accent)",
        short_name="Whisper Small",
        default_repo_id="openai/whisper-small",
        badge_meta="16 kHz • 6+ GB VRAM",
        resolution=0,
        max_seq_length=256,
        sample_rate=16000,
        min_vram_gb=5.0,
        recommended_vram_gb=8.0,
        summary="Adapt OpenAI Whisper to accurately transcribe your voice, accent, or jargon.",
        best_for="Custom voice dictation, medical/technical terms, accents, and noisy microphones.",
        beginner_note="Very fast & forgiving! Needs short 3–15s .wav clips paired with exact transcripts.",
        default_precision="bf16",
        lora_target_modules=("q_proj", "v_proj"),
    ),
    ModelFamily.WHISPER_MEDIUM: ModelSpec(
        id=ModelFamily.WHISPER_MEDIUM,
        modality=Modality.VOICE,
        name="Whisper Medium (High-Accuracy ASR)",
        short_name="Whisper Medium",
        default_repo_id="openai/whisper-medium",
        badge_meta="16 kHz • 10+ GB VRAM",
        resolution=0,
        max_seq_length=256,
        sample_rate=16000,
        min_vram_gb=9.0,
        recommended_vram_gb=12.0,
        summary="Higher-accuracy Whisper speech recognition adapted to your speaker or domain.",
        best_for="Difficult accents, specialized vocabulary, and broadcast/podcast transcription.",
        beginner_note="Noticeably stronger accuracy than Whisper Small while still fitting easily on 12–16 GB GPUs.",
        default_precision="bf16",
        lora_target_modules=("q_proj", "v_proj"),
    ),
}


def _hp(
    *,
    rank: int,
    alpha: int,
    lr: float,
    epochs: int,
    batch: int,
    accum: int,
    sched: str,
    warmup: int,
    prec: str,
    grad_ckpt: bool,
    res: int = 0,
    seq: int = 0,
    sr: int = 0,
    qlora: bool = False,
    save_every: int = 2,
    vram: float = 8.0,
    time_hint: str = "~5-10 min",
) -> PresetHyperparams:
    return PresetHyperparams(
        lora_rank=rank,
        lora_alpha=alpha,
        learning_rate=lr,
        epochs=epochs,
        batch_size=batch,
        gradient_accumulation_steps=accum,
        lr_scheduler=sched,
        lr_warmup_steps=warmup,
        mixed_precision=prec,
        gradient_checkpointing=grad_ckpt,
        resolution=res,
        max_seq_length=seq,
        sample_rate=sr,
        use_4bit_qlora=qlora,
        save_every_n_epochs=save_every,
        estimated_vram_gb=vram,
        estimated_time_hint=time_hint,
    )


PRESET_SPECS: Dict[QualityPreset, PresetSpec] = {
    QualityPreset.BEGINNER: PresetSpec(
        id=QualityPreset.BEGINNER,
        name="Beginner — Fast & Safe",
        badge="Recommended First Run",
        tagline="Quick results with gentle settings that avoid ruining your model.",
        plain_english=(
            "Uses a compact LoRA size and a safe learning pace so you can test your dataset "
            "quickly without overfitting (memorizing exact training examples)."
        ),
        when_to_use="Your first test run, smaller datasets, or verifying formatting & quality.",
        accent_hex="#10B981",
        per_model={
            # Image (SD 1.5 uses bf16 by default for stability; fp16 auto-uses GradScaler)
            ModelFamily.SD15: _hp(rank=8, alpha=8, lr=1e-4, epochs=8, batch=1, accum=2, sched="cosine", warmup=20, prec="bf16", grad_ckpt=True, res=512, save_every=4, vram=5.5, time_hint="~3-6 min (15 imgs)"),
            ModelFamily.SDXL: _hp(rank=8, alpha=8, lr=8e-5, epochs=8, batch=1, accum=2, sched="cosine", warmup=20, prec="bf16", grad_ckpt=True, res=1024, save_every=4, vram=10.5, time_hint="~8-15 min (15 imgs)"),
            ModelFamily.FLUX: _hp(rank=8, alpha=8, lr=1e-4, epochs=6, batch=1, accum=4, sched="constant_with_warmup", warmup=20, prec="bf16", grad_ckpt=True, res=768, qlora=True, save_every=3, vram=11.5, time_hint="~15-25 min (4-bit NF4)"),
            # Text / LLM
            ModelFamily.QWEN25_3B: _hp(rank=8, alpha=16, lr=2e-4, epochs=3, batch=1, accum=4, sched="cosine", warmup=15, prec="bf16", grad_ckpt=True, seq=512, qlora=False, save_every=1, vram=9.5, time_hint="~3-8 min (200 rows)"),
            ModelFamily.LLAMA32_3B: _hp(rank=8, alpha=16, lr=2e-4, epochs=3, batch=1, accum=4, sched="cosine", warmup=15, prec="bf16", grad_ckpt=True, seq=512, qlora=False, save_every=1, vram=9.5, time_hint="~3-8 min (200 rows)"),
            ModelFamily.QWEN25_7B: _hp(rank=8, alpha=16, lr=1.5e-4, epochs=2, batch=1, accum=4, sched="cosine", warmup=15, prec="bf16", grad_ckpt=True, seq=512, qlora=True, save_every=1, vram=10.5, time_hint="~6-12 min (4-bit QLoRA)"),
            # Voice / Audio
            ModelFamily.VOXCPM2: _hp(rank=16, alpha=16, lr=1e-4, epochs=6, batch=1, accum=4, sched="cosine", warmup=20, prec="bf16", grad_ckpt=True, seq=2048, sr=48000, qlora=False, save_every=1, vram=10.5, time_hint="~8-15 min (60 clips)"),
            ModelFamily.ORPHEUS_3B: _hp(rank=16, alpha=32, lr=2e-4, epochs=6, batch=1, accum=4, sched="cosine", warmup=10, prec="bf16", grad_ckpt=True, seq=2048, sr=24000, qlora=True, save_every=1, vram=7.5, time_hint="~8-14 min (60 clips)"),
            ModelFamily.SPEECHT5_TTS: _hp(rank=16, alpha=32, lr=2e-4, epochs=20, batch=1, accum=2, sched="cosine", warmup=25, prec="fp32", grad_ckpt=False, sr=16000, save_every=5, vram=5.5, time_hint="~4-8 min (60 clips)"),
            ModelFamily.WHISPER_SMALL: _hp(rank=8, alpha=16, lr=5e-4, epochs=4, batch=2, accum=2, sched="cosine", warmup=15, prec="bf16", grad_ckpt=False, sr=16000, save_every=2, vram=4.5, time_hint="~3-6 min (50 clips)"),
            ModelFamily.WHISPER_MEDIUM: _hp(rank=8, alpha=16, lr=3e-4, epochs=4, batch=1, accum=4, sched="cosine", warmup=15, prec="bf16", grad_ckpt=True, sr=16000, save_every=2, vram=8.5, time_hint="~6-12 min (50 clips)"),
        },
    ),
    QualityPreset.BALANCED: PresetSpec(
        id=QualityPreset.BALANCED,
        name="Balanced — Everyday Sweet Spot",
        badge="Best All-Rounder",
        tagline="Great accuracy and flexibility without slow training times.",
        plain_english=(
            "Doubles the LoRA capacity so it captures faces, writing voice, or speech nuances cleanly "
            "while still generalizing to brand-new prompts."
        ),
        when_to_use="Most real projects once you know your dataset is clean and well-labeled.",
        accent_hex="#3B82F6",
        per_model={
            # Image
            ModelFamily.SD15: _hp(rank=16, alpha=16, lr=1e-4, epochs=12, batch=1, accum=4, sched="cosine", warmup=40, prec="bf16", grad_ckpt=True, res=512, save_every=3, vram=6.5, time_hint="~6-12 min (20 imgs)"),
            ModelFamily.SDXL: _hp(rank=16, alpha=16, lr=1e-4, epochs=12, batch=1, accum=4, sched="cosine", warmup=40, prec="bf16", grad_ckpt=True, res=1024, save_every=3, vram=12.0, time_hint="~15-25 min (20 imgs)"),
            ModelFamily.FLUX: _hp(rank=16, alpha=16, lr=1e-4, epochs=10, batch=1, accum=4, sched="cosine", warmup=40, prec="bf16", grad_ckpt=True, res=1024, qlora=True, save_every=2, vram=13.5, time_hint="~25-45 min (4-bit NF4)"),
            # Text / LLM
            ModelFamily.QWEN25_3B: _hp(rank=16, alpha=32, lr=1.5e-4, epochs=4, batch=1, accum=8, sched="cosine", warmup=30, prec="bf16", grad_ckpt=True, seq=1024, qlora=False, save_every=1, vram=11.0, time_hint="~8-18 min (500 rows)"),
            ModelFamily.LLAMA32_3B: _hp(rank=16, alpha=32, lr=1.5e-4, epochs=4, batch=1, accum=8, sched="cosine", warmup=30, prec="bf16", grad_ckpt=True, seq=1024, qlora=False, save_every=1, vram=11.0, time_hint="~8-18 min (500 rows)"),
            ModelFamily.QWEN25_7B: _hp(rank=16, alpha=32, lr=1e-4, epochs=3, batch=1, accum=8, sched="cosine", warmup=30, prec="bf16", grad_ckpt=True, seq=1024, qlora=True, save_every=1, vram=12.5, time_hint="~15-30 min (4-bit QLoRA)"),
            # Voice / Audio
            ModelFamily.VOXCPM2: _hp(rank=32, alpha=32, lr=1e-4, epochs=7, batch=1, accum=8, sched="cosine", warmup=30, prec="bf16", grad_ckpt=True, seq=2048, sr=48000, qlora=False, save_every=1, vram=11.5, time_hint="~12-22 min (60 clips)"),
            ModelFamily.ORPHEUS_3B: _hp(rank=32, alpha=64, lr=1.5e-4, epochs=7, batch=1, accum=4, sched="cosine", warmup=15, prec="bf16", grad_ckpt=True, seq=2048, sr=24000, qlora=True, save_every=1, vram=8.5, time_hint="~12-20 min (60 clips)"),
            ModelFamily.SPEECHT5_TTS: _hp(rank=24, alpha=48, lr=1.5e-4, epochs=40, batch=1, accum=2, sched="cosine", warmup=30, prec="fp32", grad_ckpt=False, sr=16000, save_every=10, vram=6.0, time_hint="~8-15 min (60 clips)"),
            ModelFamily.WHISPER_SMALL: _hp(rank=16, alpha=32, lr=3e-4, epochs=6, batch=2, accum=4, sched="cosine", warmup=30, prec="bf16", grad_ckpt=False, sr=16000, save_every=2, vram=5.5, time_hint="~6-12 min (100 clips)"),
            ModelFamily.WHISPER_MEDIUM: _hp(rank=16, alpha=32, lr=2e-4, epochs=6, batch=1, accum=8, sched="cosine", warmup=30, prec="bf16", grad_ckpt=True, sr=16000, save_every=2, vram=10.5, time_hint="~12-22 min (100 clips)"),
        },
    ),
    QualityPreset.HIGH_QUALITY: PresetSpec(
        id=QualityPreset.HIGH_QUALITY,
        name="High Quality — Maximum Detail",
        badge="Deep & Detailed",
        tagline="Higher LoRA capacity and slower, finer learning for maximum fidelity.",
        plain_english=(
            "Uses a larger LoRA rank with a gentler learning rate and more passes over your dataset. "
            "Captures intricate details, subtle writing nuances, or fine vocal timbre."
        ),
        when_to_use="Larger, super-clean datasets when you want peak quality and don't mind longer runs.",
        accent_hex="#8B5CF6",
        per_model={
            # Image
            ModelFamily.SD15: _hp(rank=32, alpha=16, lr=6e-5, epochs=16, batch=1, accum=4, sched="cosine", warmup=60, prec="bf16", grad_ckpt=True, res=512, save_every=4, vram=7.5, time_hint="~12-20 min (30 imgs)"),
            ModelFamily.SDXL: _hp(rank=32, alpha=16, lr=6e-5, epochs=16, batch=1, accum=4, sched="cosine", warmup=60, prec="bf16", grad_ckpt=True, res=1024, save_every=4, vram=13.5, time_hint="~25-45 min (30 imgs)"),
            ModelFamily.FLUX: _hp(rank=32, alpha=16, lr=8e-5, epochs=14, batch=1, accum=4, sched="cosine", warmup=60, prec="bf16", grad_ckpt=True, res=1024, qlora=True, save_every=2, vram=14.8, time_hint="~45-80 min (4-bit NF4)"),
            # Text / LLM
            ModelFamily.QWEN25_3B: _hp(rank=32, alpha=64, lr=8e-5, epochs=5, batch=1, accum=8, sched="cosine", warmup=50, prec="bf16", grad_ckpt=True, seq=2048, qlora=False, save_every=1, vram=13.5, time_hint="~20-40 min (1k rows)"),
            ModelFamily.LLAMA32_3B: _hp(rank=32, alpha=64, lr=8e-5, epochs=5, batch=1, accum=8, sched="cosine", warmup=50, prec="bf16", grad_ckpt=True, seq=2048, qlora=False, save_every=1, vram=13.5, time_hint="~20-40 min (1k rows)"),
            ModelFamily.QWEN25_7B: _hp(rank=32, alpha=64, lr=6e-5, epochs=4, batch=1, accum=8, sched="cosine", warmup=50, prec="bf16", grad_ckpt=True, seq=2048, qlora=True, save_every=1, vram=14.5, time_hint="~35-65 min (4-bit QLoRA)"),
            # Voice / Audio
            ModelFamily.VOXCPM2: _hp(rank=64, alpha=64, lr=8e-5, epochs=8, batch=1, accum=8, sched="cosine", warmup=40, prec="bf16", grad_ckpt=True, seq=2048, sr=48000, qlora=False, save_every=1, vram=13.0, time_hint="~18-32 min (60 clips)"),
            ModelFamily.ORPHEUS_3B: _hp(rank=64, alpha=64, lr=1e-4, epochs=8, batch=1, accum=4, sched="cosine", warmup=20, prec="bf16", grad_ckpt=True, seq=2048, sr=24000, qlora=True, save_every=1, vram=9.5, time_hint="~18-30 min (60 clips)"),
            ModelFamily.SPEECHT5_TTS: _hp(rank=32, alpha=64, lr=1e-4, epochs=60, batch=1, accum=2, sched="cosine", warmup=40, prec="fp32", grad_ckpt=False, sr=16000, save_every=15, vram=6.5, time_hint="~12-22 min (60 clips)"),
            ModelFamily.WHISPER_SMALL: _hp(rank=32, alpha=64, lr=1.5e-4, epochs=10, batch=2, accum=4, sched="cosine", warmup=50, prec="bf16", grad_ckpt=False, sr=16000, save_every=2, vram=6.5, time_hint="~15-25 min (200 clips)"),
            ModelFamily.WHISPER_MEDIUM: _hp(rank=32, alpha=64, lr=1e-4, epochs=10, batch=1, accum=8, sched="cosine", warmup=50, prec="bf16", grad_ckpt=True, sr=16000, save_every=2, vram=12.5, time_hint="~25-45 min (200 clips)"),
        },
    ),
}


def get_modality_spec(modality: Modality) -> ModalitySpec:
    return MODALITY_SPECS[modality]


def get_models_for_modality(modality: Modality) -> List[ModelSpec]:
    return [spec for spec in MODEL_SPECS.values() if spec.modality == modality]


def default_model_for_modality(modality: Modality, gpu_vram_gb: float = 0.0) -> ModelFamily:
    if modality == Modality.IMAGE:
        return ModelFamily.SDXL if gpu_vram_gb >= 12.0 else ModelFamily.SD15
    if modality == Modality.TEXT:
        return ModelFamily.QWEN25_3B
    return ModelFamily.ORPHEUS_3B if gpu_vram_gb >= 10.0 else ModelFamily.SPEECHT5_TTS


def get_model_spec(model: ModelFamily) -> ModelSpec:
    return MODEL_SPECS[model]


def get_preset_spec(preset: QualityPreset) -> PresetSpec:
    return PRESET_SPECS[preset]


def get_preset_params(model: ModelFamily, preset: QualityPreset) -> PresetHyperparams:
    return PRESET_SPECS[preset].per_model[model]


def estimate_effective_vram_gb(
    model: ModelFamily,
    preset: QualityPreset,
    use_4bit_qlora: bool,
) -> float:
    """Return honest VRAM estimate accounting for whether 4-bit NF4 quantization is enabled."""
    hp = get_preset_params(model, preset)
    if model == ModelFamily.FLUX and not use_4bit_qlora:
        # Unquantized bf16 Flux 12B transformer alone takes ~23.8 GB + activations
        return max(24.0, hp.estimated_vram_gb + 12.5)
    if model == ModelFamily.QWEN25_7B and not use_4bit_qlora:
        return max(18.0, hp.estimated_vram_gb + 7.5)
    if model == ModelFamily.ORPHEUS_3B and not use_4bit_qlora:
        return max(12.0, hp.estimated_vram_gb + 4.5)
    if model in (ModelFamily.QWEN25_3B, ModelFamily.LLAMA32_3B) and use_4bit_qlora:
        return max(6.0, hp.estimated_vram_gb - 3.0)
    return hp.estimated_vram_gb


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
        f"Exceeds GPU VRAM ({estimated_vram_gb:.1f} GB needed vs {gpu_vram_gb:.1f} GB available)",
        "This recipe will likely run Out of Memory on this GPU. Pick SDXL / SD 1.5, enable 4-bit QLoRA (for LLMs), or use a smaller model.",
    )


@dataclass(frozen=True)
class VoiceEpochRecommendation:
    recommended_epochs: int
    recommended_save_every: int
    tier_label: str
    reason: str
    should_adjust: bool


def recommend_voice_training_epochs(
    model_family: ModelFamily,
    clip_count: int,
    *,
    current_epochs: int = 0,
    preset: QualityPreset = QualityPreset.BALANCED,
) -> VoiceEpochRecommendation:
    """Scale Voice LoRA epochs inversely with clip count so larger Medium/Pro datasets stay in the optimizer sweet spot."""
    hp = get_preset_params(model_family, preset)
    n = max(0, int(clip_count))

    if model_family in (ModelFamily.ORPHEUS_3B, ModelFamily.VOXCPM2):
        engine_lbl = "VoxCPM2" if model_family == ModelFamily.VOXCPM2 else "Orpheus 3B"
        if n >= 350:
            rec_ep = 2 if (n >= 700 or preset == QualityPreset.BEGINNER) else 3
            rec_save = 1
            tier_lbl = "Pro (400–1,200 clips)"
            reason = (
                f"With {n} clips, {rec_ep} epochs delivers ~{max(1, (n * rec_ep) // 4)} optimizer steps — "
                "keeping vocal identity crisp without overfitting, while per-epoch checkpoints let you pick the best validation loss."
            )
        elif n >= 120:
            rec_ep = 5 if preset == QualityPreset.HIGH_QUALITY else 4
            rec_save = 1
            tier_lbl = "Medium (120–349 clips)"
            reason = (
                f"With {n} clips, {rec_ep} epochs keeps total optimizer steps in {engine_lbl}'s sweet spot "
                "so expressive cadence shines without memorizing individual takes."
            )
        else:
            rec_ep = hp.epochs  # 6-8 epochs for Base (~60 clips)
            rec_save = 1
            tier_lbl = "Base (~60 clips)"
            reason = f"Compact datasets (~{n or 60} clips) benefit from {rec_ep} epochs to build strong vocal identity."
    elif model_family == ModelFamily.SPEECHT5_TTS:
        if n >= 350:
            rec_ep = 10
            rec_save = 2
            tier_lbl = "Pro (400+ clips)"
            reason = f"With {n} clips, {rec_ep} epochs gives SpeechT5 plenty of steps without overtraining."
        elif n >= 120:
            rec_ep = 20
            rec_save = 5
            tier_lbl = "Medium (120–349 clips)"
            reason = f"With {n} clips, {rec_ep} epochs balances SpeechT5 adaptation speed and clarity."
        else:
            rec_ep = hp.epochs
            rec_save = hp.save_every_n_epochs
            tier_lbl = "Base (~60 clips)"
            reason = f"Compact SpeechT5 datasets (~{n or 60} clips) need {rec_ep} epochs for enough vocal timbre steps."
    else:
        # Whisper ASR
        if n >= 350:
            rec_ep = 2
            rec_save = 1
            tier_lbl = "Pro (400+ clips)"
            reason = f"With {n} clips, {rec_ep} epochs adapts Whisper cleanly without hurting general transcription."
        elif n >= 120:
            rec_ep = 4
            rec_save = 1
            tier_lbl = "Medium (120–349 clips)"
            reason = f"With {n} clips, {rec_ep} epochs keeps Whisper accurate and prevents memorization."
        else:
            rec_ep = hp.epochs
            rec_save = hp.save_every_n_epochs
            tier_lbl = "Base (~60 clips)"
            reason = f"Compact Whisper sets work well at {rec_ep} epochs."

    should_adjust = bool(n >= 120 and current_epochs > 0 and current_epochs > rec_ep + 1)
    return VoiceEpochRecommendation(
        recommended_epochs=rec_ep,
        recommended_save_every=rec_save,
        tier_label=tier_lbl,
        reason=reason,
        should_adjust=should_adjust,
    )


def estimate_voice_time_hint(
    model_family: ModelFamily,
    preset: QualityPreset,
    clip_count: int,
    epochs: int,
) -> str:
    """Scale estimated training duration dynamically with actual active clip count & epochs (never stuck on '(60 clips)')."""
    hp = get_preset_params(model_family, preset)
    n = max(0, int(clip_count or 0))
    if n <= 0:
        return hp.estimated_time_hint
    base_clips = 50.0 if model_family in (ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM) else 60.0
    base_ep = max(1.0, float(hp.epochs))
    cur_ep = max(1.0, float(epochs or hp.epochs))
    # Rough minutes at baseline preset
    base_lo_hi = {
        (ModelFamily.VOXCPM2, QualityPreset.BEGINNER): (8.0, 15.0),
        (ModelFamily.VOXCPM2, QualityPreset.BALANCED): (12.0, 22.0),
        (ModelFamily.VOXCPM2, QualityPreset.HIGH_QUALITY): (18.0, 32.0),
        (ModelFamily.ORPHEUS_3B, QualityPreset.BEGINNER): (8.0, 14.0),
        (ModelFamily.ORPHEUS_3B, QualityPreset.BALANCED): (12.0, 20.0),
        (ModelFamily.ORPHEUS_3B, QualityPreset.HIGH_QUALITY): (18.0, 30.0),
        (ModelFamily.SPEECHT5_TTS, QualityPreset.BEGINNER): (4.0, 8.0),
        (ModelFamily.SPEECHT5_TTS, QualityPreset.BALANCED): (8.0, 15.0),
        (ModelFamily.SPEECHT5_TTS, QualityPreset.HIGH_QUALITY): (12.0, 22.0),
        (ModelFamily.WHISPER_SMALL, QualityPreset.BEGINNER): (3.0, 6.0),
        (ModelFamily.WHISPER_SMALL, QualityPreset.BALANCED): (6.0, 12.0),
        (ModelFamily.WHISPER_SMALL, QualityPreset.HIGH_QUALITY): (10.0, 18.0),
        (ModelFamily.WHISPER_MEDIUM, QualityPreset.BEGINNER): (6.0, 12.0),
        (ModelFamily.WHISPER_MEDIUM, QualityPreset.BALANCED): (12.0, 22.0),
        (ModelFamily.WHISPER_MEDIUM, QualityPreset.HIGH_QUALITY): (20.0, 35.0),
    }
    lo_b, hi_b = base_lo_hi.get((model_family, preset), (8.0, 15.0))
    scale = (n / base_clips) * (cur_ep / base_ep)
    # Fixed startup/load overhead (~2 min) + scaled training time
    lo_m = max(2, int(round(2.0 + max(0.0, lo_b - 2.0) * scale)))
    hi_m = max(lo_m + 2, int(round(2.0 + max(0.0, hi_b - 2.0) * scale)))
    if hi_m >= 90:
        return f"~{lo_m / 60.0:.1f}-{hi_m / 60.0:.1f} hr ({n} clips)"
    return f"~{lo_m}-{hi_m} min ({n} clips)"
