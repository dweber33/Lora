"""Multi-modal LoRA training engine for Image (SD1.5/SDXL/Flux), Text (LLM/QLoRA), and Voice (Whisper/SpeechT5/Orpheus)."""

from __future__ import annotations

import json
import math
import random
import struct
import sys
import time
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from lora_studio.core.config import TrainingConfig
from lora_studio.core.dataset import scan_dataset
from lora_studio.core.presets import Modality, ModelFamily, get_model_spec
from lora_studio.core.text_dataset import scan_text_dataset
from lora_studio.core.voice_dataset import scan_voice_dataset

EVENT_PREFIX = "__LORA_EVENT__:"


def emit_event(event_type: str, **payload: Any) -> None:
    """Emit a single structured JSON event line to stdout for the GUI."""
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


def _is_cancelled(cancel_flag: Optional[Path]) -> bool:
    return bool(cancel_flag and cancel_flag.exists())


def _save_run_metadata(
    out_dir: Path,
    config: TrainingConfig,
    summary_extra: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    config.save_json(out_dir / "config.json")
    summary = {
        "project_name": config.project_name,
        "modality": config.modality,
        "model_family": config.model_family,
        "preset": config.preset,
        "base_model": config.base_model,
        "trigger_word": config.trigger_word if config.get_modality() == Modality.IMAGE else "",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        **summary_extra,
    }
    (out_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


def _count_dataset_items(config: TrainingConfig) -> Tuple[int, str]:
    """Return (item_count, human_summary) for the active modality."""
    modality = config.get_modality()
    if modality == Modality.IMAGE:
        ds = scan_dataset(config.dataset_dir, target_resolution=config.resolution, trigger_word=config.trigger_word)
        return ds.image_count, f"{ds.image_count} image(s) ({ds.captioned_count} captioned)"
    if modality == Modality.TEXT:
        ds = scan_text_dataset(config.dataset_dir, max_seq_length=config.max_seq_length)
        return ds.example_count, f"{ds.example_count} text example(s) (~{ds.avg_tokens} avg tokens)"
    ds = scan_voice_dataset(
        config.dataset_dir,
        target_sample_rate=config.sample_rate,
        max_audio_seconds=config.max_audio_seconds,
    )
    return ds.clip_count, f"{ds.clip_count} audio clip(s) ({ds.transcribed_count} transcribed, {ds.total_duration_sec:.1f}s)"


def _run_dry_run(config: TrainingConfig, cancel_flag: Optional[Path] = None) -> int:
    """Fast, zero-VRAM practice run across Image, Text, or Voice datasets."""
    modality = config.get_modality()
    emit_event("stage", stage=f"Scanning {modality.value} dataset (Practice Dry-Run)...")
    item_count, desc = _count_dataset_items(config)
    if item_count == 0:
        emit_event("error", message=f"No readable {modality.value} training items found in '{config.dataset_dir}'.")
        return 1

    out_dir = config.project_output_path()
    out_dir.mkdir(parents=True, exist_ok=True)

    total_steps = max(12, min(40, config.estimate_total_steps(item_count)))
    epochs = max(1, config.epochs)
    steps_per_epoch = max(1, math.ceil(total_steps / epochs))

    emit_event("log", message=f"Practice Dry-Run started ({modality.value.upper()}) on {desc}. Simulating {total_steps} steps...")
    emit_event("stage", stage=f"Training {modality.value.title()} LoRA (Practice Dry-Run)")

    # Modality-realistic loss scales
    if modality == Modality.IMAGE:
        start_loss, floor_loss, jitter = 0.28, 0.045, 0.012
    elif modality == Modality.TEXT:
        start_loss, floor_loss, jitter = 1.95, 0.58, 0.055
    else:
        start_loss, floor_loss, jitter = 1.45, 0.34, 0.045

    rng = random.Random(config.seed)
    start_time = time.monotonic()
    losses: List[float] = []
    checkpoints: List[str] = []

    for step in range(1, total_steps + 1):
        if _is_cancelled(cancel_flag):
            emit_event("cancelled", message="Training stopped by user during Practice Dry-Run.")
            return 0

        time.sleep(0.05)
        progress_ratio = step / total_steps
        epoch = min(epochs, ((step - 1) // steps_per_epoch) + 1)

        base_loss = (start_loss - floor_loss) * math.exp(-2.1 * progress_ratio) + floor_loss
        loss = max(0.02, base_loss + rng.uniform(-jitter, jitter))
        losses.append(loss)

        lr = config.learning_rate * (0.5 * (1.0 + math.cos(math.pi * progress_ratio)))
        elapsed = time.monotonic() - start_time
        eta = max(0.0, (elapsed / step) * (total_steps - step))

        emit_event(
            "progress",
            step=step,
            total_steps=total_steps,
            epoch=epoch,
            total_epochs=epochs,
            loss=round(loss, 5),
            lr=lr,
            eta_seconds=round(eta, 1),
        )

        if step % steps_per_epoch == 0 and config.save_every_n_epochs > 0:
            if epoch % config.save_every_n_epochs == 0 and epoch < epochs:
                ckpt_file = out_dir / f"{config.project_name}_epoch{epoch:02d}_dryrun.txt"
                ckpt_file.write_text(
                    f"Dry-run {modality.value} checkpoint at epoch {epoch}, step {step}, loss {loss:.5f}\n",
                    encoding="utf-8",
                )
                checkpoints.append(str(ckpt_file))
                emit_event("checkpoint", path=str(ckpt_file), epoch=epoch, step=step)

    final_note = out_dir / f"{config.project_name}_DRY_RUN_README.txt"
    final_note.write_text(
        f"This folder was created by LoRA Studio's Practice / Dry-Run Mode ({modality.value.upper()}).\n"
        "Turn off 'Practice / Dry-Run Mode' to train a real GPU LoRA adapter.\n",
        encoding="utf-8",
    )
    _save_run_metadata(
        out_dir,
        config,
        {
            "dry_run": True,
            "items": item_count,
            "total_steps": total_steps,
            "final_loss": round(losses[-1], 5) if losses else None,
            "checkpoints": checkpoints,
            "output_file": str(final_note),
        },
    )
    emit_event(
        "completed",
        output_dir=str(out_dir),
        output_file=str(final_note),
        final_loss=round(losses[-1], 5) if losses else 0.0,
        dry_run=True,
    )
    return 0


def _check_ml_imports(modality: Modality) -> Tuple[bool, List[str]]:
    required = ["torch", "peft", "transformers", "safetensors"]
    if modality == Modality.IMAGE:
        required.extend(["torchvision", "diffusers"])
    missing: List[str] = []
    for mod in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(mod)
    return (len(missing) == 0, missing)


def _build_lr_lambda(
    scheduler_name: str,
    warmup_steps: int,
    total_steps: int,
) -> Callable[[int], float]:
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

    if config.mixed_precision == "bf16" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        weight_dtype = torch.bfloat16
    elif config.mixed_precision == "fp16" and device.type == "cuda":
        weight_dtype = torch.float16
    else:
        weight_dtype = torch.float32

    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)

    return device, weight_dtype


# =============================================================================
# 1. IMAGE LORA TRAINER (SD 1.5, SDXL, FLUX)
# =============================================================================

def _run_image_training(config: TrainingConfig, cancel_flag: Optional[Path] = None) -> int:
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
    from peft import LoraConfig

    ds_summary = scan_dataset(
        config.dataset_dir,
        target_resolution=config.resolution,
        trigger_word=config.trigger_word,
    )
    if ds_summary.image_count == 0:
        emit_event("error", message="No readable images found in the selected dataset folder.")
        return 1

    device, weight_dtype = _select_device_and_dtype(config)
    model_family = config.get_model_family()
    model_spec = get_model_spec(model_family)
    out_dir = config.project_output_path()
    out_dir.mkdir(parents=True, exist_ok=True)

    emit_event(
        "log",
        message=(
            f"Starting {model_spec.name} Image LoRA training on {device} "
            f"(dtype={weight_dtype}, rank={config.lora_rank}, alpha={config.lora_alpha}, "
            f"res={config.resolution}px, images={ds_summary.image_count})."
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
                pixel_values = self.transform(im.convert("RGB"))
            return {"pixel_values": pixel_values, "caption": item.caption.strip() or self.default_caption}

    dataset = ImageCaptionDataset(
        ds_summary.items,
        resolution=config.resolution,
        default_caption=config.trigger_word,
        center_crop=config.center_crop,
        random_flip=config.random_flip,
    )
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, drop_last=False)
    steps_per_epoch = max(1, math.ceil(len(dataloader) / max(1, config.gradient_accumulation_steps)))
    total_steps = steps_per_epoch * config.epochs

    emit_event("stage", stage=f"Loading {model_spec.short_name} base model...")
    base_source = config.base_model.strip()
    is_single_file = Path(base_source).is_file() and base_source.lower().endswith((".safetensors", ".ckpt"))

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
        save_fn = lambda path: StableDiffusionPipeline.save_lora_weights(
            save_directory=str(path),
            unet_lora_layers={k: v for k, v in unet.state_dict().items() if "lora" in k},
            safe_serialization=True,
        )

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
        save_fn = lambda path: StableDiffusionXLPipeline.save_lora_weights(
            save_directory=str(path),
            unet_lora_layers={k: v for k, v in unet.state_dict().items() if "lora" in k},
            safe_serialization=True,
        )

    elif model_family == ModelFamily.FLUX:
        from diffusers import FluxPipeline

        pipe = FluxPipeline.from_pretrained(base_source, torch_dtype=weight_dtype)
        vae = pipe.vae.to(device, dtype=weight_dtype)
        transformer = pipe.transformer.to(device, dtype=weight_dtype)
        vae.requires_grad_(False)
        transformer.requires_grad_(False)
        pipe.text_encoder.requires_grad_(False)
        pipe.text_encoder_2.requires_grad_(False)
        pipe.text_encoder.to(device, dtype=weight_dtype)
        pipe.text_encoder_2.to(device, dtype=weight_dtype)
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
        save_fn = lambda path: FluxPipeline.save_lora_weights(
            save_directory=str(path),
            transformer_lora_layers={k: v for k, v in transformer.state_dict().items() if "lora" in k},
            safe_serialization=True,
        )
    else:
        emit_event("error", message=f"Unsupported image model family: {config.model_family}")
        return 1

    lora_params = [p for p in trainable_model.parameters() if p.requires_grad]
    for p in lora_params:
        p.data = p.data.to(torch.float32)

    optimizer = torch.optim.AdamW(lora_params, lr=config.learning_rate, weight_decay=1e-2)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=_build_lr_lambda(config.lr_scheduler, config.lr_warmup_steps, total_steps),
    )

    emit_event("stage", stage=f"Training {model_spec.short_name} LoRA...")
    trainable_model.train()

    global_step = 0
    accum_loss = 0.0
    accum_count = 0
    checkpoints: List[str] = []
    final_loss = 0.0
    start_time = time.monotonic()

    for epoch in range(1, config.epochs + 1):
        for batch_idx, batch in enumerate(dataloader):
            if _is_cancelled(cancel_flag):
                emit_event("cancelled", message=f"Training stopped by user at epoch {epoch}, step {global_step}.")
                return 0

            pixel_values = batch["pixel_values"].to(device, dtype=vae.dtype)
            captions = list(batch["caption"])

            with torch.no_grad():
                latents = vae.encode(pixel_values).latent_dist.sample()
                scaling = getattr(vae.config, "scaling_factor", 0.18215)
                shift = getattr(vae.config, "shift_factor", 0.0) or 0.0
                latents = ((latents - shift) * scaling).to(dtype=weight_dtype)

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]

            if model_family == ModelFamily.SD15:
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device, dtype=torch.long)
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                tokens = tokenizer(
                    captions, padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt"
                ).input_ids.to(device)
                with torch.no_grad():
                    encoder_hidden_states = text_encoder(tokens)[0].to(dtype=weight_dtype)
                model_pred = trainable_model(noisy_latents, timesteps, encoder_hidden_states).sample
                target = noise
            elif model_family == ModelFamily.SDXL:
                timesteps = torch.randint(0, noise_scheduler.config.num_train_timesteps, (bsz,), device=device, dtype=torch.long)
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                with torch.no_grad():
                    t1 = tokenizer(captions, padding="max_length", truncation=True, max_length=tokenizer.model_max_length, return_tensors="pt").input_ids.to(device)
                    t2 = tokenizer_2(captions, padding="max_length", truncation=True, max_length=tokenizer_2.model_max_length, return_tensors="pt").input_ids.to(device)
                    enc1 = text_encoder(t1, output_hidden_states=True).hidden_states[-2]
                    enc2_out = text_encoder_2(t2, output_hidden_states=True)
                    prompt_embeds = torch.cat([enc1, enc2_out.hidden_states[-2]], dim=-1).to(dtype=weight_dtype)
                    pooled = enc2_out[0]
                time_ids = torch.tensor(
                    [[config.resolution, config.resolution, 0, 0, config.resolution, config.resolution]] * bsz,
                    device=device,
                    dtype=weight_dtype,
                )
                model_pred = trainable_model(
                    noisy_latents,
                    timesteps,
                    prompt_embeds,
                    added_cond_kwargs={"text_embeds": pooled.to(dtype=weight_dtype), "time_ids": time_ids},
                ).sample
                target = noise
            else:
                with torch.no_grad():
                    prompt_embeds, pooled_embeds, text_ids = pipe.encode_prompt(prompt=captions, prompt_2=captions, device=device)
                sigmas = torch.rand((bsz, 1, 1, 1), device=device, dtype=weight_dtype)
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
                packed_latents = FluxPipeline._pack_latents(
                    noisy_latents, bsz, noisy_latents.shape[1], noisy_latents.shape[2], noisy_latents.shape[3]
                )
                img_ids = FluxPipeline._prepare_latent_image_ids(
                    bsz, noisy_latents.shape[2] // 2, noisy_latents.shape[3] // 2, device, weight_dtype
                )
                guidance = (
                    torch.full((bsz,), 3.5, device=device, dtype=weight_dtype)
                    if getattr(trainable_model.config, "guidance_embeds", False)
                    else None
                )
                model_pred = trainable_model(
                    hidden_states=packed_latents,
                    timestep=sigmas.view(bsz),
                    guidance=guidance,
                    pooled_projections=pooled_embeds.to(dtype=weight_dtype),
                    encoder_hidden_states=prompt_embeds.to(dtype=weight_dtype),
                    txt_ids=text_ids,
                    img_ids=img_ids,
                ).sample
                model_pred = FluxPipeline._unpack_latents(
                    model_pred, height=config.resolution, width=config.resolution, vae_scale_factor=pipe.vae_scale_factor
                )
                target = noise - latents

            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
            (loss / max(1, config.gradient_accumulation_steps)).backward()
            accum_loss += float(loss.detach().item())
            accum_count += 1

            if (batch_idx + 1) % max(1, config.gradient_accumulation_steps) == 0 or (batch_idx + 1) == len(dataloader):
                torch.nn.utils.clip_grad_norm_(lora_params, config.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                final_loss = accum_loss / max(1, accum_count)
                accum_loss, accum_count = 0.0, 0
                elapsed = time.monotonic() - start_time
                eta = max(0.0, (elapsed / global_step) * max(0, total_steps - global_step))
                emit_event(
                    "progress",
                    step=global_step,
                    total_steps=total_steps,
                    epoch=epoch,
                    total_epochs=config.epochs,
                    loss=round(final_loss, 5),
                    lr=optimizer.param_groups[0]["lr"],
                    eta_seconds=round(eta, 1),
                )

        if config.save_every_n_epochs > 0 and epoch % config.save_every_n_epochs == 0 and epoch < config.epochs:
            ckpt_dir = out_dir / f"checkpoint_epoch_{epoch:02d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            save_fn(ckpt_dir)
            checkpoints.append(str(ckpt_dir))
            emit_event("checkpoint", path=str(ckpt_dir), epoch=epoch, step=global_step)

    emit_event("stage", stage="Saving final Image LoRA (.safetensors)...")
    save_fn(out_dir)
    final_weights = out_dir / "pytorch_lora_weights.safetensors"
    friendly_weights = out_dir / f"{config.project_name}.safetensors"
    if final_weights.exists() and not friendly_weights.exists():
        final_weights.replace(friendly_weights)

    _save_run_metadata(
        out_dir,
        config,
        {
            "dry_run": False,
            "items": ds_summary.image_count,
            "total_steps": global_step,
            "final_loss": round(final_loss, 5),
            "checkpoints": checkpoints,
            "output_file": str(friendly_weights if friendly_weights.exists() else out_dir),
        },
    )
    emit_event(
        "completed",
        output_dir=str(out_dir),
        output_file=str(friendly_weights if friendly_weights.exists() else out_dir),
        final_loss=round(final_loss, 5),
        dry_run=False,
    )
    return 0


# =============================================================================
# 2. TEXT / LLM LORA & QLORA TRAINER (QWEN 2.5, LLAMA 3.2, MISTRAL, ETC.)
# =============================================================================

def _run_text_training(config: TrainingConfig, cancel_flag: Optional[Path] = None) -> int:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ds_summary = scan_text_dataset(config.dataset_dir, max_seq_length=config.max_seq_length)
    valid_items = [ex for ex in ds_summary.items if ex.is_valid]
    if not valid_items:
        emit_event("error", message="No valid Prompt -> Response examples found in the selected text dataset.")
        return 1

    device, weight_dtype = _select_device_and_dtype(config)
    model_spec = get_model_spec(config.get_model_family())
    out_dir = config.project_output_path()
    out_dir.mkdir(parents=True, exist_ok=True)

    emit_event("stage", stage=f"Loading {model_spec.short_name} tokenizer & model...")
    tokenizer = AutoTokenizer.from_pretrained(config.base_model.strip(), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if config.use_4bit_qlora and device.type == "cuda":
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
        except Exception:
            emit_event(
                "log",
                message="4-bit QLoRA requested, but bitsandbytes is not installed — loading in standard bf16/fp16 instead.",
            )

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

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        target_modules=list(model_spec.lora_target_modules),
    )
    model = get_peft_model(model, lora_cfg)

    def _format_example(ex) -> Tuple[str, str]:
        sys_txt = ex.system.strip() or config.system_prompt.strip()
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            prompt_msgs = []
            if sys_txt:
                prompt_msgs.append({"role": "system", "content": sys_txt})
            prompt_msgs.append({"role": "user", "content": ex.prompt.strip()})
            full_msgs = prompt_msgs + [{"role": "assistant", "content": ex.response.strip()}]
            prompt_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_str = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
            return prompt_str, full_str
        prefix = f"System: {sys_txt}\n" if sys_txt else ""
        prompt_str = f"{prefix}User: {ex.prompt.strip()}\nAssistant: "
        full_str = f"{prompt_str}{ex.response.strip()}{tokenizer.eos_token or ''}"
        return prompt_str, full_str

    class CausalTextDataset(Dataset):
        def __init__(self, examples):
            self.encoded: List[Dict[str, List[int]]] = []
            for ex in examples:
                p_str, f_str = _format_example(ex)
                p_ids = tokenizer(p_str, add_special_tokens=False).input_ids
                f_ids = tokenizer(f_str, truncation=True, max_length=config.max_seq_length, add_special_tokens=False).input_ids
                if len(f_ids) < 2:
                    continue
                prompt_len = min(len(p_ids), len(f_ids) - 1)
                labels = ([-100] * prompt_len) + f_ids[prompt_len:]
                self.encoded.append({"input_ids": f_ids, "labels": labels})

        def __len__(self) -> int:
            return len(self.encoded)

        def __getitem__(self, idx: int) -> Dict[str, List[int]]:
            return self.encoded[idx]

    pad_id = tokenizer.pad_token_id or 0

    def _collate(batch: List[Dict[str, List[int]]]) -> Dict[str, torch.Tensor]:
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

    dataset = CausalTextDataset(valid_items)
    if len(dataset) == 0:
        emit_event("error", message="No tokenizable text examples after formatting.")
        return 1

    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, collate_fn=_collate)
    steps_per_epoch = max(1, math.ceil(len(dataloader) / max(1, config.gradient_accumulation_steps)))
    total_steps = steps_per_epoch * config.epochs

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=1e-2)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=_build_lr_lambda(config.lr_scheduler, config.lr_warmup_steps, total_steps)
    )

    emit_event(
        "log",
        message=(
            f"Starting {model_spec.name} Text LoRA training on {device} "
            f"(examples={len(dataset)}, rank={config.lora_rank}, alpha={config.lora_alpha}, "
            f"max_seq={config.max_seq_length})."
        ),
    )
    emit_event("stage", stage=f"Training {model_spec.short_name} Text LoRA...")
    model.train()

    global_step = 0
    accum_loss = 0.0
    accum_count = 0
    checkpoints: List[str] = []
    final_loss = 0.0
    start_time = time.monotonic()

    for epoch in range(1, config.epochs + 1):
        for batch_idx, batch in enumerate(dataloader):
            if _is_cancelled(cancel_flag):
                emit_event("cancelled", message=f"Training stopped by user at epoch {epoch}, step {global_step}.")
                return 0

            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            loss = outputs.loss
            (loss / max(1, config.gradient_accumulation_steps)).backward()
            accum_loss += float(loss.detach().item())
            accum_count += 1

            if (batch_idx + 1) % max(1, config.gradient_accumulation_steps) == 0 or (batch_idx + 1) == len(dataloader):
                torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                final_loss = accum_loss / max(1, accum_count)
                accum_loss, accum_count = 0.0, 0
                elapsed = time.monotonic() - start_time
                eta = max(0.0, (elapsed / global_step) * max(0, total_steps - global_step))
                emit_event(
                    "progress",
                    step=global_step,
                    total_steps=total_steps,
                    epoch=epoch,
                    total_epochs=config.epochs,
                    loss=round(final_loss, 5),
                    lr=optimizer.param_groups[0]["lr"],
                    eta_seconds=round(eta, 1),
                )

        if config.save_every_n_epochs > 0 and epoch % config.save_every_n_epochs == 0 and epoch < config.epochs:
            ckpt_dir = out_dir / f"checkpoint_epoch_{epoch:02d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            checkpoints.append(str(ckpt_dir))
            emit_event("checkpoint", path=str(ckpt_dir), epoch=epoch, step=global_step)

    emit_event("stage", stage="Saving final Text LoRA adapter...")
    model.save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))

    adapter_file = out_dir / "adapter_model.safetensors"
    _save_run_metadata(
        out_dir,
        config,
        {
            "dry_run": False,
            "items": len(dataset),
            "total_steps": global_step,
            "final_loss": round(final_loss, 5),
            "checkpoints": checkpoints,
            "output_file": str(adapter_file if adapter_file.exists() else out_dir),
        },
    )
    emit_event(
        "completed",
        output_dir=str(out_dir),
        output_file=str(adapter_file if adapter_file.exists() else out_dir),
        final_loss=round(final_loss, 5),
        dry_run=False,
    )
    return 0


# =============================================================================
# 3. VOICE / AUDIO LORA TRAINER (WHISPER, SPEECHT5 TTS, ORPHEUS)
# =============================================================================

def _load_audio_mono(audio_path: Path, target_sr: int, max_seconds: int):
    """Load mono float32 waveform resampled to target_sr without requiring FFmpeg."""
    import torch

    samples = None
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

    if orig_sr != target_sr and samples.numel() > 1:
        new_len = max(1, int(round(samples.numel() * (target_sr / float(orig_sr)))))
        samples = torch.nn.functional.interpolate(
            samples.view(1, 1, -1), size=new_len, mode="linear", align_corners=False
        ).view(-1)

    max_samples = max(1, int(target_sr * max_seconds))
    if samples.numel() > max_samples:
        samples = samples[:max_samples]
    return samples.numpy()


def _run_voice_training(config: TrainingConfig, cancel_flag: Optional[Path] = None) -> int:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from peft import LoraConfig, get_peft_model

    ds_summary = scan_voice_dataset(
        config.dataset_dir,
        target_sample_rate=config.sample_rate,
        max_audio_seconds=config.max_audio_seconds,
    )
    transcribed = [c for c in ds_summary.items if c.has_transcript]
    if not transcribed:
        emit_event(
            "error",
            message="No transcribed audio clips found. Add .txt transcripts or metadata.csv on Step 2 first.",
        )
        return 1

    device, weight_dtype = _select_device_and_dtype(config)
    model_family = config.get_model_family()
    model_spec = get_model_spec(model_family)
    out_dir = config.project_output_path()
    out_dir.mkdir(parents=True, exist_ok=True)

    emit_event("stage", stage=f"Loading {model_spec.short_name} voice model...")

    if model_family == ModelFamily.WHISPER_SMALL:
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        processor = WhisperProcessor.from_pretrained(config.base_model.strip())
        base_model = WhisperForConditionalGeneration.from_pretrained(
            config.base_model.strip(), torch_dtype=weight_dtype
        ).to(device)
        base_model.config.use_cache = False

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

        class WhisperDataset(Dataset):
            def __len__(self) -> int:
                return len(transcribed)

            def __getitem__(self, idx: int):
                clip = transcribed[idx]
                wav = _load_audio_mono(clip.audio_path, config.sample_rate, config.max_audio_seconds)
                feats = processor.feature_extractor(wav, sampling_rate=config.sample_rate, return_tensors="pt").input_features[0]
                label_ids = processor.tokenizer(clip.transcript, truncation=True, max_length=256).input_ids
                return {"input_features": feats, "labels": label_ids}

        pad_token_id = processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id

        def _collate_whisper(batch):
            feats = torch.stack([b["input_features"] for b in batch])
            max_l = max(len(b["labels"]) for b in batch)
            labels = [b["labels"] + [-100] * (max_l - len(b["labels"])) for b in batch]
            return {"input_features": feats, "labels": torch.tensor(labels, dtype=torch.long)}

        dataloader = DataLoader(WhisperDataset(), batch_size=config.batch_size, shuffle=True, collate_fn=_collate_whisper)
        forward_step = lambda b: model(
            input_features=b["input_features"].to(device, dtype=weight_dtype),
            labels=b["labels"].to(device),
        ).loss
        save_extra = lambda path: processor.save_pretrained(str(path))

    elif model_family == ModelFamily.SPEECHT5_TTS:
        from transformers import SpeechT5ForTextToSpeech, SpeechT5Processor

        processor = SpeechT5Processor.from_pretrained(config.base_model.strip())
        base_model = SpeechT5ForTextToSpeech.from_pretrained(config.base_model.strip()).to(device)
        base_model.config.use_cache = False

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

        # Deterministic speaker embedding vector seeded by speaker_name
        gen = torch.Generator().manual_seed(abs(hash(config.speaker_name)) % (2**31))
        speaker_embed = torch.nn.functional.normalize(torch.randn(1, 512, generator=gen), dim=-1).to(device)

        class SpeechT5Dataset(Dataset):
            def __len__(self) -> int:
                return len(transcribed)

            def __getitem__(self, idx: int):
                clip = transcribed[idx]
                wav = _load_audio_mono(clip.audio_path, config.sample_rate, config.max_audio_seconds)
                enc = processor(text=clip.transcript, audio_target=wav, sampling_rate=config.sample_rate, return_tensors="pt")
                return {
                    "input_ids": enc["input_ids"][0],
                    "labels": enc["labels"][0],
                }

        def _collate_t5(batch):
            pad_id = processor.tokenizer.pad_token_id or 0
            max_txt = max(b["input_ids"].shape[0] for b in batch)
            max_mel = max(b["labels"].shape[0] for b in batch)
            # SpeechT5 reduction_factor requires target mel frames divisible by reduction_factor
            rf = getattr(base_model.config, "reduction_factor", 2)
            if max_mel % rf != 0:
                max_mel += rf - (max_mel % rf)
            in_ids, attn, mels = [], [], []
            for b in batch:
                t_pad = max_txt - b["input_ids"].shape[0]
                in_ids.append(torch.nn.functional.pad(b["input_ids"], (0, t_pad), value=pad_id))
                attn.append(torch.cat([torch.ones(b["input_ids"].shape[0], dtype=torch.long), torch.zeros(t_pad, dtype=torch.long)]))
                m_pad = max_mel - b["labels"].shape[0]
                mel = torch.nn.functional.pad(b["labels"], (0, 0, 0, m_pad), value=-100.0)
                mels.append(mel)
            return {
                "input_ids": torch.stack(in_ids),
                "attention_mask": torch.stack(attn),
                "labels": torch.stack(mels),
            }

        dataloader = DataLoader(SpeechT5Dataset(), batch_size=config.batch_size, shuffle=True, collate_fn=_collate_t5)
        forward_step = lambda b: model(
            input_ids=b["input_ids"].to(device),
            attention_mask=b["attention_mask"].to(device),
            speaker_embeddings=speaker_embed.expand(b["input_ids"].shape[0], -1),
            labels=b["labels"].to(device),
        ).loss
        save_extra = lambda path: processor.save_pretrained(str(path))

    elif model_family == ModelFamily.ORPHEUS_3B:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import TaskType

        tokenizer = AutoTokenizer.from_pretrained(config.base_model.strip(), use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        base_model = AutoModelForCausalLM.from_pretrained(config.base_model.strip(), torch_dtype=weight_dtype).to(device)
        if config.gradient_checkpointing and hasattr(base_model, "gradient_checkpointing_enable"):
            base_model.gradient_checkpointing_enable()
        base_model.config.use_cache = False
        model = get_peft_model(
            base_model,
            LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=config.lora_rank,
                lora_alpha=config.lora_alpha,
                lora_dropout=0.05,
                bias="none",
                target_modules=list(model_spec.lora_target_modules),
            ),
        )

        class OrpheusDataset(Dataset):
            def __len__(self) -> int:
                return len(transcribed)

            def __getitem__(self, idx: int):
                clip = transcribed[idx]
                prompt = f"{config.speaker_name}: {clip.transcript}{tokenizer.eos_token or ''}"
                ids = tokenizer(prompt, truncation=True, max_length=config.max_seq_length).input_ids
                return {"input_ids": ids}

        pad_id = tokenizer.pad_token_id or 0

        def _collate_orpheus(batch):
            max_l = max(len(b["input_ids"]) for b in batch)
            ids, mask, lbls = [], [], []
            for b in batch:
                pad = max_l - len(b["input_ids"])
                ids.append(b["input_ids"] + [pad_id] * pad)
                mask.append([1] * len(b["input_ids"]) + [0] * pad)
                lbls.append(b["input_ids"] + [-100] * pad)
            return {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long),
                "labels": torch.tensor(lbls, dtype=torch.long),
            }

        dataloader = DataLoader(OrpheusDataset(), batch_size=config.batch_size, shuffle=True, collate_fn=_collate_orpheus)
        forward_step = lambda b: model(
            input_ids=b["input_ids"].to(device),
            attention_mask=b["attention_mask"].to(device),
            labels=b["labels"].to(device),
        ).loss
        save_extra = lambda path: tokenizer.save_pretrained(str(path))
    else:
        emit_event("error", message=f"Unsupported voice model family: {config.model_family}")
        return 1

    steps_per_epoch = max(1, math.ceil(len(dataloader) / max(1, config.gradient_accumulation_steps)))
    total_steps = steps_per_epoch * config.epochs

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=config.learning_rate, weight_decay=1e-2)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=_build_lr_lambda(config.lr_scheduler, config.lr_warmup_steps, total_steps)
    )

    emit_event(
        "log",
        message=(
            f"Starting {model_spec.name} Voice LoRA training on {device} "
            f"(clips={len(transcribed)}, rank={config.lora_rank}, sample_rate={config.sample_rate}Hz)."
        ),
    )
    emit_event("stage", stage=f"Training {model_spec.short_name} Voice LoRA...")
    model.train()

    global_step = 0
    accum_loss = 0.0
    accum_count = 0
    checkpoints: List[str] = []
    final_loss = 0.0
    start_time = time.monotonic()

    for epoch in range(1, config.epochs + 1):
        for batch_idx, batch in enumerate(dataloader):
            if _is_cancelled(cancel_flag):
                emit_event("cancelled", message=f"Training stopped by user at epoch {epoch}, step {global_step}.")
                return 0

            loss = forward_step(batch)
            (loss / max(1, config.gradient_accumulation_steps)).backward()
            accum_loss += float(loss.detach().item())
            accum_count += 1

            if (batch_idx + 1) % max(1, config.gradient_accumulation_steps) == 0 or (batch_idx + 1) == len(dataloader):
                torch.nn.utils.clip_grad_norm_(trainable_params, config.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                final_loss = accum_loss / max(1, accum_count)
                accum_loss, accum_count = 0.0, 0
                elapsed = time.monotonic() - start_time
                eta = max(0.0, (elapsed / global_step) * max(0, total_steps - global_step))
                emit_event(
                    "progress",
                    step=global_step,
                    total_steps=total_steps,
                    epoch=epoch,
                    total_epochs=config.epochs,
                    loss=round(final_loss, 5),
                    lr=optimizer.param_groups[0]["lr"],
                    eta_seconds=round(eta, 1),
                )

        if config.save_every_n_epochs > 0 and epoch % config.save_every_n_epochs == 0 and epoch < config.epochs:
            ckpt_dir = out_dir / f"checkpoint_epoch_{epoch:02d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(ckpt_dir))
            checkpoints.append(str(ckpt_dir))
            emit_event("checkpoint", path=str(ckpt_dir), epoch=epoch, step=global_step)

    emit_event("stage", stage="Saving final Voice LoRA adapter...")
    model.save_pretrained(str(out_dir))
    save_extra(out_dir)

    adapter_file = out_dir / "adapter_model.safetensors"
    _save_run_metadata(
        out_dir,
        config,
        {
            "dry_run": False,
            "items": len(transcribed),
            "total_steps": global_step,
            "final_loss": round(final_loss, 5),
            "checkpoints": checkpoints,
            "output_file": str(adapter_file if adapter_file.exists() else out_dir),
        },
    )
    emit_event(
        "completed",
        output_dir=str(out_dir),
        output_file=str(adapter_file if adapter_file.exists() else out_dir),
        final_loss=round(final_loss, 5),
        dry_run=False,
    )
    return 0


def run_training(config: TrainingConfig, cancel_flag: Optional[Path] = None) -> int:
    """Entry point routing to Dry-Run or real Image / Text / Voice LoRA training."""
    try:
        if config.dry_run:
            return _run_dry_run(config, cancel_flag=cancel_flag)

        modality = config.get_modality()
        ok, missing = _check_ml_imports(modality)
        if not ok:
            emit_event(
                "error",
                message=(
                    f"Training packages are not installed yet: {', '.join(missing)}. "
                    "Open 'Learn & Setup' and click 'Install / Update GPU Training Engine' (or run Setup_Training_Engine.bat)."
                ),
            )
            return 2

        if modality == Modality.IMAGE:
            return _run_image_training(config, cancel_flag=cancel_flag)
        if modality == Modality.TEXT:
            return _run_text_training(config, cancel_flag=cancel_flag)
        if modality == Modality.VOICE:
            return _run_voice_training(config, cancel_flag=cancel_flag)

        emit_event("error", message=f"Unsupported modality: {config.modality}")
        return 1
    except Exception as exc:
        emit_event("error", message=f"{type(exc).__name__}: {exc}")
        return 1
