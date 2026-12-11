"""LoRA training engine supporting SD 1.5, SDXL, and Flux.1 with structured live events."""

from __future__ import annotations

import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from lora_studio.core.config import TrainingConfig
from lora_studio.core.dataset import scan_dataset
from lora_studio.core.presets import ModelFamily, get_model_spec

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
        "model_family": config.model_family,
        "preset": config.preset,
        "base_model": config.base_model,
        "trigger_word": config.trigger_word,
        "completed_at": datetime.now(timezone.utc).isoformat(),
        **summary_extra,
    }
    (out_dir / "training_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )


def _run_dry_run(config: TrainingConfig, cancel_flag: Optional[Path] = None) -> int:
    """Fast, zero-VRAM practice run using the user's real dataset folder."""
    emit_event("stage", stage="Scanning dataset (Practice Dry-Run)...")
    ds = scan_dataset(
        config.dataset_dir,
        target_resolution=config.resolution,
        trigger_word=config.trigger_word,
    )
    if ds.image_count == 0:
        emit_event("error", message="No readable images found in the selected dataset folder.")
        return 1

    out_dir = config.project_output_path()
    out_dir.mkdir(parents=True, exist_ok=True)

    total_steps = max(12, min(40, config.estimate_total_steps(ds.image_count)))
    epochs = max(1, config.epochs)
    steps_per_epoch = max(1, math.ceil(total_steps / epochs))

    emit_event(
        "log",
        message=(
            f"Practice Dry-Run started on {ds.image_count} image(s) "
            f"({ds.captioned_count} captioned). Simulating {total_steps} steps..."
        ),
    )
    emit_event("stage", stage="Training (Practice Dry-Run)")

    rng = random.Random(config.seed)
    start_time = time.monotonic()
    losses: List[float] = []
    checkpoints: List[str] = []

    for step in range(1, total_steps + 1):
        if _is_cancelled(cancel_flag):
            emit_event("cancelled", message="Training stopped by user during Practice Dry-Run.")
            return 0

        time.sleep(0.06)
        progress_ratio = step / total_steps
        epoch = min(epochs, ((step - 1) // steps_per_epoch) + 1)

        # Realistic smooth cosine decay with minor stochastic batch noise
        base_loss = 0.28 * math.exp(-2.1 * progress_ratio) + 0.045
        loss = max(0.02, base_loss + rng.uniform(-0.012, 0.012))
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
                    f"Dry-run checkpoint at epoch {epoch}, step {step}, loss {loss:.5f}\n",
                    encoding="utf-8",
                )
                checkpoints.append(str(ckpt_file))
                emit_event("checkpoint", path=str(ckpt_file), epoch=epoch, step=step)

    final_note = out_dir / f"{config.project_name}_DRY_RUN_README.txt"
    final_note.write_text(
        "This folder was created by LoRA Studio's Practice / Dry-Run Mode.\n"
        "Turn off 'Practice / Dry-Run Mode' to train a real .safetensors LoRA on your GPU.\n",
        encoding="utf-8",
    )
    _save_run_metadata(
        out_dir,
        config,
        {
            "dry_run": True,
            "images": ds.image_count,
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


def _check_ml_imports() -> Tuple[bool, List[str]]:
    missing: List[str] = []
    for mod in ("torch", "torchvision", "diffusers", "peft", "transformers", "safetensors"):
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
        if scheduler_name == "constant" or scheduler_name == "constant_with_warmup":
            return 1.0
        progress = float(current_step - warmup) / float(max(1, total - warmup))
        progress = min(1.0, max(0.0, progress))
        if scheduler_name == "linear":
            return max(0.05, 1.0 - progress)
        # Default: cosine
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return lr_lambda


def _run_real_training(config: TrainingConfig, cancel_flag: Optional[Path] = None) -> int:
    """Real PyTorch + Diffusers + PEFT LoRA training loop for SD 1.5, SDXL, and Flux.1."""
    ok, missing = _check_ml_imports()
    if not ok:
        emit_event(
            "error",
            message=(
                f"Training packages are not installed yet: {', '.join(missing)}. "
                "Open the 'Learn & Setup' tab and click 'Install Training Engine' (or run Setup_Training_Engine.bat)."
            ),
        )
        return 2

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

    model_family = config.get_model_family()
    model_spec = get_model_spec(model_family)
    out_dir = config.project_output_path()
    out_dir.mkdir(parents=True, exist_ok=True)

    emit_event(
        "log",
        message=(
            f"Starting {model_spec.name} LoRA training on {device} "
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
                rgb = im.convert("RGB")
                pixel_values = self.transform(rgb)
            caption = item.caption.strip() or self.default_caption
            return {"pixel_values": pixel_values, "caption": caption}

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

    emit_event("stage", stage=f"Loading {model_spec.short_name} base model (first download may take a few minutes)...")

    base_source = config.base_model.strip()
    is_single_file = Path(base_source).is_file() and base_source.lower().endswith((".safetensors", ".ckpt"))

    # --- Load model family pipeline components ---
    if model_family == ModelFamily.SD15:
        from diffusers import DDPMScheduler, StableDiffusionPipeline

        if is_single_file:
            pipe = StableDiffusionPipeline.from_single_file(base_source, torch_dtype=weight_dtype)
        else:
            pipe = StableDiffusionPipeline.from_pretrained(base_source, torch_dtype=weight_dtype)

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

        lora_cfg = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            init_lora_weights="gaussian",
            target_modules=list(model_spec.lora_target_modules),
        )
        unet.add_adapter(lora_cfg)
        trainable_model = unet
        save_fn = lambda path: StableDiffusionPipeline.save_lora_weights(
            save_directory=str(path),
            unet_lora_layers={k: v for k, v in unet.state_dict().items() if "lora" in k},
            safe_serialization=True,
        )

    elif model_family == ModelFamily.SDXL:
        from diffusers import DDPMScheduler, StableDiffusionXLPipeline

        if is_single_file:
            pipe = StableDiffusionXLPipeline.from_single_file(base_source, torch_dtype=weight_dtype)
        else:
            pipe = StableDiffusionXLPipeline.from_pretrained(base_source, torch_dtype=weight_dtype)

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

        lora_cfg = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            init_lora_weights="gaussian",
            target_modules=list(model_spec.lora_target_modules),
        )
        unet.add_adapter(lora_cfg)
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
        noise_scheduler = pipe.scheduler

        vae.requires_grad_(False)
        transformer.requires_grad_(False)
        pipe.text_encoder.requires_grad_(False)
        pipe.text_encoder_2.requires_grad_(False)
        pipe.text_encoder.to(device, dtype=weight_dtype)
        pipe.text_encoder_2.to(device, dtype=weight_dtype)

        if config.gradient_checkpointing:
            transformer.enable_gradient_checkpointing()

        lora_cfg = LoraConfig(
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            init_lora_weights="gaussian",
            target_modules=list(model_spec.lora_target_modules),
        )
        transformer.add_adapter(lora_cfg)
        trainable_model = transformer
        save_fn = lambda path: FluxPipeline.save_lora_weights(
            save_directory=str(path),
            transformer_lora_layers={k: v for k, v in transformer.state_dict().items() if "lora" in k},
            safe_serialization=True,
        )
    else:
        emit_event("error", message=f"Unsupported model family: {config.model_family}")
        return 1

    # Ensure trainable LoRA weights are fp32 for optimizer stability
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
                latents = (latents - shift) * scaling
                latents = latents.to(dtype=weight_dtype)

            noise = torch.randn_like(latents)
            bsz = latents.shape[0]

            if model_family == ModelFamily.SD15:
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=device,
                    dtype=torch.long,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                tokens = tokenizer(
                    captions,
                    padding="max_length",
                    truncation=True,
                    max_length=tokenizer.model_max_length,
                    return_tensors="pt",
                ).input_ids.to(device)
                with torch.no_grad():
                    encoder_hidden_states = text_encoder(tokens)[0].to(dtype=weight_dtype)
                model_pred = trainable_model(noisy_latents, timesteps, encoder_hidden_states).sample
                target = noise

            elif model_family == ModelFamily.SDXL:
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (bsz,),
                    device=device,
                    dtype=torch.long,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                with torch.no_grad():
                    t1 = tokenizer(
                        captions,
                        padding="max_length",
                        truncation=True,
                        max_length=tokenizer.model_max_length,
                        return_tensors="pt",
                    ).input_ids.to(device)
                    t2 = tokenizer_2(
                        captions,
                        padding="max_length",
                        truncation=True,
                        max_length=tokenizer_2.model_max_length,
                        return_tensors="pt",
                    ).input_ids.to(device)
                    enc1 = text_encoder(t1, output_hidden_states=True).hidden_states[-2]
                    enc2_out = text_encoder_2(t2, output_hidden_states=True)
                    enc2 = enc2_out.hidden_states[-2]
                    pooled = enc2_out[0]
                    prompt_embeds = torch.cat([enc1, enc2], dim=-1).to(dtype=weight_dtype)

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

            else:  # FLUX flow-matching objective
                with torch.no_grad():
                    prompt_embeds, pooled_embeds, text_ids = pipe.encode_prompt(
                        prompt=captions,
                        prompt_2=captions,
                        device=device,
                    )
                sigmas = torch.rand((bsz, 1, 1, 1), device=device, dtype=weight_dtype)
                noisy_latents = (1.0 - sigmas) * latents + sigmas * noise
                packed_latents = FluxPipeline._pack_latents(
                    noisy_latents,
                    batch_size=bsz,
                    num_channels_latents=noisy_latents.shape[1],
                    height=noisy_latents.shape[2],
                    width=noisy_latents.shape[3],
                )
                img_ids = FluxPipeline._prepare_latent_image_ids(
                    bsz,
                    noisy_latents.shape[2] // 2,
                    noisy_latents.shape[3] // 2,
                    device,
                    weight_dtype,
                )
                guidance = torch.full((bsz,), 3.5, device=device, dtype=weight_dtype) if getattr(
                    trainable_model.config, "guidance_embeds", False
                ) else None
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
                    model_pred,
                    height=config.resolution,
                    width=config.resolution,
                    vae_scale_factor=pipe.vae_scale_factor,
                )
                target = noise - latents

            loss = F.mse_loss(model_pred.float(), target.float(), reduction="mean")
            scaled_loss = loss / max(1, config.gradient_accumulation_steps)
            scaled_loss.backward()

            accum_loss += float(loss.detach().item())
            accum_count += 1

            should_step = (
                (batch_idx + 1) % max(1, config.gradient_accumulation_steps) == 0
                or (batch_idx + 1) == len(dataloader)
            )
            if should_step:
                torch.nn.utils.clip_grad_norm_(lora_params, config.max_grad_norm)
                optimizer.step()
                lr_scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                avg_loss = accum_loss / max(1, accum_count)
                final_loss = avg_loss
                accum_loss = 0.0
                accum_count = 0

                elapsed = time.monotonic() - start_time
                eta = max(0.0, (elapsed / global_step) * max(0, total_steps - global_step))
                current_lr = optimizer.param_groups[0]["lr"]

                emit_event(
                    "progress",
                    step=global_step,
                    total_steps=total_steps,
                    epoch=epoch,
                    total_epochs=config.epochs,
                    loss=round(avg_loss, 5),
                    lr=current_lr,
                    eta_seconds=round(eta, 1),
                )

        if config.save_every_n_epochs > 0 and epoch % config.save_every_n_epochs == 0 and epoch < config.epochs:
            ckpt_dir = out_dir / f"checkpoint_epoch_{epoch:02d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            save_fn(ckpt_dir)
            checkpoints.append(str(ckpt_dir))
            emit_event("checkpoint", path=str(ckpt_dir), epoch=epoch, step=global_step)

    emit_event("stage", stage="Saving final LoRA (.safetensors)...")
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
            "images": ds_summary.image_count,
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


def run_training(config: TrainingConfig, cancel_flag: Optional[Path] = None) -> int:
    """Entry point for executing either Practice Dry-Run or Real GPU LoRA training."""
    try:
        if config.dry_run:
            return _run_dry_run(config, cancel_flag=cancel_flag)
        return _run_real_training(config, cancel_flag=cancel_flag)
    except Exception as exc:
        emit_event("error", message=f"{type(exc).__name__}: {exc}")
        return 1
