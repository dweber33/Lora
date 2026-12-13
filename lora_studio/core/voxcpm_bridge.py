"""VoxCPM2 (48 kHz native studio TTS) LoRA training & inference bridge for LoRA Studio.

Matches OpenBMB's VoxCPM 2.0.x (`voxcpm>=2.0.0`) tensor packing, LoRA checkpoint format
(`lora_weights.safetensors` + `lora_config.json`), and native 48 kHz AudioVAE V2 inference
without requiring optional demo/denoiser dependencies (`gradio`, `argbind`, `modelscope`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

VOXCPM2_DEFAULT_REPO = "openbmb/VoxCPM2"
VOXCPM2_ENCODE_SAMPLE_RATE = 16000
VOXCPM2_OUTPUT_SAMPLE_RATE = 48000
VOXCPM2_LORA_WEIGHTS_FILENAME = "lora_weights.safetensors"
VOXCPM2_LORA_CONFIG_FILENAME = "lora_config.json"

# VoxCPM2 special boundary tokens (matching voxcpm.training.packers.AudioFeatureProcessingPacker)
VOXCPM_AUDIO_START_ID = 101
VOXCPM_AUDIO_END_ID = 102


def build_voxcpm_lora_config_dict(
    *,
    base_model: str = VOXCPM2_DEFAULT_REPO,
    r: int = 32,
    alpha: int = 32,
    dropout: float = 0.0,
    enable_lm: bool = True,
    enable_dit: bool = True,
    enable_proj: bool = False,
    sample_rate: int = VOXCPM2_OUTPUT_SAMPLE_RATE,
) -> Dict[str, Any]:
    """Build JSON-serializable VoxCPM2 LoRA metadata compatible with upstream VoxCPM."""
    return {
        "architecture": "voxcpm2",
        "base_model": str(base_model),
        "sample_rate": int(sample_rate),
        "lora_config": {
            "enable_lm": bool(enable_lm),
            "enable_dit": bool(enable_dit),
            "enable_proj": bool(enable_proj),
            "r": int(r),
            "alpha": int(alpha),
            "dropout": float(dropout),
            "target_modules_lm": ["q_proj", "v_proj", "k_proj", "o_proj"],
            "target_modules_dit": ["q_proj", "v_proj", "k_proj", "o_proj"],
        },
    }


def load_voxcpm_lora_config_dict(lora_path: Path) -> Dict[str, Any]:
    """Read `lora_config.json` next to a VoxCPM2 checkpoint directory or `.safetensors` file."""
    p = Path(lora_path)
    folder = p if p.is_dir() else p.parent
    candidates = [
        folder / VOXCPM2_LORA_CONFIG_FILENAME,
        folder.parent / VOXCPM2_LORA_CONFIG_FILENAME,
    ]
    for cfg_file in candidates:
        if cfg_file.is_file():
            try:
                data = json.loads(cfg_file.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except Exception:
                continue
    return {}


def resolve_voxcpm_weights_path(lora_path: Path) -> Optional[Path]:
    """Resolve a VoxCPM2 LoRA weights file (`.safetensors` or `.ckpt`/`.pth`) from a path or directory."""
    p = Path(lora_path)
    if p.is_file() and p.suffix.lower() in (".safetensors", ".ckpt", ".pth"):
        return p
    if p.is_dir():
        for name in (VOXCPM2_LORA_WEIGHTS_FILENAME, "lora_weights.ckpt"):
            cand = p / name
            if cand.is_file():
                return cand
        st_files = sorted(p.glob("*.safetensors"))
        if st_files:
            return st_files[0]
    return None


def save_voxcpm_lora_checkpoint(
    model: Any,
    save_dir: Path,
    *,
    base_model: str = VOXCPM2_DEFAULT_REPO,
    r: int = 32,
    alpha: int = 32,
    dropout: float = 0.0,
    enable_lm: bool = True,
    enable_dit: bool = True,
    enable_proj: bool = False,
) -> Path:
    """Save VoxCPM2 LoRA weights (`lora_weights.safetensors`) + `lora_config.json`."""
    from safetensors.torch import save_file

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    state_dict = {
        name: param.detach().to("cpu").contiguous()
        for name, param in model.named_parameters()
        if "lora_" in name
    }
    if not state_dict and hasattr(model, "get_lora_state_dict"):
        raw_sd = model.get_lora_state_dict()
        state_dict = {k: v.detach().to("cpu").contiguous() for k, v in raw_sd.items()}

    weights_path = save_dir / VOXCPM2_LORA_WEIGHTS_FILENAME
    save_file(state_dict, str(weights_path))

    meta = build_voxcpm_lora_config_dict(
        base_model=base_model,
        r=r,
        alpha=alpha,
        dropout=dropout,
        enable_lm=enable_lm,
        enable_dit=enable_dit,
        enable_proj=enable_proj,
        sample_rate=int(getattr(model, "sample_rate", VOXCPM2_OUTPUT_SAMPLE_RATE)),
    )
    (save_dir / VOXCPM2_LORA_CONFIG_FILENAME).write_text(
        json.dumps(meta, indent=2),
        encoding="utf-8",
    )
    return weights_path


def set_voxcpm_lora_strength(tts_model: Any, strength: float) -> int:
    """Scale all VoxCPM2 `LoRALinear` layers to `base_scaling * strength` (0.0 = pure base voice)."""
    scale_mult = max(0.0, float(strength))
    count = 0
    iter_fn = getattr(tts_model, "_iter_lora_modules", None)
    modules = list(iter_fn()) if callable(iter_fn) else [
        m for m in tts_model.modules() if hasattr(m, "scaling") and hasattr(m, "_base_scaling")
    ]
    for mod in modules:
        mod.scaling.fill_(float(mod._base_scaling) * scale_mult)
        count += 1
    return count


def enable_voxcpm_gradient_checkpointing(model: Any) -> None:
    """Enable PyTorch non-reentrant gradient checkpointing on VoxCPM2's MiniCPM LM blocks to save VRAM."""
    import torch
    from torch.utils.checkpoint import checkpoint as torch_checkpoint

    for lm_name in ("base_lm", "residual_lm"):
        lm = getattr(model, lm_name, None)
        if lm is None or getattr(lm, "_lora_studio_gc_patched", False):
            continue

        def _make_forward(lm_mod):
            def _ckpt_forward(inputs_embeds: torch.Tensor, is_causal: bool = True):
                if lm_mod.rope_emb is not None:
                    position_ids = torch.arange(0, inputs_embeds.size(1), dtype=torch.long, device=inputs_embeds.device)
                    position_emb = lm_mod.rope_emb(position_ids)
                else:
                    position_emb = None
                hidden_states = inputs_embeds
                next_decoder_cache: List[Any] = []
                use_ckpt = bool(lm_mod.training and torch.is_grad_enabled())
                for decoder_layer in lm_mod.layers:
                    if use_ckpt:
                        def _layer_fn(hs, _layer=decoder_layer, _pos=position_emb, _causal=is_causal):
                            out_h, _ = _layer(hs, _pos, _causal)
                            return out_h

                        hidden_states = torch_checkpoint(_layer_fn, hidden_states, use_reentrant=False)
                        next_decoder_cache.append(None)
                    else:
                        hidden_states, this_cache = decoder_layer(hidden_states, position_emb, is_causal)
                        next_decoder_cache.append(this_cache)
                hidden_states = lm_mod.norm(hidden_states)
                return hidden_states, next_decoder_cache

            return _ckpt_forward

        lm.forward = _make_forward(lm)
        lm._lora_studio_gc_patched = True


def pack_voxcpm_tts_sample(
    text_ids: Sequence[int],
    audio_waveform: Any,
    audio_vae: Any,
    *,
    patch_size: int = 4,
    encode_sample_rate: int = VOXCPM2_ENCODE_SAMPLE_RATE,
    max_len: int = 2048,
) -> Optional[Dict[str, Any]]:
    """Encode a waveform with AudioVAEV2 and pack into VoxCPM2Model.forward() tensors on CPU.

    Mirrors `voxcpm.training.packers.AudioFeatureProcessingPacker.process_tts_data()` exactly:
      `[text_ids..., 101, 0 * audio_len, 102]` with `loss_mask = 1` on audio patches and `labels[-2] = 1`.
    """
    import torch

    if not text_ids:
        return None

    vae_dev = next(audio_vae.parameters()).device
    wav = torch.as_tensor(audio_waveform, dtype=torch.float32, device=vae_dev)
    if wav.ndim == 2:
        wav = wav.mean(dim=0)
    if wav.numel() < 160:
        return None

    hop = int(getattr(audio_vae, "hop_length", 640))
    patch_len = max(1, hop * int(patch_size))
    wav_b = wav.unsqueeze(0).unsqueeze(1)  # [1, 1, T]
    rem = wav_b.size(-1) % patch_len
    if rem != 0:
        wav_b = torch.nn.functional.pad(wav_b, (0, patch_len - rem))

    with torch.no_grad():
        z = audio_vae.encode(wav_b, int(encode_sample_rate))  # [1, D, T_vae]
        feats = z.transpose(1, 2).contiguous()  # [1, T_vae, D]

    t_vae = feats.size(1)
    if t_vae < patch_size:
        return None
    pad_frames = (patch_size - (t_vae % patch_size)) % patch_size
    if pad_frames > 0:
        feats = torch.nn.functional.pad(feats.transpose(1, 2), (0, pad_frames)).transpose(1, 2).contiguous()

    # Reshape [1, T_patches * P, D] -> [T_patches, P, D]
    feat_dim = feats.size(-1)
    audio_len = feats.size(1) // patch_size
    if audio_len <= 0:
        return None
    audio_feats = feats.view(audio_len, patch_size, feat_dim).to("cpu", dtype=torch.float32)

    txt_t = torch.tensor(list(text_ids), dtype=torch.int32)
    text_prefix = torch.cat([txt_t, torch.tensor([VOXCPM_AUDIO_START_ID], dtype=torch.int32)], dim=0)
    text_len = int(text_prefix.size(0))

    # Truncate audio patches only if total sequence exceeds max_len
    avail_audio = max_len - text_len - 1
    if avail_audio < 2:
        return None
    if audio_len > avail_audio:
        audio_feats = audio_feats[:avail_audio]
        audio_len = avail_audio

    text_tokens = torch.cat(
        [
            text_prefix,
            torch.zeros(audio_len, dtype=torch.int32),
            torch.tensor([VOXCPM_AUDIO_END_ID], dtype=torch.int32),
        ],
        dim=0,
    )
    pad_feat_prefix = torch.zeros((text_len, patch_size, feat_dim), dtype=torch.float32)
    pad_feat_end = torch.zeros((1, patch_size, feat_dim), dtype=torch.float32)
    packed_audio_feats = torch.cat([pad_feat_prefix, audio_feats, pad_feat_end], dim=0)

    text_mask = torch.cat(
        [torch.ones(text_len, dtype=torch.int32), torch.zeros(audio_len, dtype=torch.int32), torch.ones(1, dtype=torch.int32)],
        dim=0,
    )
    audio_mask = torch.cat(
        [torch.zeros(text_len, dtype=torch.int32), torch.ones(audio_len, dtype=torch.int32), torch.zeros(1, dtype=torch.int32)],
        dim=0,
    )
    loss_mask = audio_mask.clone()

    total_len = text_len + audio_len + 1
    labels = torch.zeros(total_len, dtype=torch.int32)
    labels[-2] = 1  # Stop token target on final audio patch (matches upstream AudioFeatureProcessingPacker)

    return {
        "text_tokens": text_tokens,
        "audio_feats": packed_audio_feats,
        "text_mask": text_mask,
        "audio_mask": audio_mask,
        "loss_mask": loss_mask,
        "labels": labels,
    }


def collate_voxcpm_batch(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad variable-length packed VoxCPM2 samples into a single batch dict for `VoxCPM2Model.forward()`."""
    import torch

    max_t = max(int(s["text_tokens"].size(0)) for s in samples)
    patch_size = int(samples[0]["audio_feats"].size(1))
    feat_dim = int(samples[0]["audio_feats"].size(2))

    def _pad_1d(t: torch.Tensor) -> torch.Tensor:
        if t.size(0) >= max_t:
            return t[:max_t]
        return torch.cat([t, torch.zeros(max_t - t.size(0), dtype=t.dtype)], dim=0)

    def _pad_3d(t: torch.Tensor) -> torch.Tensor:
        if t.size(0) >= max_t:
            return t[:max_t]
        return torch.cat([t, torch.zeros((max_t - t.size(0), patch_size, feat_dim), dtype=t.dtype)], dim=0)

    pos_list = []
    for s in samples:
        cur = int(s["text_tokens"].size(0))
        pos = torch.arange(0, cur, dtype=torch.long)
        if cur < max_t:
            pos = torch.cat([pos, torch.zeros(max_t - cur, dtype=torch.long)], dim=0)
        pos_list.append(pos)

    return {
        "text_tokens": torch.stack([_pad_1d(s["text_tokens"]) for s in samples], dim=0),
        "audio_feats": torch.stack([_pad_3d(s["audio_feats"]) for s in samples], dim=0),
        "text_mask": torch.stack([_pad_1d(s["text_mask"]) for s in samples], dim=0),
        "audio_mask": torch.stack([_pad_1d(s["audio_mask"]) for s in samples], dim=0),
        "loss_mask": torch.stack([_pad_1d(s["loss_mask"]) for s in samples], dim=0),
        "position_ids": torch.stack(pos_list, dim=0),
        "labels": torch.stack([_pad_1d(s["labels"]) for s in samples], dim=0),
    }
