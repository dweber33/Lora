"""Isolated LoRA inference engine powering the 'Try Your LoRA' playground (with Base vs LoRA comparison)."""

from __future__ import annotations

import json
import struct
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw

from lora_studio.core.orpheus_codec import (
    ORPHEUS_END_OF_SPEECH,
    ORPHEUS_PAD_TOKEN,
    ORPHEUS_SAMPLE_RATE,
    ORPHEUS_SNAC_REPO,
    build_orpheus_inference_prompt,
    decode_orpheus_tokens_to_waveform,
    format_orpheus_prompt_text,
    normalize_text_for_speecht5,
)
from lora_studio.core.presets import Modality, ModelFamily
from lora_studio.core.trainer import _load_audio_mono, _select_device_and_dtype, emit_event


@dataclass
class InferenceRequest:
    modality: str
    model_family: str
    base_model: str
    lora_path: str
    prompt: str = ""
    system_prompt: str = "You are a helpful, clear, and concise assistant."
    audio_input_path: str = ""
    reference_wav_path: str = ""
    lora_strength: float = 0.85
    compare_base: bool = True
    seed: int = 42
    steps: int = 24
    use_4bit: bool = False
    whisper_language: str = "en"
    speaker_name: str = ""
    greedy: bool = True
    output_dir: str = ""
    dry_run: bool = False

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "InferenceRequest":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in raw.items() if k in valid})


def build_image_lora_call_kwargs(model_family: ModelFamily, lora_strength: float) -> Dict[str, Any]:
    """Return the exact diffusers pipeline kwarg for LoRA strength (Flux requires joint_attention_kwargs)."""
    if model_family == ModelFamily.FLUX:
        return {"joint_attention_kwargs": {"scale": float(lora_strength)}}
    return {"cross_attention_kwargs": {"scale": float(lora_strength)}}


def resolve_peft_adapter_dir(lora_path: str | Path) -> Path:
    """Resolve a PEFT adapter directory even when the user or caller passes a file inside it (e.g. adapter_model.safetensors)."""
    p = Path(lora_path)
    if p.is_file():
        return p.parent
    return p


def resolve_speaker_embedding_path(adapter_dir: Path) -> Path | None:
    """Locate speaker_embedding.pt inside the adapter folder or its parent run folder (for epoch checkpoints)."""
    for candidate in (adapter_dir / "speaker_embedding.pt", adapter_dir.parent / "speaker_embedding.pt"):
        if candidate.is_file():
            return candidate
    return None


def resolve_lora_run_metadata(lora_path: str | Path) -> Dict[str, Any] | None:
    """Locate a LoRA Studio run's config.json alongside a LoRA file or checkpoint folder."""
    if not lora_path:
        return None
    target = Path(lora_path)
    if not target.exists():
        return None

    start_dir = target if target.is_dir() else target.parent
    candidates = [start_dir]
    # Walk up up to 2 ancestor folders (e.g. checkpoints/epoch_04/ -> run_YYYYMMDD_HHMMSS/)
    cur = start_dir
    for _ in range(2):
        if cur.parent == cur:
            break
        cur = cur.parent
        candidates.append(cur)

    for folder in candidates:
        cfg_file = folder / "config.json"
        if not cfg_file.is_file():
            continue
        try:
            raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        # Distinguish LoRA Studio's run config.json from Hugging Face model config.json
        if (
            isinstance(raw, dict)
            and raw.get("modality") in {m.value for m in Modality}
            and raw.get("model_family") in {f.value for f in ModelFamily}
            and isinstance(raw.get("base_model"), str)
            and raw.get("base_model").strip()
        ):
            return {
                "config_path": str(cfg_file),
                "project_name": str(raw.get("project_name", "")),
                "modality": str(raw["modality"]),
                "model_family": str(raw["model_family"]),
                "base_model": str(raw["base_model"]).strip(),
                "use_4bit_qlora": bool(raw.get("use_4bit_qlora", False)),
                "system_prompt": str(raw.get("system_prompt", "")),
                "trigger_word": str(raw.get("trigger_word", "")),
                "speaker_name": str(raw.get("speaker_name", "")),
                "dataset_dir": str(raw.get("dataset_dir", "")),
                "voice_excluded_clips": list(raw.get("voice_excluded_clips") or []),
                "whisper_language": str(raw.get("whisper_language", "en")),
                "seed": int(raw.get("seed", 42)),
            }
    return None


def _reseed_torch(seed: int) -> None:
    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _write_dry_run_wav(path: Path, freq_hz: float = 440.0, seconds: float = 1.0, sr: int = 16000) -> None:
    import math

    n = int(seconds * sr)
    samples = [int(6000 * math.sin(2.0 * math.pi * freq_hz * i / sr)) for i in range(n)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *samples))


def _run_dry_inference(req: InferenceRequest) -> int:
    out_dir = Path(req.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    modality = Modality(req.modality)
    emit_event("stage", stage="Generating Practice Dry-Run preview...")

    if modality == Modality.IMAGE:
        lora_img = out_dir / "with_lora.png"
        im = Image.new("RGB", (512, 512), color=(25, 45, 82))
        d = ImageDraw.Draw(im)
        d.text((24, 30), f"With LoRA (Strength {req.lora_strength:.2f})", fill=(96, 165, 250))
        d.text((24, 70), (req.prompt or "(no prompt)")[:46], fill=(241, 245, 249))
        im.save(lora_img)

        base_img_str = ""
        if req.compare_base:
            base_img = out_dir / "base_model.png"
            im_b = Image.new("RGB", (512, 512), color=(30, 36, 48))
            db = ImageDraw.Draw(im_b)
            db.text((24, 30), "Base Model (No LoRA)", fill=(148, 163, 184))
            db.text((24, 70), (req.prompt or "(no prompt)")[:46], fill=(241, 245, 249))
            im_b.save(base_img)
            base_img_str = str(base_img)

        emit_event("infer_result", modality="image", lora_image=str(lora_img), base_image=base_img_str)
        return 0

    if modality == Modality.TEXT:
        lora_text = f"[Practice Dry-Run — With LoRA @ strength {req.lora_strength:.2f}]\nTailored response to: {req.prompt}"
        base_text = f"[Practice Dry-Run — Base Model]\nGeneric base response to: {req.prompt}" if req.compare_base else ""
        emit_event("infer_result", modality="text", lora_text=lora_text, base_text=base_text)
        return 0

    # Voice
    if req.model_family in (ModelFamily.WHISPER_SMALL.value, ModelFamily.WHISPER_MEDIUM.value):
        lora_tx = f"[Practice Dry-Run — Whisper + LoRA] Transcribed clip: {Path(req.audio_input_path).name if req.audio_input_path else 'sample.wav'}"
        base_tx = "[Practice Dry-Run — Base Whisper] Standard base transcription." if req.compare_base else ""
        emit_event("infer_result", modality="voice_asr", lora_text=lora_tx, base_text=base_tx)
        return 0

    if req.model_family == ModelFamily.VOXCPM2.value:
        sr = 48000
        engine = "voxcpm2"
    elif req.model_family == ModelFamily.ORPHEUS_3B.value:
        sr = ORPHEUS_SAMPLE_RATE
        engine = "orpheus_3b"
    else:
        sr = 16000
        engine = "speecht5_tts"
    lora_wav = out_dir / "speech_with_lora.wav"
    _write_dry_run_wav(lora_wav, freq_hz=440.0, sr=sr)
    base_wav_str = ""
    if req.compare_base:
        base_wav = out_dir / "speech_base.wav"
        _write_dry_run_wav(base_wav, freq_hz=330.0, sr=sr)
        base_wav_str = str(base_wav)
    emit_event(
        "infer_result",
        modality="voice_tts",
        lora_audio=str(lora_wav),
        base_audio=base_wav_str,
        sample_rate=sr,
        engine=engine,
        reference_audio=req.reference_wav_path if (engine == "voxcpm2" and req.reference_wav_path) else "",
    )
    return 0


def run_inference(req: InferenceRequest) -> int:
    """Run real (or Practice Dry-Run) inference comparing Base Model vs Trained LoRA."""
    try:
        if req.dry_run:
            return _run_dry_inference(req)

        import torch
        from lora_studio.core.config import TrainingConfig

        out_dir = Path(req.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        modality = Modality(req.modality)
        model_family = ModelFamily(req.model_family)
        dummy_cfg = TrainingConfig(mixed_precision="bf16", seed=req.seed)
        device, weight_dtype = _select_device_and_dtype(dummy_cfg)

        if modality == Modality.IMAGE:
            from diffusers import FluxPipeline, StableDiffusionPipeline, StableDiffusionXLPipeline

            emit_event("stage", stage=f"Loading {model_family.value.upper()} pipeline...")
            cls_map = {
                ModelFamily.SD15: StableDiffusionPipeline,
                ModelFamily.SDXL: StableDiffusionXLPipeline,
                ModelFamily.FLUX: FluxPipeline,
            }
            pipe_cls = cls_map[model_family]

            if model_family == ModelFamily.FLUX and req.use_4bit and device.type == "cuda":
                from diffusers import BitsAndBytesConfig as DiffusersBnBConfig
                from diffusers import FluxTransformer2DModel
                from transformers import BitsAndBytesConfig as TransformersBnBConfig
                from transformers import T5EncoderModel

                __import__("bitsandbytes")
                emit_event("stage", stage="Loading 4-bit NF4 Flux transformer & T5 encoder (12–16 GB VRAM mode)...")
                flux_qcfg = DiffusersBnBConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=weight_dtype,
                )
                transformer = FluxTransformer2DModel.from_pretrained(
                    req.base_model,
                    subfolder="transformer",
                    quantization_config=flux_qcfg,
                    torch_dtype=weight_dtype,
                )
                t5_qcfg = TransformersBnBConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=weight_dtype,
                )
                t5_enc = T5EncoderModel.from_pretrained(
                    req.base_model,
                    subfolder="text_encoder_2",
                    quantization_config=t5_qcfg,
                    torch_dtype=weight_dtype,
                )
                pipe = FluxPipeline.from_pretrained(
                    req.base_model,
                    transformer=transformer,
                    text_encoder_2=t5_enc,
                    torch_dtype=weight_dtype,
                )
            elif Path(req.base_model).is_file() and hasattr(pipe_cls, "from_single_file"):
                pipe = pipe_cls.from_single_file(req.base_model, torch_dtype=weight_dtype)
            else:
                pipe = pipe_cls.from_pretrained(req.base_model, torch_dtype=weight_dtype)

            if hasattr(pipe, "safety_checker"):
                pipe.safety_checker = None
            using_offload = False
            if model_family == ModelFamily.FLUX and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
                using_offload = True
            else:
                pipe.to(device)

            gen_dev = "cpu" if (using_offload or device.type != "cuda") else device
            base_img_str = ""
            if req.compare_base:
                emit_event("stage", stage="Generating Base Model image (without LoRA)...")
                gen = torch.Generator(device=gen_dev).manual_seed(req.seed)
                base_img = pipe(req.prompt, num_inference_steps=req.steps, generator=gen).images[0]
                base_path = out_dir / "base_model.png"
                base_img.save(base_path)
                base_img_str = str(base_path)

            emit_event("stage", stage=f"Loading LoRA (strength {req.lora_strength:.2f}) & generating image...")
            lora_file = Path(req.lora_path)
            if lora_file.is_file():
                pipe.load_lora_weights(str(lora_file.parent), weight_name=lora_file.name)
            else:
                pipe.load_lora_weights(str(lora_file))
            gen = torch.Generator(device=gen_dev).manual_seed(req.seed)
            lora_kwargs = build_image_lora_call_kwargs(model_family, req.lora_strength)
            lora_img = pipe(
                req.prompt,
                num_inference_steps=req.steps,
                generator=gen,
                **lora_kwargs,
            ).images[0]
            lora_out = out_dir / "with_lora.png"
            lora_img.save(lora_out)
            emit_event("infer_result", modality="image", lora_image=str(lora_out), base_image=base_img_str)
            return 0

        if modality == Modality.TEXT:
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer

            emit_event("stage", stage="Loading base LLM & LoRA adapter...")
            tokenizer = AutoTokenizer.from_pretrained(req.base_model, use_fast=True)
            if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                tokenizer.pad_token = tokenizer.eos_token

            load_4bit = bool(req.use_4bit and device.type == "cuda")
            if load_4bit:
                from transformers import BitsAndBytesConfig

                __import__("bitsandbytes")
                emit_event("stage", stage="Loading base LLM in 4-bit NF4 QLoRA mode...")
                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=weight_dtype,
                )
                base_model = AutoModelForCausalLM.from_pretrained(
                    req.base_model,
                    quantization_config=qcfg,
                    device_map="auto",
                )
            else:
                base_model = AutoModelForCausalLM.from_pretrained(req.base_model, torch_dtype=weight_dtype).to(device)

            def _gen_reply(model_obj) -> str:
                _reseed_torch(req.seed)
                msgs = []
                if req.system_prompt.strip():
                    msgs.append({"role": "system", "content": req.system_prompt.strip()})
                msgs.append({"role": "user", "content": req.prompt.strip()})
                if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
                    text_in = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                else:
                    text_in = f"User: {req.prompt.strip()}\nAssistant: "
                target_dev = next(model_obj.parameters()).device
                inputs = tokenizer(text_in, return_tensors="pt", return_token_type_ids=False).to(target_dev)
                inputs.pop("token_type_ids", None)
                gen_kwargs: Dict[str, Any] = {
                    "max_new_tokens": 256,
                    "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
                }
                if req.greedy:
                    gen_kwargs["do_sample"] = False
                else:
                    gen_kwargs["do_sample"] = True
                    gen_kwargs["temperature"] = 0.7
                with torch.no_grad():
                    out_ids = model_obj.generate(**inputs, **gen_kwargs)
                return tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

            base_text = ""
            if req.compare_base:
                emit_event("stage", stage="Generating Base LLM reply...")
                base_text = _gen_reply(base_model)

            emit_event("stage", stage="Applying LoRA & generating reply...")
            adapter_dir = resolve_peft_adapter_dir(req.lora_path)
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            if not load_4bit:
                peft_model = peft_model.to(device)
            lora_text = _gen_reply(peft_model)
            emit_event("infer_result", modality="text", lora_text=lora_text, base_text=base_text)
            return 0

        # Voice: Whisper ASR or SpeechT5 TTS
        from peft import PeftModel

        adapter_dir = resolve_peft_adapter_dir(req.lora_path)

        if model_family in (ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM):
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            if not req.audio_input_path or not Path(req.audio_input_path).exists():
                emit_event("error", message="Please select a .wav audio clip to transcribe.")
                return 1
            emit_event("stage", stage="Loading Whisper & transcribing audio clip...")
            whisper_lang = (req.whisper_language or "").strip() or None
            proc_kwargs: Dict[str, Any] = {"task": "transcribe"}
            if whisper_lang:
                proc_kwargs["language"] = whisper_lang
            processor = WhisperProcessor.from_pretrained(req.base_model, **proc_kwargs)
            base_model = WhisperForConditionalGeneration.from_pretrained(req.base_model, torch_dtype=weight_dtype).to(device)
            wav = _load_audio_mono(Path(req.audio_input_path), 16000, 30)
            feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype=weight_dtype)

            gen_kwargs_w: Dict[str, Any] = {"task": "transcribe"}
            if whisper_lang:
                gen_kwargs_w["language"] = whisper_lang

            base_tx = ""
            if req.compare_base:
                with torch.no_grad():
                    ids = base_model.generate(feats, **gen_kwargs_w)
                base_tx = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
            with torch.no_grad():
                ids = peft_model.generate(feats, **gen_kwargs_w)
            lora_tx = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            emit_event("infer_result", modality="voice_asr", lora_text=lora_tx, base_text=base_tx)
            return 0

        if model_family == ModelFamily.VOXCPM2:
            import soundfile as sf  # type: ignore
            from voxcpm import VoxCPM  # type: ignore
            from voxcpm.model.voxcpm2 import LoRAConfig as VoxCPMLoRAConfig  # type: ignore

            from lora_studio.core.voxcpm_bridge import (
                VOXCPM2_OUTPUT_SAMPLE_RATE,
                load_voxcpm_lora_config_dict,
                resolve_voxcpm_weights_path,
                set_voxcpm_lora_strength,
            )

            meta = load_voxcpm_lora_config_dict(adapter_dir)
            lc_raw = meta.get("lora_config") if isinstance(meta.get("lora_config"), dict) else {}
            vox_lora_cfg = VoxCPMLoRAConfig(
                enable_lm=bool(lc_raw.get("enable_lm", True)),
                enable_dit=bool(lc_raw.get("enable_dit", True)),
                enable_proj=bool(lc_raw.get("enable_proj", False)),
                r=int(lc_raw.get("r", 32)),
                alpha=int(lc_raw.get("alpha", 32)),
                dropout=float(lc_raw.get("dropout", 0.0)),
            )
            weights_file = resolve_voxcpm_weights_path(adapter_dir)
            if weights_file is None:
                raise FileNotFoundError(
                    f"Could not find VoxCPM2 LoRA weights (lora_weights.safetensors) in: {adapter_dir}"
                )

            emit_event("stage", stage="Loading VoxCPM2 (48 kHz studio TTS) + Voice LoRA adapter...")
            vox_model = VoxCPM.from_pretrained(
                hf_model_id=req.base_model,
                load_denoiser=False,
                optimize=False,
                device=str(device),
                lora_config=vox_lora_cfg,
                lora_weights_path=str(weights_file),
            )
            sr_out = int(getattr(vox_model.tts_model, "sample_rate", VOXCPM2_OUTPUT_SAMPLE_RATE))
            text_to_speak = req.prompt.strip() or "Hello! This is a quick test of my custom 48 kHz VoxCPM2 voice."
            ref_wav = req.reference_wav_path.strip()
            ref_wav_arg = ref_wav if (ref_wav and Path(ref_wav).is_file()) else None

            base_wav_str = ""
            if req.compare_base:
                base_ref_note = f" + ref '{Path(ref_wav_arg).name}' (fair zero-shot)" if ref_wav_arg else ""
                emit_event(
                    "stage",
                    stage=f"Synthesizing Base VoxCPM2 48 kHz voice (LoRA disabled{base_ref_note})...",
                )
                set_voxcpm_lora_strength(vox_model.tts_model, 0.0)
                _reseed_torch(req.seed)
                base_gen_kwargs: Dict[str, Any] = {
                    "text": text_to_speak,
                    "cfg_value": 2.0,
                    "inference_timesteps": 10,
                }
                if ref_wav_arg:
                    # Fair comparison: pass the SAME reference clip to Base (zero-shot cloning) and Trained!
                    base_gen_kwargs["reference_wav_path"] = ref_wav_arg
                wav_b = vox_model.generate(**base_gen_kwargs)
                bp = out_dir / "speech_base.wav"
                sf.write(str(bp), wav_b, sr_out)
                base_wav_str = str(bp)

            lora_standalone_str = ""
            if ref_wav_arg:
                emit_event(
                    "stage",
                    stage=f"Synthesizing Trained VoxCPM2 LoRA standalone (strength {req.lora_strength:.2f}, no reference clip)...",
                )
                set_voxcpm_lora_strength(vox_model.tts_model, req.lora_strength)
                _reseed_torch(req.seed)
                wav_ls = vox_model.generate(
                    text=text_to_speak,
                    cfg_value=2.0,
                    inference_timesteps=10,
                )
                lsp = out_dir / "speech_lora_standalone.wav"
                sf.write(str(lsp), wav_ls, sr_out)
                lora_standalone_str = str(lsp)

            ref_stage_note = f" + ref '{Path(ref_wav_arg).name}'" if ref_wav_arg else ""
            emit_event(
                "stage",
                stage=f"Synthesizing your 48 kHz VoxCPM2 Voice LoRA (strength {req.lora_strength:.2f}{ref_stage_note})...",
            )
            set_voxcpm_lora_strength(vox_model.tts_model, req.lora_strength)
            _reseed_torch(req.seed)
            gen_kwargs: Dict[str, Any] = {
                "text": text_to_speak,
                "cfg_value": 2.0,
                "inference_timesteps": 10,
            }
            if ref_wav_arg:
                gen_kwargs["reference_wav_path"] = ref_wav_arg
            wav_l = vox_model.generate(**gen_kwargs)
            lp = out_dir / "speech_with_lora.wav"
            sf.write(str(lp), wav_l, sr_out)
            emit_event(
                "infer_result",
                modality="voice_tts",
                lora_audio=str(lp),
                base_audio=base_wav_str,
                lora_standalone_audio=lora_standalone_str,
                has_speaker_embedding=False,
                sample_rate=sr_out,
                engine="voxcpm2",
                reference_audio=ref_wav_arg or "",
            )
            return 0

        if model_family == ModelFamily.ORPHEUS_3B:
            import soundfile as sf  # type: ignore
            from snac import SNAC  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer

            emit_event("stage", stage="Loading Orpheus 3B + 24 kHz SNAC neural audio codec...")
            tokenizer = AutoTokenizer.from_pretrained(req.base_model)
            load_4bit = bool(req.use_4bit and device.type == "cuda")
            if load_4bit:
                from transformers import BitsAndBytesConfig

                __import__("bitsandbytes")
                emit_event("stage", stage="Loading Orpheus 3B in 4-bit NF4 mode...")
                qcfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=weight_dtype,
                )
                base_model = AutoModelForCausalLM.from_pretrained(
                    req.base_model,
                    quantization_config=qcfg,
                    device_map="auto",
                )
            else:
                base_model = AutoModelForCausalLM.from_pretrained(req.base_model, torch_dtype=weight_dtype).to(device)

            snac_model = SNAC.from_pretrained(ORPHEUS_SNAC_REPO).eval().to(device)
            text_to_speak = req.prompt.strip() or "Hello! This is a quick test of my custom voice trained in LoRA Studio."
            speaker_label = req.speaker_name.strip()

            def _synth_orpheus(model_obj, spk: str):
                _reseed_torch(req.seed)
                prompt_str = format_orpheus_prompt_text(text_to_speak, spk)
                text_ids = list(tokenizer(prompt_str, add_special_tokens=False).input_ids)
                prompt_ids = build_orpheus_inference_prompt(text_ids)
                target_dev = next(model_obj.parameters()).device
                in_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=target_dev)
                attn_mask = torch.ones_like(in_tensor)
                with torch.no_grad():
                    out_ids = model_obj.generate(
                        input_ids=in_tensor,
                        attention_mask=attn_mask,
                        max_new_tokens=1600,
                        do_sample=True,
                        temperature=0.6,
                        top_p=0.95,
                        repetition_penalty=1.1,
                        eos_token_id=ORPHEUS_END_OF_SPEECH,
                        pad_token_id=ORPHEUS_PAD_TOKEN,
                    )
                new_tokens = out_ids[0][len(prompt_ids) :].detach().cpu().tolist()
                return decode_orpheus_tokens_to_waveform(new_tokens, snac_model, device)

            base_wav_str = ""
            if req.compare_base:
                emit_event("stage", stage="Synthesizing Base Orpheus 3B voice (reference speaker 'tara')...")
                wav_b = _synth_orpheus(base_model, "tara")
                bp = out_dir / "speech_base.wav"
                sf.write(str(bp), wav_b, ORPHEUS_SAMPLE_RATE)
                base_wav_str = str(bp)

            emit_event("stage", stage="Applying Voice LoRA & synthesizing your 24 kHz studio voice...")
            peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            if not load_4bit:
                peft_model = peft_model.to(device)
            wav_l = _synth_orpheus(peft_model, speaker_label)
            lp = out_dir / "speech_with_lora.wav"
            sf.write(str(lp), wav_l, ORPHEUS_SAMPLE_RATE)
            emit_event(
                "infer_result",
                modality="voice_tts",
                lora_audio=str(lp),
                base_audio=base_wav_str,
                has_speaker_embedding=False,
                sample_rate=ORPHEUS_SAMPLE_RATE,
                engine="orpheus_3b",
            )
            return 0

        # SpeechT5 TTS
        import soundfile as sf  # type: ignore
        from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

        emit_event("stage", stage="Loading SpeechT5 + HiFi-GAN vocoder & synthesizing speech...")
        processor = SpeechT5Processor.from_pretrained(req.base_model)
        base_model = SpeechT5ForTextToSpeech.from_pretrained(req.base_model).to(device)
        vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device)

        embed_file = resolve_speaker_embedding_path(adapter_dir)
        if embed_file is not None:
            speaker_embed = torch.load(embed_file, map_location=device, weights_only=True)
            if speaker_embed.ndim == 1:
                speaker_embed = speaker_embed.unsqueeze(0)
            speaker_embed = speaker_embed.to(device=device, dtype=base_model.dtype)
        else:
            speaker_embed = torch.zeros((1, 512), device=device, dtype=base_model.dtype)

        norm_prompt = normalize_text_for_speecht5(req.prompt.strip() or "Hello from LoRA Studio.")
        inputs = processor(text=norm_prompt, return_tensors="pt").to(device)
        base_wav_str = ""
        if req.compare_base:
            emit_event("stage", stage="Synthesizing Base SpeechT5 clip...")
            with torch.no_grad():
                speech_b = base_model.generate_speech(inputs["input_ids"], speaker_embed, vocoder=vocoder)
            bp = out_dir / "speech_base.wav"
            sf.write(str(bp), speech_b.cpu().numpy(), 16000)
            base_wav_str = str(bp)

        emit_event("stage", stage="Applying Voice LoRA & synthesizing your custom voice...")
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir)).to(device)
        with torch.no_grad():
            speech_l = peft_model.generate_speech(inputs["input_ids"], speaker_embed, vocoder=vocoder)
        lp = out_dir / "speech_with_lora.wav"
        sf.write(str(lp), speech_l.cpu().numpy(), 16000)
        emit_event(
            "infer_result",
            modality="voice_tts",
            lora_audio=str(lp),
            base_audio=base_wav_str,
            has_speaker_embedding=bool(embed_file is not None),
        )
        return 0

    except Exception as exc:
        emit_event("error", message=f"{type(exc).__name__}: {exc}")
        return 1
