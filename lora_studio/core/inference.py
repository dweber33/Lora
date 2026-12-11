"""Isolated LoRA inference engine powering the 'Try Your LoRA' playground (with Base vs LoRA comparison)."""

from __future__ import annotations

import json
import struct
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image, ImageDraw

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
    lora_strength: float = 0.85
    compare_base: bool = True
    seed: int = 42
    steps: int = 24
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

    lora_wav = out_dir / "speech_with_lora.wav"
    _write_dry_run_wav(lora_wav, freq_hz=440.0)
    base_wav_str = ""
    if req.compare_base:
        base_wav = out_dir / "speech_base.wav"
        _write_dry_run_wav(base_wav, freq_hz=330.0)
        base_wav_str = str(base_wav)
    emit_event("infer_result", modality="voice_tts", lora_audio=str(lora_wav), base_audio=base_wav_str)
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
            if Path(req.base_model).is_file() and hasattr(pipe_cls, "from_single_file"):
                pipe = pipe_cls.from_single_file(req.base_model, torch_dtype=weight_dtype)
            else:
                pipe = pipe_cls.from_pretrained(req.base_model, torch_dtype=weight_dtype)
            if hasattr(pipe, "safety_checker"):
                pipe.safety_checker = None
            if model_family == ModelFamily.FLUX and hasattr(pipe, "enable_model_cpu_offload"):
                pipe.enable_model_cpu_offload()
            else:
                pipe.to(device)

            base_img_str = ""
            if req.compare_base:
                emit_event("stage", stage="Generating Base Model image (without LoRA)...")
                gen = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(req.seed)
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
            gen = torch.Generator(device=device if device.type == "cuda" else "cpu").manual_seed(req.seed)
            lora_img = pipe(
                req.prompt,
                num_inference_steps=req.steps,
                generator=gen,
                cross_attention_kwargs={"scale": req.lora_strength},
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
            base_model = AutoModelForCausalLM.from_pretrained(req.base_model, torch_dtype=weight_dtype).to(device)

            def _gen_reply(model_obj) -> str:
                msgs = []
                if req.system_prompt.strip():
                    msgs.append({"role": "system", "content": req.system_prompt.strip()})
                msgs.append({"role": "user", "content": req.prompt.strip()})
                if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
                    text_in = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                else:
                    text_in = f"User: {req.prompt.strip()}\nAssistant: "
                inputs = tokenizer(text_in, return_tensors="pt").to(device)
                with torch.no_grad():
                    out_ids = model_obj.generate(**inputs, max_new_tokens=256, do_sample=True, temperature=0.7)
                return tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()

            base_text = ""
            if req.compare_base:
                emit_event("stage", stage="Generating Base LLM reply...")
                base_text = _gen_reply(base_model)

            emit_event("stage", stage="Applying LoRA & generating reply...")
            peft_model = PeftModel.from_pretrained(base_model, req.lora_path).to(device)
            lora_text = _gen_reply(peft_model)
            emit_event("infer_result", modality="text", lora_text=lora_text, base_text=base_text)
            return 0

        # Voice: Whisper ASR or SpeechT5 TTS
        from peft import PeftModel

        if model_family in (ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM):
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            if not req.audio_input_path or not Path(req.audio_input_path).exists():
                emit_event("error", message="Please select a .wav audio clip to transcribe.")
                return 1
            emit_event("stage", stage="Loading Whisper & transcribing audio clip...")
            processor = WhisperProcessor.from_pretrained(req.base_model, language="en", task="transcribe")
            base_model = WhisperForConditionalGeneration.from_pretrained(req.base_model, torch_dtype=weight_dtype).to(device)
            wav = _load_audio_mono(Path(req.audio_input_path), 16000, 30)
            feats = processor.feature_extractor(wav, sampling_rate=16000, return_tensors="pt").input_features.to(device, dtype=weight_dtype)

            base_tx = ""
            if req.compare_base:
                with torch.no_grad():
                    ids = base_model.generate(feats)
                base_tx = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()

            peft_model = PeftModel.from_pretrained(base_model, req.lora_path).to(device)
            with torch.no_grad():
                ids = peft_model.generate(feats)
            lora_tx = processor.batch_decode(ids, skip_special_tokens=True)[0].strip()
            emit_event("infer_result", modality="voice_asr", lora_text=lora_tx, base_text=base_tx)
            return 0

        # SpeechT5 TTS
        import soundfile as sf  # type: ignore
        from transformers import SpeechT5ForTextToSpeech, SpeechT5HifiGan, SpeechT5Processor

        emit_event("stage", stage="Loading SpeechT5 + HiFi-GAN vocoder & synthesizing speech...")
        processor = SpeechT5Processor.from_pretrained(req.base_model)
        base_model = SpeechT5ForTextToSpeech.from_pretrained(req.base_model).to(device)
        vocoder = SpeechT5HifiGan.from_pretrained("microsoft/speecht5_hifigan").to(device)

        embed_file = Path(req.lora_path) / "speaker_embedding.pt"
        if embed_file.exists():
            speaker_embed = torch.load(embed_file, map_location=device, weights_only=True)
        else:
            speaker_embed = torch.zeros((1, 512), device=device)

        inputs = processor(text=req.prompt.strip() or "Hello from LoRA Studio.", return_tensors="pt").to(device)
        base_wav_str = ""
        if req.compare_base:
            with torch.no_grad():
                speech_b = base_model.generate_speech(inputs["input_ids"], speaker_embed, vocoder=vocoder)
            bp = out_dir / "speech_base.wav"
            sf.write(str(bp), speech_b.cpu().numpy(), 16000)
            base_wav_str = str(bp)

        peft_model = PeftModel.from_pretrained(base_model, req.lora_path).to(device)
        with torch.no_grad():
            speech_l = peft_model.generate_speech(inputs["input_ids"], speaker_embed, vocoder=vocoder)
        lp = out_dir / "speech_with_lora.wav"
        sf.write(str(lp), speech_l.cpu().numpy(), 16000)
        emit_event("infer_result", modality="voice_tts", lora_audio=str(lp), base_audio=base_wav_str)
        return 0

    except Exception as exc:
        emit_event("error", message=f"{type(exc).__name__}: {exc}")
        return 1
