"""Evaluation helpers (checkpoint discovery, training advice) and 1-click LoRA export to user tools."""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from lora_studio.core.config import TrainingConfig
from lora_studio.core.presets import Modality, ModelFamily, get_model_spec


@dataclass(frozen=True)
class CheckpointEntry:
    label: str
    epoch: int
    path: Path
    is_final: bool = False


def discover_run_checkpoints(lora_or_run_path: str | Path) -> List[CheckpointEntry]:
    """Discover all intermediate epoch checkpoints and the final adapter inside a run folder."""
    raw = str(lora_or_run_path or "").strip()
    if not raw:
        return []
    p = Path(raw)
    if not p.exists():
        return []

    run_dir = p if p.is_dir() else p.parent
    # If user picked a checkpoint subfolder directly, walk up one level to find sibling checkpoints
    if run_dir.name.lower().startswith(("checkpoint-", "checkpoint_")) and (run_dir.parent / "config.json").is_file():
        run_dir = run_dir.parent

    entries: List[CheckpointEntry] = []
    for child in sorted(run_dir.iterdir()):
        if not child.is_dir():
            continue
        m = re.match(r"checkpoint[-_]epoch[-_](\d+)", child.name, re.IGNORECASE)
        if not m:
            continue
        ep = int(m.group(1))
        # PEFT adapters (adapter_config.json) MUST load from the directory; Diffusers Image LoRAs load the .safetensors file
        if (child / "adapter_config.json").is_file():
            target = child
        else:
            st_files = sorted(child.glob("*.safetensors"))
            target = st_files[0] if st_files else child
        entries.append(CheckpointEntry(label=f"Epoch {ep}", epoch=ep, path=target, is_final=False))

    entries.sort(key=lambda e: e.epoch)

    # Final adapter in run_dir
    final_target: Optional[Path] = None
    if (run_dir / "adapter_config.json").is_file():
        final_target = run_dir
    elif p.is_file() and p.parent == run_dir:
        final_target = p
    else:
        top_st = sorted(run_dir.glob("*.safetensors"))
        if top_st:
            final_target = top_st[0]
        elif (run_dir / "training_summary.json").is_file():
            final_target = run_dir

    if final_target is not None:
        final_ep = 0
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
        if final_ep <= 0 and entries:
            final_ep = entries[-1].epoch
        lbl = f"Final (Ep {final_ep})" if final_ep > 0 else "Final"
        entries.append(CheckpointEntry(label=lbl, epoch=final_ep, path=final_target, is_final=True))

    return entries


def analyze_training_advice(
    run_dir_or_file: str | Path | None = None,
    *,
    losses: Optional[Sequence[float]] = None,
    modality: str = "",
    model_family: str = "",
) -> Dict[str, str]:
    """Produce modality-aware, plain-English next-step training advice from loss history or training_summary.json."""
    summary: Dict[str, Any] = {}
    if run_dir_or_file:
        p = Path(run_dir_or_file)
        rdir = p if p.is_dir() else p.parent
        if rdir.name.lower().startswith(("checkpoint-", "checkpoint_")) and (rdir.parent / "training_summary.json").is_file():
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

    final_loss = summary.get("final_loss")
    best_loss = summary.get("best_loss")
    epochs = int(summary.get("epochs") or 0)
    dry_run = bool(summary.get("dry_run", False))

    if losses and len(losses) >= 6:
        first_third = sum(losses[: max(1, len(losses) // 3)]) / max(1, len(losses) // 3)
        last_third = sum(losses[-max(1, len(losses) // 3) :]) / max(1, len(losses) // 3)
        min_loss = min(losses)
        min_idx = list(losses).index(min_loss)
        if last_third > min_loss * 1.18 and min_idx < len(losses) * 0.75:
            return {
                "status": "warn",
                "headline": "Possible overtraining late in the run",
                "advice": "Loss hit its lowest point earlier and rose toward the end. Try an earlier checkpoint from the Version picker or cut Learning Rate in half.",
            }
        if first_third > 0 and (first_third - last_third) / first_third < 0.08:
            return {
                "status": "warn",
                "headline": "Loss barely changed — model may be undertrained",
                "advice": "Try switching to the Balanced preset, adding a few more epochs, or checking your dataset labels.",
            }

    if dry_run:
        return {
            "status": "info",
            "headline": "Practice / Dry-Run adapter",
            "advice": "This folder is from Dry-Run mode. Turn off Dry-Run Mode on Step 4 to train real GPU LoRA weights.",
        }

    if isinstance(final_loss, (int, float)) and isinstance(best_loss, (int, float)) and best_loss > 0:
        if final_loss > best_loss * 1.15:
            rec_ep = max(1, int(round(epochs * 0.7))) if epochs > 2 else max(1, epochs - 1)
            return {
                "status": "warn",
                "headline": f"Final loss ({final_loss:.4f}) is above best loss ({best_loss:.4f})",
                "advice": f"Later epochs may be overfitting. Test an earlier checkpoint (around Epoch {rec_ep}) using the Checkpoint picker below, or retrain with fewer epochs.",
            }
        if is_voice and not is_whisper:
            return {
                "status": "ok",
                "headline": f"Healthy convergence (Final {final_loss:.4f} • Best {best_loss:.4f})",
                "advice": "Pick a test sentence below and click 'Speak & Compare' to listen to Base vs Your Voice right here. Try different checkpoints if the voice sounds slightly robotic.",
            }
        if is_voice and is_whisper:
            return {
                "status": "ok",
                "headline": f"Healthy convergence (Final {final_loss:.4f} • Best {best_loss:.4f})",
                "advice": "Pick a short .wav recording below and click 'Transcribe & Compare' to check accuracy on your voice or jargon.",
            }
        if is_text:
            return {
                "status": "ok",
                "headline": f"Healthy convergence (Final {final_loss:.4f} • Best {best_loss:.4f})",
                "advice": "Enter a test prompt below to compare Base LLM vs Your LoRA's tone and accuracy. When happy, click Export LoRA… for an Ollama Modelfile.",
            }
        return {
            "status": "ok",
            "headline": f"Healthy convergence (Final {final_loss:.4f} • Best {best_loss:.4f})",
            "advice": "Compare checkpoints at Strength 0.6–1.0 in Base vs LoRA or Epoch Grid mode. If it looks sharp and follows new prompts, you're ready to Export!",
        }

    if is_voice and not is_whisper:
        return {
            "status": "info",
            "headline": "Ready to listen to your Voice LoRA",
            "advice": "Choose a test sentence below and click 'Speak & Compare' to hear your trained voice right inside LoRA Studio.",
        }
    if is_voice and is_whisper:
        return {
            "status": "info",
            "headline": "Ready to test Whisper transcription",
            "advice": "Browse to a short .wav clip below and compare Base Whisper vs your fine-tuned LoRA side-by-side.",
        }
    if is_text:
        return {
            "status": "info",
            "headline": "Ready to chat with your Text LoRA",
            "advice": "Type a prompt below to compare Base LLM vs Your LoRA side-by-side.",
        }
    return {
        "status": "info",
        "headline": "Ready to evaluate",
        "advice": "Test your LoRA side-by-side against the base model or run an Epoch Grid to find the cleanest checkpoint.",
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
        if fam == ModelFamily.ORPHEUS_3B:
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
