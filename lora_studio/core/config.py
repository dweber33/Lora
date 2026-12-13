"""Multi-modal training configuration model, validation, persistence, and plain-English glossary."""

from __future__ import annotations

import json
import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    QualityPreset,
    get_model_spec,
    get_preset_params,
)
from lora_studio.core.safe_io import atomic_write_json


CONFIG_SCHEMA_VERSION = 1


def default_output_dir() -> str:
    """Return a stable, CWD-independent default output folder inside the user's home directory."""
    return str(Path.home() / "LoRA_Studio_Outputs")


@dataclass(frozen=True)
class FieldExplanation:
    label: str
    short_help: str
    plain_english: str
    tip: str


FIELD_EXPLANATIONS: Dict[str, FieldExplanation] = {
    "project_name": FieldExplanation(
        label="LoRA Name",
        short_help="The folder and filename for your finished LoRA adapter.",
        plain_english="Used to name the output folder and saved LoRA weights file. Each run gets its own timestamped subfolder.",
        tip="Keep it short without special characters, e.g. 'my_dog_baxter', 'coding_assistant', or 'narrator_voice'.",
    ),
    "trigger_word": FieldExplanation(
        label="Trigger Word",
        short_help="A unique keyword you type in image prompts to activate your LoRA.",
        plain_english=(
            "A rare made-up token (like 'ohwx_dog' or 'sks_style') tied to your visual subject during training. "
            "Whenever you include this word in a prompt later, the model recalls what it learned."
        ),
        tip="Pick an uncommon 1-2 word phrase that isn't an everyday dictionary word by itself.",
    ),
    "sample_prompts": FieldExplanation(
        label="Checkpoint Preview Prompts (one per line, optional)",
        short_help="Generates preview images at each saved checkpoint so you can pick the best epoch.",
        plain_english=(
            "Whenever a checkpoint is saved during Image training, LoRA Studio renders these prompts into the run's "
            "samples/ folder so you can visually compare epoch 4 vs epoch 8 vs final."
        ),
        tip="Include your trigger word, e.g. 'ohwx_subject portrait in warm studio light'.",
    ),
    "system_prompt": FieldExplanation(
        label="Default System Prompt (LLM)",
        short_help="Optional role instruction prepended to Text / LLM examples that don't define their own.",
        plain_english=(
            "Sets the persona or behavior you want the language model to adopt (for example: "
            "'You are a concise, helpful technical writer.'). Leave blank if your dataset already includes system prompts."
        ),
        tip="Keep it consistent with the system prompt you'll use when chatting with the trained model.",
    ),
    "speaker_name": FieldExplanation(
        label="Speaker / Voice Label",
        short_help="Name identifying the voice or accent in this audio dataset.",
        plain_english="Saved alongside your voice LoRA and SpeechT5 speaker embedding (speaker_embedding.pt).",
        tip="Example: 'daniel_studio' or 'narrator_warm'.",
    ),
    "base_model": FieldExplanation(
        label="Base Model (Hugging Face ID or Local Path)",
        short_help="The starting pretrained model your LoRA will specialize.",
        plain_english=(
            "A LoRA is a small add-on trained on top of a base model. You can use the default Hugging Face model ID "
            "(downloaded automatically on first run) or point to a local folder / checkpoint."
        ),
        tip="Leave the default unless you want to train specifically on a custom checkpoint.",
    ),
    "hf_token": FieldExplanation(
        label="Hugging Face Token (only for gated models like FLUX.1-dev or Llama 3.2)",
        short_help="Free 'Read' token starting with hf_... (not needed for SD 1.5, SDXL, Qwen 2.5, Whisper, or SpeechT5).",
        plain_english=(
            "Only needed to download gated models (FLUX.1-dev, Llama 3.2). On Hugging Face, create a simple 'Read' token "
            "(no Write/Fine-grained/Billing permissions needed) and click 'Agree and access repository' on the model's page. "
            "Never saved inside config.json."
        ),
        tip="Click 'How to Get Token…' for a 2-minute step-by-step walkthrough with direct links.",
    ),
    "dataset_dir": FieldExplanation(
        label="Dataset Path",
        short_help="Folder of images/audio clips, or a JSONL/CSV file for Text/LLM training.",
        plain_english="Points LoRA Studio to the training examples prepared on Step 2.",
        tip="Use Step 2 to inspect, edit, and validate your dataset before starting.",
    ),
    "output_dir": FieldExplanation(
        label="Output Folder",
        short_help="Parent folder where each training run saves its own timestamped subfolder.",
        plain_english="Every run creates outputs/<project_name>/run_YYYYMMDD_HHMMSS/ so earlier runs are never overwritten.",
        tip="Checkpoints saved mid-training let you compare earlier vs later epochs if a run overfits.",
    ),
    "lora_rank": FieldExplanation(
        label="LoRA Rank (Detail Capacity)",
        short_help="Controls how much new information the LoRA can store (and its file size).",
        plain_english=(
            "Think of Rank as the size of the notebook the model uses to take notes. "
            "Rank 8 is compact and fast; Rank 16 is the everyday sweet spot; Rank 32 captures extra detail."
        ),
        tip="Higher isn't always better! Too high on a small dataset can memorize training examples.",
    ),
    "lora_alpha": FieldExplanation(
        label="LoRA Alpha (Strength Scaling)",
        short_help="Controls how strongly the LoRA's updates are weighted during training.",
        plain_english=(
            "Image LoRAs typically use Alpha = Rank (1:1). Text & Voice LoRAs often use Alpha = 2× Rank (e.g. Rank 16, Alpha 32)."
        ),
        tip="Stick with the preset's ratio unless you're following a specific recipe.",
    ),
    "learning_rate": FieldExplanation(
        label="Learning Rate (Study Speed)",
        short_help="How big of a change the model makes after looking at each batch.",
        plain_english=(
            "Too high and the model scrambles what it already knows. Too low and it barely learns. "
            "Image LoRAs usually shine around 8e-5 to 1e-4; LLM/Voice LoRAs often use 1e-4 to 3e-4."
        ),
        tip="If outputs look distorted or repetitive, try cutting the learning rate in half.",
    ),
    "epochs": FieldExplanation(
        label="Training Epochs (Full Passes)",
        short_help="How many times the trainer reviews every item in your dataset.",
        plain_english=(
            "1 epoch = seeing your entire dataset once. Small image datasets often take 8–14 epochs; "
            "larger LLM datasets usually only need 2–5 epochs to avoid memorizing responses."
        ),
        tip="Use 'Save Checkpoint Every' so you can compare earlier and later epochs.",
    ),
    "resolution": FieldExplanation(
        label="Training Resolution (Image)",
        short_help="Pixel size images are resized/cropped to during training.",
        plain_english="SD 1.5 was built for 512px, while SDXL and Flux were built for 1024px.",
        tip="Use 512 for SD 1.5 and 1024 for SDXL / Flux.",
    ),
    "max_seq_length": FieldExplanation(
        label="Max Sequence Length (Tokens)",
        short_help="Maximum prompt + response length processed per Text / LLM example.",
        plain_english=(
            "1 token is roughly ¾ of an English word. 512–1024 tokens covers most Q&A and chat turns "
            "and uses far less VRAM than 2048–4096."
        ),
        tip="Start with 512 or 1024 unless your examples are long essays or full code files.",
    ),
    "use_4bit_qlora": FieldExplanation(
        label="4-Bit NF4 Quantization / QLoRA (VRAM Saver)",
        short_help="Loads frozen Flux.1 or 7B+ LLM base weights in 4-bit NF4 via bitsandbytes (~60% less VRAM).",
        plain_english=(
            "Shrinks the 12B Flux transformer from ~24 GB down to ~7 GB and 7B LLMs from ~15 GB down to ~6 GB "
            "so they fit comfortably on 12–16 GB GPUs (like an RTX 5070 Ti). Your trained LoRA is still saved as "
            "a standard full-precision .safetensors adapter. Requires bitsandbytes."
        ),
        tip="Keep ON for Flux.1 and 7B+ LLMs on 12–16 GB GPUs.",
    ),
    "sample_rate": FieldExplanation(
        label="Audio Sample Rate (Hz)",
        short_help="Target audio sample rate clips are band-limited resampled to during Voice training.",
        plain_english="Whisper and SpeechT5 expect 16,000 Hz mono audio.",
        tip="Leave at the model's native sample rate — LoRA Studio resamples cleanly with anti-aliasing.",
    ),
    "max_audio_seconds": FieldExplanation(
        label="Max Clip Length (Seconds)",
        short_help="Clips longer than this are skipped during training to prevent truncated audio / hallucination.",
        plain_english="Short 3–15 second speech segments train fastest and cleanest for both Whisper and TTS.",
        tip="15 seconds is ideal for TTS; up to 30 seconds works well for Whisper.",
    ),
    "whisper_language": FieldExplanation(
        label="Whisper Language",
        short_help="Spoken language for Whisper training and Try It transcription (leave Auto for multilingual).",
        plain_english="Sets Whisper's language token during fine-tuning and inference so non-English datasets train properly.",
        tip="Pick the primary language spoken in your recordings, or Auto-detect for mixed-language clips.",
    ),
    "batch_size": FieldExplanation(
        label="Batch Size",
        short_help="How many examples the GPU processes at the exact same moment.",
        plain_english="Batch size 1 or 2 uses minimal VRAM and pairs smoothly with Gradient Accumulation.",
        tip="Keep at 1 on 8–16 GB GPUs for large image or LLM models.",
    ),
    "gradient_accumulation_steps": FieldExplanation(
        label="Gradient Accumulation",
        short_help="Simulates a larger batch without using extra GPU memory.",
        plain_english="Averages gradients across N mini-batches before updating weights — steadier learning at zero extra VRAM cost.",
        tip="2 to 8 is ideal for most datasets.",
    ),
    "mixed_precision": FieldExplanation(
        label="Precision (bf16 / fp16 / fp32)",
        short_help="Number format used on the GPU to save memory and boost speed.",
        plain_english=(
            "bf16 is fast and numerically stable on RTX 30/40/50 GPUs. "
            "fp16 automatically enables torch.amp.GradScaler to prevent NaN loss."
        ),
        tip="On an RTX 5070 Ti, bf16 is fast and rock-solid.",
    ),
    "gradient_checkpointing": FieldExplanation(
        label="Gradient Checkpointing (Memory Saver)",
        short_help="Cuts GPU VRAM usage dramatically in exchange for ~15% slower steps.",
        plain_english="Recomputes intermediate activations on the fly instead of storing them in VRAM.",
        tip="Keep ON for SDXL, Flux, and 3B–7B LLMs on 12–16 GB GPUs.",
    ),
    "lr_scheduler": FieldExplanation(
        label="Learning Rate Schedule",
        short_help="How the study speed changes from start to finish.",
        plain_english="'cosine' starts at full speed and gently slows down near the end so the LoRA settles cleanly.",
        tip="'cosine' is a reliable default across Image, Text, and Voice.",
    ),
    "save_every_n_epochs": FieldExplanation(
        label="Save Checkpoint Every N Epochs",
        short_help="Automatically saves intermediate versions during training.",
        plain_english="Saves snapshots mid-run so you can pick the sweetest epoch even if later epochs overfit.",
        tip="Set to 1–4 depending on total epochs.",
    ),
    "seed": FieldExplanation(
        label="Random Seed",
        short_help="Makes training reproducible when comparing runs.",
        plain_english="Keeping the same seed lets you test changing one setting fairly.",
        tip="42 is a classic default.",
    ),
    "dry_run": FieldExplanation(
        label="Practice / Dry-Run Mode",
        short_help="Tests your full workflow & live charts in seconds without downloading models or using VRAM.",
        plain_english="Simulates training on your real dataset (Image, Text, or Voice) so you can verify everything before a GPU run.",
        tip="Great for your very first test click!",
    ),
}


@dataclass
class ValidationIssue:
    level: str  # "error" | "warning"
    field: str
    message: str
    suggestion: str = ""


@dataclass
class TrainingConfig:
    project_name: str = "my_first_lora"
    project_id: str = ""
    project_folder: str = ""
    modality: str = Modality.IMAGE.value
    model_family: str = ModelFamily.SDXL.value
    preset: str = QualityPreset.BEGINNER.value
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    trigger_word: str = "ohwx_subject"
    system_prompt: str = "You are a helpful, clear, and concise assistant."
    speaker_name: str = "custom_voice"
    dataset_dir: str = ""
    output_dir: str = field(default_factory=default_output_dir)

    # Shared + modality-specific hyperparameters
    resolution: int = 1024
    max_seq_length: int = 1024
    use_4bit_qlora: bool = False
    sample_rate: int = 16000
    max_audio_seconds: int = 15
    whisper_language: str = "en"
    # Non-destructive Voice Dataset filters ("Record Once, Adapt per Model")
    voice_expressive_tag_filter: str = "auto"  # "auto" | "include" | "exclude"
    voice_min_sample_rate: int = 0  # 0 = All, 24000 = >=24kHz, 48000 = 48kHz only
    voice_excluded_categories: List[str] = field(default_factory=list)
    voice_excluded_clips: List[str] = field(default_factory=list)
    # Multi-dataset Voice support: combine primary dataset_dir with extra folders (toggleable per run)
    extra_voice_dataset_dirs: List[str] = field(default_factory=list)
    disabled_voice_dataset_dirs: List[str] = field(default_factory=list)
    lora_rank: int = 8
    lora_alpha: int = 8
    learning_rate: float = 8e-5
    epochs: int = 8
    batch_size: int = 1
    gradient_accumulation_steps: int = 2
    lr_scheduler: str = "cosine"
    lr_warmup_steps: int = 20
    mixed_precision: str = "bf16"
    gradient_checkpointing: bool = True
    save_every_n_epochs: int = 4
    seed: int = 42
    max_grad_norm: float = 1.0
    center_crop: bool = True
    random_flip: bool = False
    dry_run: bool = False
    extra_notes: str = ""
    sample_prompts: List[str] = field(default_factory=list)

    @classmethod
    def from_preset(
        cls,
        model: ModelFamily,
        preset: QualityPreset,
        project_name: str = "my_first_lora",
        trigger_word: str = "ohwx_subject",
        dataset_dir: str = "",
        output_dir: str | None = None,
    ) -> "TrainingConfig":
        model_spec = get_model_spec(model)
        hp = get_preset_params(model, preset)
        return cls(
            project_name=project_name,
            project_id=str(uuid.uuid4()),
            project_folder="",
            modality=model_spec.modality.value,
            model_family=model.value,
            preset=preset.value,
            base_model=model_spec.default_repo_id,
            trigger_word=trigger_word,
            dataset_dir=dataset_dir,
            output_dir=output_dir or default_output_dir(),
            resolution=hp.resolution or 1024,
            max_seq_length=hp.max_seq_length or 1024,
            use_4bit_qlora=hp.use_4bit_qlora,
            sample_rate=hp.sample_rate or 16000,
            lora_rank=hp.lora_rank,
            lora_alpha=hp.lora_alpha,
            learning_rate=hp.learning_rate,
            epochs=hp.epochs,
            batch_size=hp.batch_size,
            gradient_accumulation_steps=hp.gradient_accumulation_steps,
            lr_scheduler=hp.lr_scheduler,
            lr_warmup_steps=hp.lr_warmup_steps,
            mixed_precision=hp.mixed_precision,
            gradient_checkpointing=hp.gradient_checkpointing,
            save_every_n_epochs=hp.save_every_n_epochs,
        )

    def apply_preset(self, model: ModelFamily, preset: QualityPreset, update_base_model: bool = True) -> None:
        model_spec = get_model_spec(model)
        hp = get_preset_params(model, preset)
        self.modality = model_spec.modality.value
        self.model_family = model.value
        self.preset = preset.value
        if update_base_model:
            self.base_model = model_spec.default_repo_id
        if hp.resolution:
            self.resolution = hp.resolution
        if hp.max_seq_length:
            self.max_seq_length = hp.max_seq_length
        if hp.sample_rate:
            self.sample_rate = hp.sample_rate
        self.use_4bit_qlora = hp.use_4bit_qlora
        self.lora_rank = hp.lora_rank
        self.lora_alpha = hp.lora_alpha
        self.learning_rate = hp.learning_rate
        self.epochs = hp.epochs
        self.batch_size = hp.batch_size
        self.gradient_accumulation_steps = hp.gradient_accumulation_steps
        self.lr_scheduler = hp.lr_scheduler
        self.lr_warmup_steps = hp.lr_warmup_steps
        self.mixed_precision = hp.mixed_precision
        self.gradient_checkpointing = hp.gradient_checkpointing
        self.save_every_n_epochs = hp.save_every_n_epochs

    def reset_voice_filters(self) -> None:
        """Reset all non-destructive voice dataset filters back to model-aware defaults."""
        self.voice_expressive_tag_filter = "auto"
        self.voice_min_sample_rate = 0
        self.voice_excluded_categories = []
        self.voice_excluded_clips = []

    @staticmethod
    def _norm_dir_key(path_str: str) -> str:
        try:
            return str(Path(path_str).expanduser().resolve()).lower()
        except Exception:
            return str(path_str).strip().rstrip("/\\").lower()

    def all_voice_dataset_dirs(self) -> List[str]:
        """Return deduplicated list of configured voice folders: primary `dataset_dir` + `extra_voice_dataset_dirs`."""
        seen: set[str] = set()
        out: List[str] = []
        for raw in [self.dataset_dir, *self.extra_voice_dataset_dirs]:
            s = str(raw or "").strip()
            if not s:
                continue
            key = self._norm_dir_key(s)
            if key not in seen:
                seen.add(key)
                out.append(s)
        return out

    def enabled_voice_dataset_dirs(self) -> List[str]:
        """Return currently enabled voice dataset folders (excluding any toggled off in Step 2)."""
        disabled_keys = {self._norm_dir_key(d) for d in self.disabled_voice_dataset_dirs if str(d or "").strip()}
        return [d for d in self.all_voice_dataset_dirs() if self._norm_dir_key(d) not in disabled_keys]

    def get_modality(self) -> Modality:
        return Modality(self.modality)

    def get_model_family(self) -> ModelFamily:
        return ModelFamily(self.model_family)

    def get_preset(self) -> QualityPreset:
        return QualityPreset(self.preset)

    def ensure_project_id(self) -> str:
        """Ensure this project has a stable UUID (migrating older configs in place without moving files)."""
        if not self.project_id.strip():
            self.project_id = str(uuid.uuid4())
        return self.project_id

    def safe_project_slug(self) -> str:
        return "".join(c if c.isalnum() or c in "-_" else "_" for c in self.project_name.strip()) or "lora_run"

    def project_output_path(self) -> Path:
        if self.project_folder.strip():
            pf = Path(self.project_folder.strip())
            return pf if pf.is_absolute() else (Path(self.output_dir) / pf)
        return Path(self.output_dir) / self.safe_project_slug()

    def create_run_output_path(self) -> Path:
        """Allocate a unique per-run subfolder so repeated runs never collide or lose prior weights."""
        base = self.project_output_path()
        stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S")
        candidate = base / stamp
        suffix = 1
        while candidate.exists():
            candidate = base / f"{stamp}_{suffix:02d}"
            suffix += 1
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate

    def estimate_total_steps(self, item_count: int, *, val_fraction: float = 0.0) -> int:
        if item_count <= 0:
            return 0
        eff_items = item_count
        if val_fraction > 0.0 and item_count >= 5:
            val_n = max(1, min(int(round(item_count * val_fraction)), item_count - 1))
            eff_items = max(1, item_count - val_n)
        steps_per_epoch = max(1, math.ceil(eff_items / max(1, self.batch_size * self.gradient_accumulation_steps)))
        return steps_per_epoch * max(1, self.epochs)

    def validate(self, item_count: int | None = None, image_count: int | None = None) -> List[ValidationIssue]:
        """Validate configuration across Image, Text, and Voice modalities."""
        count = item_count if item_count is not None else image_count
        modality = self.get_modality()
        issues: List[ValidationIssue] = []

        if not self.project_name.strip():
            issues.append(
                ValidationIssue(
                    level="error",
                    field="project_name",
                    message="Please give your LoRA a name.",
                    suggestion="For example: 'my_pet_lora', 'writer_tone', or 'my_voice'.",
                )
            )

        if not self.base_model.strip():
            issues.append(
                ValidationIssue(
                    level="error",
                    field="base_model",
                    message="Base model cannot be empty.",
                    suggestion="Select a preset on Step 1 to restore the recommended base model.",
                )
            )

        if modality == Modality.VOICE:
            all_vdirs = self.all_voice_dataset_dirs()
            enabled_vdirs = self.enabled_voice_dataset_dirs()
            if not all_vdirs:
                issues.append(
                    ValidationIssue(
                        level="error",
                        field="dataset_dir",
                        message="No voice audio clips folder selected yet.",
                        suggestion="Go to Step 2 (Dataset) to select or create one.",
                    )
                )
            elif not enabled_vdirs:
                issues.append(
                    ValidationIssue(
                        level="error",
                        field="dataset_dir",
                        message="All voice dataset folders are currently unchecked.",
                        suggestion="Go to Step 2 and check at least one folder under 'Included Voice Datasets'.",
                    )
                )
            else:
                missing_dirs = [d for d in enabled_vdirs if not Path(d).exists()]
                not_dirs = [d for d in enabled_vdirs if Path(d).exists() and not Path(d).is_dir()]
                if missing_dirs:
                    issues.append(
                        ValidationIssue(
                            level="error",
                            field="dataset_dir",
                            message=f"Dataset path does not exist: {missing_dirs[0]}",
                            suggestion="Select an existing dataset folder on Step 2.",
                        )
                    )
                elif not_dirs:
                    issues.append(
                        ValidationIssue(
                            level="error",
                            field="dataset_dir",
                            message="Please select a folder (not a single file) for Image/Voice datasets.",
                        )
                    )
                elif count is not None and count == 0:
                    issues.append(
                        ValidationIssue(
                            level="error",
                            field="dataset_dir",
                            message="No readable training items were found in the selected dataset.",
                            suggestion="Open Step 2 to inspect or populate your dataset.",
                        )
                    )
                elif count is not None and count < 10:
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            field="dataset_dir",
                            message=f"Only {count} voice clip(s) found — aim for 20+ clean clips (5+ minutes).",
                            suggestion="Use the Guided Dataset Builder on Step 2 to record more clips.",
                        )
                    )
        elif not self.dataset_dir.strip():
            what = {
                Modality.IMAGE: "training images folder",
                Modality.TEXT: "JSONL/CSV text dataset file",
                Modality.VOICE: "voice audio clips folder",
            }[modality]
            issues.append(
                ValidationIssue(
                    level="error",
                    field="dataset_dir",
                    message=f"No {what} selected yet.",
                    suggestion="Go to Step 2 (Dataset) to select or create one.",
                )
            )
        else:
            ds_path = Path(self.dataset_dir)
            if not ds_path.exists():
                issues.append(
                    ValidationIssue(
                        level="error",
                        field="dataset_dir",
                        message=f"Dataset path does not exist: {self.dataset_dir}",
                        suggestion="Select an existing dataset on Step 2.",
                    )
                )
            elif modality in (Modality.IMAGE, Modality.VOICE) and not ds_path.is_dir():
                issues.append(
                    ValidationIssue(
                        level="error",
                        field="dataset_dir",
                        message="Please select a folder (not a single file) for Image/Voice datasets.",
                    )
                )
            elif count is not None and count == 0:
                issues.append(
                    ValidationIssue(
                        level="error",
                        field="dataset_dir",
                        message="No readable training items were found in the selected dataset.",
                        suggestion="Open Step 2 to inspect or populate your dataset.",
                    )
                )
            elif count is not None:
                if modality == Modality.IMAGE and count < 5:
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            field="dataset_dir",
                            message=f"Only {count} image(s) found. Most image LoRAs work best with 10–30 images.",
                        )
                    )
                elif modality == Modality.TEXT and count < 10:
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            field="dataset_dir",
                            message=f"Only {count} text example(s) found. LLMs typically need 50+ diverse examples.",
                        )
                    )
                elif modality == Modality.VOICE and count < 5:
                    issues.append(
                        ValidationIssue(
                            level="warning",
                            field="dataset_dir",
                            message=f"Only {count} audio clip(s) found. Voice LoRAs work best with 20+ clean speech clips.",
                        )
                    )

        if not self.output_dir.strip():
            issues.append(
                ValidationIssue(
                    level="error",
                    field="output_dir",
                    message="Please choose an output folder where your LoRA will be saved.",
                )
            )

        if modality == Modality.IMAGE and not self.trigger_word.strip():
            issues.append(
                ValidationIssue(
                    level="warning",
                    field="trigger_word",
                    message="Trigger word is empty.",
                    suggestion="Adding a unique trigger word makes it much easier to activate your Image LoRA.",
                )
            )

        if self.lora_rank < 1 or self.lora_rank > 256:
            issues.append(ValidationIssue(level="error", field="lora_rank", message="LoRA Rank must be between 1 and 256."))

        if self.lora_alpha < 1 or self.lora_alpha > 512:
            issues.append(ValidationIssue(level="error", field="lora_alpha", message="LoRA Alpha must be between 1 and 512."))

        if self.batch_size < 1 or self.batch_size > 64:
            issues.append(ValidationIssue(level="error", field="batch_size", message="Batch Size must be between 1 and 64."))

        if self.gradient_accumulation_steps < 1 or self.gradient_accumulation_steps > 128:
            issues.append(
                ValidationIssue(
                    level="error",
                    field="gradient_accumulation_steps",
                    message="Gradient Accumulation must be between 1 and 128.",
                )
            )

        if self.save_every_n_epochs < 0:
            issues.append(
                ValidationIssue(
                    level="error",
                    field="save_every_n_epochs",
                    message="Save Checkpoint Every N Epochs cannot be negative.",
                )
            )

        if self.learning_rate <= 0 or self.learning_rate > 1e-2:
            issues.append(
                ValidationIssue(
                    level="error",
                    field="learning_rate",
                    message="Learning Rate should be between 1e-7 and 1e-2.",
                )
            )
        elif modality == Modality.IMAGE and self.learning_rate > 5e-4:
            issues.append(
                ValidationIssue(
                    level="warning",
                    field="learning_rate",
                    message=f"Learning rate {self.learning_rate:.1e} is quite high for image LoRAs and may distort images.",
                    suggestion="Try 1e-4 or lower for smoother results.",
                )
            )

        if modality == Modality.IMAGE and (self.resolution < 256 or self.resolution % 64 != 0):
            issues.append(
                ValidationIssue(
                    level="error",
                    field="resolution",
                    message="Resolution must be at least 256 and a multiple of 64 (e.g., 512, 768, 1024).",
                )
            )

        if modality == Modality.TEXT and (self.max_seq_length < 64 or self.max_seq_length > 32768):
            issues.append(
                ValidationIssue(
                    level="error",
                    field="max_seq_length",
                    message="Max Sequence Length must be between 64 and 32768 tokens.",
                )
            )

        if modality == Modality.VOICE:
            is_whisper = self.get_model_family() in (ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM)
            max_allowed = 30 if is_whisper else 60
            if self.max_audio_seconds < 1 or self.max_audio_seconds > max_allowed:
                issues.append(
                    ValidationIssue(
                        level="error",
                        field="max_audio_seconds",
                        message=(
                            f"Max Clip Length must be between 1 and {max_allowed} seconds"
                            + (" (Whisper only processes up to 30s of audio)." if is_whisper else ".")
                        ),
                    )
                )

        if self.epochs < 1:
            issues.append(ValidationIssue(level="error", field="epochs", message="Epochs must be at least 1."))

        return issues

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["schema_version"] = CONFIG_SCHEMA_VERSION
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        # Backwards compatibility for v0.1.0 configs without explicit `modality`
        if "modality" not in filtered and "model_family" in filtered:
            try:
                spec = get_model_spec(ModelFamily(filtered["model_family"]))
                filtered["modality"] = spec.modality.value
            except Exception:
                pass
        return cls(**filtered)

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        return atomic_write_json(target, self.to_dict(), indent=2, keep_backup=True)

    @classmethod
    def load_json(cls, path: str | Path) -> "TrainingConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
