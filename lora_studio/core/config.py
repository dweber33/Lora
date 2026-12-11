"""Training configuration model, validation, persistence, and plain-English glossary."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from lora_studio.core.presets import (
    ModelFamily,
    QualityPreset,
    get_model_spec,
    get_preset_params,
)


@dataclass(frozen=True)
class FieldExplanation:
    label: str
    short_help: str
    plain_english: str
    tip: str


FIELD_EXPLANATIONS: Dict[str, FieldExplanation] = {
    "project_name": FieldExplanation(
        label="LoRA Name",
        short_help="The filename for your finished LoRA model.",
        plain_english="Used to name the output folder and the final .safetensors file you load in ComfyUI or A1111.",
        tip="Keep it short without special characters, e.g. 'my_dog_baxter' or 'watercolor_style'.",
    ),
    "trigger_word": FieldExplanation(
        label="Trigger Word",
        short_help="A unique keyword you type in prompts to activate your LoRA.",
        plain_english=(
            "A rare made-up token (like 'ohwx dog' or 'sks_jacket') that gets tied to your subject during training. "
            "Whenever you include this word in an image prompt later, the model recalls what it learned."
        ),
        tip="Pick an uncommon 1-2 word phrase that isn't a common everyday word by itself.",
    ),
    "base_model": FieldExplanation(
        label="Base Model (Hugging Face ID or Local Path)",
        short_help="The starting image model your LoRA will teach new concepts to.",
        plain_english=(
            "A LoRA is a small add-on trained on top of a base model. You can use the default Hugging Face model ID "
            "(downloaded automatically on first run) or point to a local folder / .safetensors checkpoint."
        ),
        tip="Leave the default unless you want to train specifically on a custom community checkpoint.",
    ),
    "dataset_dir": FieldExplanation(
        label="Training Images Folder",
        short_help="Folder containing your training photos and matching .txt captions.",
        plain_english=(
            "Put 10 to 50 clear, varied images of your subject or style in one folder. "
            "Each image can have a matching .txt file with the same name describing what is in the picture."
        ),
        tip="Quality beats quantity! 15 varied, sharp photos usually beat 100 blurry or identical ones.",
    ),
    "output_dir": FieldExplanation(
        label="Output Folder",
        short_help="Where your trained LoRA (.safetensors) and checkpoints will be saved.",
        plain_english="Every saved checkpoint and your final LoRA file will appear inside a subfolder named after your project.",
        tip="Checkpoints saved mid-training let you compare earlier vs later versions if a run overfits.",
    ),
    "lora_rank": FieldExplanation(
        label="LoRA Rank (Detail Capacity)",
        short_help="Controls how much detail the LoRA can store (and its file size).",
        plain_english=(
            "Think of Rank as the size of the notebook the model uses to take notes about your images. "
            "Rank 8 is compact and fast; Rank 16 is the standard sweet spot; Rank 32 captures extra detail."
        ),
        tip="Higher isn't always better! Too high on a small dataset can memorize backgrounds instead of the subject.",
    ),
    "lora_alpha": FieldExplanation(
        label="LoRA Alpha (Strength Scaling)",
        short_help="Controls how strongly the LoRA's updates are weighted during training.",
        plain_english=(
            "Usually kept equal to Rank (1:1) or half of Rank (1:2). Keeping Alpha equal to Rank is the "
            "simplest, most predictable default for beginners."
        ),
        tip="Leave equal to Rank unless you're following a specific recipe.",
    ),
    "learning_rate": FieldExplanation(
        label="Learning Rate (Study Speed)",
        short_help="How big of a change the model makes after looking at each batch of images.",
        plain_english=(
            "Too high (e.g. 1e-3) and the model scrambles what it knows ('fried' images). "
            "Too low (e.g. 1e-6) and it barely learns anything. Around 1e-4 (0.0001) is the sweet spot for LoRAs."
        ),
        tip="If results look over-cooked or noisy, try cutting the learning rate in half.",
    ),
    "epochs": FieldExplanation(
        label="Training Epochs (Full Passes)",
        short_help="How many times the trainer reviews every image in your dataset.",
        plain_english=(
            "1 epoch = looking at every training image once. With 15-25 images, 8 to 14 epochs is usually ideal. "
            "Too few epochs = weak likeness; too many = the LoRA ignores your prompt and copies training photos."
        ),
        tip="Use 'Save Checkpoint Every' so you can test epoch 6, 8, 10 and pick the best one!",
    ),
    "resolution": FieldExplanation(
        label="Training Resolution",
        short_help="Pixel size images are resized/cropped to during training.",
        plain_english=(
            "SD 1.5 was built for 512px, while SDXL and Flux were built for 1024px. "
            "Higher resolution captures finer details but uses significantly more GPU memory."
        ),
        tip="Use 512 for SD 1.5 and 1024 for SDXL / Flux (or 768 on Flux to save VRAM).",
    ),
    "batch_size": FieldExplanation(
        label="Batch Size",
        short_help="How many images the GPU processes at the exact same moment.",
        plain_english="Batch size 1 uses the least VRAM and works great for LoRA training when paired with Gradient Accumulation.",
        tip="Keep at 1 on 8-16 GB GPUs to avoid Out-of-Memory errors.",
    ),
    "gradient_accumulation_steps": FieldExplanation(
        label="Gradient Accumulation",
        short_help="Simulates a larger batch without using extra GPU memory.",
        plain_english=(
            "Instead of updating weights after every single image, the trainer averages lessons across N images "
            "first — giving smoother, steadier learning at zero extra VRAM cost."
        ),
        tip="2 to 4 is ideal for most datasets.",
    ),
    "mixed_precision": FieldExplanation(
        label="Precision (bf16 / fp16)",
        short_help="Number format used on the GPU to save memory and boost speed.",
        plain_english=(
            "bf16 (Brain Float 16) is modern, fast, and super stable on RTX 30/40/50 series GPUs. "
            "fp16 works well on older cards and SD 1.5. fp32 uses double the VRAM and is rarely needed."
        ),
        tip="On an RTX 5070 Ti, bf16 is fast and rock-solid.",
    ),
    "gradient_checkpointing": FieldExplanation(
        label="Gradient Checkpointing (Memory Saver)",
        short_help="Cuts GPU VRAM usage dramatically in exchange for ~15% slower steps.",
        plain_english="Frees intermediate math during training and recalculates it only when needed. Essential for SDXL & Flux on 12-16 GB GPUs.",
        tip="Keep ON unless you have a 24+ GB GPU and want slightly faster SD 1.5 training.",
    ),
    "lr_scheduler": FieldExplanation(
        label="Learning Rate Schedule",
        short_help="How the study speed changes from start to finish.",
        plain_english=(
            "'cosine' starts at full speed and gently slows down near the end so the LoRA settles cleanly. "
            "'constant_with_warmup' keeps a steady pace after a gentle start."
        ),
        tip="'cosine' is a reliable default for almost all runs.",
    ),
    "save_every_n_epochs": FieldExplanation(
        label="Save Checkpoint Every N Epochs",
        short_help="Automatically saves intermediate versions during training.",
        plain_english=(
            "Saves extra .safetensors snapshots along the way. That way, even if the final epoch overtrains, "
            "you already have an earlier, cleaner checkpoint ready to use."
        ),
        tip="Set to 2-4 so you get 2-4 checkpoints to compare.",
    ),
    "seed": FieldExplanation(
        label="Random Seed",
        short_help="Makes training reproducible if you want to compare changes fairly.",
        plain_english="Any whole number works. Keeping the same seed lets you test changing one setting at a time.",
        tip="42 is a classic default.",
    ),
    "dry_run": FieldExplanation(
        label="Practice / Dry-Run Mode",
        short_help="Tests your workflow & live charts in seconds without downloading models or using VRAM.",
        plain_english=(
            "Simulates a training run on your actual dataset folder so you can verify your setup, captions, "
            "and output path before running real GPU training."
        ),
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
    model_family: str = ModelFamily.SDXL.value
    preset: str = QualityPreset.BEGINNER.value
    base_model: str = "stabilityai/stable-diffusion-xl-base-1.0"
    trigger_word: str = "ohwx_subject"
    dataset_dir: str = ""
    output_dir: str = str(Path.cwd() / "outputs")

    # Hyperparameters (populated from preset, editable in Settings)
    resolution: int = 1024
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
            model_family=model.value,
            preset=preset.value,
            base_model=model_spec.default_repo_id,
            trigger_word=trigger_word,
            dataset_dir=dataset_dir,
            output_dir=output_dir or str(Path.cwd() / "outputs"),
            resolution=hp.resolution,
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
        self.model_family = model.value
        self.preset = preset.value
        if update_base_model:
            self.base_model = model_spec.default_repo_id
        self.resolution = hp.resolution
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

    def get_model_family(self) -> ModelFamily:
        return ModelFamily(self.model_family)

    def get_preset(self) -> QualityPreset:
        return QualityPreset(self.preset)

    def project_output_path(self) -> Path:
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.project_name.strip()) or "lora_run"
        return Path(self.output_dir) / safe_name

    def estimate_total_steps(self, image_count: int) -> int:
        if image_count <= 0:
            return 0
        steps_per_epoch = max(1, math.ceil(image_count / max(1, self.batch_size * self.gradient_accumulation_steps)))
        return steps_per_epoch * max(1, self.epochs)

    def validate(self, image_count: int | None = None) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []

        if not self.project_name.strip():
            issues.append(
                ValidationIssue(
                    level="error",
                    field="project_name",
                    message="Please give your LoRA a name.",
                    suggestion="For example: 'my_pet_lora' or 'vintage_poster_style'.",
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

        if not self.dataset_dir.strip():
            issues.append(
                ValidationIssue(
                    level="error",
                    field="dataset_dir",
                    message="No training images folder selected yet.",
                    suggestion="Go to Step 2 (Dataset & Captions) and choose a folder with your images.",
                )
            )
        else:
            ds_path = Path(self.dataset_dir)
            if not ds_path.exists() or not ds_path.is_dir():
                issues.append(
                    ValidationIssue(
                        level="error",
                        field="dataset_dir",
                        message=f"Dataset folder does not exist: {self.dataset_dir}",
                        suggestion="Select an existing folder containing PNG/JPG/WebP images.",
                    )
                )
            elif image_count is not None and image_count == 0:
                issues.append(
                    ValidationIssue(
                        level="error",
                        field="dataset_dir",
                        message="No supported images found in the selected folder.",
                        suggestion="Add PNG, JPG, JPEG, or WebP images to your dataset folder.",
                    )
                )
            elif image_count is not None and image_count < 5:
                issues.append(
                    ValidationIssue(
                        level="warning",
                        field="dataset_dir",
                        message=f"Only {image_count} image(s) found. Most LoRAs work best with 10-30 images.",
                        suggestion="Add more varied angles/lighting if possible, or keep epochs modest.",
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

        if not self.trigger_word.strip():
            issues.append(
                ValidationIssue(
                    level="warning",
                    field="trigger_word",
                    message="Trigger word is empty.",
                    suggestion="Adding a unique trigger word makes it much easier to activate your LoRA in prompts.",
                )
            )

        if self.lora_rank < 1 or self.lora_rank > 256:
            issues.append(
                ValidationIssue(
                    level="error",
                    field="lora_rank",
                    message="LoRA Rank must be between 1 and 256.",
                )
            )

        if self.learning_rate <= 0 or self.learning_rate > 1e-2:
            issues.append(
                ValidationIssue(
                    level="error",
                    field="learning_rate",
                    message="Learning Rate should be between 1e-7 and 1e-2 (typically ~1e-4).",
                )
            )
        elif self.learning_rate > 5e-4:
            issues.append(
                ValidationIssue(
                    level="warning",
                    field="learning_rate",
                    message=f"Learning rate {self.learning_rate:.1e} is quite high and may overfit or distort images.",
                    suggestion="Try 1e-4 (0.0001) or lower for smoother results.",
                )
            )

        if self.resolution < 256 or self.resolution % 64 != 0:
            issues.append(
                ValidationIssue(
                    level="error",
                    field="resolution",
                    message="Resolution must be at least 256 and a multiple of 64 (e.g., 512, 768, 1024).",
                )
            )

        if self.epochs < 1:
            issues.append(
                ValidationIssue(
                    level="error",
                    field="epochs",
                    message="Epochs must be at least 1.",
                )
            )

        return issues

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TrainingConfig":
        valid_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        return cls(**filtered)

    def save_json(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return target

    @classmethod
    def load_json(cls, path: str | Path) -> "TrainingConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)
