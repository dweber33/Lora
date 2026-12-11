# Guided Presets Reference

LoRA Studio includes 9 curated presets (3 image model families × 3 quality tiers). Selecting any combination on **Step 1** automatically populates these values, which can still be customized under **Step 3 → Show Advanced Settings**.

---

## Stable Diffusion 1.5 (`sd15`)
Default base model: `stable-diffusion-v1-5/stable-diffusion-v1-5`

| Setting | Beginner — Fast & Safe | Balanced — Everyday Sweet Spot | High Quality — Maximum Detail |
| :--- | :---: | :---: | :---: |
| **Resolution** | 512 × 512 | 512 × 512 | 512 × 512 |
| **LoRA Rank / Alpha** | 8 / 8 | 16 / 16 | 32 / 16 |
| **Learning Rate** | `1.0e-4` | `1.0e-4` | `6.0e-5` |
| **Epochs** | 8 | 12 | 16 |
| **Batch / Grad Accum** | 1 / 2 | 1 / 4 | 1 / 4 |
| **LR Scheduler** | `cosine` | `cosine` | `cosine` |
| **Mixed Precision** | `fp16` | `fp16` | `fp16` |
| **Gradient Checkpointing** | ON | ON | ON |
| **Save Checkpoint Every** | 4 epochs | 3 epochs | 4 epochs |
| **Est. VRAM** | ~5.5 GB | ~6.5 GB | ~7.5 GB |

---

## Stable Diffusion XL (`sdxl`)
Default base model: `stabilityai/stable-diffusion-xl-base-1.0`

| Setting | Beginner — Fast & Safe | Balanced — Everyday Sweet Spot | High Quality — Maximum Detail |
| :--- | :---: | :---: | :---: |
| **Resolution** | 1024 × 1024 | 1024 × 1024 | 1024 × 1024 |
| **LoRA Rank / Alpha** | 8 / 8 | 16 / 16 | 32 / 16 |
| **Learning Rate** | `8.0e-5` | `1.0e-4` | `6.0e-5` |
| **Epochs** | 8 | 12 | 16 |
| **Batch / Grad Accum** | 1 / 2 | 1 / 4 | 1 / 4 |
| **LR Scheduler** | `cosine` | `cosine` | `cosine` |
| **Mixed Precision** | `bf16` | `bf16` | `bf16` |
| **Gradient Checkpointing** | ON | ON | ON |
| **Save Checkpoint Every** | 4 epochs | 3 epochs | 4 epochs |
| **Est. VRAM** | ~10.5 GB | ~12.0 GB | ~13.5 GB |

---

## Flux.1 (`flux`)
Default base model: `black-forest-labs/FLUX.1-dev`

| Setting | Beginner — Fast & Safe | Balanced — Everyday Sweet Spot | High Quality — Maximum Detail |
| :--- | :---: | :---: | :---: |
| **Resolution** | 768 × 768 | 1024 × 1024 | 1024 × 1024 |
| **LoRA Rank / Alpha** | 8 / 8 | 16 / 16 | 32 / 16 |
| **Learning Rate** | `1.0e-4` | `1.0e-4` | `8.0e-5` |
| **Epochs** | 6 | 10 | 14 |
| **Batch / Grad Accum** | 1 / 4 | 1 / 4 | 1 / 4 |
| **LR Scheduler** | `constant_with_warmup` | `cosine` | `cosine` |
| **Mixed Precision** | `bf16` | `bf16` | `bf16` |
| **Gradient Checkpointing** | ON | ON | ON |
| **Save Checkpoint Every** | 3 epochs | 2 epochs | 2 epochs |
| **Est. VRAM** | ~13.5 GB | ~15.0 GB | ~15.5 GB |

> **Note on Flux.1-dev:** Hugging Face requires accepting the model license and logging in once (`huggingface-cli login`) before downloading `black-forest-labs/FLUX.1-dev`.
