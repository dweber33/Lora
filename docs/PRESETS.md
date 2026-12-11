# Guided Presets Reference (All 27 Recipes)

LoRA Studio includes **27 curated recipes** across **3 modalities** (Image, Text/LLM, Voice/Audio), **9 base models**, and **3 quality tiers**. Selecting any combination on Step 1 fills these settings automatically.

---

## 1. Image LoRA Presets

### Stable Diffusion 1.5 (`sd15`) — `stable-diffusion-v1-5/stable-diffusion-v1-5`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Resolution | 512px | 512px | 512px |
| Rank / Alpha | 8 / 8 | 16 / 16 | 32 / 16 |
| Learning Rate | `1.0e-4` | `1.0e-4` | `6.0e-5` |
| Epochs | 8 | 12 | 16 |
| Precision / Est. VRAM | `fp16` / ~5.5 GB | `fp16` / ~6.5 GB | `fp16` / ~7.5 GB |

### Stable Diffusion XL (`sdxl`) — `stabilityai/stable-diffusion-xl-base-1.0`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Resolution | 1024px | 1024px | 1024px |
| Rank / Alpha | 8 / 8 | 16 / 16 | 32 / 16 |
| Learning Rate | `8.0e-5` | `1.0e-4` | `6.0e-5` |
| Epochs | 8 | 12 | 16 |
| Precision / Est. VRAM | `bf16` / ~10.5 GB | `bf16` / ~12.0 GB | `bf16` / ~13.5 GB |

### Flux.1 (`flux`) — `black-forest-labs/FLUX.1-dev`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Resolution | 768px | 1024px | 1024px |
| Rank / Alpha | 8 / 8 | 16 / 16 | 32 / 16 |
| Learning Rate | `1.0e-4` | `1.0e-4` | `8.0e-5` |
| Epochs | 6 | 10 | 14 |
| Precision / Est. VRAM | `bf16` / ~13.5 GB | `bf16` / ~15.0 GB | `bf16` / ~15.5 GB |

---

## 2. Text / LLM LoRA Presets

### Qwen 2.5 3B (`qwen25_3b`) & Llama 3.2 3B (`llama32_3b`)
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Max Seq Length | 512 tokens | 1024 tokens | 2048 tokens |
| Rank / Alpha | 8 / 16 | 16 / 32 | 32 / 64 |
| Learning Rate | `2.0e-4` | `1.5e-4` | `8.0e-5` |
| Epochs | 3 | 4 | 5 |
| 4-Bit QLoRA / Est. VRAM | Off / ~8.5 GB | Off / ~10.5 GB | Off / ~13.0 GB |

### Qwen 2.5 7B (`qwen25_7b`) — `Qwen/Qwen2.5-7B-Instruct`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Max Seq Length | 512 tokens | 1024 tokens | 2048 tokens |
| Rank / Alpha | 8 / 16 | 16 / 32 | 32 / 64 |
| Learning Rate | `1.5e-4` | `1.0e-4` | `6.0e-5` |
| Epochs | 2 | 3 | 4 |
| 4-Bit QLoRA / Est. VRAM | **ON** / ~10.5 GB | **ON** / ~12.5 GB | **ON** / ~14.5 GB |

---

## 3. Voice / Audio LoRA Presets

### Whisper Small (`whisper_small`) — `openai/whisper-small`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Sample Rate | 16,000 Hz | 16,000 Hz | 16,000 Hz |
| Rank / Alpha | 8 / 16 | 16 / 32 | 32 / 64 |
| Learning Rate | `5.0e-4` | `3.0e-4` | `1.5e-4` |
| Epochs | 4 | 6 | 10 |
| Precision / Est. VRAM | `bf16` / ~4.5 GB | `bf16` / ~5.5 GB | `bf16` / ~6.5 GB |

### SpeechT5 TTS (`speecht5_tts`) — `microsoft/speecht5_tts`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Sample Rate | 16,000 Hz | 16,000 Hz | 16,000 Hz |
| Rank / Alpha | 8 / 16 | 16 / 32 | 32 / 64 |
| Learning Rate | `2.0e-4` | `1.5e-4` | `8.0e-5` |
| Epochs | 5 | 10 | 16 |
| Precision / Est. VRAM | `fp32` / ~5.5 GB | `fp32` / ~6.5 GB | `fp32` / ~7.5 GB |

### Orpheus 3B (`orpheus_3b`) — `canopylabs/orpheus-3b-0.1-ft`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Sample Rate / Seq | 24 kHz / 512 tok | 24 kHz / 1024 tok | 24 kHz / 2048 tok |
| Rank / Alpha | 8 / 16 | 16 / 32 | 32 / 64 |
| Learning Rate | `1.5e-4` | `1.0e-4` | `6.0e-5` |
| Epochs | 3 | 5 | 8 |
| 4-Bit QLoRA / Est. VRAM | **ON** / ~11.5 GB | **ON** / ~13.5 GB | **ON** / ~15.0 GB |
