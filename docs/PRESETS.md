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
| Precision / Est. VRAM | `bf16` / ~5.5 GB | `bf16` / ~6.5 GB | `bf16` / ~7.5 GB |

### Stable Diffusion XL (`sdxl`) — `stabilityai/stable-diffusion-xl-base-1.0`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Resolution | 1024px | 1024px | 1024px |
| Rank / Alpha | 8 / 8 | 16 / 16 | 32 / 16 |
| Learning Rate | `8.0e-5` | `1.0e-4` | `6.0e-5` |
| Epochs | 8 | 12 | 16 |
| Precision / Est. VRAM | `bf16` / ~10.5 GB | `bf16` / ~12.0 GB | `bf16` / ~13.5 GB |

### Flux.1 (`flux`) — `black-forest-labs/FLUX.1-dev` *(12–16 GB GPU with 4-Bit NF4 • HF Token)*
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Resolution | 768px | 1024px | 1024px |
| Rank / Alpha | 8 / 8 | 16 / 16 | 32 / 16 |
| Learning Rate | `1.0e-4` | `1.0e-4` | `8.0e-5` |
| Epochs | 6 | 10 | 14 |
| 4-Bit NF4 / Est. VRAM | **ON** / ~11.5 GB | **ON** / ~13.5 GB | **ON** / ~14.8 GB |

> LoRA Studio trains Flux in 3 low-VRAM stages: (1) pre-cache VAE image latents & unload VAE, (2) pre-cache CLIP + 4-bit T5-XXL text embeddings & unload encoders, (3) train LoRA adapters on a **4-bit NF4 quantized Flux transformer** (`bitsandbytes`). Unchecking 4-Bit NF4 in Step 3 switches to full `bf16` (~24–28 GB VRAM). Finished LoRAs are saved as standard full-precision `.safetensors` files.

---

## 2. Text / LLM LoRA Presets

### Qwen 2.5 3B (`qwen25_3b`) & Llama 3.2 3B (`llama32_3b`)
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Max Seq Length | 512 tokens | 1024 tokens | 2048 tokens |
| Rank / Alpha | 8 / 16 | 16 / 32 | 32 / 64 |
| Learning Rate | `2.0e-4` | `1.5e-4` | `8.0e-5` |
| Epochs | 3 | 4 | 5 |
| 4-Bit QLoRA / Est. VRAM | Off / ~9.5 GB | Off / ~11.0 GB | Off / ~13.5 GB |

### Qwen 2.5 7B (`qwen25_7b`) — `Qwen/Qwen2.5-7B-Instruct` *(Requires `bitsandbytes`)*
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Max Seq Length | 512 tokens | 1024 tokens | 2048 tokens |
| Rank / Alpha | 8 / 16 | 16 / 32 | 32 / 64 |
| Learning Rate | `1.5e-4` | `1.0e-4` | `6.0e-5` |
| Epochs | 2 | 3 | 4 |
| 4-Bit QLoRA / Est. VRAM | **Required** / ~10.5 GB | **Required** / ~12.5 GB | **Required** / ~14.5 GB |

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

### Whisper Medium (`whisper_medium`) — `openai/whisper-medium`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Sample Rate | 16,000 Hz | 16,000 Hz | 16,000 Hz |
| Rank / Alpha | 8 / 16 | 16 / 32 | 32 / 64 |
| Learning Rate | `3.0e-4` | `2.0e-4` | `1.0e-4` |
| Epochs | 4 | 6 | 10 |
| Precision / Est. VRAM | `bf16` / ~8.5 GB | `bf16` / ~10.5 GB | `bf16` / ~12.5 GB |

### SpeechT5 TTS (`speecht5_tts`) — `microsoft/speecht5_tts`
| Setting | Beginner | Balanced | High Quality |
| :--- | :---: | :---: | :---: |
| Sample Rate | 16,000 Hz | 16,000 Hz | 16,000 Hz |
| Rank / Alpha | 8 / 16 | 16 / 32 | 32 / 64 |
| Learning Rate | `2.0e-4` | `1.5e-4` | `8.0e-5` |
| Epochs | 5 | 10 | 16 |
| Precision / Est. VRAM | `fp32` / ~5.5 GB | `fp32` / ~6.5 GB | `fp32` / ~7.5 GB |
