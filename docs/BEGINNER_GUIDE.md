# Beginner's Guide to Training LoRAs (Image, Text & Voice)

New to LoRA training? This plain-English guide explains how LoRA works across **Images**, **Text (LLMs)**, and **Voice / Audio**, and how to get clean results right away.

---

## 1. What Is a LoRA?

A **LoRA** (*Low-Rank Adaptation*) freezes a large pretrained AI model and trains tiny lightweight adapter weights on top of it. Because you only train a tiny fraction of the model's parameters, a LoRA trains on a consumer GPU (such as a 16 GB RTX 5070 Ti) and saves to a compact file you can swap in and out at will.

---

## 2. How Image, Text, and Voice LoRAs Differ

| | Image LoRA | Text / LLM LoRA | Voice / Audio LoRA |
| :--- | :--- | :--- | :--- |
| **Goal** | Teach a face, pet, product, or art style | Teach writing tone, format, or domain Q&A | Adapt speech recognition or neural TTS voice |
| **Dataset** | 10–30 sharp photos + `.txt` captions | 50–1,000+ Prompt → Response rows (`.jsonl`/`.csv`) | 20–200 clean `.wav` clips (3–12s) + transcripts |
| **Key Setting** | Trigger Word + Resolution (`512` / `1024`) | Max Sequence Length + 4-bit QLoRA (7B+) | Sample Rate (`16 kHz` / `24 kHz`) + Clip Length |
| **Best Starter Preset** | SDXL or SD 1.5 • Beginner | Qwen 2.5 3B • Beginner | Whisper Small or SpeechT5 • Beginner |

---

## 3. Dataset Tips by Modality

### Image LoRAs
- Collect **10–30 sharp, well-lit photos** with varied angles, poses, and backgrounds.
- Pick a unique **Trigger Word** (e.g. `ohwx_baxter`) and include it in every `.txt` caption alongside a natural description of the background, lighting, and clothing.
- Use Step 2's **Auto-Fill Missing Captions** and **Prepend Trigger Word to All** buttons to prepare a folder in seconds.

### Text / LLM LoRAs
- Start with Step 2's **Create Starter Dataset…** button to generate a clean `.jsonl` template you can edit directly inside LoRA Studio.
- LoRA Studio also imports `.jsonl`, `.json`, and `.csv` datasets using `prompt`/`response`, `instruction`/`output`, or OpenAI `messages` formats.
- Keep responses consistent in style and tone. **50–300 clean, high-signal examples** beat thousands of messy ones.
- Enable **4-Bit QLoRA** (requires optional `bitsandbytes`) when fine-tuning 7B+ models on 12–16 GB GPUs.

### Voice / Audio LoRAs
- **Recording cleanliness is #1:** record in a quiet room with no background music, hum, or heavy echo.
- Split long recordings into short **3–12 second sentence clips** (`.wav` mono is ideal; LoRA Studio automatically resamples sample rates during training).
- Pair each clip with a matching `.txt` transcript (or a `metadata.csv` file) containing the exact spoken words.

---

## 4. Reading Loss & Troubleshooting

- **Healthy training:** The live Loss curve trends downward smoothly with small step-to-step wiggles.
- **Underfitting** *(model barely reflects your training data)*:
  - Switch from **Beginner** to **Balanced** preset, or add a few epochs.
  - For images, verify your Trigger Word appears in your captions AND in your generation prompt.
- **Overfitting** *(images look deep-fried/copied, LLM repeats training answers verbatim, or voice sounds robotic)*:
  - Test an **earlier checkpoint** saved in your project's output folder.
  - Lower the **Learning Rate** (try half) or reduce **Epochs**.
- **Out of GPU Memory (OOM):**
  - Close games, video editors, or GPU-heavy apps.
  - Ensure **Gradient Checkpointing** is ON and **Batch Size** is `1`.
  - For Text LLMs, lower **Max Sequence Length** (e.g. `512`) or enable **4-Bit QLoRA**.
