# Beginner's Guide to Training LoRAs with LoRA Studio

New to LoRA training? This guide explains every concept in plain English so you can get great results on your very first run.

---

## 1. What is a LoRA?

A **LoRA** (*Low-Rank Adaptation*) is a small add-on file (usually 15–150 MB `.safetensors`) that teaches an existing AI image model something new — such as:
- A specific **person, pet, or character**
- A specific **product or object**
- A distinct **art style, lighting mood, or aesthetic**

Instead of retraining a massive 6–24 GB base model from scratch, LoRA training freezes the base model and only trains tiny adapter layers on top of it.

---

## 2. Preparing a Great Dataset (The #1 Secret to Good LoRAs)

Your training images matter more than any slider or setting.

### How many images?
- **Character / Pet / Object:** 12–25 clear photos
- **Art Style:** 20–50 consistent examples

### What makes good training images?
- **Sharp & well-lit:** Avoid blurry screenshots, heavy JPEG compression, or watermarks.
- **Varied backgrounds & poses:** If every photo of your dog is on the same red couch, the LoRA will start putting a red couch in every generated image!
- **Good framing:** Mix close-ups, medium shots, and full-body shots (for subjects).

---

## 3. Trigger Words & Captions Explained

### Trigger Word
A **trigger word** is a unique keyword (for example `ohwx_baxter` or `sks_watercolor`) that you include in your captions during training and in your prompts afterward. It acts like a switch that tells the AI *"activate my LoRA here."*

### Captions (`.txt` files)
Each image in your folder can have a matching `.txt` file with the exact same name:
```text
photo_01.png
photo_01.txt  -->  "ohwx_baxter, golden retriever sitting on green grass, sunny afternoon, outdoor photo"
```

**Why write captions?**
Whatever you *describe* in the caption (green grass, sunny afternoon, blue jacket) gets separated from your trigger word. Whatever is *consistent across photos* and tied to your trigger word becomes what the LoRA learns!

> **Shortcut in LoRA Studio:** On Step 2, click **Auto-Fill Missing Captions** to generate starter `.txt` files for every image, then click each thumbnail to tweak descriptions.

---

## 4. Which Model & Preset Should I Pick?

- **Stable Diffusion 1.5 (512px):** Fastest to train (3–10 minutes), great for practicing the workflow or stylized art.
- **SDXL 1.0 (1024px):** Crisp detail and huge community checkpoint ecosystem. Ideal everyday choice for 12–16 GB GPUs (such as an RTX 5070 Ti).
- **Flux.1 (768–1024px):** Best photorealism and natural language prompt following; uses the most VRAM and takes longer to train.

Start with the **Beginner — Fast & Safe** preset on your first dataset run. Once you confirm your captions and likeness look good, try **Balanced** for stronger detail.

---

## 5. Reading the Live Loss Curve & Troubleshooting

During Step 4, watch the **Training Loss** chart:
- **Healthy run:** Loss bounces slightly from step to step but steadily trends downward over time.
- **Underfit** *(generated images barely resemble your subject)*:
  - Switch from **Beginner** to **Balanced** preset, or increase **Epochs** slightly (e.g. from 8 to 12).
  - Double-check that your Trigger Word is included in your captions AND in your generation prompt.
- **Overfit** *(generated images look deep-fried, overly contrasty, or ignore your prompt and copy training photos)*:
  - Test an **earlier checkpoint** saved in your output folder (e.g., `checkpoint_epoch_04`).
  - Lower the **Learning Rate** (e.g. cut it in half from `1e-4` to `5e-5`) or reduce **Epochs**.
- **Out of GPU Memory (OOM):**
  - Close heavy GPU apps (games, video editors, local LLMs, browser tabs with hardware acceleration).
  - Verify **Gradient Checkpointing** is ON and **Batch Size** is `1`.
  - Switch to the **Beginner** preset or lower Resolution (e.g. `768` on Flux).
