"""Single source of truth for ML training engine packages (tested version ranges)."""

from __future__ import annotations

from typing import List

CUDA_TORCH_INDEX_URL = "https://download.pytorch.org/whl/cu130"

TORCH_PACKAGES: List[str] = [
    "torch>=2.4.0,<3.0.0",
    "torchvision>=0.19.0,<1.0.0",
    "torchaudio>=2.4.0,<3.0.0",
]

ML_CORE_PACKAGES: List[str] = [
    "diffusers>=0.32.0,<0.36.0",
    "peft>=0.13.0,<0.18.0",
    "transformers>=4.48.0,<5.0.0",
    "accelerate>=1.0.0,<2.0.0",
    "safetensors>=0.4.5,<1.0.0",
    "soundfile>=0.12.1,<1.0.0",
    "scipy>=1.11.0,<2.0.0",
    "bitsandbytes>=0.44.0,<1.0.0",
    "speechbrain>=1.0.0,<2.0.0",
]
