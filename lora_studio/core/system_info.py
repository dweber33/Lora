"""Hardware, GPU VRAM, and multi-modal ML dependency inspection utilities."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import psutil

from lora_studio.core.presets import Modality


def detect_hf_token() -> Optional[str]:
    """Detect a Hugging Face token from env, huggingface_hub.get_token(), or standard cache file."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    try:
        import huggingface_hub  # type: ignore

        tok = huggingface_hub.get_token()
        if tok and tok.strip():
            return tok.strip()
    except Exception:
        pass
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.exists():
        try:
            tok = token_file.read_text(encoding="utf-8").strip()
            if tok:
                return tok
        except OSError:
            pass
    return None


def save_hf_token(token: str) -> Path:
    """Persist a Hugging Face token to the standard HF CLI cache location (never inside config.json)."""
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text(token.strip(), encoding="utf-8")
    return token_file


def validate_hf_token_format(token: str) -> Tuple[bool, str]:
    """Quick local check catching common beginner mistakes (blank, token nickname instead of hf_... secret)."""
    cleaned = (token or "").strip()
    if not cleaned:
        return False, "No token entered yet. Paste your Hugging Face Read token (starts with 'hf_')."
    if " " in cleaned or "\n" in cleaned:
        return False, "Token contains spaces — copy only the single secret string starting with 'hf_'."
    if not cleaned.startswith("hf_"):
        return (
            False,
            "That doesn't look like a Hugging Face token (tokens always start with 'hf_'). "
            "Make sure you copied the secret token after clicking 'Create token', not the token name.",
        )
    if len(cleaned) < 20:
        return False, "That token looks too short — make sure you copied the full 'hf_...' string."
    return True, "Token format looks valid."


def verify_hf_token(token: str, model_repo: str = "") -> Dict[str, Any]:
    """Verify a Hugging Face token online and (if gated model_repo given) check repository license access."""
    cleaned = (token or "").strip() or (detect_hf_token() or "")
    ok_fmt, fmt_msg = validate_hf_token_format(cleaned)
    if not ok_fmt:
        return {"ok": False, "username": "", "repo_access": None, "needs_license": False, "message": fmt_msg}

    username = ""
    try:
        req = urllib.request.Request(
            "https://huggingface.co/api/whoami-v2",
            headers={"Authorization": f"Bearer {cleaned}", "User-Agent": "LoRA-Studio"},
        )
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            username = str(data.get("name") or data.get("fullname") or "authenticated user")
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            return {
                "ok": False,
                "username": "",
                "repo_access": None,
                "needs_license": False,
                "message": "Hugging Face rejected this token. Double-check you copied the full 'hf_...' secret from a Read token.",
            }
        return {
            "ok": False,
            "username": "",
            "repo_access": None,
            "needs_license": False,
            "message": f"Could not verify token right now (HTTP {exc.code}).",
        }
    except Exception as exc:
        return {
            "ok": False,
            "username": "",
            "repo_access": None,
            "needs_license": False,
            "message": f"Network error while contacting Hugging Face: {exc}",
        }

    repo = (model_repo or "").strip()
    if repo and "/" in repo and not Path(repo).exists():
        try:
            # Checking access to config/model_index file reliably tests gated repo license acceptance
            check_url = f"https://huggingface.co/{repo}/resolve/main/model_index.json"
            req_m = urllib.request.Request(
                check_url,
                method="HEAD",
                headers={"Authorization": f"Bearer {cleaned}", "User-Agent": "LoRA-Studio"},
            )
            with urllib.request.urlopen(req_m, timeout=8):
                return {
                    "ok": True,
                    "username": username,
                    "repo_access": True,
                    "needs_license": False,
                    "message": f"✓ Connected as @{username} — access to {repo} is confirmed!",
                }
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                # Non-diffusers repo (e.g. Llama 3.2) uses config.json instead of model_index.json
                try:
                    req_c = urllib.request.Request(
                        f"https://huggingface.co/{repo}/resolve/main/config.json",
                        method="HEAD",
                        headers={"Authorization": f"Bearer {cleaned}", "User-Agent": "LoRA-Studio"},
                    )
                    with urllib.request.urlopen(req_c, timeout=8):
                        return {
                            "ok": True,
                            "username": username,
                            "repo_access": True,
                            "needs_license": False,
                            "message": f"✓ Connected as @{username} — access to {repo} is confirmed!",
                        }
                except urllib.error.HTTPError as exc2:
                    if exc2.code in (401, 403):
                        return {
                            "ok": True,
                            "username": username,
                            "repo_access": False,
                            "needs_license": True,
                            "message": (
                                f"✓ Token valid (@{username}), but you still need to accept the license on "
                                f"huggingface.co/{repo} (click 'Agree and access repository')."
                            ),
                        }
                except Exception:
                    pass
            elif exc.code in (401, 403):
                return {
                    "ok": True,
                    "username": username,
                    "repo_access": False,
                    "needs_license": True,
                    "message": (
                        f"✓ Token valid (@{username}), but you still need to accept the license on "
                        f"huggingface.co/{repo} (click 'Agree and access repository')."
                    ),
                }
        except Exception:
            pass

    return {
        "ok": True,
        "username": username,
        "repo_access": None,
        "needs_license": False,
        "message": f"✓ Connected to Hugging Face as @{username}!",
    }


@dataclass
class GpuInfo:
    available: bool = False
    name: str = "No NVIDIA GPU detected"
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    utilization_pct: int = 0
    temperature_c: int = 0
    driver_version: str = ""

    @property
    def vram_total_gb(self) -> float:
        return self.vram_total_mb / 1024.0 if self.vram_total_mb else 0.0

    @property
    def vram_used_gb(self) -> float:
        return self.vram_used_mb / 1024.0 if self.vram_used_mb else 0.0

    @property
    def vram_pct(self) -> int:
        if self.vram_total_mb <= 0:
            return 0
        return min(100, int(round((self.vram_used_mb / self.vram_total_mb) * 100)))


@dataclass
class EnvironmentStatus:
    python_version: str
    os_name: str
    ram_total_gb: float
    disk_free_gb: float
    gpu: GpuInfo
    packages: Dict[str, Optional[str]] = field(default_factory=dict)
    cuda_torch_ready: bool = False

    def missing_packages_for(
        self,
        modality: Modality,
        require_qlora: bool = False,
        require_snac: bool = False,
        require_voxcpm: bool = False,
    ) -> List[str]:
        required = ["torch", "peft", "transformers", "accelerate", "safetensors"]
        if modality == Modality.IMAGE:
            required.extend(["torchvision", "diffusers"])
        if require_qlora:
            required.append("bitsandbytes")
        if require_snac:
            required.append("snac")
        if require_voxcpm:
            required.append("voxcpm")
        return [pkg for pkg in required if self.packages.get(pkg) is None]

    def ready_for_modality(
        self,
        modality: Modality,
        require_qlora: bool = False,
        require_snac: bool = False,
        require_voxcpm: bool = False,
    ) -> bool:
        return (
            len(
                self.missing_packages_for(
                    modality,
                    require_qlora=require_qlora,
                    require_snac=require_snac,
                    require_voxcpm=require_voxcpm,
                )
            )
            == 0
        )

    @property
    def ml_packages_installed(self) -> bool:
        return self.ready_for_modality(Modality.IMAGE)


def query_gpu_info() -> GpuInfo:
    """Query live NVIDIA GPU stats via nvidia-smi without importing PyTorch."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return GpuInfo()

    try:
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        result = subprocess.run(
            [
                smi,
                "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=creationflags,
            check=False,
        )
        if result.returncode != 0 or not result.stdout.strip():
            return GpuInfo()

        first_line = result.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 6:
            return GpuInfo()

        def _safe_int(val: str) -> int:
            try:
                return int(float(val))
            except ValueError:
                return 0

        return GpuInfo(
            available=True,
            name=parts[0],
            vram_total_mb=_safe_int(parts[1]),
            vram_used_mb=_safe_int(parts[2]),
            utilization_pct=_safe_int(parts[3]),
            temperature_c=_safe_int(parts[4]),
            driver_version=parts[5],
        )
    except Exception:
        return GpuInfo()


def get_package_version(name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def inspect_environment(check_path: Path | None = None, gpu_override: GpuInfo | None = None) -> EnvironmentStatus:
    """Inspect Python, GPU, RAM, disk space, and multi-modal ML package readiness."""
    target = check_path or Path.cwd()
    ram_total_gb = psutil.virtual_memory().total / (1024**3)
    try:
        disk_free_gb = shutil.disk_usage(target).free / (1024**3)
    except Exception:
        disk_free_gb = 0.0

    tracked = [
        "PySide6",
        "Pillow",
        "torch",
        "torchvision",
        "torchaudio",
        "diffusers",
        "peft",
        "transformers",
        "accelerate",
        "safetensors",
        "soundfile",
        "bitsandbytes",
        "speechbrain",
        "snac",
        "voxcpm",
    ]
    packages = {pkg: get_package_version(pkg) for pkg in tracked}
    torch_ver = packages.get("torch") or ""
    cuda_torch_ready = "+cu" in torch_ver

    return EnvironmentStatus(
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        os_name=f"{platform.system()} {platform.release()}",
        ram_total_gb=ram_total_gb,
        disk_free_gb=disk_free_gb,
        gpu=gpu_override if gpu_override is not None else query_gpu_info(),
        packages=packages,
        cuda_torch_ready=cuda_torch_ready,
    )
