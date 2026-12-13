"""Crash-safe atomic file writing helpers (.tmp + fsync + os.replace + optional .bak)."""

from __future__ import annotations

import json
import os
import shutil
import threading
import wave
from pathlib import Path
from typing import Any


def _temp_sibling(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp.{os.getpid()}.{threading.get_ident()}")


def backup_path_for(path: Path) -> Path:
    """Return the companion `.bak` path for a JSON or text file."""
    return path.with_name(f"{path.name}.bak")


def atomic_write_bytes(
    path: str | Path,
    data: bytes,
    *,
    keep_backup: bool = False,
) -> Path:
    """Write raw bytes via a temp file, fsync, optional `.bak` snapshot, and atomic `os.replace`."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_sibling(target)
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        if keep_backup and target.is_file():
            try:
                shutil.copy2(target, backup_path_for(target))
            except OSError:
                pass
        os.replace(tmp, target)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return target


def atomic_write_text(
    path: str | Path,
    text: str,
    *,
    encoding: str = "utf-8",
    keep_backup: bool = False,
) -> Path:
    """Write UTF-8 text atomically via `.tmp` + `fsync` + `os.replace` (with optional `.bak`)."""
    return atomic_write_bytes(path, text.encode(encoding), keep_backup=keep_backup)


def atomic_write_json(
    path: str | Path,
    payload: Any,
    *,
    indent: int = 2,
    keep_backup: bool = True,
) -> Path:
    """Write JSON atomically via `.tmp` + `fsync` + `os.replace`, keeping one `.bak` copy by default."""
    return atomic_write_text(
        path,
        json.dumps(payload, indent=indent),
        encoding="utf-8",
        keep_backup=keep_backup,
    )


def atomic_write_wav_pcm16(
    path: str | Path,
    pcm16_bytes: bytes,
    *,
    channels: int = 1,
    sample_rate: int = 16000,
    keep_backup: bool = False,
) -> Path:
    """Write a complete 16-bit PCM WAV via `.tmp` + `fsync` + `os.replace` so crashes never corrupt audio."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = _temp_sibling(target)
    try:
        with open(tmp, "wb") as fh:
            with wave.open(fh, "wb") as wf:
                wf.setnchannels(int(channels))
                wf.setsampwidth(2)
                wf.setframerate(int(sample_rate))
                wf.writeframes(pcm16_bytes)
            fh.flush()
            os.fsync(fh.fileno())
        if keep_backup and target.is_file():
            try:
                shutil.copy2(target, backup_path_for(target))
            except OSError:
                pass
        os.replace(tmp, target)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return target
