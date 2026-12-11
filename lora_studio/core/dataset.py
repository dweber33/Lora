"""Dataset scanning, caption editing, trigger-word helpers, and readiness checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from PIL import Image

SUPPORTED_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


@dataclass
class DatasetItem:
    image_path: Path
    caption_path: Path
    caption: str
    width: int
    height: int
    file_size_bytes: int

    @property
    def filename(self) -> str:
        return self.image_path.name

    @property
    def has_caption(self) -> bool:
        return bool(self.caption.strip())


@dataclass
class HealthCheck:
    status: str  # "ok" | "warn" | "error"
    title: str
    detail: str


@dataclass
class DatasetSummary:
    folder: Path | None
    items: List[DatasetItem] = field(default_factory=list)
    checks: List[HealthCheck] = field(default_factory=list)

    @property
    def image_count(self) -> int:
        return len(self.items)

    @property
    def captioned_count(self) -> int:
        return sum(1 for item in self.items if item.has_caption)

    @property
    def missing_caption_count(self) -> int:
        return self.image_count - self.captioned_count

    @property
    def overall_status(self) -> str:
        if any(c.status == "error" for c in self.checks):
            return "error"
        if any(c.status == "warn" for c in self.checks):
            return "warn"
        return "ok"


def caption_path_for(image_path: Path) -> Path:
    return image_path.with_suffix(".txt")


def read_caption(image_path: Path) -> str:
    txt = caption_path_for(image_path)
    if txt.exists():
        return txt.read_text(encoding="utf-8", errors="replace").strip()
    return ""


def write_caption(image_path: Path, caption: str) -> Path:
    txt = caption_path_for(image_path)
    txt.write_text(caption.strip(), encoding="utf-8")
    return txt


def _read_oriented_size(im: Image.Image) -> tuple[int, int]:
    """Read upright (width, height) from image header + EXIF Orientation tag without decoding pixels."""
    width, height = im.size
    try:
        orientation = im.getexif().get(0x0112, 1)
    except Exception:
        orientation = 1
    if orientation in (5, 6, 7, 8):
        return height, width
    return width, height


def compute_dataset_checks(
    items: List[DatasetItem],
    target_resolution: int = 1024,
    trigger_word: str = "",
    unreadable: int = 0,
) -> List[HealthCheck]:
    """Compute beginner-friendly dataset health checks in memory (zero disk I/O)."""
    checks: List[HealthCheck] = []
    if not items:
        checks.append(
            HealthCheck(
                status="error",
                title="No readable images found",
                detail="Supported formats: PNG, JPG, JPEG, WebP, BMP.",
            )
        )
        return checks

    count = len(items)
    low_res = sum(1 for i in items if min(i.width, i.height) < target_resolution // 2)

    if count < 5:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"Small dataset ({count} images)",
                detail="LoRAs usually learn best with 10-30 varied images. Fewer than 5 may overfit quickly.",
            )
        )
    elif count <= 100:
        checks.append(
            HealthCheck(
                status="ok",
                title=f"Great dataset size ({count} images)",
                detail="Right in the sweet spot for clean, flexible LoRA training.",
            )
        )
    else:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"Large dataset ({count} images)",
                detail="Training will take longer. Consider lowering epochs so the total step count stays balanced.",
            )
        )

    if unreadable > 0:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{unreadable} corrupted/unreadable file(s) skipped",
                detail="Remove or re-save broken image files in this folder.",
            )
        )

    if low_res > 0:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{low_res} low-resolution image(s)",
                detail=f"Some images are smaller than {target_resolution // 2}px on one side and may look soft when upscaled.",
            )
        )
    else:
        checks.append(
            HealthCheck(
                status="ok",
                title="Image resolutions look sharp",
                detail=f"All images are large enough for {target_resolution}px training.",
            )
        )

    missing_caps = sum(1 for i in items if not i.has_caption)
    if missing_caps == 0:
        checks.append(
            HealthCheck(
                status="ok",
                title="Every image has a caption",
                detail="Matched .txt caption files are ready for training.",
            )
        )
    elif missing_caps == count:
        checks.append(
            HealthCheck(
                status="warn",
                title="No caption files (.txt) yet",
                detail="Use 'Auto-Fill Missing Captions' below to create captions with your trigger word in one click.",
            )
        )
    else:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{missing_caps} of {count} image(s) missing captions",
                detail="Uncaptioned images will fall back to your trigger word alone. Filling them in improves results.",
            )
        )

    tw = trigger_word.strip().lower()
    if tw:
        with_tw = sum(1 for i in items if tw in i.caption.lower())
        if with_tw == count:
            checks.append(
                HealthCheck(
                    status="ok",
                    title=f"Trigger word '{trigger_word}' present in all captions",
                    detail="This helps the model cleanly associate your trigger word with your subject.",
                )
            )
        elif with_tw == 0:
            checks.append(
                HealthCheck(
                    status="warn",
                    title=f"Trigger word '{trigger_word}' not found in captions",
                    detail="Click 'Prepend Trigger Word to All' so the model learns to respond to your keyword.",
                )
            )
        else:
            checks.append(
                HealthCheck(
                    status="warn",
                    title=f"Trigger word in {with_tw}/{count} captions",
                    detail="Consider including your trigger word consistently across images featuring your subject.",
                )
            )

    return checks


def scan_dataset(
    folder: str | Path,
    target_resolution: int = 1024,
    trigger_word: str = "",
) -> DatasetSummary:
    """Fast header-only folder scan (reads EXIF orientation tag without decoding full pixels)."""
    if not folder:
        return DatasetSummary(
            folder=None,
            items=[],
            checks=[
                HealthCheck(
                    status="error",
                    title="No dataset folder selected",
                    detail="Choose or drop a folder containing 10-30 images of your subject or style.",
                )
            ],
        )

    root = Path(folder)
    if not root.exists() or not root.is_dir():
        return DatasetSummary(
            folder=root,
            items=[],
            checks=[
                HealthCheck(
                    status="error",
                    title="Folder not found",
                    detail=f"The path '{root}' does not exist.",
                )
            ],
        )

    image_paths = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
    )

    items: List[DatasetItem] = []
    unreadable = 0
    for img_path in image_paths:
        try:
            with Image.open(img_path) as im:
                width, height = _read_oriented_size(im)
        except Exception:
            unreadable += 1
            continue

        cap = read_caption(img_path)
        items.append(
            DatasetItem(
                image_path=img_path,
                caption_path=caption_path_for(img_path),
                caption=cap,
                width=width,
                height=height,
                file_size_bytes=img_path.stat().st_size,
            )
        )

    checks = compute_dataset_checks(
        items,
        target_resolution=target_resolution,
        trigger_word=trigger_word,
        unreadable=unreadable,
    )
    return DatasetSummary(folder=root, items=items, checks=checks)


def _clean_filename_to_phrase(stem: str) -> str:
    """Turn 'golden_retriever_01' into 'golden retriever' for starter captions."""
    cleaned = re.sub(r"[_\-]+", " ", stem)
    cleaned = re.sub(r"\b\d+\b", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def auto_generate_starter_captions(
    folder: str | Path,
    trigger_word: str = "",
    subject_description: str = "",
    overwrite_existing: bool = False,
) -> int:
    """Create clean starter .txt captions for images in a folder. Returns count written."""
    summary = scan_dataset(folder)
    written = 0
    tw = trigger_word.strip()
    desc = subject_description.strip()

    for item in summary.items:
        if item.has_caption and not overwrite_existing:
            continue

        parts: List[str] = []
        if tw:
            parts.append(tw)
        if desc:
            parts.append(desc)
        else:
            phrase = _clean_filename_to_phrase(item.image_path.stem)
            if phrase and phrase.lower() != tw.lower():
                parts.append(phrase)

        caption = ", ".join(p for p in parts if p) or tw or "photo"
        write_caption(item.image_path, caption)
        written += 1

    return written


def prepend_trigger_word(folder: str | Path, trigger_word: str) -> int:
    """Ensure every caption in the folder starts with the trigger word. Returns count updated."""
    tw = trigger_word.strip()
    if not tw:
        return 0

    summary = scan_dataset(folder)
    updated = 0
    for item in summary.items:
        existing = item.caption.strip()
        if tw.lower() in existing.lower():
            continue
        new_caption = f"{tw}, {existing}" if existing else tw
        write_caption(item.image_path, new_caption)
        updated += 1
    return updated
