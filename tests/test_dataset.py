"""Tests for dataset scanning, EXIF portrait orientation, captions, and trigger word helpers."""

from pathlib import Path

from PIL import Image

from lora_studio.core.dataset import (
    auto_generate_starter_captions,
    prepend_trigger_word,
    read_caption,
    scan_dataset,
    write_caption,
)


def _create_sample_images(folder: Path, count: int = 6, size: tuple[int, int] = (1024, 1024)) -> None:
    for i in range(count):
        img = Image.new("RGB", size, color=(20 * i % 255, 80, 160))
        img.save(folder / f"golden_dog_{i:02d}.png")


def test_scan_and_auto_caption(tmp_path: Path):
    _create_sample_images(tmp_path, count=6)

    summary = scan_dataset(tmp_path, target_resolution=1024, trigger_word="ohwx_dog")
    assert summary.image_count == 6
    assert summary.captioned_count == 0
    assert summary.missing_caption_count == 6

    created = auto_generate_starter_captions(tmp_path, trigger_word="ohwx_dog")
    assert created == 6

    after = scan_dataset(tmp_path, target_resolution=1024, trigger_word="ohwx_dog")
    assert after.captioned_count == 6
    assert after.overall_status == "ok"
    assert "ohwx_dog" in read_caption(tmp_path / "golden_dog_00.png")


def test_scan_respects_exif_portrait_rotation(tmp_path: Path):
    # Raw pixels are 400x200 landscape, but EXIF Orientation=6 (90° CW) makes it a 200x400 portrait photo
    img = Image.new("RGB", (400, 200), color=(100, 140, 200))
    exif = img.getexif()
    exif[274] = 6  # Orientation = Rotate 90 CW
    img.save(tmp_path / "phone_portrait.jpg", exif=exif)

    summary = scan_dataset(tmp_path, target_resolution=256)
    assert summary.image_count == 1
    assert summary.items[0].width == 200
    assert summary.items[0].height == 400


def test_prepend_trigger_word_is_idempotent(tmp_path: Path):
    _create_sample_images(tmp_path, count=3)
    write_caption(tmp_path / "golden_dog_00.png", "sitting on grass")
    write_caption(tmp_path / "golden_dog_01.png", "ohwx_dog, running on beach")

    updated = prepend_trigger_word(tmp_path, "ohwx_dog")
    assert updated == 2
    assert read_caption(tmp_path / "golden_dog_00.png") == "ohwx_dog, sitting on grass"
    assert read_caption(tmp_path / "golden_dog_02.png") == "ohwx_dog"
    assert prepend_trigger_word(tmp_path, "ohwx_dog") == 0
