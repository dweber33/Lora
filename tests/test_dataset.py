"""Tests for dataset scanning, caption creation, trigger word prepending, and health checks."""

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


def test_prepend_trigger_word_is_idempotent(tmp_path: Path):
    _create_sample_images(tmp_path, count=3)
    write_caption(tmp_path / "golden_dog_00.png", "sitting on grass")
    write_caption(tmp_path / "golden_dog_01.png", "ohwx_dog, running on beach")

    updated = prepend_trigger_word(tmp_path, "ohwx_dog")
    assert updated == 2  # 00 and 02 updated; 01 already had it
    assert read_caption(tmp_path / "golden_dog_00.png") == "ohwx_dog, sitting on grass"
    assert read_caption(tmp_path / "golden_dog_02.png") == "ohwx_dog"

    # Running a second time changes nothing
    assert prepend_trigger_word(tmp_path, "ohwx_dog") == 0
