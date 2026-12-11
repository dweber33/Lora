"""Tests for TrainingConfig serialization, presets, step estimation, and validation."""

from pathlib import Path

from lora_studio.core.config import FIELD_EXPLANATIONS, TrainingConfig
from lora_studio.core.presets import ModelFamily, QualityPreset


def test_config_roundtrip_json(tmp_path: Path):
    cfg = TrainingConfig.from_preset(
        ModelFamily.FLUX,
        QualityPreset.BALANCED,
        project_name="studio_cat",
        trigger_word="ohwx_cat",
        dataset_dir=str(tmp_path),
        output_dir=str(tmp_path / "out"),
    )
    saved = cfg.save_json(tmp_path / "profile.json")
    loaded = TrainingConfig.load_json(saved)
    assert loaded.to_dict() == cfg.to_dict()


def test_apply_preset_updates_hyperparams():
    cfg = TrainingConfig.from_preset(ModelFamily.SD15, QualityPreset.BEGINNER)
    assert cfg.resolution == 512
    assert cfg.lora_rank == 8

    cfg.apply_preset(ModelFamily.SDXL, QualityPreset.HIGH_QUALITY)
    assert cfg.model_family == ModelFamily.SDXL.value
    assert cfg.resolution == 1024
    assert cfg.lora_rank == 32
    assert "xl" in cfg.base_model.lower()


def test_validation_catches_missing_dataset_and_bad_values(tmp_path: Path):
    cfg = TrainingConfig(project_name="", dataset_dir="", resolution=500, learning_rate=0.5, epochs=0)
    issues = cfg.validate()
    error_fields = {i.field for i in issues if i.level == "error"}
    assert {"project_name", "dataset_dir", "resolution", "learning_rate", "epochs"} <= error_fields


def test_estimate_total_steps():
    cfg = TrainingConfig(epochs=10, batch_size=1, gradient_accumulation_steps=2)
    assert cfg.estimate_total_steps(20) == 100
    assert cfg.estimate_total_steps(0) == 0


def test_plain_english_explanations_exist_for_key_fields():
    for key in ("project_name", "trigger_word", "lora_rank", "learning_rate", "epochs", "gradient_checkpointing"):
        assert key in FIELD_EXPLANATIONS
        assert len(FIELD_EXPLANATIONS[key].plain_english) > 20
