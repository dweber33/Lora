"""Tests for TrainingConfig serialization, presets, step estimation, and full numeric validation."""

from pathlib import Path

from lora_studio.core.config import FIELD_EXPLANATIONS, TrainingConfig, default_output_dir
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
    cfg.sample_prompts = ["ohwx_cat portrait in warm studio light"]
    saved = cfg.save_json(tmp_path / "profile.json")
    loaded = TrainingConfig.load_json(saved)
    assert loaded.to_dict() == cfg.to_dict()


def test_apply_preset_updates_hyperparams():
    cfg = TrainingConfig.from_preset(ModelFamily.SD15, QualityPreset.BEGINNER)
    assert cfg.resolution == 512
    assert cfg.lora_rank == 8
    assert cfg.mixed_precision == "bf16"

    cfg.apply_preset(ModelFamily.SDXL, QualityPreset.HIGH_QUALITY)
    assert cfg.model_family == ModelFamily.SDXL.value
    assert cfg.resolution == 1024
    assert cfg.lora_rank == 32
    assert "xl" in cfg.base_model.lower()


def test_validation_catches_all_numeric_and_missing_fields():
    cfg = TrainingConfig(
        project_name="",
        dataset_dir="",
        resolution=500,
        learning_rate=0.5,
        epochs=0,
        batch_size=0,
        gradient_accumulation_steps=0,
        lora_alpha=0,
        save_every_n_epochs=-1,
    )
    issues = cfg.validate()
    error_fields = {i.field for i in issues if i.level == "error"}
    assert {
        "project_name",
        "dataset_dir",
        "resolution",
        "learning_rate",
        "epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "lora_alpha",
        "save_every_n_epochs",
    } <= error_fields


def test_voice_max_audio_seconds_validation(tmp_path: Path):
    cfg = TrainingConfig.from_preset(ModelFamily.WHISPER_SMALL, QualityPreset.BEGINNER, dataset_dir=str(tmp_path))
    cfg.max_audio_seconds = 0
    error_fields = {i.field for i in cfg.validate(item_count=5) if i.level == "error"}
    assert "max_audio_seconds" in error_fields


def test_default_output_dir_is_cwd_independent(monkeypatch, tmp_path: Path):
    first = default_output_dir()
    monkeypatch.chdir(tmp_path)
    second = default_output_dir()
    assert first == second


def test_estimate_total_steps():
    cfg = TrainingConfig(epochs=10, batch_size=1, gradient_accumulation_steps=2)
    assert cfg.estimate_total_steps(20) == 100
    assert cfg.estimate_total_steps(0) == 0


def test_plain_english_explanations_exist_for_key_fields():
    for key in (
        "project_name",
        "trigger_word",
        "lora_rank",
        "learning_rate",
        "epochs",
        "gradient_checkpointing",
        "hf_token",
        "sample_prompts",
    ):
        assert key in FIELD_EXPLANATIONS
        assert len(FIELD_EXPLANATIONS[key].plain_english) > 20
