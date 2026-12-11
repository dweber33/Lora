"""Tests for guided model specs, preset matrix, and VRAM fit evaluation."""

from lora_studio.core.presets import (
    MODEL_SPECS,
    PRESET_SPECS,
    ModelFamily,
    QualityPreset,
    evaluate_vram_fit,
    get_preset_params,
)


def test_every_model_and_preset_combination_is_defined():
    for model in ModelFamily:
        assert model in MODEL_SPECS
        for preset in QualityPreset:
            assert preset in PRESET_SPECS
            hp = get_preset_params(model, preset)
            assert hp.lora_rank >= 4
            assert hp.lora_alpha >= 4
            assert 0 < hp.learning_rate < 1e-2
            assert hp.epochs >= 1
            assert hp.resolution in (512, 768, 1024)
            assert hp.estimated_vram_gb > 0


def test_quality_tiers_scale_rank_monotonically():
    for model in ModelFamily:
        beg = get_preset_params(model, QualityPreset.BEGINNER)
        bal = get_preset_params(model, QualityPreset.BALANCED)
        hq = get_preset_params(model, QualityPreset.HIGH_QUALITY)
        assert beg.lora_rank < bal.lora_rank < hq.lora_rank


def test_vram_fit_categories():
    assert evaluate_vram_fit(16.0, 10.5)[0] == "great"
    assert evaluate_vram_fit(16.0, 15.0)[0] == "tight"
    assert evaluate_vram_fit(8.0, 13.5)[0] == "too_low"
    assert evaluate_vram_fit(None, 10.0)[0] == "unknown"
