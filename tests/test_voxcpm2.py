"""Unit, PyTorch bridge, dry-run, export, and GUI tests for VoxCPM2 48 kHz Voice LoRA support."""

from __future__ import annotations

import json
import os
from pathlib import Path

from lora_studio.core.concept_library import compute_lora_anatomy, estimate_vram_breakdown
from lora_studio.core.config import TrainingConfig
from lora_studio.core.export_tools import discover_run_checkpoints, export_lora_package
from lora_studio.core.inference import InferenceRequest, run_inference
from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    QualityPreset,
    get_model_spec,
    get_models_for_modality,
    get_preset_params,
    recommend_voice_training_epochs,
)
from lora_studio.core.project_tracker import scan_training_runs
from lora_studio.core.trainer import run_training


def test_voxcpm2_presets_anatomy_vram_and_smart_epochs():
    voice_models = [m.id for m in get_models_for_modality(Modality.VOICE)]
    assert ModelFamily.VOXCPM2 in voice_models

    spec = get_model_spec(ModelFamily.VOXCPM2)
    assert spec.default_repo_id == "openbmb/VoxCPM2"
    assert spec.sample_rate == 48000
    assert spec.requires_hf_token is False

    r_beg = get_preset_params(ModelFamily.VOXCPM2, QualityPreset.BEGINNER)
    r_bal = get_preset_params(ModelFamily.VOXCPM2, QualityPreset.BALANCED)
    r_hq = get_preset_params(ModelFamily.VOXCPM2, QualityPreset.HIGH_QUALITY)
    assert r_beg.lora_rank < r_bal.lora_rank < r_hq.lora_rank
    assert r_bal.sample_rate == 48000

    anatomy = compute_lora_anatomy(ModelFamily.VOXCPM2, r_bal.lora_rank, r_bal.lora_alpha)
    assert anatomy.trainable_params > 0
    assert anatomy.estimated_file_mb > 0

    vb = estimate_vram_breakdown(
        ModelFamily.VOXCPM2,
        QualityPreset.BALANCED,
        use_4bit_qlora=False,
        gradient_checkpointing=True,
        rank=r_bal.lora_rank,
        gpu_vram_gb=16.0,
    )
    assert vb.total_gb <= 16.0
    assert vb.status in ("great", "tight")

    rec_base = recommend_voice_training_epochs(ModelFamily.VOXCPM2, 60, current_epochs=7)
    rec_med = recommend_voice_training_epochs(ModelFamily.VOXCPM2, 200, current_epochs=7)
    rec_pro = recommend_voice_training_epochs(ModelFamily.VOXCPM2, 550, current_epochs=7)
    assert rec_base.recommended_epochs > rec_med.recommended_epochs > rec_pro.recommended_epochs


def test_voxcpm2_bridge_packing_lora_save_load_strength_and_export(tmp_path: Path):
    import torch
    import torch.nn as nn
    from voxcpm.modules.layers.lora import LoRALinear

    from lora_studio.core.voxcpm_bridge import (
        VOXCPM_AUDIO_END_ID,
        VOXCPM_AUDIO_START_ID,
        collate_voxcpm_batch,
        load_voxcpm_lora_config_dict,
        pack_voxcpm_tts_sample,
        resolve_voxcpm_weights_path,
        save_voxcpm_lora_checkpoint,
        set_voxcpm_lora_strength,
    )

    class _TinyAudioVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hop_length = 160
            self.sample_rate = 16000
            self.dummy = nn.Parameter(torch.zeros(1))

        def encode(self, wav: torch.Tensor, sr: int) -> torch.Tensor:
            # wav: [B, 1, T] -> [B, D=8, T_vae = T // hop_length]
            t_vae = max(4, wav.size(-1) // self.hop_length)
            return torch.ones((wav.size(0), 8, t_vae), dtype=torch.float32, device=wav.device)

    vae = _TinyAudioVAE()
    sample1 = pack_voxcpm_tts_sample([11, 12, 13], torch.zeros(3200), vae, patch_size=4, encode_sample_rate=16000)
    sample2 = pack_voxcpm_tts_sample([21, 22], torch.zeros(6400), vae, patch_size=4, encode_sample_rate=16000)
    assert sample1 is not None and sample2 is not None
    # Sequence structure: [text..., 101, 0 * audio_len, 102]
    assert int(sample1["text_tokens"][3].item()) == VOXCPM_AUDIO_START_ID
    assert int(sample1["text_tokens"][-1].item()) == VOXCPM_AUDIO_END_ID
    assert int(sample1["labels"][-2].item()) == 1
    assert int(sample1["loss_mask"].sum().item()) == int(sample1["audio_mask"].sum().item())

    batch = collate_voxcpm_batch([sample1, sample2])
    assert batch["text_tokens"].shape[0] == 2
    assert batch["audio_feats"].shape[0] == 2
    assert batch["audio_feats"].shape[2] == 4
    assert batch["audio_feats"].shape[3] == 8

    # Test real LoRALinear checkpoint save/load, strength scaling, checkpoint discovery, tracker & export
    class _TinyVoxLoRAModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.sample_rate = 48000
            self.proj = LoRALinear(nn.Linear(8, 8), r=4, alpha=8, dropout=0.0)
            with torch.no_grad():
                self.proj.lora_B.fill_(0.5)

    m = _TinyVoxLoRAModel()
    run_dir = tmp_path / "run_voxcpm2_test"
    ckpt_dir = run_dir / "checkpoint_epoch_1"
    cfg = TrainingConfig.from_preset(ModelFamily.VOXCPM2, QualityPreset.BALANCED)
    cfg.project_name = "StudioVox"
    run_dir.mkdir(parents=True)
    cfg.save_json(run_dir / "config.json")
    (run_dir / "training_summary.json").write_text(
        json.dumps({"dry_run": False, "epochs": 2, "final_loss": 0.42, "output_file": str(run_dir)}),
        encoding="utf-8",
    )

    save_voxcpm_lora_checkpoint(m, ckpt_dir, base_model="openbmb/VoxCPM2", r=4, alpha=8)
    w_path = save_voxcpm_lora_checkpoint(m, run_dir, base_model="openbmb/VoxCPM2", r=4, alpha=8)
    assert w_path.name == "lora_weights.safetensors"
    assert resolve_voxcpm_weights_path(run_dir) == w_path

    meta = load_voxcpm_lora_config_dict(run_dir)
    assert meta["architecture"] == "voxcpm2"
    assert meta["lora_config"]["r"] == 4
    assert meta["lora_config"]["alpha"] == 8

    # Strength scaling toggles cleanly between 0.0 (base) and custom strengths
    assert set_voxcpm_lora_strength(m, 0.0) == 1
    assert float(m.proj.scaling.item()) == 0.0
    assert set_voxcpm_lora_strength(m, 0.5) == 1
    assert abs(float(m.proj.scaling.item()) - 1.0) < 1e-5  # base_scaling = 8/4 = 2.0 -> 0.5x = 1.0

    # Checkpoint discovery, project tracker, and export script
    ckpts = discover_run_checkpoints(run_dir)
    assert len(ckpts) == 2
    assert ckpts[0].epoch == 1 and ckpts[0].path == ckpt_dir
    assert ckpts[1].is_final is True and ckpts[1].path == run_dir

    runs = scan_training_runs([tmp_path])
    assert any(r.run_dir == run_dir and r.is_adapter_ready for r in runs)

    exp_dir = tmp_path / "exported_vox"
    exp = export_lora_package(run_dir, exp_dir, config=cfg)
    script_path = Path(exp["primary_output"]) / "use_my_voice.py"
    assert script_path.is_file()
    script_txt = script_path.read_text(encoding="utf-8")
    assert "openbmb/VoxCPM2" in script_txt
    assert "from voxcpm import VoxCPM" in script_txt


def test_voxcpm2_dry_run_training_inference_and_gui_pages(tmp_path: Path):
    import wave

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from lora_studio.ui.pages.settings_page import SettingsPage
    from lora_studio.ui.pages.setup_page import SetupPage
    from lora_studio.ui.pages.test_page import TestLoRAPage

    app = QApplication.instance() or QApplication([])

    # 1. Dry-run voice training with VoxCPM2
    ds_dir = tmp_path / "voice_ds"
    ds_dir.mkdir()
    for i in range(1, 5):
        with wave.open(str(ds_dir / f"clip_{i:03d}.wav"), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(48000)
            wf.writeframes(b"\x00\x00" * 48000)
        (ds_dir / f"clip_{i:03d}.txt").write_text(f"Clean studio sentence number {i}.", encoding="utf-8")

    out_root = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(ModelFamily.VOXCPM2, QualityPreset.BEGINNER)
    cfg.project_name = "VoxDryRun"
    cfg.dataset_dir = str(ds_dir)
    cfg.output_dir = str(out_root)
    cfg.epochs = 2
    cfg.dry_run = True
    assert run_training(cfg) == 0

    # 2. Dry-run 48 kHz Try It inference
    infer_dir = tmp_path / "infer_vox"
    req = InferenceRequest(
        modality=Modality.VOICE.value,
        model_family=ModelFamily.VOXCPM2.value,
        base_model="openbmb/VoxCPM2",
        lora_path=str(out_root),
        prompt="Testing VoxCPM2 48 kHz studio output.",
        output_dir=str(infer_dir),
        compare_base=True,
        lora_strength=0.85,
        dry_run=True,
    )
    assert run_inference(req) == 0
    with wave.open(str(infer_dir / "speech_with_lora.wav"), "rb") as wf:
        assert wf.getframerate() == 48000

    # 3. GUI smoke: SetupPage, SettingsPage (48000 Hz), and TestLoRAPage (VoxCPM2 label + strength slider)
    from lora_studio.core.system_info import GpuInfo

    setup_pg = SetupPage(cfg, GpuInfo(name="NVIDIA GeForce RTX 5070 Ti", vram_total_mb=16384))
    assert ModelFamily.VOXCPM2 in setup_pg._model_cards
    settings_pg = SettingsPage(cfg)
    settings_pg.refresh_from_config()
    assert settings_pg.sample_rate_combo.currentData() == 48000

    test_pg = TestLoRAPage(cfg)
    test_pg.refresh_from_config()
    assert "VoxCPM2 (48 kHz)" in test_pg.page_subtitle.text()
    assert "Zero-Shot" in test_pg.base_voice_hdr.text()
    assert not test_pg.strength_slider.isHidden()

    setup_pg.close()
    settings_pg.close()
    test_pg.close()
    app.processEvents()
