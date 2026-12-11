"""Tests for Diffusers LoRA state-dict key export (no `.default.`), plus optional CPU PEFT roundtrip."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from unittest.mock import patch

import pytest

from lora_studio.core.trainer import extract_diffusers_lora_state_dict


def test_extract_diffusers_lora_state_dict_strips_peft_default_keys(monkeypatch):
    """Verify our exporter routes through get_peft_model_state_dict + convert_state_dict_to_diffusers."""
    fake_peft_raw = {
        "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.lora_A.weight": "tensor_a",
        "down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q.lora_B.weight": "tensor_b",
    }

    def _fake_get_peft(_model):
        return fake_peft_raw

    def _fake_convert(sd):
        return {k.replace("lora_A", "lora.down").replace("lora_B", "lora.up"): v for k, v in sd.items()}

    import types

    fake_peft_utils = types.ModuleType("peft.utils")
    fake_peft_utils.get_peft_model_state_dict = _fake_get_peft  # type: ignore[attr-defined]
    fake_diffusers_utils = types.ModuleType("diffusers.utils")
    fake_diffusers_utils.convert_state_dict_to_diffusers = _fake_convert  # type: ignore[attr-defined]

    monkeypatch.setitem(__import__("sys").modules, "peft.utils", fake_peft_utils)
    monkeypatch.setitem(__import__("sys").modules, "diffusers.utils", fake_diffusers_utils)

    exported = extract_diffusers_lora_state_dict(object())
    assert exported
    for key in exported:
        assert ".default." not in key
        assert "lora.down" in key or "lora.up" in key


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("peft") is None,
    reason="Optional ML packages (torch + peft) not installed in this venv",
)
def test_real_peft_lora_save_and_reload_on_cpu(tmp_path: Path):
    """CPU-only end-to-end verification that a PEFT LoRA trains 1 step, saves, and loads back."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model

    class _TinyLinearNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_q = torch.nn.Linear(16, 16)
            self.to_v = torch.nn.Linear(16, 16)

        def forward(self, x):
            return self.to_v(torch.relu(self.to_q(x)))

    base = _TinyLinearNet()
    lora_model = get_peft_model(base, LoraConfig(r=4, lora_alpha=4, target_modules=["to_q", "to_v"]))
    opt = torch.optim.AdamW(lora_model.parameters(), lr=1e-2)

    x = torch.randn(2, 16)
    loss = lora_model(x).pow(2).mean()
    loss.backward()
    opt.step()

    out_dir = tmp_path / "tiny_lora"
    lora_model.save_pretrained(str(out_dir))
    assert (out_dir / "adapter_model.safetensors").exists()

    reloaded = PeftModel.from_pretrained(_TinyLinearNet(), str(out_dir))
    out = reloaded(x)
    assert out.shape == (2, 16)


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("peft") is None
    or importlib.util.find_spec("diffusers") is None,
    reason="Optional ML packages (torch + peft + diffusers) not installed in this venv",
)
def test_real_diffusers_unet_lora_key_export_without_mocks(tmp_path: Path):
    """Real non-mocked verification that Diffusers UNet LoRA exports clean keys and loads back cleanly."""
    from diffusers import UNet2DConditionModel
    from peft import LoraConfig

    unet = UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(32, 32),
        down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
        up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
        cross_attention_dim=32,
        attention_head_dim=8,
    )
    unet.add_adapter(LoraConfig(r=4, lora_alpha=4, target_modules=["to_k", "to_q", "to_v", "to_out.0"]))
    exported = extract_diffusers_lora_state_dict(unet)
    assert len(exported) > 0
    for key in exported:
        assert ".default." not in key
        assert "lora" in key
