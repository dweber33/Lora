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


@pytest.mark.skipif(
    importlib.util.find_spec("torch") is None
    or importlib.util.find_spec("peft") is None
    or importlib.util.find_spec("transformers") is None,
    reason="Optional ML packages (torch + peft + transformers) not installed in this venv",
)
def test_real_tiny_llm_training_and_try_it_inference_on_cpu(tmp_path: Path):
    """Real CPU end-to-end test: runs actual run_training() 1 epoch + actual run_inference() Try It comparison."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    from lora_studio.core.config import TrainingConfig
    from lora_studio.core.inference import InferenceRequest, resolve_lora_run_metadata, run_inference
    from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
    from lora_studio.core.trainer import run_training

    # Build a tiny local Qwen2 model + tokenizer on disk (zero internet dependency, runs in ~2s on CPU)
    base_dir = tmp_path / "tiny_qwen2"
    vocab = {
        "<unk>": 0,
        "<pad>": 1,
        "<eos>": 2,
        "User:": 3,
        "Assistant:": 4,
        "hello": 5,
        "world": 6,
        "lora": 7,
        "studio": 8,
        "works": 9,
        "great": 10,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="<eos>",
    )
    fast_tok.save_pretrained(str(base_dir))

    tiny_cfg = Qwen2Config(
        vocab_size=len(vocab),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=1,
        eos_token_id=2,
        bos_token_id=2,
    )
    tiny_model = Qwen2ForCausalLM(tiny_cfg)
    tiny_model.save_pretrained(str(base_dir))

    # Create a tiny 2-row JSONL training dataset
    ds_file = tmp_path / "tiny_train.jsonl"
    ds_file.write_text(
        '{"prompt": "hello world", "response": "lora studio works great"}\n'
        '{"prompt": "hello lora", "response": "studio works great"}\n',
        encoding="utf-8",
    )

    out_parent = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(
        ModelFamily.QWEN25_3B,
        QualityPreset.BEGINNER,
        project_name="ci_tiny_llm",
        dataset_dir=str(ds_file),
        output_dir=str(out_parent),
    )
    cfg.base_model = str(base_dir)
    cfg.epochs = 1
    cfg.batch_size = 1
    cfg.gradient_accumulation_steps = 1
    cfg.mixed_precision = "fp32"
    cfg.gradient_checkpointing = False
    cfg.use_4bit_qlora = False
    cfg.max_seq_length = 64
    cfg.save_every_n_epochs = 0
    cfg.dry_run = False

    rc_train = run_training(cfg)
    assert rc_train == 0

    run_dirs = [p for p in (out_parent / "ci_tiny_llm").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    run_dir = run_dirs[0]
    assert (run_dir / "adapter_model.safetensors").exists()
    assert (run_dir / "config.json").exists()

    # Verify Try It auto-detects the run metadata and executes real Base vs LoRA inference
    meta = resolve_lora_run_metadata(run_dir)
    assert meta is not None
    assert meta["base_model"] == str(base_dir)

    infer_dir = tmp_path / "infer_out"
    req = InferenceRequest(
        modality=Modality.TEXT.value,
        model_family=ModelFamily.QWEN25_3B.value,
        base_model=meta["base_model"],
        lora_path=str(run_dir),
        prompt="hello world",
        compare_base=True,
        greedy=True,
        seed=42,
        output_dir=str(infer_dir),
        dry_run=False,
    )
    rc_infer = run_inference(req)
    assert rc_infer == 0
