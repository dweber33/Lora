"""End-to-end tests for packaged worker (`python -m lora_studio.worker`), Stop & Save, unique runs, and QLoRA check."""

import struct
import subprocess
import sys
import wave
from pathlib import Path

from PIL import Image

from lora_studio.core.config import TrainingConfig
from lora_studio.core.inference import InferenceRequest
from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    QualityPreset,
    estimate_effective_vram_gb,
    evaluate_vram_fit,
    get_preset_params,
)
from lora_studio.core.text_dataset import create_starter_text_dataset
from lora_studio.core.trainer import (
    _check_ml_imports,
    parse_event_line,
    prepare_whisper_labels,
    resolve_cuda_precision_name,
)
from lora_studio.core.voice_dataset import write_transcript


def _run_worker(cfg_path: Path, cancel_flag: Path | None = None, save_cancel_flag: Path | None = None):
    cmd = [sys.executable, "-u", "-m", "lora_studio.worker", "--config", str(cfg_path)]
    if cancel_flag is not None:
        cmd.extend(["--cancel-flag", str(cancel_flag)])
    if save_cancel_flag is not None:
        cmd.extend(["--save-cancel-flag", str(save_cancel_flag)])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
    events = [parse_event_line(line) for line in proc.stdout.splitlines()]
    return proc, [e for e in events if e is not None]


def test_worker_image_dry_run_creates_unique_run_folders_and_samples(tmp_path: Path):
    ds_dir = tmp_path / "img_dataset"
    ds_dir.mkdir()
    for i in range(5):
        Image.new("RGB", (512, 512), color=(40 * i, 100, 180)).save(ds_dir / f"sample_{i}.png")
        (ds_dir / f"sample_{i}.txt").write_text(f"ohwx_test sample {i}", encoding="utf-8")

    out_dir = tmp_path / "outputs"
    cfg = TrainingConfig.from_preset(
        ModelFamily.SD15,
        QualityPreset.BEGINNER,
        project_name="unit_img_lora",
        trigger_word="ohwx_test",
        dataset_dir=str(ds_dir),
        output_dir=str(out_dir),
    )
    cfg.dry_run = True
    cfg.epochs = 4
    cfg.save_every_n_epochs = 2
    cfg.sample_prompts = ["ohwx_test studio portrait"]
    cfg_path = cfg.save_json(tmp_path / "img_cfg.json")

    proc1, events1 = _run_worker(cfg_path)
    proc2, events2 = _run_worker(cfg_path)
    assert proc1.returncode == 0, proc1.stderr
    assert proc2.returncode == 0, proc2.stderr

    comp1 = next(e for e in events1 if e["event"] == "completed")
    comp2 = next(e for e in events2 if e["event"] == "completed")
    assert comp1["output_dir"] != comp2["output_dir"]  # Separate folder per run!
    assert any(e["event"] == "sample" for e in events1)
    assert (Path(comp1["output_dir"]) / "training_summary.json").exists()


def test_worker_text_and_voice_dry_runs(tmp_path: Path):
    ds_file = create_starter_text_dataset(tmp_path / "text.jsonl")
    out_dir = tmp_path / "outputs"
    tcfg = TrainingConfig.from_preset(
        ModelFamily.QWEN25_3B,
        QualityPreset.BEGINNER,
        project_name="unit_text_lora",
        dataset_dir=str(ds_file),
        output_dir=str(out_dir),
    )
    tcfg.dry_run = True
    proc_t, ev_t = _run_worker(tcfg.save_json(tmp_path / "text_cfg.json"))
    assert proc_t.returncode == 0, proc_t.stderr
    assert any(e["event"] == "completed" for e in ev_t)

    voice_dir = tmp_path / "voice_ds"
    voice_dir.mkdir()
    for i in range(3):
        wav_path = voice_dir / f"clip_{i}.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(struct.pack("<16000h", *([0] * 16000)))
        write_transcript(wav_path, f"Sample voice line number {i}.")

    vcfg = TrainingConfig.from_preset(
        ModelFamily.WHISPER_SMALL,
        QualityPreset.BEGINNER,
        project_name="unit_voice_lora",
        dataset_dir=str(voice_dir),
        output_dir=str(out_dir),
    )
    vcfg.dry_run = True
    proc_v, ev_v = _run_worker(vcfg.save_json(tmp_path / "voice_cfg.json"))
    assert proc_v.returncode == 0, proc_v.stderr
    assert any(e["event"] == "completed" for e in ev_v)


def test_worker_stop_and_stop_and_save_flags(tmp_path: Path):
    ds_dir = tmp_path / "dataset"
    ds_dir.mkdir()
    Image.new("RGB", (512, 512), color=(90, 90, 90)).save(ds_dir / "only.png")

    cfg = TrainingConfig.from_preset(
        ModelFamily.SD15,
        QualityPreset.BEGINNER,
        project_name="cancel_test",
        dataset_dir=str(ds_dir),
        output_dir=str(tmp_path / "outputs"),
    )
    cfg.dry_run = True
    cfg_path = cfg.save_json(tmp_path / "cancel_cfg.json")

    cancel_flag = tmp_path / "cancel.flag"
    cancel_flag.write_text("stop", encoding="utf-8")
    proc, events = _run_worker(cfg_path, cancel_flag=cancel_flag)
    assert proc.returncode == 0
    assert "cancelled" in [e["event"] for e in events]

    save_flag = tmp_path / "save_cancel.flag"
    save_flag.write_text("save_and_stop", encoding="utf-8")
    proc_s, events_s = _run_worker(cfg_path, save_cancel_flag=save_flag)
    assert proc_s.returncode == 0
    comp = next(e for e in events_s if e["event"] == "completed")
    assert comp["stopped_early_saved"] is True
    assert (Path(comp["output_dir"]) / "training_summary.json").exists()


def test_flux_vram_estimate_quantized_vs_unquantized_on_16gb_gpu():
    hp = get_preset_params(ModelFamily.FLUX, QualityPreset.BEGINNER)
    assert hp.use_4bit_qlora is True
    # 4-bit NF4 + cached VAE/T5 fits comfortably on 16 GB RTX 5070 Ti
    q_vram = estimate_effective_vram_gb(ModelFamily.FLUX, QualityPreset.BEGINNER, use_4bit_qlora=True)
    assert q_vram <= 12.5
    assert evaluate_vram_fit(16.0, q_vram)[0] == "great"

    # Unchecking 4-bit NF4 jumps honestly back to 24+ GB (too_low on 16 GB GPU)
    full_vram = estimate_effective_vram_gb(ModelFamily.FLUX, QualityPreset.BEGINNER, use_4bit_qlora=False)
    assert full_vram >= 24.0
    assert evaluate_vram_fit(16.0, full_vram)[0] == "too_low"

    # Preflight / import checker enforces bitsandbytes when Flux 4-bit NF4 is enabled
    cfg = TrainingConfig.from_preset(ModelFamily.FLUX, QualityPreset.BEGINNER)
    assert cfg.use_4bit_qlora is True
    ok, missing = _check_ml_imports(cfg)
    if not ok:
        assert "bitsandbytes" in missing or "torch" in missing


def test_whisper_label_stripping_and_30s_limit(tmp_path: Path):
    # Strips duplicate leading <|startoftranscript|> BOS token
    assert prepare_whisper_labels([50258, 50259, 50359, 100, 200], 50258) == [50259, 50359, 100, 200]
    assert prepare_whisper_labels([50259, 100], 50258) == [50259, 100]

    # Whisper rejects >30s clip ceiling
    cfg = TrainingConfig.from_preset(ModelFamily.WHISPER_SMALL, QualityPreset.BEGINNER, dataset_dir=str(tmp_path))
    cfg.max_audio_seconds = 45
    err_fields = {i.field for i in cfg.validate(item_count=5) if i.level == "error"}
    assert "max_audio_seconds" in err_fields


def test_older_gpu_bf16_falls_back_to_fp16_instead_of_fp32():
    assert resolve_cuda_precision_name("bf16", cuda_available=True, bf16_supported=True) == "bf16"
    assert resolve_cuda_precision_name("bf16", cuda_available=True, bf16_supported=False) == "fp16"
    assert resolve_cuda_precision_name("bf16", cuda_available=False, bf16_supported=False) == "fp32"


def test_worker_inference_dry_run_mode(tmp_path: Path):
    req = InferenceRequest(
        modality=Modality.IMAGE.value,
        model_family=ModelFamily.SDXL.value,
        base_model="stabilityai/stable-diffusion-xl-base-1.0",
        lora_path="",
        prompt="ohwx_subject portrait",
        lora_strength=0.85,
        compare_base=True,
        output_dir=str(tmp_path / "infer_out"),
        dry_run=True,
    )
    req_path = req.save_json(tmp_path / "req.json")
    proc = subprocess.run(
        [sys.executable, "-u", "-m", "lora_studio.worker", "--infer", str(req_path)],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    events = [parse_event_line(ln) for ln in proc.stdout.splitlines()]
    res = next(e for e in events if e and e["event"] == "infer_result")
    assert Path(res["lora_image"]).exists()
    assert Path(res["base_image"]).exists()
