"""Packaged isolated CLI worker invoked via `python -m lora_studio.worker` (supports training and inference)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from lora_studio.core.config import TrainingConfig
from lora_studio.core.inference import InferenceRequest, run_inference
from lora_studio.core.trainer import emit_event, run_training


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LoRA Studio isolated training & inference worker")
    parser.add_argument("--config", default="", help="Path to TrainingConfig JSON file (training mode)")
    parser.add_argument("--infer", default="", help="Path to InferenceRequest JSON file (Try Your LoRA mode)")
    parser.add_argument("--cancel-flag", default="", help="Optional path to immediate stop flag file")
    parser.add_argument("--save-cancel-flag", default="", help="Optional path to stop-and-save flag file")
    args = parser.parse_args(argv)

    if args.infer:
        try:
            req = InferenceRequest.load_json(args.infer)
        except Exception as exc:
            emit_event("error", message=f"Could not read inference request: {exc}")
            return 1
        return run_inference(req)

    if not args.config:
        emit_event("error", message="Either --config or --infer must be provided.")
        return 1

    try:
        config = TrainingConfig.load_json(args.config)
    except Exception as exc:
        emit_event("error", message=f"Could not read training config: {exc}")
        return 1

    cancel_flag = Path(args.cancel_flag) if args.cancel_flag else None
    save_cancel_flag = Path(args.save_cancel_flag) if args.save_cancel_flag else None
    return run_training(config, cancel_flag=cancel_flag, save_cancel_flag=save_cancel_flag)


if __name__ == "__main__":
    exit_code = main()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    # On Windows, PyTorch/CUDA/bitsandbytes DLL teardown during interpreter exit can
    # sporadically trigger 0xC0000005 after training/inference has already saved and flushed
    # all output cleanly. Exiting directly after flushing prevents spurious post-completion
    # crash errors while the OS reclaims all GPU VRAM and RAM immediately.
    if sys.platform == "win32":
        os._exit(exit_code)
    raise SystemExit(exit_code)
