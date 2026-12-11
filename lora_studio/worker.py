"""Packaged isolated CLI worker invoked via `python -m lora_studio.worker`."""

from __future__ import annotations

import argparse
from pathlib import Path

from lora_studio.core.config import TrainingConfig
from lora_studio.core.trainer import emit_event, run_training


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LoRA Studio isolated training worker")
    parser.add_argument("--config", required=True, help="Path to TrainingConfig JSON file")
    parser.add_argument("--cancel-flag", default="", help="Optional path to immediate stop flag file")
    parser.add_argument("--save-cancel-flag", default="", help="Optional path to stop-and-save flag file")
    args = parser.parse_args(argv)

    try:
        config = TrainingConfig.load_json(args.config)
    except Exception as exc:
        emit_event("error", message=f"Could not read training config: {exc}")
        return 1

    cancel_flag = Path(args.cancel_flag) if args.cancel_flag else None
    save_cancel_flag = Path(args.save_cancel_flag) if args.save_cancel_flag else None
    return run_training(config, cancel_flag=cancel_flag, save_cancel_flag=save_cancel_flag)


if __name__ == "__main__":
    raise SystemExit(main())
