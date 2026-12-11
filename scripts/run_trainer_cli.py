"""Standalone CLI worker invoked by LoRA Studio GUI to isolate GPU memory per run."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure repo root is importable when launched as a script
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lora_studio.core.config import TrainingConfig
from lora_studio.core.trainer import emit_event, run_training


def main() -> int:
    parser = argparse.ArgumentParser(description="LoRA Studio isolated training worker")
    parser.add_argument("--config", required=True, help="Path to TrainingConfig JSON file")
    parser.add_argument("--cancel-flag", default="", help="Optional path to cancellation flag file")
    args = parser.parse_args()

    try:
        config = TrainingConfig.load_json(args.config)
    except Exception as exc:
        emit_event("error", message=f"Could not read training config: {exc}")
        return 1

    cancel_flag = Path(args.cancel_flag) if args.cancel_flag else None
    return run_training(config, cancel_flag=cancel_flag)


if __name__ == "__main__":
    raise SystemExit(main())
