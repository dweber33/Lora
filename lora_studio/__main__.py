"""Allow launching LoRA Studio via `python -m lora_studio`."""

from lora_studio.app import main

if __name__ == "__main__":
    raise SystemExit(main())
