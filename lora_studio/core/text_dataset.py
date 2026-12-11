"""Text / LLM dataset loader, multi-turn chat preserver, editor, and readiness checker."""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

from lora_studio.core.dataset import HealthCheck

SUPPORTED_TEXT_EXTENSIONS = {".jsonl", ".json", ".csv"}

_PLACEHOLDER_RE = re.compile(r"^\s*\[(?:write your|todo|placeholder|insert |your ideal)[^\]]*\]\s*$", re.IGNORECASE)


def is_placeholder_text(text: str) -> bool:
    """Return True if a response or prompt is an unfilled bracketed template placeholder."""
    return bool(_PLACEHOLDER_RE.match(text.strip()))


@dataclass
class TextExample:
    prompt: str = ""
    response: str = ""
    system: str = ""
    messages: List[Dict[str, str]] = field(default_factory=list)

    def to_messages(self, default_system: str = "") -> List[Dict[str, str]]:
        """Return canonical multi-turn message list preserving every turn intact."""
        if self.messages:
            has_sys = any(m.get("role") == "system" for m in self.messages)
            if not has_sys and default_system.strip():
                return [{"role": "system", "content": default_system.strip()}] + list(self.messages)
            return list(self.messages)

        msgs: List[Dict[str, str]] = []
        sys_txt = self.system.strip() or default_system.strip()
        if sys_txt:
            msgs.append({"role": "system", "content": sys_txt})
        if self.prompt.strip():
            msgs.append({"role": "user", "content": self.prompt.strip()})
        if self.response.strip():
            msgs.append({"role": "assistant", "content": self.response.strip()})
        return msgs

    @property
    def is_multi_turn(self) -> bool:
        if not self.messages:
            return False
        asst_turns = sum(1 for m in self.messages if m.get("role") == "assistant")
        return asst_turns > 1

    @property
    def estimated_prompt_tokens(self) -> int:
        if self.messages:
            first_asst = next((i for i, m in enumerate(self.messages) if m.get("role") == "assistant"), len(self.messages))
            chars = sum(len(m.get("content", "")) for m in self.messages[:first_asst])
            return max(1, chars // 4)
        return max(1, (len(self.system) + len(self.prompt)) // 4)

    @property
    def estimated_tokens(self) -> int:
        if self.messages:
            chars = sum(len(m.get("content", "")) for m in self.messages)
            return max(1, chars // 4)
        total_chars = len(self.system) + len(self.prompt) + len(self.response)
        return max(1, total_chars // 4)

    @property
    def is_valid(self) -> bool:
        if self.messages:
            has_user = any(
                m.get("role") == "user" and m.get("content", "").strip() and not is_placeholder_text(m.get("content", ""))
                for m in self.messages
            )
            has_asst = any(
                m.get("role") == "assistant" and m.get("content", "").strip() and not is_placeholder_text(m.get("content", ""))
                for m in self.messages
            )
            return has_user and has_asst
        p = self.prompt.strip()
        r = self.response.strip()
        return bool(p and r and not is_placeholder_text(p) and not is_placeholder_text(r))


@dataclass
class TextDatasetSummary:
    path: Path | None
    items: List[TextExample] = field(default_factory=list)
    checks: List[HealthCheck] = field(default_factory=list)
    skipped_rows: int = 0

    @property
    def example_count(self) -> int:
        return len(self.items)

    @property
    def avg_tokens(self) -> int:
        if not self.items:
            return 0
        return int(round(sum(i.estimated_tokens for i in self.items) / len(self.items)))

    @property
    def overall_status(self) -> str:
        if any(c.status == "error" for c in self.checks):
            return "error"
        if any(c.status == "warn" for c in self.checks):
            return "warn"
        return "ok"


def _row_to_example(row: Dict[str, Any]) -> TextExample | None:
    """Parse common LLM dataset row formats while preserving multi-turn conversations intact."""
    if not isinstance(row, dict):
        return None

    # OpenAI / ChatML messages list format — preserve full turn list!
    if "messages" in row and isinstance(row["messages"], list):
        cleaned: List[Dict[str, str]] = []
        system_txt = ""
        first_user = ""
        first_asst = ""
        for msg in row["messages"]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "")).strip().lower()
            content = str(msg.get("content", "")).strip()
            if role not in ("system", "user", "assistant") or not content:
                continue
            cleaned.append({"role": role, "content": content})
            if role == "system" and not system_txt:
                system_txt = content
            elif role == "user" and not first_user:
                first_user = content
            elif role == "assistant" and not first_asst:
                first_asst = content
        if first_user and first_asst:
            return TextExample(prompt=first_user, response=first_asst, system=system_txt, messages=cleaned)
        return None

    # Prompt/response or Alpaca instruction/input/output
    prompt = str(row.get("prompt") or row.get("instruction") or row.get("question") or "").strip()
    extra_in = str(row.get("input") or "").strip()
    if extra_in and prompt:
        prompt = f"{prompt}\n\n{extra_in}"
    elif extra_in and not prompt:
        prompt = extra_in

    response = str(row.get("response") or row.get("output") or row.get("answer") or row.get("completion") or "").strip()
    system = str(row.get("system") or "").strip()

    if prompt or response:
        return TextExample(prompt=prompt, response=response, system=system)

    # Fallback plain completion format
    plain = str(row.get("text") or "").strip()
    if plain:
        return TextExample(prompt="Continue the following text:", response=plain, system=system)

    return None


def scan_text_dataset(path: str | Path, max_seq_length: int = 1024) -> TextDatasetSummary:
    """Load a JSONL, JSON, or CSV text dataset and compute beginner-friendly readiness checks."""
    if not path:
        return TextDatasetSummary(
            path=None,
            items=[],
            checks=[
                HealthCheck(
                    status="error",
                    title="No text dataset selected",
                    detail="Choose a .jsonl / .csv file, or click 'Create Starter Dataset' to build one right here.",
                )
            ],
        )

    target = Path(path)
    if target.is_dir():
        candidates = sorted(
            p for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS
        )
        if candidates:
            target = candidates[0]
        else:
            return TextDatasetSummary(
                path=target,
                items=[],
                checks=[
                    HealthCheck(
                        status="error",
                        title="No .jsonl, .json, or .csv file found in folder",
                        detail="Select a JSONL/CSV file or create a starter template.",
                    )
                ],
            )

    if not target.exists():
        return TextDatasetSummary(
            path=target,
            items=[],
            checks=[
                HealthCheck(
                    status="error",
                    title="Dataset file not found",
                    detail=f"The file '{target}' does not exist.",
                )
            ],
        )

    items: List[TextExample] = []
    skipped = 0
    suffix = target.suffix.lower()

    try:
        if suffix == ".jsonl":
            for raw_line in target.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    ex = _row_to_example(row)
                    if ex:
                        items.append(ex)
                    else:
                        skipped += 1
                except json.JSONDecodeError:
                    skipped += 1
        elif suffix == ".json":
            raw = json.loads(target.read_text(encoding="utf-8", errors="replace"))
            rows = raw if isinstance(raw, list) else raw.get("data", []) if isinstance(raw, dict) else []
            for row in rows:
                ex = _row_to_example(row)
                if ex:
                    items.append(ex)
                else:
                    skipped += 1
        elif suffix == ".csv":
            with target.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    ex = _row_to_example(row)
                    if ex:
                        items.append(ex)
                    else:
                        skipped += 1
        else:
            return TextDatasetSummary(
                path=target,
                items=[],
                checks=[
                    HealthCheck(
                        status="error",
                        title=f"Unsupported file format ({suffix})",
                        detail="Please use .jsonl, .json, or .csv files for Text / LLM training.",
                    )
                ],
            )
    except Exception as exc:
        return TextDatasetSummary(
            path=target,
            items=[],
            checks=[
                HealthCheck(
                    status="error",
                    title="Could not read dataset file",
                    detail=str(exc),
                )
            ],
        )

    checks: List[HealthCheck] = []
    if not items:
        checks.append(
            HealthCheck(
                status="error",
                title="No valid Prompt → Response examples found",
                detail="Each row should have 'prompt'/'response', 'instruction'/'output', or 'messages'.",
            )
        )
        return TextDatasetSummary(path=target, items=[], checks=checks, skipped_rows=skipped)

    count = len(items)
    multi_count = sum(1 for i in items if i.is_multi_turn)
    multi_note = f" ({multi_count} multi-turn)" if multi_count else ""
    if count < 20:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"Small LLM dataset ({count} examples{multi_note})",
                detail="Great for quick testing; for strong real-world behavior, aim for 50–500+ varied examples.",
            )
        )
    else:
        checks.append(
            HealthCheck(
                status="ok",
                title=f"Strong dataset size ({count} examples{multi_note})",
                detail="Plenty of examples for clean LoRA style or task adaptation.",
            )
        )

    incomplete = sum(1 for i in items if not i.is_valid)
    if incomplete > 0:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{incomplete} example(s) missing prompt or response",
                detail="Click those rows in the list and fill in both Prompt and Ideal Response.",
            )
        )
    else:
        checks.append(
            HealthCheck(
                status="ok",
                title="All examples have valid prompts and responses",
                detail="Multi-turn chats keep all turns intact with assistant-only loss masking.",
            )
        )

    overlong_prompts = sum(1 for i in items if i.estimated_prompt_tokens >= max_seq_length)
    too_long = sum(1 for i in items if i.estimated_tokens > max_seq_length)
    if overlong_prompts > 0:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{overlong_prompts} prompt(s) alone exceed Max Sequence Length ({max_seq_length} tokens)",
                detail="Examples whose prompt exceeds the sequence window are automatically skipped during training. Raise Max Sequence Length on Step 3 to include them.",
            )
        )
    elif too_long > 0:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{too_long} example(s) exceed Max Sequence Length ({max_seq_length} tokens)",
                detail="Long responses will be truncated unless you raise Max Sequence Length on Step 3.",
            )
        )
    else:
        avg_tok = int(round(sum(i.estimated_tokens for i in items) / count))
        checks.append(
            HealthCheck(
                status="ok",
                title=f"Token lengths fit cleanly (~{avg_tok} avg tokens)",
                detail=f"All examples fit within your {max_seq_length}-token window.",
            )
        )

    if skipped > 0:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{skipped} malformed row(s) skipped",
                detail="Check for invalid JSON lines or empty columns.",
            )
        )

    return TextDatasetSummary(path=target, items=items, checks=checks, skipped_rows=skipped)


def save_text_dataset(path: str | Path, items: List[TextExample]) -> Path:
    """Save text examples as clean newline-delimited JSON (.jsonl), preserving multi-turn chats."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for item in items:
        if item.is_multi_turn:
            lines.append(json.dumps({"messages": item.messages}, ensure_ascii=False))
        else:
            record: Dict[str, str] = {"prompt": item.prompt.strip(), "response": item.response.strip()}
            if item.system.strip():
                record["system"] = item.system.strip()
            lines.append(json.dumps(record, ensure_ascii=False))
    target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return target


def create_starter_text_dataset(path: str | Path) -> Path:
    """Create a friendly starter JSONL dataset so beginners can edit real examples right away."""
    starter = [
        TextExample(
            system="You are a clear, friendly technical explainer who avoids jargon.",
            prompt="Explain what a LoRA is in two sentences.",
            response=(
                "A LoRA is a tiny add-on file that teaches an AI model a new skill, style, or voice without "
                "retraining the entire multi-gigabyte model. Because it only trains a small number of adapter weights, "
                "it runs quickly on a home GPU and is easy to share."
            ),
        ),
        TextExample(
            system="You are a clear, friendly technical explainer who avoids jargon.",
            prompt="How do I know if my model is overfitting?",
            response=(
                "Overfitting happens when a model memorizes your exact training examples instead of learning the "
                "general pattern. You can fix it by adding more varied examples, lowering the learning rate, or using "
                "an earlier checkpoint."
            ),
        ),
        TextExample(
            system="You are a clear, friendly technical explainer who avoids jargon.",
            prompt="What does batch size do during training?",
            response=(
                "Batch size is how many training examples your GPU studies at the exact same moment. Keeping it small "
                "(like 1 or 2) saves GPU memory while gradient accumulation still gives you smooth learning."
            ),
        ),
        TextExample(
            system="You are a clear, friendly technical explainer who avoids jargon.",
            prompt="Write a concise checklist before starting a training run.",
            response=(
                "1. Pick a base model that fits your GPU VRAM.\n"
                "2. Double-check that your dataset has clean, varied examples.\n"
                "3. Start with the Beginner preset and save intermediate checkpoints."
            ),
        ),
        TextExample(
            system="You are a clear, friendly technical explainer who avoids jargon.",
            prompt="Why is bf16 precision popular on modern NVIDIA GPUs?",
            response=(
                "bf16 cuts GPU memory usage roughly in half compared to fp32 while keeping a wide numeric range, "
                "making training both faster and more stable on RTX 30, 40, and 50 series GPUs."
            ),
        ),
    ]
    return save_text_dataset(path, starter)
