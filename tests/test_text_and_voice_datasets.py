"""Tests for Text (multi-turn masking, overlong drop) and Voice (LJSpeech commas, WAV) datasets."""

import json
import struct
import wave
from pathlib import Path
from types import SimpleNamespace

from lora_studio.core.text_dataset import (
    TextExample,
    create_starter_text_dataset,
    save_text_dataset,
    scan_text_dataset,
)
from lora_studio.core.trainer import encode_multiturn_example
from lora_studio.core.voice_dataset import (
    auto_create_starter_transcripts,
    export_metadata_csv,
    scan_voice_dataset,
    write_transcript,
)


class _CharTokenizer:
    """Minimal deterministic 1-char-per-token tokenizer for verifying multi-turn masking."""

    eos_token = "<EOS>"
    chat_template = None

    def __call__(self, text: str, add_special_tokens: bool = False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])


def _write_test_wav(path: Path, seconds: float = 2.0, sample_rate: int = 16000) -> None:
    n_frames = int(seconds * sample_rate)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_frames}h", *([0] * n_frames)))


def test_starter_text_dataset_and_roundtrip(tmp_path: Path):
    ds_file = create_starter_text_dataset(tmp_path / "starter.jsonl")
    summary = scan_text_dataset(ds_file, max_seq_length=1024)
    assert summary.example_count == 5
    assert summary.avg_tokens > 10

    summary.items.append(TextExample(prompt="Hi", response="Hello there!"))
    save_text_dataset(ds_file, summary.items)
    reloaded = scan_text_dataset(ds_file)
    assert reloaded.example_count == 6


def test_multiturn_chat_is_preserved_and_masked_per_assistant_turn(tmp_path: Path):
    ds_file = tmp_path / "multiturn.jsonl"
    row = {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "The answer is 4."},
            {"role": "user", "content": "Now double it."},
            {"role": "assistant", "content": "Doubled is 8."},
        ]
    }
    ds_file.write_text(json.dumps(row) + "\n", encoding="utf-8")

    summary = scan_text_dataset(ds_file)
    assert summary.example_count == 1
    ex = summary.items[0]
    assert ex.is_multi_turn is True
    assert len(ex.messages) == 5
    assert ex.prompt == "What is 2+2?"  # Never merged with "Now double it."!

    # Roundtrip preserves all 5 turns
    saved = save_text_dataset(tmp_path / "saved.jsonl", summary.items)
    reloaded = scan_text_dataset(saved)
    assert len(reloaded.items[0].messages) == 5

    # Token masking supervises ONLY the two assistant turns
    tok = _CharTokenizer()
    enc = encode_multiturn_example(tok, ex.to_messages(), max_seq_length=512)
    assert enc is not None
    unmasked_chars = "".join(chr(t) for t in enc["labels"] if t != -100)
    assert "The answer is 4." in unmasked_chars
    assert "Doubled is 8." in unmasked_chars
    assert "What is 2+2?" not in unmasked_chars
    assert "Now double it." not in unmasked_chars


def test_overlong_prompt_example_is_dropped():
    tok = _CharTokenizer()
    msgs = [
        {"role": "user", "content": "x" * 200},
        {"role": "assistant", "content": "short reply"},
    ]
    # Window smaller than prompt -> must return None instead of training on 1 garbage token
    assert encode_multiturn_example(tok, msgs, max_seq_length=64) is None


def test_ljspeech_metadata_csv_with_commas_in_transcripts(tmp_path: Path):
    for i in range(3):
        _write_test_wav(tmp_path / f"LJ001-000{i}.wav", seconds=2.0, sample_rate=16000)

    # First line contains commas — classic LJSpeech format must still parse!
    (tmp_path / "metadata.csv").write_text(
        "LJ001-0000|Hello, world, this has commas!|Hello, world, this has commas!\n"
        "LJ001-0001|Second line, also with a comma.|Second line, also with a comma.\n"
        "LJ001-0002|Third clean line.|Third clean line.\n",
        encoding="utf-8",
    )

    summary = scan_voice_dataset(tmp_path, target_sample_rate=16000, max_audio_seconds=15)
    assert summary.clip_count == 3
    assert summary.transcribed_count == 3
    assert summary.items[0].transcript == "Hello, world, this has commas!"


def test_voice_dataset_scan_transcripts_and_metadata_csv_export(tmp_path: Path):
    for i in range(4):
        _write_test_wav(tmp_path / f"voice_line_{i:02d}.wav", seconds=2.5, sample_rate=16000)

    created = auto_create_starter_transcripts(tmp_path)
    assert created == 4
    write_transcript(tmp_path / "voice_line_00.wav", "Hello, LoRA Studio.")
    csv_path = export_metadata_csv(tmp_path)
    assert csv_path.exists()

    for txt in tmp_path.glob("*.txt"):
        txt.unlink()
    from_csv = scan_voice_dataset(tmp_path)
    assert from_csv.transcribed_count == 4
    assert from_csv.items[0].transcript == "Hello, LoRA Studio."
