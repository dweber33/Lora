"""Tests for Text (JSONL/JSON/CSV) and Voice (WAV/transcripts/metadata.csv) dataset tools."""

import json
import struct
import wave
from pathlib import Path

from lora_studio.core.text_dataset import (
    TextExample,
    create_starter_text_dataset,
    save_text_dataset,
    scan_text_dataset,
)
from lora_studio.core.voice_dataset import (
    auto_create_starter_transcripts,
    export_metadata_csv,
    scan_voice_dataset,
    write_transcript,
)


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


def test_text_dataset_parses_openai_messages_format(tmp_path: Path):
    ds_file = tmp_path / "chat.jsonl"
    row = {
        "messages": [
            {"role": "system", "content": "Be brief."},
            {"role": "user", "content": "Say hello"},
            {"role": "assistant", "content": "Hello!"},
        ]
    }
    ds_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    summary = scan_text_dataset(ds_file)
    assert summary.example_count == 1
    assert summary.items[0].system == "Be brief."
    assert summary.items[0].prompt == "Say hello"
    assert summary.items[0].response == "Hello!"


def test_voice_dataset_scan_transcripts_and_metadata_csv(tmp_path: Path):
    for i in range(4):
        _write_test_wav(tmp_path / f"voice_line_{i:02d}.wav", seconds=2.5, sample_rate=16000)

    before = scan_voice_dataset(tmp_path, target_sample_rate=16000, max_audio_seconds=15)
    assert before.clip_count == 4
    assert before.transcribed_count == 0
    assert abs(before.total_duration_sec - 10.0) < 0.2

    created = auto_create_starter_transcripts(tmp_path)
    assert created == 4

    write_transcript(tmp_path / "voice_line_00.wav", "Hello from LoRA Studio.")
    csv_path = export_metadata_csv(tmp_path)
    assert csv_path.exists()
    assert "Hello from LoRA Studio." in csv_path.read_text(encoding="utf-8")

    # Remove .txt files and verify metadata.csv fallback works
    for txt in tmp_path.glob("*.txt"):
        txt.unlink()
    from_csv = scan_voice_dataset(tmp_path)
    assert from_csv.transcribed_count == 4
    assert from_csv.items[0].transcript == "Hello from LoRA Studio."
