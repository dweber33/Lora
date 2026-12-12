"""Voice / Audio dataset scanner, transcript editor, metadata.csv exporter, and health checks."""

from __future__ import annotations

import csv
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple

from lora_studio.core.dataset import HealthCheck

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}


@dataclass
class VoiceClip:
    audio_path: Path
    transcript_path: Path
    transcript: str
    duration_sec: float
    sample_rate: int
    channels: int
    file_size_bytes: int

    @property
    def filename(self) -> str:
        return self.audio_path.name

    @property
    def has_transcript(self) -> bool:
        return bool(self.transcript.strip())


@dataclass
class VoiceDatasetSummary:
    folder: Path | None
    items: List[VoiceClip] = field(default_factory=list)
    checks: List[HealthCheck] = field(default_factory=list)

    @property
    def clip_count(self) -> int:
        return len(self.items)

    @property
    def transcribed_count(self) -> int:
        return sum(1 for c in self.items if c.has_transcript)

    @property
    def total_duration_sec(self) -> float:
        return sum(c.duration_sec for c in self.items)

    @property
    def overall_status(self) -> str:
        if any(c.status == "error" for c in self.checks):
            return "error"
        if any(c.status == "warn" for c in self.checks):
            return "warn"
        return "ok"


def transcript_path_for(audio_path: Path) -> Path:
    return audio_path.with_suffix(".txt")


def write_transcript(audio_path: Path, text: str) -> Path:
    txt = transcript_path_for(audio_path)
    txt.write_text(text.strip(), encoding="utf-8")
    return txt


def _is_standard_csv_header(first_line: str) -> bool:
    """Return True if line 1 is an explicit comma-separated metadata.csv header."""
    cols = [c.strip().lower() for c in first_line.split(",")]
    known_file_cols = {"file_name", "filename", "audio", "path"}
    known_text_cols = {"transcription", "transcript", "text"}
    return any(c in known_file_cols for c in cols) and any(c in known_text_cols for c in cols)


def _load_metadata_csv_map(folder: Path) -> Dict[str, str]:
    """Load optional metadata.csv (supports `file_name,transcription` OR LJSpeech `id|text` even with commas)."""
    meta_file = folder / "metadata.csv"
    if not meta_file.exists():
        return {}
    mapping: Dict[str, str] = {}
    try:
        lines = [ln for ln in meta_file.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
        if not lines:
            return {}
        if "|" in lines[0] and not _is_standard_csv_header(lines[0]):
            for line in lines:
                parts = line.split("|")
                if len(parts) >= 2:
                    raw_id = parts[0].strip()
                    text = parts[-1].strip()
                    if raw_id and text:
                        mapping[Path(raw_id).stem] = text
                        mapping[raw_id] = text
        else:
            reader = csv.DictReader(lines)
            for row in reader:
                fname = (row.get("file_name") or row.get("filename") or row.get("audio") or "").strip()
                text = (row.get("transcription") or row.get("transcript") or row.get("text") or "").strip()
                if fname and text:
                    mapping[fname] = text
                    mapping[Path(fname).stem] = text
    except Exception:
        return {}
    return mapping


def _inspect_audio_metadata(audio_path: Path) -> Tuple[float, int, int]:
    """Return (duration_sec, sample_rate, channels) using stdlib wave or optional soundfile."""
    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate() or 16000
                channels = wf.getnchannels() or 1
                duration = frames / float(rate) if rate > 0 else 0.0
                return (round(duration, 2), rate, channels)
        except Exception:
            pass

    try:
        import soundfile as sf  # type: ignore

        info = sf.info(str(audio_path))
        return (round(float(info.duration), 2), int(info.samplerate), int(info.channels))
    except Exception:
        return (0.0, 0, 0)


def scan_voice_dataset(
    folder: str | Path,
    target_sample_rate: int = 16000,
    max_audio_seconds: int = 15,
) -> VoiceDatasetSummary:
    """Scan a folder of speech clips, load .txt / metadata.csv transcripts, and run audio checks."""
    if not folder:
        return VoiceDatasetSummary(
            folder=None,
            items=[],
            checks=[
                HealthCheck(
                    status="error",
                    title="No voice audio folder selected",
                    detail="Drop a folder containing short 3–15s .wav clips and matching .txt transcripts (or metadata.csv).",
                )
            ],
        )

    root = Path(folder)
    if not root.exists() or not root.is_dir():
        return VoiceDatasetSummary(
            folder=root,
            items=[],
            checks=[
                HealthCheck(
                    status="error",
                    title="Audio folder not found",
                    detail=f"The path '{root}' does not exist.",
                )
            ],
        )

    audio_files = sorted(
        p for p in root.iterdir()
        if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS
    )
    meta_map = _load_metadata_csv_map(root)

    items: List[VoiceClip] = []
    too_long = 0
    too_short = 0
    sr_mismatch = 0

    for audio_path in audio_files:
        dur, sr, ch = _inspect_audio_metadata(audio_path)
        txt_path = transcript_path_for(audio_path)
        if txt_path.exists():
            transcript = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        else:
            transcript = meta_map.get(audio_path.name) or meta_map.get(audio_path.stem) or ""

        if dur > max_audio_seconds:
            too_long += 1
        elif 0 < dur < 1.0:
            too_short += 1

        if sr > 0 and sr != target_sample_rate:
            sr_mismatch += 1

        items.append(
            VoiceClip(
                audio_path=audio_path,
                transcript_path=txt_path,
                transcript=transcript,
                duration_sec=dur,
                sample_rate=sr,
                channels=ch,
                file_size_bytes=audio_path.stat().st_size,
            )
        )

    checks: List[HealthCheck] = []
    if not items:
        checks.append(
            HealthCheck(
                status="error",
                title="No audio clips found",
                detail="Supported audio formats: WAV (recommended), FLAC, MP3, OGG.",
            )
        )
        return VoiceDatasetSummary(folder=root, items=[], checks=checks)

    count = len(items)
    total_min = sum(c.duration_sec for c in items) / 60.0
    if count < 10:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"Small voice dataset ({count} clips • {total_min:.1f} min)",
                detail="Great for a quick test; aim for 30+ clean clips (5–30 minutes total) for natural results.",
            )
        )
    else:
        checks.append(
            HealthCheck(
                status="ok",
                title=f"Good voice dataset ({count} clips • {total_min:.1f} min)",
                detail="Clean segmented clips ready for voice/speech LoRA fine-tuning.",
            )
        )

    missing_tx = sum(1 for c in items if not c.has_transcript)
    if missing_tx == 0:
        checks.append(
            HealthCheck(
                status="ok",
                title="Every audio clip has a transcript",
                detail="Exact transcripts ensure accurate pronunciation and alignment.",
            )
        )
    else:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{missing_tx} of {count} clip(s) missing transcripts",
                detail="Click each clip to type what is spoken, or include a metadata.csv file.",
            )
        )

    if too_long > 0:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{too_long} clip(s) longer than {max_audio_seconds}s",
                detail="Long clips use extra VRAM and will be trimmed during training. Split into 3–12s sentences for best quality.",
            )
        )
    elif too_short > 0:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{too_short} very short clip(s) (<1 second)",
                detail="Clips under 1 second rarely carry enough vocal context.",
            )
        )
    else:
        checks.append(
            HealthCheck(
                status="ok",
                title="Clip lengths look ideal",
                detail=f"All measured clips fit within your {max_audio_seconds}s ceiling.",
            )
        )

    distinct_rates = sorted({clip.sample_rate for clip in items if clip.sample_rate > 0})
    if len(distinct_rates) > 1:
        rates_str = " + ".join(f"{r / 1000.0:.1f} kHz" for r in distinct_rates)
        checks.append(
            HealthCheck(
                status="warn",
                title=f"Mixed sample rates detected ({rates_str} mixed)",
                detail=(
                    "Training still works (LoRA Studio auto-resamples every clip), but mixing 16 kHz Bluetooth clips "
                    "with 48 kHz wired clips can make vocal brightness vary across sentences. For the cleanest voice clone, "
                    "record an entire dataset with one consistent mic and sample rate."
                ),
            )
        )

    if sr_mismatch > 0:
        checks.append(
            HealthCheck(
                status="ok",
                title=f"Auto-resampling enabled ({sr_mismatch} clip(s) differ from {target_sample_rate} Hz)",
                detail=f"LoRA Studio automatically resamples clips to {target_sample_rate} Hz mono during training.",
            )
        )

    return VoiceDatasetSummary(folder=root, items=items, checks=checks)


def auto_create_starter_transcripts(folder: str | Path, overwrite_existing: bool = False) -> int:
    """Create starter .txt transcript files from filenames for any clip missing one."""
    summary = scan_voice_dataset(folder)
    written = 0
    for clip in summary.items:
        if clip.has_transcript and not overwrite_existing:
            continue
        phrase = re.sub(r"[_\-]+", " ", clip.audio_path.stem)
        phrase = re.sub(r"\b\d+\b", "", phrase).strip()
        text = phrase or "Sample spoken utterance."
        write_transcript(clip.audio_path, text)
        written += 1
    return written


def export_metadata_csv(folder: str | Path) -> Path:
    """Export all clip transcripts to a standard Hugging Face metadata.csv inside the folder."""
    root = Path(folder)
    summary = scan_voice_dataset(root)
    out_csv = root / "metadata.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file_name", "transcription"])
        for clip in summary.items:
            writer.writerow([clip.filename, clip.transcript.strip()])
    return out_csv
