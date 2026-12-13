"""Voice / Audio dataset scanner, transcript editor, metadata.csv exporter, and health checks."""

from __future__ import annotations

import csv
import json
import re
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from lora_studio.core.dataset import HealthCheck
from lora_studio.core.presets import ModelFamily

SUPPORTED_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}

# Matches Orpheus-style inline non-verbal expressive tags like <gasp>, <laugh>, <sigh>, <chuckle>, <cough>, <yawn>
INLINE_EXPRESSIVE_TAG_RE = re.compile(r"<([a-zA-Z][a-zA-Z0-9_-]{1,24})>")

VOICE_EXPRESSIVE_FILTER_MODES = ("auto", "include", "exclude")
VOICE_MIN_SAMPLE_RATE_OPTIONS: Tuple[Tuple[str, int], ...] = (
    ("All sample rates", 0),
    ("≥ 24 kHz (Studio / HD only)", 24000),
    ("48 kHz only (Ultra HD)", 48000),
)


def extract_inline_tags(transcript: str) -> List[str]:
    """Return unique lowercase inline non-verbal tags (e.g. ['<gasp>', '<laugh>']) found in a transcript."""
    if not transcript:
        return []
    seen: set[str] = set()
    tags: List[str] = []
    for match in INLINE_EXPRESSIVE_TAG_RE.finditer(transcript):
        tag = f"<{match.group(1).lower()}>"
        if tag not in seen:
            seen.add(tag)
            tags.append(tag)
    return tags


def has_inline_expressive_tags(transcript: str) -> bool:
    """Return True if a transcript contains any inline non-verbal expressive tag like <gasp> or <laugh>."""
    return bool(transcript and INLINE_EXPRESSIVE_TAG_RE.search(transcript))


def resolve_expressive_tag_policy(
    model_family: str | ModelFamily | None,
    mode: str = "auto",
) -> Tuple[str, str, str]:
    """Resolve expressive-tag filter mode for the active model.

    Returns `(effective_action, dropdown_auto_label, short_reason)` where `effective_action` is
    `"include"` or `"exclude"`.
    """
    fam_str = model_family.value if isinstance(model_family, ModelFamily) else str(model_family or "").strip().lower()
    norm_mode = (mode or "auto").strip().lower()
    if norm_mode not in VOICE_EXPRESSIVE_FILTER_MODES:
        norm_mode = "auto"

    model_short_map = {
        ModelFamily.ORPHEUS_3B.value: "Orpheus 3B",
        ModelFamily.VOXCPM2.value: "VoxCPM2",
        ModelFamily.SPEECHT5_TTS.value: "SpeechT5",
        ModelFamily.WHISPER_SMALL.value: "Whisper Small",
        ModelFamily.WHISPER_MEDIUM.value: "Whisper Medium",
    }
    model_lbl = model_short_map.get(fam_str, fam_str or "this model")

    # Auto mode: Orpheus 3B natively trains on <gasp>/<laugh>/<sigh>; VoxCPM2/SpeechT5/Whisper exclude them
    auto_action = "include" if fam_str == ModelFamily.ORPHEUS_3B.value else "exclude"
    auto_verb = "Include" if auto_action == "include" else "Exclude"
    auto_label = f"Auto ({auto_verb} for {model_lbl})"

    if norm_mode == "include":
        return ("include", auto_label, "manual include")
    if norm_mode == "exclude":
        return ("exclude", auto_label, "manual exclude")
    return (auto_action, auto_label, f"auto for {model_lbl}")


@dataclass
class VoiceClip:
    audio_path: Path
    transcript_path: Path
    transcript: str
    duration_sec: float
    sample_rate: int
    channels: int
    file_size_bytes: int
    category_key: str = ""
    category_label: str = ""
    inline_tags: List[str] = field(default_factory=list)
    included: bool = True
    exclude_reasons: List[str] = field(default_factory=list)

    @property
    def filename(self) -> str:
        return self.audio_path.name

    @property
    def has_transcript(self) -> bool:
        return bool(self.transcript.strip())

    @property
    def has_expressive_tags(self) -> bool:
        return bool(self.inline_tags) or has_inline_expressive_tags(self.transcript)

    @property
    def primary_exclude_reason(self) -> str:
        return self.exclude_reasons[0] if self.exclude_reasons else ""


@dataclass
class VoiceFilterStats:
    total_clips: int = 0
    active_clips: int = 0
    active_duration_sec: float = 0.0
    excluded_total: int = 0
    excluded_expressive: int = 0
    excluded_sample_rate: int = 0
    excluded_category: int = 0
    excluded_manual: int = 0
    expressive_mode: str = "auto"
    effective_tag_action: str = "include"
    tag_policy_label: str = "Auto"
    tag_reason_note: str = ""
    min_sample_rate: int = 0
    excluded_categories: List[str] = field(default_factory=list)
    excluded_manual_clips: List[str] = field(default_factory=list)

    @property
    def active_minutes(self) -> float:
        return self.active_duration_sec / 60.0

    def exclusion_breakdown_parts(self) -> List[str]:
        parts: List[str] = []
        if self.excluded_expressive > 0:
            note = f" ({self.tag_reason_note})" if self.tag_reason_note else ""
            parts.append(f"{self.excluded_expressive} expressive-tag clip(s){note}")
        if self.excluded_sample_rate > 0 and self.min_sample_rate > 0:
            khz = self.min_sample_rate / 1000.0
            khz_str = f"{khz:.0f}" if abs(khz - round(khz)) < 0.05 else f"{khz:.1f}"
            parts.append(f"{self.excluded_sample_rate} below {khz_str} kHz")
        if self.excluded_category > 0:
            parts.append(f"{self.excluded_category} by category")
        if self.excluded_manual > 0:
            parts.append(f"{self.excluded_manual} manual")
        return parts

    def format_summary_banner(self) -> str:
        base = f"Using {self.active_clips} / {self.total_clips} clips ({self.active_minutes:.1f} min)"
        parts = self.exclusion_breakdown_parts()
        if parts:
            return f"{base}  •  Excluded: {', '.join(parts)}"
        if self.total_clips == 0:
            return "No audio clips loaded"
        return f"{base}  •  All clips active ({self.tag_policy_label})"

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "total_clips": self.total_clips,
            "active_clips": self.active_clips,
            "active_duration_sec": round(self.active_duration_sec, 2),
            "excluded_total": self.excluded_total,
            "excluded_expressive": self.excluded_expressive,
            "excluded_sample_rate": self.excluded_sample_rate,
            "excluded_category": self.excluded_category,
            "excluded_manual": self.excluded_manual,
            "expressive_mode": self.expressive_mode,
            "effective_tag_action": self.effective_tag_action,
            "tag_policy_label": self.tag_policy_label,
            "min_sample_rate": self.min_sample_rate,
            "excluded_categories": list(self.excluded_categories),
            "excluded_manual_count": len(self.excluded_manual_clips),
            "summary_text": self.format_summary_banner(),
        }


@dataclass
class VoiceDatasetSummary:
    folder: Path | None
    items: List[VoiceClip] = field(default_factory=list)
    checks: List[HealthCheck] = field(default_factory=list)
    available_categories: List[Tuple[str, str]] = field(default_factory=list)
    filter_stats: Optional[VoiceFilterStats] = None

    @property
    def active_items(self) -> List[VoiceClip]:
        return [c for c in self.items if c.included]

    @property
    def clip_count(self) -> int:
        return len(self.items)

    @property
    def active_clip_count(self) -> int:
        return sum(1 for c in self.items if c.included)

    @property
    def transcribed_count(self) -> int:
        return sum(1 for c in self.items if c.has_transcript)

    @property
    def active_transcribed_count(self) -> int:
        return sum(1 for c in self.items if c.included and c.has_transcript)

    @property
    def total_duration_sec(self) -> float:
        return sum(c.duration_sec for c in self.items)

    @property
    def active_duration_sec(self) -> float:
        return sum(c.duration_sec for c in self.items if c.included)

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


def _load_voice_session_categories(folder: Path) -> Tuple[Dict[str, Tuple[str, str]], List[Tuple[str, str]]]:
    """Read optional per-clip category metadata from voice_session.json (read-only, non-destructive)."""
    sess_file = folder / "voice_session.json"
    if not sess_file.is_file():
        return ({}, [])
    try:
        raw = json.loads(sess_file.read_text(encoding="utf-8"))
    except Exception:
        return ({}, [])
    lines = (raw.get("script_lines") or raw.get("lines")) if isinstance(raw, dict) else None
    if not isinstance(lines, list):
        return ({}, [])

    clip_map: Dict[str, Tuple[str, str]] = {}
    ordered_cats: List[Tuple[str, str]] = []
    seen_cats: set[str] = set()
    for entry in lines:
        if not isinstance(entry, dict):
            continue
        fname = str(entry.get("clip_filename") or "").strip()
        ckey = str(entry.get("category_key") or "").strip()
        clbl = str(entry.get("category_label") or ckey).strip()
        if fname and ckey:
            clip_map[fname] = (ckey, clbl)
            if ckey not in seen_cats:
                seen_cats.add(ckey)
                ordered_cats.append((ckey, clbl))
    return (clip_map, ordered_cats)


def _build_voice_health_checks(
    clips: Sequence[VoiceClip],
    *,
    target_sample_rate: int,
    max_audio_seconds: int,
    filter_stats: Optional[VoiceFilterStats] = None,
) -> List[HealthCheck]:
    """Compute voice dataset readiness checks over the active (non-excluded) clips."""
    checks: List[HealthCheck] = []
    if filter_stats is not None and filter_stats.excluded_total > 0:
        parts = filter_stats.exclusion_breakdown_parts()
        checks.append(
            HealthCheck(
                status="ok" if filter_stats.active_clips > 0 else "error",
                title=(
                    f"Non-destructive filters active: {filter_stats.active_clips} / {filter_stats.total_clips} clip(s) selected"
                ),
                detail=(
                    f"Excluded {', '.join(parts)}. Your original .wav and .txt files on disk are completely untouched."
                ),
            )
        )

    if not clips:
        if filter_stats is not None and filter_stats.total_clips > 0:
            checks.append(
                HealthCheck(
                    status="error",
                    title="All clips were excluded by active filters",
                    detail="Relax your Sample Rate, Category, Expressive Tag, or Manual clip filters to include clips for training.",
                )
            )
        else:
            checks.append(
                HealthCheck(
                    status="error",
                    title="No audio clips found",
                    detail="Supported audio formats: WAV (recommended), FLAC, MP3, OGG.",
                )
            )
        return checks

    count = len(clips)
    total_min = sum(c.duration_sec for c in clips) / 60.0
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

    missing_tx = sum(1 for c in clips if not c.has_transcript)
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

    too_long = sum(1 for c in clips if c.duration_sec > max_audio_seconds)
    too_short = sum(1 for c in clips if 0 < c.duration_sec < 1.0)
    if too_long > 0:
        checks.append(
            HealthCheck(
                status="warn",
                title=f"{too_long} clip(s) longer than {max_audio_seconds}s",
                detail="Long clips use extra VRAM and will be skipped during training. Split into 3–12s sentences for best quality.",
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

    distinct_rates = sorted({clip.sample_rate for clip in clips if clip.sample_rate > 0})
    if len(distinct_rates) > 1:
        rates_str = " + ".join(f"{r / 1000.0:.1f} kHz" for r in distinct_rates)
        checks.append(
            HealthCheck(
                status="warn",
                title=f"Mixed sample rates detected ({rates_str} mixed)",
                detail=(
                    "Training still works (LoRA Studio auto-resamples every clip), but mixing 16 kHz Bluetooth clips "
                    "with 48 kHz wired clips can make vocal brightness vary across sentences. Tip: use the Min Sample Rate "
                    "filter above (e.g. '48 kHz only') to train exclusively on your high-res takes without duplicating folders."
                ),
            )
        )

    sr_mismatch = sum(1 for c in clips if c.sample_rate > 0 and c.sample_rate != target_sample_rate)
    if sr_mismatch > 0:
        checks.append(
            HealthCheck(
                status="ok",
                title=f"Auto-resampling enabled ({sr_mismatch} clip(s) differ from {target_sample_rate} Hz)",
                detail=f"LoRA Studio automatically resamples clips to {target_sample_rate} Hz mono during training.",
            )
        )

    return checks


def apply_voice_dataset_filters(
    summary: VoiceDatasetSummary,
    *,
    model_family: str | ModelFamily | None = None,
    expressive_tag_filter: str = "auto",
    min_sample_rate: int = 0,
    excluded_categories: Sequence[str] = (),
    excluded_clips: Sequence[str] = (),
    target_sample_rate: int = 16000,
    max_audio_seconds: int = 15,
) -> VoiceFilterStats:
    """Apply model-aware + manual non-destructive filters in-place on `summary` and refresh health checks."""
    eff_action, auto_label, reason_note = resolve_expressive_tag_policy(model_family, expressive_tag_filter)
    norm_mode = (expressive_tag_filter or "auto").strip().lower()
    if norm_mode not in VOICE_EXPRESSIVE_FILTER_MODES:
        norm_mode = "auto"

    policy_label = (
        auto_label
        if norm_mode == "auto"
        else ("Include All" if norm_mode == "include" else "Exclude Tagged Clips")
    )
    min_sr = max(0, int(min_sample_rate or 0))
    excl_cat_set = {str(c).strip() for c in excluded_categories if str(c).strip()}
    excl_clip_set = {Path(str(f)).name.lower() for f in excluded_clips if str(f).strip()}

    ex_expr = 0
    ex_sr = 0
    ex_cat = 0
    ex_man = 0
    active_cnt = 0
    active_dur = 0.0

    khz_label = ""
    if min_sr > 0:
        khz = min_sr / 1000.0
        khz_label = f"< {khz:.0f} kHz" if abs(khz - round(khz)) < 0.05 else f"< {khz:.1f} kHz"

    for clip in summary.items:
        reasons: List[str] = []
        if clip.filename.lower() in excl_clip_set:
            reasons.append("Manual")
            ex_man += 1
        if eff_action == "exclude" and clip.has_expressive_tags:
            reasons.append("Expressive tag")
            ex_expr += 1
        if min_sr > 0 and clip.sample_rate > 0 and clip.sample_rate < min_sr:
            reasons.append(khz_label)
            ex_sr += 1
        if excl_cat_set and clip.category_key and clip.category_key in excl_cat_set:
            reasons.append(f"Category: {clip.category_label or clip.category_key}")
            ex_cat += 1

        clip.exclude_reasons = reasons
        clip.included = len(reasons) == 0
        if clip.included:
            active_cnt += 1
            active_dur += clip.duration_sec

    total = len(summary.items)
    stats = VoiceFilterStats(
        total_clips=total,
        active_clips=active_cnt,
        active_duration_sec=active_dur,
        excluded_total=total - active_cnt,
        excluded_expressive=ex_expr,
        excluded_sample_rate=ex_sr,
        excluded_category=ex_cat,
        excluded_manual=ex_man,
        expressive_mode=norm_mode,
        effective_tag_action=eff_action,
        tag_policy_label=policy_label,
        tag_reason_note=reason_note,
        min_sample_rate=min_sr,
        excluded_categories=sorted(excl_cat_set),
        excluded_manual_clips=sorted(excl_clip_set),
    )
    summary.filter_stats = stats
    summary.checks = _build_voice_health_checks(
        summary.active_items,
        target_sample_rate=target_sample_rate,
        max_audio_seconds=max_audio_seconds,
        filter_stats=stats,
    )
    return stats


def scan_voice_dataset(
    folder: str | Path,
    target_sample_rate: int = 16000,
    max_audio_seconds: int = 15,
    *,
    model_family: str | ModelFamily | None = None,
    expressive_tag_filter: Optional[str] = None,
    min_sample_rate: int = 0,
    excluded_categories: Sequence[str] = (),
    excluded_clips: Sequence[str] = (),
) -> VoiceDatasetSummary:
    """Scan a folder of speech clips, load .txt / metadata.csv transcripts, and apply optional non-destructive filters."""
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
    cat_map, ordered_cats = _load_voice_session_categories(root)

    items: List[VoiceClip] = []
    present_cat_keys: set[str] = set()

    for audio_path in audio_files:
        dur, sr, ch = _inspect_audio_metadata(audio_path)
        txt_path = transcript_path_for(audio_path)
        if txt_path.exists():
            transcript = txt_path.read_text(encoding="utf-8", errors="replace").strip()
        else:
            transcript = meta_map.get(audio_path.name) or meta_map.get(audio_path.stem) or ""

        ckey, clbl = cat_map.get(audio_path.name, ("", ""))
        if ckey:
            present_cat_keys.add(ckey)

        items.append(
            VoiceClip(
                audio_path=audio_path,
                transcript_path=txt_path,
                transcript=transcript,
                duration_sec=dur,
                sample_rate=sr,
                channels=ch,
                file_size_bytes=audio_path.stat().st_size,
                category_key=ckey,
                category_label=clbl,
                inline_tags=extract_inline_tags(transcript),
            )
        )

    avail_cats = [(k, lbl) for k, lbl in ordered_cats if k in present_cat_keys]
    summary = VoiceDatasetSummary(folder=root, items=items, checks=[], available_categories=avail_cats)

    if not items:
        summary.checks = _build_voice_health_checks([], target_sample_rate=target_sample_rate, max_audio_seconds=max_audio_seconds)
        return summary

    filters_requested = (
        model_family is not None
        or expressive_tag_filter is not None
        or int(min_sample_rate or 0) > 0
        or bool(excluded_categories)
        or bool(excluded_clips)
    )
    if filters_requested:
        apply_voice_dataset_filters(
            summary,
            model_family=model_family,
            expressive_tag_filter=expressive_tag_filter or "auto",
            min_sample_rate=min_sample_rate,
            excluded_categories=excluded_categories,
            excluded_clips=excluded_clips,
            target_sample_rate=target_sample_rate,
            max_audio_seconds=max_audio_seconds,
        )
    else:
        summary.checks = _build_voice_health_checks(
            items,
            target_sample_rate=target_sample_rate,
            max_audio_seconds=max_audio_seconds,
            filter_stats=None,
        )

    return summary


def pick_best_reference_voice_clip(
    folder: str | Path,
    *,
    min_sec: float = 5.0,
    max_sec: float = 8.0,
    preferred_sample_rate: int = 48000,
    excluded_clips: Sequence[str] = (),
) -> Optional[VoiceClip]:
    """Auto-pick the cleanest 5–8s recorded voice clip from a dataset for VoxCPM2 reference anchoring.

    Prefers highest sample rate (e.g. 48 kHz), clean neutral speech without inline expressive tags
    (`<gasp>`, `<laugh>`, etc.), non-excluded clips, and duration closest to 6.5 seconds.
    """
    if not folder:
        return None
    root = Path(folder)
    if not root.is_dir():
        return None

    summary = scan_voice_dataset(root)
    if not summary.items:
        return None

    excl_set = {Path(str(f)).name.lower() for f in excluded_clips if str(f).strip()}
    target_mid = (min_sec + max_sec) / 2.0

    def _score(clip: VoiceClip) -> Tuple[int, int, int, int, float]:
        is_manual_excl = 1 if clip.filename.lower() in excl_set else 0
        has_tags = 1 if clip.has_expressive_tags else 0
        in_ideal_window = 0 if (min_sec <= clip.duration_sec <= max_sec) else (1 if (3.0 <= clip.duration_sec <= 12.0) else 2)
        sr_rank = -(clip.sample_rate if clip.sample_rate > 0 else 0)
        # Prefer >= preferred_sample_rate first, then highest SR
        sr_bucket = 0 if clip.sample_rate >= preferred_sample_rate else (1 if clip.sample_rate >= 24000 else 2)
        dist = abs(clip.duration_sec - target_mid)
        return (is_manual_excl, has_tags, in_ideal_window, sr_bucket, sr_rank * 1e-6 + dist)

    candidates = [c for c in summary.items if c.duration_sec >= 1.0] or list(summary.items)
    return min(candidates, key=_score)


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
