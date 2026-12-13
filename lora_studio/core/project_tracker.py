"""Project, training run, resumable builder session, and local disk storage tracker."""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from lora_studio.core.config import default_output_dir
from lora_studio.core.dataset import SUPPORTED_IMAGE_EXTENSIONS
from lora_studio.core.dataset_builder import (
    BUILDER_SESSION_FILENAME,
    VOICE_SESSION_FILENAME,
    compute_voice_progress,
    default_datasets_dir,
    load_voice_session,
)
from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    QualityPreset,
    get_model_spec,
    get_preset_spec,
)


def default_hf_cache_dir() -> Path:
    """Return the local Hugging Face Hub cache directory."""
    env_hub = os.environ.get("HF_HUB_CACHE", "").strip()
    if env_hub:
        return Path(env_hub)
    env_home = os.environ.get("HF_HOME", "").strip()
    if env_home:
        return Path(env_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def format_bytes(num_bytes: int) -> str:
    size = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024.0 or unit == "TB":
            if unit in ("B", "KB"):
                return f"{size:.0f} {unit}"
            if unit == "MB":
                return f"{size:.1f} {unit}"
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return "0 B"


def format_duration(seconds: Optional[float]) -> str:
    if seconds is None or seconds < 0:
        return "—"
    total_s = int(round(seconds))
    if total_s < 60:
        return f"{total_s}s"
    mins, secs = divmod(total_s, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m"


def format_timestamp_short(iso_str: str) -> str:
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return dt.strftime("%Y-%m-%d %H:%M")
    except Exception:
        return iso_str[:16].replace("T", " ")


def _dedupe_existing_dirs(roots: Sequence[Path | str]) -> List[Path]:
    seen: set[str] = set()
    out: List[Path] = []
    for r in roots:
        if not r:
            continue
        p = Path(r)
        if not p.exists() or not p.is_dir():
            continue
        try:
            key = str(p.resolve()).lower()
        except OSError:
            key = str(p).lower()
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def _dir_size_bytes(root: Path) -> int:
    """Fast non-recursive-stack disk size calculation ignoring symlinks to avoid HF cache double counting."""
    if not root.exists():
        return 0
    if root.is_file():
        try:
            return root.stat().st_size
        except OSError:
            return 0
    total = 0
    stack: List[Path] = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                        elif entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                    except OSError:
                        continue
        except OSError:
            continue
    return total


@dataclass
class DatasetSessionRecord:
    session_path: Path
    dataset_dir: Path
    modality: str
    blueprint_id: str
    title: str
    completed_count: int
    total_count: int
    total_duration_sec: float = 0.0
    current_index: int = 0
    updated_at: str = ""

    @property
    def percent(self) -> int:
        if self.total_count <= 0:
            return 0
        return max(0, min(100, int(round((self.completed_count / float(self.total_count)) * 100.0))))

    @property
    def progress_label(self) -> str:
        if self.modality == Modality.VOICE.value:
            mins = self.total_duration_sec / 60.0
            return f"{self.completed_count} / {self.total_count} clips • {mins:.1f} min"
        if self.modality == Modality.IMAGE.value:
            return f"{self.completed_count} / {self.total_count} photos tagged"
        return f"{self.completed_count} / {self.total_count} cards answered"


@dataclass
class TrainingRunRecord:
    run_dir: Path
    project_name: str
    run_name: str
    modality: str
    model_family: str
    model_short_name: str
    preset: str
    preset_label: str
    base_model: str
    lora_rank: int
    lora_alpha: int
    learning_rate: float
    epochs: int
    items: int
    total_steps: int
    final_loss: Optional[float]
    best_loss: Optional[float]
    elapsed_seconds: Optional[float]
    checkpoint_count: int
    status: str  # "Completed" | "Stopped & Saved" | "Dry-Run"
    dry_run: bool
    output_file: Optional[Path]
    is_adapter_ready: bool
    size_bytes: int
    timestamp: str
    config_path: Optional[Path]
    trigger_word: str = ""
    speaker_name: str = ""
    sample_images: List[Path] = field(default_factory=list)
    best_epoch: Optional[int] = None
    best_val_loss: Optional[float] = None
    best_checkpoint_path: Optional[Path] = None
    best_checkpoint_export: Optional[Path] = None


@dataclass
class StorageBreakdown:
    outputs_bytes: int = 0
    datasets_bytes: int = 0
    hf_cache_bytes: int = 0
    hf_cached_models_count: int = 0

    @property
    def total_bytes(self) -> int:
        return self.outputs_bytes + self.datasets_bytes + self.hf_cache_bytes


@dataclass
class SavedProjectRecord:
    project_file: Path
    project_dir: Path
    project_id: str
    project_name: str
    modality: str
    model_family: str
    model_short_name: str
    dataset_dir: str = ""
    extra_voice_dataset_dirs: List[str] = field(default_factory=list)
    updated_at: str = ""
    run_count: int = 0
    best_loss: Optional[float] = None
    best_val_loss: Optional[float] = None
    best_epoch: Optional[int] = None
    best_adapter_path: Optional[Path] = None
    best_checkpoint_export: Optional[Path] = None
    best_checkpoints_by_model: Dict[str, Any] = field(default_factory=dict)
    trigger_word: str = ""
    speaker_name: str = ""

    def all_dataset_dirs(self) -> List[str]:
        out: List[str] = []
        for d in [self.dataset_dir, *self.extra_voice_dataset_dirs]:
            s = str(d or "").strip()
            if s and s not in out:
                out.append(s)
        return out


@dataclass
class DashboardSnapshot:
    runs: List[TrainingRunRecord] = field(default_factory=list)
    sessions: List[DatasetSessionRecord] = field(default_factory=list)
    storage: StorageBreakdown = field(default_factory=StorageBreakdown)
    projects: List[SavedProjectRecord] = field(default_factory=list)

    @property
    def total_projects(self) -> int:
        names = {r.project_name for r in self.runs}
        names.update(p.project_name for p in self.projects if p.project_name)
        return len(names)

    @property
    def total_runs(self) -> int:
        return len(self.runs)

    @property
    def real_gpu_runs(self) -> int:
        return sum(1 for r in self.runs if not r.dry_run)

    @property
    def dry_runs(self) -> int:
        return sum(1 for r in self.runs if r.dry_run)

    @property
    def ready_adapters_count(self) -> int:
        return sum(1 for r in self.runs if r.is_adapter_ready)

    @property
    def in_progress_sessions_count(self) -> int:
        return len(self.sessions)

    def best_loss_by_project(self) -> Dict[str, float]:
        best: Dict[str, float] = {}
        for r in self.runs:
            if r.final_loss is None:
                continue
            cur = best.get(r.project_name)
            if cur is None or r.final_loss < cur:
                best[r.project_name] = r.final_loss
        return best

    def runs_for_project(self, project_name: str) -> List[TrainingRunRecord]:
        return [r for r in self.runs if r.project_name == project_name]


def _is_lora_studio_config(raw: Any) -> bool:
    return (
        isinstance(raw, dict)
        and raw.get("modality") in {m.value for m in Modality}
        and raw.get("model_family") in {f.value for f in ModelFamily}
    )


def _discover_run_dirs(root: Path, max_depth: int = 3) -> List[Path]:
    """Find run folders containing training_summary.json or LoRA Studio config.json (skipping checkpoints/samples)."""
    found: List[Path] = []
    stack: List[tuple[Path, int]] = [(root, 0)]
    skip_names = {"samples", "__pycache__", ".git"}

    while stack:
        cur, depth = stack.pop()
        summary_file = cur / "training_summary.json"
        config_file = cur / "config.json"
        is_run = False
        if summary_file.is_file():
            is_run = True
        elif config_file.is_file():
            try:
                if _is_lora_studio_config(json.loads(config_file.read_text(encoding="utf-8"))):
                    is_run = True
            except Exception:
                pass
        if is_run:
            found.append(cur)
            continue

        if depth >= max_depth:
            continue
        try:
            with os.scandir(cur) as it:
                for entry in it:
                    if entry.is_dir(follow_symlinks=False):
                        name = entry.name
                        if (
                            name in skip_names
                            or name.startswith(("checkpoint_", "checkpoint-", "BEST_"))
                            or re.match(r"^.+_ep\d+$", name, re.IGNORECASE)
                        ):
                            continue
                        stack.append((Path(entry.path), depth + 1))
        except OSError:
            continue
    return found


def _parse_run_dir(run_dir: Path) -> Optional[TrainingRunRecord]:
    summary_file = run_dir / "training_summary.json"
    config_file = run_dir / "config.json"
    summary: Dict[str, Any] = {}
    cfg: Dict[str, Any] = {}

    if summary_file.is_file():
        try:
            loaded = json.loads(summary_file.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                summary = loaded
        except Exception:
            pass
    if config_file.is_file():
        try:
            loaded = json.loads(config_file.read_text(encoding="utf-8"))
            if _is_lora_studio_config(loaded):
                cfg = loaded
        except Exception:
            pass

    if not summary and not cfg:
        return None

    modality = str(cfg.get("modality") or summary.get("modality") or Modality.IMAGE.value)
    model_family = str(cfg.get("model_family") or summary.get("model_family") or ModelFamily.SDXL.value)
    preset = str(cfg.get("preset") or QualityPreset.BEGINNER.value)

    try:
        model_short = get_model_spec(ModelFamily(model_family)).short_name
    except Exception:
        model_short = model_family.upper()

    try:
        preset_label = get_preset_spec(QualityPreset(preset)).name.split("—")[0].strip()
    except Exception:
        preset_label = preset.title()

    project_name = str(cfg.get("project_name") or summary.get("project_name") or run_dir.parent.name or run_dir.name)
    dry_run = bool(summary.get("dry_run", cfg.get("dry_run", False)))
    stopped_early = bool(summary.get("stopped_early_saved", False))
    if dry_run:
        status = "Dry-Run"
    elif stopped_early:
        status = "Stopped & Saved"
    else:
        status = "Completed"

    final_loss_raw = summary.get("final_loss")
    final_loss = float(final_loss_raw) if isinstance(final_loss_raw, (int, float)) else None
    best_loss_raw = summary.get("best_loss")
    best_loss = float(best_loss_raw) if isinstance(best_loss_raw, (int, float)) else final_loss
    elapsed_raw = summary.get("elapsed_seconds")
    elapsed_seconds = float(elapsed_raw) if isinstance(elapsed_raw, (int, float)) else None

    ckpts_list = summary.get("checkpoints")
    if isinstance(ckpts_list, list):
        ckpt_count = len(ckpts_list)
    else:
        ckpt_count = sum(
            1
            for p in run_dir.iterdir()
            if p.is_dir()
            and not p.name.startswith("BEST_")
            and (p.name.startswith(("checkpoint_", "checkpoint-")) or bool(re.match(r"^.+_ep\d+$", p.name, re.IGNORECASE)))
        )

    best_epoch_raw = summary.get("best_epoch")
    best_epoch = int(best_epoch_raw) if isinstance(best_epoch_raw, int) and best_epoch_raw > 0 else None
    best_val_raw = summary.get("best_val_loss")
    best_val_loss = float(best_val_raw) if isinstance(best_val_raw, (int, float)) else None
    best_ckpt_raw = summary.get("best_checkpoint_path")
    best_checkpoint_path = Path(str(best_ckpt_raw)) if (isinstance(best_ckpt_raw, str) and best_ckpt_raw.strip()) else None
    best_exp_raw = summary.get("best_checkpoint_export")
    best_checkpoint_export = Path(str(best_exp_raw)) if (isinstance(best_exp_raw, str) and best_exp_raw.strip()) else None

    # Locate real LoRA artifact (.safetensors or adapter_model.safetensors)
    output_file: Optional[Path] = None
    out_raw = summary.get("output_file")
    if isinstance(out_raw, str) and out_raw.strip():
        cand = Path(out_raw)
        if cand.exists():
            output_file = cand
    if output_file is None:
        if (run_dir / "adapter_model.safetensors").is_file() or (run_dir / "lora_weights.safetensors").is_file():
            output_file = run_dir
        else:
            st_files = sorted(run_dir.glob("*.safetensors"))
            if st_files:
                output_file = st_files[0]

    is_adapter_ready = False
    if not dry_run:
        if (run_dir / "adapter_model.safetensors").is_file() or (run_dir / "lora_weights.safetensors").is_file():
            is_adapter_ready = True
            if output_file is None or output_file.name in ("adapter_model.safetensors", "lora_weights.safetensors"):
                # PEFT & VoxCPM2 adapters are loaded from their containing folder
                output_file = run_dir
        elif output_file is not None and output_file.is_file() and output_file.suffix.lower() == ".safetensors":
            is_adapter_ready = True
        elif any(run_dir.glob("*.safetensors")):
            is_adapter_ready = True

    timestamp = str(summary.get("saved_at") or "")
    if not timestamp:
        ref = summary_file if summary_file.is_file() else config_file
        try:
            timestamp = datetime.fromtimestamp(ref.stat().st_mtime).isoformat(timespec="seconds")
        except OSError:
            timestamp = ""

    samples_dir = run_dir / "samples"
    sample_images: List[Path] = []
    if samples_dir.is_dir():
        sample_images = sorted(
            p for p in samples_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )

    return TrainingRunRecord(
        run_dir=run_dir,
        project_name=project_name,
        run_name=run_dir.name,
        modality=modality,
        model_family=model_family,
        model_short_name=model_short,
        preset=preset,
        preset_label=preset_label,
        base_model=str(cfg.get("base_model") or ""),
        lora_rank=int(cfg.get("lora_rank", 8) or 8),
        lora_alpha=int(cfg.get("lora_alpha", 8) or 8),
        learning_rate=float(cfg.get("learning_rate", 1e-4) or 1e-4),
        epochs=int(cfg.get("epochs", 1) or 1),
        items=int(summary.get("items", 0) or 0),
        total_steps=int(summary.get("total_steps", 0) or 0),
        final_loss=final_loss,
        best_loss=best_loss,
        elapsed_seconds=elapsed_seconds,
        checkpoint_count=ckpt_count,
        status=status,
        dry_run=dry_run,
        output_file=output_file,
        is_adapter_ready=is_adapter_ready,
        size_bytes=_dir_size_bytes(run_dir),
        timestamp=timestamp,
        config_path=config_file if config_file.is_file() else None,
        trigger_word=str(summary.get("trigger_word") or cfg.get("trigger_word") or ""),
        speaker_name=str(cfg.get("speaker_name") or ""),
        sample_images=sample_images,
        best_epoch=best_epoch,
        best_val_loss=best_val_loss,
        best_checkpoint_path=best_checkpoint_path,
        best_checkpoint_export=best_checkpoint_export,
    )


def scan_training_runs(output_roots: Sequence[Path | str]) -> List[TrainingRunRecord]:
    """Scan output roots for all LoRA Studio training runs, sorted newest first."""
    roots = _dedupe_existing_dirs(output_roots)
    seen_runs: set[str] = set()
    records: List[TrainingRunRecord] = []

    for root in roots:
        for run_dir in _discover_run_dirs(root):
            try:
                key = str(run_dir.resolve()).lower()
            except OSError:
                key = str(run_dir).lower()
            if key in seen_runs:
                continue
            seen_runs.add(key)
            rec = _parse_run_dir(run_dir)
            if rec is not None:
                records.append(rec)

    records.sort(key=lambda r: r.timestamp, reverse=True)
    return records


def _parse_builder_session_file(session_file: Path) -> Optional[DatasetSessionRecord]:
    if session_file.name == VOICE_SESSION_FILENAME:
        data = load_voice_session(session_file)
        if data is None:
            return None
        prog = compute_voice_progress(data.drafts)
        title = data.dataset_dir.name
        if data.speaker_name and data.speaker_name != "clip":
            title = f"{data.speaker_name} ({data.dataset_dir.name})"
        return DatasetSessionRecord(
            session_path=session_file,
            dataset_dir=data.dataset_dir,
            modality=Modality.VOICE.value,
            blueprint_id=data.blueprint_id,
            title=title,
            completed_count=prog.recorded_count,
            total_count=prog.total_count,
            total_duration_sec=prog.total_duration_sec,
            current_index=data.current_index,
            updated_at=data.updated_at,
        )

    try:
        raw = json.loads(session_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
    except Exception:
        return None

    mod = str(raw.get("modality") or "")
    if mod not in (Modality.IMAGE.value, Modality.TEXT.value):
        return None

    if mod == Modality.IMAGE.value:
        title = str(raw.get("subject_name") or raw.get("trigger_word") or session_file.parent.name)
    else:
        title = str(raw.get("topic_domain") or Path(str(raw.get("output_file") or session_file.parent.name)).stem)

    updated_at = str(raw.get("updated_at") or "")
    if not updated_at:
        try:
            updated_at = datetime.fromtimestamp(session_file.stat().st_mtime).isoformat(timespec="seconds")
        except OSError:
            updated_at = ""

    return DatasetSessionRecord(
        session_path=session_file,
        dataset_dir=session_file.parent,
        modality=mod,
        blueprint_id=str(raw.get("blueprint_id") or ""),
        title=title,
        completed_count=int(raw.get("completed_count", 0) or 0),
        total_count=int(raw.get("total_count", 0) or 0),
        total_duration_sec=0.0,
        current_index=int(raw.get("current_index", 0) or 0),
        updated_at=updated_at,
    )


def scan_dataset_sessions(dataset_roots: Sequence[Path | str], max_depth: int = 3) -> List[DatasetSessionRecord]:
    """Scan dataset roots for saved voice_session.json and builder_session.json files."""
    roots = _dedupe_existing_dirs(dataset_roots)
    seen: set[str] = set()
    sessions: List[DatasetSessionRecord] = []
    target_names = {VOICE_SESSION_FILENAME, BUILDER_SESSION_FILENAME}

    for root in roots:
        stack: List[tuple[Path, int]] = [(root, 0)]
        while stack:
            cur, depth = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        if entry.is_file(follow_symlinks=False) and entry.name in target_names:
                            p = Path(entry.path)
                            try:
                                key = str(p.resolve()).lower()
                            except OSError:
                                key = str(p).lower()
                            if key not in seen:
                                seen.add(key)
                                rec = _parse_builder_session_file(p)
                                if rec is not None:
                                    sessions.append(rec)
                        elif entry.is_dir(follow_symlinks=False) and depth < max_depth:
                            if entry.name not in {"__pycache__", ".git"}:
                                stack.append((Path(entry.path), depth + 1))
            except OSError:
                continue

    sessions.sort(key=lambda s: s.updated_at, reverse=True)
    return sessions


def compute_storage_breakdown(
    output_roots: Sequence[Path | str],
    dataset_roots: Sequence[Path | str],
    hf_cache_dir: Optional[Path | str] = None,
) -> StorageBreakdown:
    """Calculate local disk storage across trained outputs, dataset folders, and cached HF models."""
    out_dirs = _dedupe_existing_dirs(output_roots)
    ds_dirs = _dedupe_existing_dirs(dataset_roots)

    out_bytes = sum(_dir_size_bytes(d) for d in out_dirs)
    ds_bytes = sum(_dir_size_bytes(d) for d in ds_dirs)

    hf_root = Path(hf_cache_dir) if hf_cache_dir else default_hf_cache_dir()
    hf_bytes = 0
    hf_models = 0
    if hf_root.is_dir():
        hf_bytes = _dir_size_bytes(hf_root)
        try:
            hf_models = sum(
                1 for e in os.scandir(hf_root) if e.is_dir(follow_symlinks=False) and e.name.startswith("models--")
            )
        except OSError:
            hf_models = 0

    return StorageBreakdown(
        outputs_bytes=out_bytes,
        datasets_bytes=ds_bytes,
        hf_cache_bytes=hf_bytes,
        hf_cached_models_count=hf_models,
    )


def _parse_project_file(project_file: Path) -> Optional[SavedProjectRecord]:
    if not project_file.is_file():
        return None
    try:
        raw = json.loads(project_file.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
    except Exception:
        return None
    cfg = raw.get("config") if isinstance(raw.get("config"), dict) else raw
    if not isinstance(cfg, dict):
        return None
    mod = str(raw.get("modality") or cfg.get("modality") or Modality.IMAGE.value)
    mf = str(cfg.get("model_family") or "")
    try:
        m_short = get_model_spec(ModelFamily(mf)).short_name
    except Exception:
        m_short = mf or "Custom"
    pname = str(raw.get("project_name") or cfg.get("project_name") or project_file.parent.name).strip()
    if not pname:
        pname = project_file.parent.name
    pid = str(raw.get("project_id") or cfg.get("project_id") or "").strip()
    updated = str(raw.get("updated_at") or "")
    if not updated:
        try:
            updated = datetime.fromtimestamp(project_file.stat().st_mtime).isoformat(timespec="seconds")
        except OSError:
            updated = ""
    extra_dirs = [str(d) for d in (cfg.get("extra_voice_dataset_dirs") or []) if str(d or "").strip()]
    best_by_model = raw.get("best_checkpoints_by_model") if isinstance(raw.get("best_checkpoints_by_model"), dict) else {}
    return SavedProjectRecord(
        project_file=project_file,
        project_dir=project_file.parent,
        project_id=pid,
        project_name=pname,
        modality=mod,
        model_family=mf,
        model_short_name=m_short,
        dataset_dir=str(cfg.get("dataset_dir") or "").strip(),
        extra_voice_dataset_dirs=extra_dirs,
        updated_at=updated,
        best_checkpoints_by_model=dict(best_by_model),
        trigger_word=str(cfg.get("trigger_word") or "").strip(),
        speaker_name=str(cfg.get("speaker_name") or "").strip(),
    )


def scan_saved_projects(
    output_roots: Sequence[Path | str],
    *,
    extra_project_files: Sequence[Path | str] = (),
    runs: Sequence[TrainingRunRecord] = (),
    max_depth: int = 2,
) -> List[SavedProjectRecord]:
    """Discover every saved `project.json` (trained or untrained) across output roots and recent_projects."""
    seen: set[str] = set()
    records: List[SavedProjectRecord] = []

    def _add(p: Path) -> None:
        if not p.is_file():
            return
        try:
            key = str(p.resolve()).lower()
        except OSError:
            key = str(p).lower()
        if key in seen:
            return
        seen.add(key)
        rec = _parse_project_file(p)
        if rec is not None:
            records.append(rec)

    for pf in extra_project_files:
        if pf and str(pf).strip():
            _add(Path(pf))

    for root in _dedupe_existing_dirs(output_roots):
        stack: List[tuple[Path, int]] = [(root, 0)]
        while stack:
            cur, depth = stack.pop()
            pf = cur / "project.json"
            if pf.is_file():
                _add(pf)
            if depth >= max_depth:
                continue
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        if entry.is_dir(follow_symlinks=False) and entry.name not in {"__pycache__", ".git", "samples"}:
                            if not entry.name.startswith("run_") and not entry.name.startswith("checkpoint-"):
                                stack.append((Path(entry.path), depth + 1))
            except OSError:
                continue

    # Enrich each saved project with run counts & best loss/adapter
    for rec in records:
        try:
            pdir_key = str(rec.project_dir.resolve()).lower()
        except OSError:
            pdir_key = str(rec.project_dir).lower()
        matched_runs: List[TrainingRunRecord] = []
        for r in runs:
            try:
                rpar_key = str(r.run_dir.parent.resolve()).lower()
            except OSError:
                rpar_key = str(r.run_dir.parent).lower()
            if rpar_key == pdir_key or r.project_name == rec.project_name:
                matched_runs.append(r)
        rec.run_count = len(matched_runs)
        losses = [r.final_loss for r in matched_runs if r.final_loss is not None]
        if losses:
            rec.best_loss = min(losses)
        ready = [r for r in matched_runs if r.is_adapter_ready]
        if ready:
            best_r = min(
                ready,
                key=lambda r: (
                    0 if r.best_val_loss is not None else 1,
                    r.best_val_loss if r.best_val_loss is not None else (r.final_loss if r.final_loss is not None else 9999.0),
                ),
            )
            rec.best_adapter_path = best_r.output_file or best_r.run_dir
            rec.best_val_loss = best_r.best_val_loss
            rec.best_epoch = best_r.best_epoch
            rec.best_checkpoint_export = best_r.best_checkpoint_export

    records.sort(key=lambda r: r.updated_at, reverse=True)
    return records


def find_owning_project_for_dataset(
    dataset_path: Path | str,
    projects: Sequence[SavedProjectRecord],
) -> Optional[SavedProjectRecord]:
    """Return the first SavedProjectRecord whose dataset_dir or extra_voice_dataset_dirs matches `dataset_path`."""
    if not dataset_path or not str(dataset_path).strip():
        return None
    try:
        target_key = str(Path(dataset_path).expanduser().resolve()).lower()
    except OSError:
        target_key = str(dataset_path).strip().rstrip("/\\").lower()
    for proj in projects:
        for d in proj.all_dataset_dirs():
            try:
                d_key = str(Path(d).expanduser().resolve()).lower()
            except OSError:
                d_key = str(d).strip().rstrip("/\\").lower()
            if d_key == target_key:
                return proj
    return None


def scan_dashboard_snapshot(
    output_roots: Optional[Sequence[Path | str]] = None,
    dataset_roots: Optional[Sequence[Path | str]] = None,
    hf_cache_dir: Optional[Path | str] = None,
    extra_project_files: Optional[Sequence[Path | str]] = None,
) -> DashboardSnapshot:
    """Gather all saved projects (trained or untrained), training runs, resumable builder sessions, and disk storage stats."""
    out_list: List[Path | str] = list(output_roots) if output_roots is not None else [Path(default_output_dir())]
    ds_list: List[Path | str] = list(dataset_roots) if dataset_roots is not None else [default_datasets_dir()]

    runs = scan_training_runs(out_list)
    projects = scan_saved_projects(out_list, extra_project_files=extra_project_files or (), runs=runs)
    sessions = scan_dataset_sessions(ds_list)
    storage = compute_storage_breakdown(out_list, ds_list, hf_cache_dir=hf_cache_dir)
    return DashboardSnapshot(runs=runs, sessions=sessions, storage=storage, projects=projects)


def delete_training_run(run_dir: Path) -> bool:
    """Safely send a verified LoRA Studio run directory to the OS Recycle Bin (fallback: rmtree)."""
    target = Path(run_dir)
    if not target.is_dir():
        return False
    if not ((target / "config.json").is_file() or (target / "training_summary.json").is_file()):
        return False
    try:
        from send2trash import send2trash

        send2trash(str(target.resolve()))
    except Exception:
        shutil.rmtree(target)
    return True
