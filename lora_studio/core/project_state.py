"""Central reactive ProjectState with persistent project.json and last-project app memory."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QObject, Signal

from lora_studio.core.config import CONFIG_SCHEMA_VERSION, TrainingConfig, default_output_dir
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset, default_model_for_modality
from lora_studio.core.safe_io import atomic_write_json

PROJECT_FILENAME = "project.json"
PROJECT_SCHEMA_VERSION = 1


def default_app_state_path() -> Path:
    """Return stable user-level app state path (~/.lora_studio/app_state.json)."""
    return Path.home() / ".lora_studio" / "app_state.json"


def load_app_state(state_path: Optional[Path] = None) -> Dict[str, Any]:
    path = Path(state_path) if state_path is not None else default_app_state_path()
    defaults: Dict[str, Any] = {
        "schema_version": 1,
        "last_project_path": "",
        "recent_projects": [],
        "custom_export_dir": "",
        "learning_depth": "simple",
        "explored_concepts": [],
    }
    if not path.is_file():
        return dict(defaults)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for k, v in defaults.items():
                raw.setdefault(k, v)
            return raw
    except Exception:
        pass
    return dict(defaults)


def save_app_state(data: Dict[str, Any], state_path: Optional[Path] = None) -> Path:
    path = Path(state_path) if state_path is not None else default_app_state_path()
    payload = dict(data)
    payload["schema_version"] = 1
    payload["updated_at"] = datetime.now(timezone.utc).isoformat()
    return atomic_write_json(path, payload, indent=2, keep_backup=True)


def save_project_file(config: TrainingConfig, project_file: Optional[Path] = None) -> Path:
    """Persist a LoRA Studio project.json atomically (with .bak) using stable project_id & folder."""
    pid = config.ensure_project_id()
    target = Path(project_file) if project_file is not None else (config.project_output_path() / PROJECT_FILENAME)
    # Lock project_folder once saved so renaming project_name later updates project.json IN PLACE instead of making a duplicate folder!
    if not config.project_folder.strip():
        try:
            rel = target.parent.resolve().relative_to(Path(config.output_dir).resolve())
            config.project_folder = str(rel)
        except Exception:
            config.project_folder = str(target.parent)
    existing_best: Dict[str, Any] = {}
    if target.is_file():
        try:
            prev = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(prev, dict) and isinstance(prev.get("best_checkpoints_by_model"), dict):
                existing_best = dict(prev["best_checkpoints_by_model"])
        except Exception:
            existing_best = {}
    payload: Dict[str, Any] = {
        "schema_version": PROJECT_SCHEMA_VERSION,
        "config_schema_version": CONFIG_SCHEMA_VERSION,
        "project_id": pid,
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "project_name": config.project_name,
        "modality": config.modality,
        "config": config.to_dict(),
    }
    if existing_best:
        payload["best_checkpoints_by_model"] = existing_best
    return atomic_write_json(target, payload, indent=2, keep_backup=True)


def record_best_checkpoint_in_project_file(
    project_dir: Path,
    *,
    model_family: str,
    run_dir: Path,
    best_epoch: Optional[int],
    best_val_loss: Optional[float],
    best_loss: Optional[float],
    best_checkpoint_path: str,
    best_checkpoint_export: str,
) -> Optional[Path]:
    """Update best_checkpoints_by_model[model_family] inside project.json if this run beats the recorded score."""
    pf = Path(project_dir) / PROJECT_FILENAME
    if not pf.is_file():
        return None
    try:
        raw = json.loads(pf.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
    except Exception:
        return None

    best_map = raw.get("best_checkpoints_by_model")
    if not isinstance(best_map, dict):
        best_map = {}

    new_score = best_val_loss if best_val_loss is not None else best_loss
    new_has_val = best_val_loss is not None
    prev = best_map.get(model_family)
    should_update = True
    if isinstance(prev, dict):
        prev_has_val = prev.get("best_val_loss") is not None
        prev_score = prev.get("best_val_loss") if prev_has_val else prev.get("best_loss")
        if prev_has_val and not new_has_val:
            should_update = False
        elif prev_has_val == new_has_val and isinstance(prev_score, (int, float)) and isinstance(new_score, (int, float)):
            should_update = float(new_score) <= float(prev_score)

    if not should_update:
        return pf

    best_map[model_family] = {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_loss": best_loss,
        "best_checkpoint_path": str(best_checkpoint_path or ""),
        "best_checkpoint_export": str(best_checkpoint_export or ""),
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    raw["best_checkpoints_by_model"] = best_map
    raw["updated_at"] = datetime.now(timezone.utc).isoformat()
    return atomic_write_json(pf, raw, indent=2, keep_backup=True)


def load_project_file(project_file: Path) -> Optional[TrainingConfig]:
    """Load a TrainingConfig from a project.json (or legacy config.json), migrating missing project_id/project_folder."""
    p = Path(project_file)
    if p.is_dir():
        p = p / PROJECT_FILENAME
    if not p.is_file():
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        cfg_data = raw.get("config") if isinstance(raw.get("config"), dict) else raw
        cfg = TrainingConfig.from_dict(cfg_data)
        if not cfg.project_id.strip():
            cfg.project_id = str(raw.get("project_id") or "").strip()
        cfg.ensure_project_id()
        # Anchor loaded project.json to its actual folder so renaming never spawns a second folder
        if p.name == PROJECT_FILENAME and not cfg.project_folder.strip():
            try:
                rel = p.parent.resolve().relative_to(Path(cfg.output_dir).resolve())
                cfg.project_folder = str(rel)
            except Exception:
                cfg.project_folder = str(p.parent)
        return cfg
    except Exception:
        return None


class ProjectState(QObject):
    """Central reactive owner of the active TrainingConfig and project persistence."""

    project_changed = Signal()
    config_changed = Signal()
    modality_changed = Signal(str)
    dataset_changed = Signal()
    project_saved = Signal(str)
    learning_depth_changed = Signal(str)
    concepts_progress_changed = Signal(int, int)

    def __init__(
        self,
        config: TrainingConfig,
        *,
        app_state_path: Optional[Path] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self._app_state_path = app_state_path
        self._active_project_file: Optional[Path] = None
        state = load_app_state(self._app_state_path)
        depth = str(state.get("learning_depth", "simple") or "simple")
        self._learning_depth = depth if depth in ("simple", "why", "under_the_hood") else "simple"
        self._explored_concepts: List[str] = [str(c) for c in (state.get("explored_concepts") or [])]

    @property
    def learning_depth(self) -> str:
        return self._learning_depth

    def set_learning_depth(self, depth: str) -> None:
        cleaned = depth if depth in ("simple", "why", "under_the_hood") else "simple"
        if cleaned == self._learning_depth:
            return
        self._learning_depth = cleaned
        state = load_app_state(self._app_state_path)
        state["learning_depth"] = cleaned
        save_app_state(state, self._app_state_path)
        self.learning_depth_changed.emit(cleaned)

    @property
    def explored_concepts(self) -> List[str]:
        return list(self._explored_concepts)

    def mark_concept_explored(self, concept_id: str, total_concepts: int = 30) -> None:
        cid = (concept_id or "").strip()
        if not cid or cid in self._explored_concepts:
            return
        self._explored_concepts.append(cid)
        state = load_app_state(self._app_state_path)
        state["explored_concepts"] = list(self._explored_concepts)
        save_app_state(state, self._app_state_path)
        self.concepts_progress_changed.emit(len(self._explored_concepts), total_concepts)

    @property
    def active_project_file(self) -> Optional[Path]:
        return self._active_project_file

    def _copy_in_place(self, source: TrainingConfig) -> None:
        for field_name, val in asdict(source).items():
            setattr(self.config, field_name, val)

    def set_modality(self, new_modality: Modality, gpu_vram_gb: float = 0.0) -> bool:
        if new_modality == self.config.get_modality():
            return False
        default_model = default_model_for_modality(new_modality, gpu_vram_gb)
        self.config.dataset_dir = ""
        self.config.apply_preset(default_model, self.config.get_preset(), update_base_model=True)
        self.modality_changed.emit(new_modality.value)
        self.project_changed.emit()
        return True

    def apply_preset(self, model: ModelFamily, preset: QualityPreset, *, update_base_model: bool = True) -> None:
        prev_mod = self.config.modality
        self.config.apply_preset(model, preset, update_base_model=update_base_model)
        if self.config.modality != prev_mod:
            self.modality_changed.emit(self.config.modality)
        self.project_changed.emit()

    def new_project(
        self,
        default_model: ModelFamily,
        *,
        preset: QualityPreset = QualityPreset.BEGINNER,
        project_name: str = "new_lora_project",
        save_existing: bool = True,
    ) -> None:
        """Flush any active project before starting a fresh one so unsaved edits are never silently discarded."""
        if save_existing and self._active_project_file is not None and self.config.project_name.strip():
            try:
                self.save_current_project(remember=True)
            except Exception:
                pass
        existing_output_dir = self.config.output_dir or default_output_dir()
        fresh = TrainingConfig.from_preset(
            default_model,
            preset,
            project_name=project_name,
            trigger_word=f"ohwx_{project_name}",
            dataset_dir="",
            output_dir=existing_output_dir,
        )
        fresh.speaker_name = project_name
        self._copy_in_place(fresh)
        self._active_project_file = None
        self.project_changed.emit()

    def load_config_file(self, path: str | Path, *, remember: bool = True) -> bool:
        loaded = load_project_file(Path(path))
        if loaded is None:
            return False
        self._copy_in_place(loaded)
        p = Path(path)
        if p.name == PROJECT_FILENAME:
            self._active_project_file = p
        else:
            self._active_project_file = self.config.project_output_path() / PROJECT_FILENAME
        if remember:
            self.save_current_project(remember=True)
        self.project_changed.emit()
        return True

    def save_current_project(self, *, remember: bool = True) -> Optional[Path]:
        if not self.config.project_name.strip():
            return None
        # Reuse existing project.json path when renaming so renaming updates IN PLACE (no duplicate project folder!)
        target = self._active_project_file
        if target is None:
            # Allocate a unique folder for brand-new projects if a different project already owns that slug
            base_dir = self.config.project_output_path()
            cand_file = base_dir / PROJECT_FILENAME
            if cand_file.is_file():
                try:
                    existing_raw = json.loads(cand_file.read_text(encoding="utf-8"))
                    existing_pid = str(existing_raw.get("project_id") or (existing_raw.get("config") or {}).get("project_id") or "").strip()
                except Exception:
                    existing_pid = ""
                cur_pid = self.config.ensure_project_id()
                if existing_pid and existing_pid != cur_pid:
                    idx = 2
                    while (base_dir.parent / f"{base_dir.name}_{idx}" / PROJECT_FILENAME).is_file():
                        idx += 1
                    base_dir = base_dir.parent / f"{base_dir.name}_{idx}"
                    cand_file = base_dir / PROJECT_FILENAME
            target = cand_file
        saved = save_project_file(self.config, project_file=target)
        self._active_project_file = saved
        if remember:
            self._remember_project(saved)
        self.project_saved.emit(str(saved))
        return saved

    def recent_project_entries(self) -> List[Dict[str, str]]:
        """Return existing recent projects from app_state.json as `[{path, name, modality, model_family}]`."""
        state = load_app_state(self._app_state_path)
        entries: List[Dict[str, str]] = []
        seen: set[str] = set()
        for raw_p in state.get("recent_projects", []) or []:
            p = Path(str(raw_p))
            if not p.is_file():
                continue
            key = str(p.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                cfg = raw.get("config") if isinstance(raw.get("config"), dict) else raw
                name = str(raw.get("project_name") or cfg.get("project_name") or p.parent.name)
                mod = str(raw.get("modality") or cfg.get("modality") or Modality.IMAGE.value)
                mf = str(cfg.get("model_family") or "")
                entries.append({"path": str(p), "name": name, "modality": mod, "model_family": mf})
            except Exception:
                continue
        return entries

    def _remember_project(self, project_file: Path) -> None:
        state = load_app_state(self._app_state_path)
        resolved = str(project_file.resolve())
        state["last_project_path"] = resolved
        recent: List[str] = [p for p in state.get("recent_projects", []) if p != resolved]
        recent.insert(0, resolved)
        state["recent_projects"] = recent[:12]
        save_app_state(state, self._app_state_path)

    def restore_last_project(self) -> Optional[Path]:
        """Restore the last active project.json saved from a previous launch, if it still exists."""
        state = load_app_state(self._app_state_path)
        last = str(state.get("last_project_path", "") or "").strip()
        if not last:
            return None
        p = Path(last)
        if not p.is_file():
            return None
        loaded = load_project_file(p)
        if loaded is None:
            return None
        self._copy_in_place(loaded)
        self._active_project_file = p
        return p

    def get_custom_export_dir(self) -> str:
        return str(load_app_state(self._app_state_path).get("custom_export_dir", "") or "")

    def set_custom_export_dir(self, folder: str) -> None:
        state = load_app_state(self._app_state_path)
        state["custom_export_dir"] = folder.strip()
        save_app_state(state, self._app_state_path)

    def notify_config_changed(self) -> None:
        self.config_changed.emit()

    def notify_dataset_changed(self) -> None:
        self.dataset_changed.emit()
