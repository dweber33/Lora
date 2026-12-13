"""Main native desktop window with multi-modal sidebar navigation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lora_studio import __app_name__, __version__
from lora_studio.core.config import TrainingConfig, default_output_dir
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset, get_modality_spec, get_model_spec
from lora_studio.core.project_state import PROJECT_FILENAME, ProjectState
from lora_studio.core.project_tracker import find_owning_project_for_dataset, scan_saved_projects
from lora_studio.core.system_info import query_gpu_info
from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog
from lora_studio.ui.export_dialog import ExportLoRADialog
from lora_studio.ui.edu_widgets import DepthSwitchBar
from lora_studio.ui.pages.dataset_page import DatasetPage
from lora_studio.ui.pages.guide_page import GuidePage
from lora_studio.ui.pages.projects_page import ProjectsPage
from lora_studio.ui.pages.settings_page import SettingsPage
from lora_studio.ui.pages.setup_page import SetupPage
from lora_studio.ui.pages.test_page import TestLoRAPage
from lora_studio.ui.pages.train_page import TrainPage
from lora_studio.ui.theme import PALETTE
from lora_studio.ui.widgets import install_scroll_wheel_guard


class MainWindow(QMainWindow):
    """Top-level native desktop window for LoRA Studio."""

    def __init__(
        self,
        *,
        restore_last_project: Optional[bool] = None,
        app_state_path: Optional[Path] = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle(f"{__app_name__} v{__version__} — Guided Image, Text & Voice LoRA Trainer")
        self.resize(1280, 840)
        self.setMinimumSize(1040, 700)

        self.gpu_info = query_gpu_info()
        default_model = (
            ModelFamily.SDXL if (self.gpu_info.available and self.gpu_info.vram_total_gb >= 12.0) else ModelFamily.SD15
        )
        self.config = TrainingConfig.from_preset(default_model, QualityPreset.BEGINNER)
        self._persist_enabled = (
            restore_last_project
            if restore_last_project is not None
            else (app_state_path is not None or os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen")
        )
        self._app_state_path = app_state_path
        self._dirty = False
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(1000)
        self._autosave_timer.timeout.connect(self._run_autosave)

        self.project_state = ProjectState(self.config, app_state_path=app_state_path, parent=self)
        if self._persist_enabled:
            self.project_state.restore_last_project()

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(252)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(16, 20, 16, 16)
        sb_layout.setSpacing(6)

        brand_title = QLabel(__app_name__)
        brand_title.setObjectName("AppTitle")
        sb_layout.addWidget(brand_title)

        brand_sub = QLabel(f"Multi-Modal LoRA Trainer • v{__version__}")
        brand_sub.setObjectName("AppSubtitle")
        sb_layout.addWidget(brand_sub)
        sb_layout.addSpacing(8)

        # Active Project Header + Recent-Project Switcher + Live Saved Indicator
        self.project_header_card = QFrame()
        self.project_header_card.setObjectName("Card")
        ph_lay = QVBoxLayout(self.project_header_card)
        ph_lay.setContentsMargins(10, 8, 10, 8)
        ph_lay.setSpacing(4)

        ph_top = QHBoxLayout()
        ph_top.setSpacing(6)
        ph_tag = QLabel("ACTIVE PROJECT")
        ph_tag.setObjectName("SidebarSection")
        ph_top.addWidget(ph_tag, 1)

        self.save_status_lbl = QLabel("Saved ✓")
        self.save_status_lbl.setStyleSheet("font-size: 10px; font-weight: 700; color: #6EE7B7; background: transparent;")
        ph_top.addWidget(self.save_status_lbl)
        ph_lay.addLayout(ph_top)

        self.project_switcher_btn = QPushButton("my_first_lora ▾")
        self.project_switcher_btn.setObjectName("SecondaryButton")
        self.project_switcher_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.project_switcher_btn.setToolTip("Switch between recent projects, start a new project, or open a saved project.json")
        self.project_switcher_menu = QMenu(self)
        self.project_switcher_menu.aboutToShow.connect(self._rebuild_recent_projects_menu)
        self.project_switcher_btn.setMenu(self.project_switcher_menu)
        ph_lay.addWidget(self.project_switcher_btn)

        self.project_meta_lbl = QLabel("")
        self.project_meta_lbl.setWordWrap(True)
        self.project_meta_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        ph_lay.addWidget(self.project_meta_lbl)
        sb_layout.addWidget(self.project_header_card)
        sb_layout.addSpacing(4)

        # Active modality pill
        self.mode_pill = QLabel()
        self.mode_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sb_layout.addWidget(self.mode_pill)
        sb_layout.addSpacing(8)

        ws_hdr = QLabel("WORKSPACE")
        ws_hdr.setObjectName("SidebarSection")
        sb_layout.addWidget(ws_hdr)

        nav_labels = [
            "◫  Projects && LoRAs",
            "1.  Project && Preset",
            "2.  Dataset && Labels",
            "3.  Tuning && Advanced",
            "4.  Train && Monitor",
            "5.  Evaluate && Export",
            "★  Learn && Setup",
        ]
        self._nav_buttons: List[QPushButton] = []
        for idx, text in enumerate(nav_labels):
            if idx == 1:
                sb_layout.addSpacing(10)
                step_hdr = QLabel("PROJECT WORKSPACE")
                step_hdr.setObjectName("SidebarSection")
                sb_layout.addWidget(step_hdr)
            elif idx == 6:
                sb_layout.addSpacing(10)
                help_hdr = QLabel("HELP & ENGINE")
                help_hdr.setObjectName("SidebarSection")
                sb_layout.addWidget(help_hdr)
            btn = QPushButton(text)
            btn.setObjectName("NavButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, page_idx=idx: self.select_page(page_idx))
            self._nav_buttons.append(btn)
            sb_layout.addWidget(btn)

        sb_layout.addStretch()

        # Global 3-Depth Learning Control (Simple | Why | Deep)
        depth_card = QFrame()
        depth_card.setObjectName("Card")
        depth_lay = QVBoxLayout(depth_card)
        depth_lay.setContentsMargins(10, 8, 10, 8)
        depth_lay.setSpacing(5)

        depth_title = QLabel("LEARNING DEPTH")
        depth_title.setObjectName("SidebarSection")
        depth_lay.addWidget(depth_title)

        self.depth_switch = DepthSwitchBar(self.project_state.learning_depth, compact=True)
        self.depth_switch.depth_changed.connect(self.project_state.set_learning_depth)
        depth_lay.addWidget(self.depth_switch)
        sb_layout.addWidget(depth_card)

        # Bottom Hardware Pill
        gpu_card = QFrame()
        gpu_card.setObjectName("Card")
        gpu_layout = QVBoxLayout(gpu_card)
        gpu_layout.setContentsMargins(12, 10, 12, 10)
        gpu_layout.setSpacing(2)

        gpu_title = QLabel("HARDWARE")
        gpu_title.setObjectName("SidebarSection")
        gpu_layout.addWidget(gpu_title)

        gpu_name = self.gpu_info.name if self.gpu_info.available else "CPU Mode"
        gpu_sub = (
            f"{self.gpu_info.vram_total_gb:.1f} GB VRAM detected"
            if self.gpu_info.available
            else "No NVIDIA GPU detected"
        )
        lbl_gpu = QLabel(gpu_name)
        lbl_gpu.setWordWrap(True)
        lbl_gpu.setStyleSheet("font-size: 12px; font-weight: 600; color: #E2E8F0; background: transparent;")
        gpu_layout.addWidget(lbl_gpu)

        lbl_vram = QLabel(gpu_sub)
        lbl_vram.setStyleSheet("font-size: 11px; color: #10B981; background: transparent;")
        gpu_layout.addWidget(lbl_vram)
        sb_layout.addWidget(gpu_card)

        root.addWidget(sidebar)

        # Page stack (0 = Projects & Stats landing hub; 1..5 = Guided Steps 1-5; 6 = Learn & Setup)
        self.stack = QStackedWidget()
        self.projects_page = ProjectsPage(
            self.config,
            app_state_path=app_state_path,
            include_recent_projects=self._persist_enabled,
        )
        self.setup_page = SetupPage(self.config, self.gpu_info)
        self.dataset_page = DatasetPage(self.config)
        self.settings_page = SettingsPage(self.config)
        self.train_page = TrainPage(self.config, initial_gpu=self.gpu_info)
        self.test_page = TestLoRAPage(self.config)
        self.guide_page = GuidePage()

        self.stack.addWidget(self.projects_page)  # 0: Projects & Stats (default landing screen)
        self.stack.addWidget(self.setup_page)     # 1: Step 1 — Project & Preset
        self.stack.addWidget(self.dataset_page)   # 2: Step 2 — Dataset & Labels
        self.stack.addWidget(self.settings_page)  # 3: Step 3 — Tuning & Advanced
        self.stack.addWidget(self.train_page)     # 4: Step 4 — Train & Monitor
        self.stack.addWidget(self.test_page)      # 5: Step 5 — Try Your LoRA
        self.stack.addWidget(self.guide_page)     # 6: Learn & Setup
        root.addWidget(self.stack, 1)

        # Cross-page sync
        self.projects_page.new_project_requested.connect(self.start_new_project)
        self.projects_page.open_project_requested.connect(self.open_project_file)
        self.projects_page.resume_session_requested.connect(self.resume_builder_session)
        self.projects_page.load_config_requested.connect(self.load_run_config_into_studio)
        self.projects_page.try_lora_requested.connect(self.try_lora_in_playground)
        self.projects_page.export_lora_requested.connect(self.open_export_dialog)

        self.setup_page.preset_applied.connect(self._on_preset_applied)
        self.setup_page.project_name_changed.connect(self._on_project_name_changed)
        self.setup_page.next_requested.connect(lambda: self.select_page(2))

        self.dataset_page.dataset_changed.connect(self._on_dataset_or_settings_changed)
        self.dataset_page.preset_recommended.connect(self._sync_all_pages)
        self.dataset_page.next_requested.connect(lambda: self.select_page(3))

        self.settings_page.config_changed.connect(self._on_dataset_or_settings_changed)
        self.settings_page.config_loaded.connect(self._sync_all_pages)
        self.settings_page.hf_token_changed.connect(self.train_page.set_hf_token)
        self.settings_page.hf_token_changed.connect(self.test_page.set_hf_token)
        self.settings_page.next_requested.connect(lambda: self.select_page(4))

        self.train_page.jump_to_page.connect(self.select_page)
        self.train_page.run_completed.connect(self._on_training_completed)
        self.test_page.jump_to_page.connect(self.select_page)
        self.test_page.export_lora_requested.connect(self.open_export_dialog)
        self.guide_page.environment_updated.connect(self.train_page.invalidate_env_cache)
        self.guide_page.concept_explored.connect(self.project_state.mark_concept_explored)
        self.project_state.learning_depth_changed.connect(self._on_learning_depth_changed)
        self.project_state.concepts_progress_changed.connect(self.guide_page.set_explored_progress)
        self._on_learning_depth_changed(self.project_state.learning_depth)
        self.guide_page.set_explored_ids(self.project_state.explored_concepts)

        # Prevent Train and Try Your LoRA from launching two simultaneous GPU workers
        self.test_page.set_gpu_busy_checker(
            lambda: "Training is currently running on Step 4." if self.train_page.is_running() else ""
        )
        self.train_page.set_gpu_busy_checker(
            lambda: "Try Your LoRA inference is currently running on Step 5." if self.test_page.is_running() else ""
        )

        self._refresh_mode_pill()
        self._refresh_project_header()
        install_scroll_wheel_guard(self)
        self.select_page(0)

    def _on_preset_applied(self) -> None:
        self._sync_all_pages()
        self._schedule_autosave()

    def _schedule_autosave(self) -> None:
        self._dirty = True
        self._refresh_project_header()
        if self._persist_enabled and self.config.project_name.strip():
            self._autosave_timer.start()

    def _run_autosave(self) -> None:
        if not self._persist_enabled or not self.config.project_name.strip():
            return
        try:
            saved = self.project_state.save_current_project(remember=True)
            if saved is not None:
                self._dirty = False
        except Exception:
            pass
        self._refresh_project_header()

    def flush_autosave(self) -> Optional[Path]:
        """Immediately save any pending project edits so switching or creating a project never drops changes."""
        self._autosave_timer.stop()
        if not self._persist_enabled or not self.config.project_name.strip():
            return None
        try:
            saved = self.project_state.save_current_project(remember=True)
            if saved is not None:
                self._dirty = False
                self._refresh_project_header()
                return saved
        except Exception:
            pass
        return None

    def _refresh_project_header(self) -> None:
        pname = self.config.project_name.strip() or "(unnamed project)"
        self.setWindowTitle(f"{pname} — {__app_name__} v{__version__}")
        display_btn = pname if len(pname) <= 22 else f"{pname[:20]}…"
        self.project_switcher_btn.setText(f"{display_btn.replace('&', '&&')} ▾")

        try:
            model_short = get_model_spec(self.config.get_model_family()).short_name
        except Exception:
            model_short = self.config.model_family
        if self.config.get_modality() == Modality.VOICE:
            ds_cnt = len(self.config.enabled_voice_dataset_dirs())
            ds_txt = f"{ds_cnt} dataset{'s' if ds_cnt != 1 else ''}" if ds_cnt else "No dataset"
        else:
            ds_txt = Path(self.config.dataset_dir).name if self.config.dataset_dir.strip() else "No dataset"
        self.project_meta_lbl.setText(f"{model_short} • {ds_txt}")

        if self._dirty:
            self.save_status_lbl.setText("Saving…" if self._autosave_timer.isActive() else "Unsaved")
            self.save_status_lbl.setStyleSheet("font-size: 10px; font-weight: 700; color: #FDE68A; background: transparent;")
        elif self.project_state.active_project_file is not None:
            self.save_status_lbl.setText("Saved ✓")
            self.save_status_lbl.setStyleSheet("font-size: 10px; font-weight: 700; color: #6EE7B7; background: transparent;")
        else:
            self.save_status_lbl.setText("Draft")
            self.save_status_lbl.setStyleSheet("font-size: 10px; font-weight: 700; color: #94A3B8; background: transparent;")

    def _rebuild_recent_projects_menu(self) -> None:
        self.project_switcher_menu.clear()
        recents = self.project_state.recent_project_entries()
        active_path = (
            str(self.project_state.active_project_file.resolve()).lower()
            if self.project_state.active_project_file is not None
            else ""
        )
        if recents:
            for entry in recents:
                p_str = entry["path"]
                is_cur = str(Path(p_str).resolve()).lower() == active_path if active_path else False
                prefix = "● " if is_cur else "   "
                lbl = f"{prefix}{entry['name']}  ({entry['modality'].title()})".replace("&", "&&")
                act = self.project_switcher_menu.addAction(lbl)
                act.triggered.connect(lambda _c=False, pf=p_str: self.open_project_file(pf))
            self.project_switcher_menu.addSeparator()
        new_act = self.project_switcher_menu.addAction("+ New LoRA Project")
        new_act.triggered.connect(self.start_new_project)
        open_act = self.project_switcher_menu.addAction("Open Project File…")
        open_act.triggered.connect(self._browse_open_project_file)

    def _browse_open_project_file(self) -> None:
        start = self.config.output_dir or default_output_dir()
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open LoRA Studio Project",
            start,
            "LoRA Studio Project (project.json config.json);;JSON Files (*.json)",
        )
        if path:
            self.open_project_file(path)

    def open_project_file(self, project_path: str) -> bool:
        """Flush current edits, open a saved project.json, and sync the whole workspace."""
        self.flush_autosave()
        if not self.project_state.load_config_file(project_path, remember=self._persist_enabled):
            return False
        self._dirty = False
        self.setup_page.reset_auto_sync_tracking()
        self._sync_all_pages()
        self._refresh_project_header()
        self.select_page(1)
        return True

    def _on_learning_depth_changed(self, depth: str) -> None:
        self.depth_switch.set_depth(depth, emit_signal=False)
        self.setup_page.set_learning_depth(depth)
        self.settings_page.set_learning_depth(depth)
        self.guide_page.set_learning_depth(depth)

    def _refresh_mode_pill(self) -> None:
        mod = self.config.get_modality()
        spec = get_modality_spec(mod)
        bg = {Modality.IMAGE: "#1D3557", Modality.TEXT: "#0D332B", Modality.VOICE: "#2B1E4A"}[mod]
        self.mode_pill.setText(f"Active Mode: {spec.name}")
        self.mode_pill.setStyleSheet(
            f"background-color: {bg}; color: {spec.accent_hex}; border: 1px solid {spec.accent_hex}; "
            "border-radius: 8px; padding: 6px 10px; font-size: 12px; font-weight: 700;"
        )
        step2_label = {
            Modality.IMAGE: "2.  Images && Captions",
            Modality.TEXT: "2.  Text Dataset (JSONL)",
            Modality.VOICE: "2.  Voice Clips && Text",
        }[mod]
        self._nav_buttons[2].setText(step2_label)

    def select_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for i, btn in enumerate(self._nav_buttons):
            btn.setProperty("active", "true" if i == index else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if index == 0:
            self.projects_page.refresh_async()
        elif index == 1:
            self.setup_page.refresh_from_config()
        elif index == 2:
            self.dataset_page.refresh_from_config()
        elif index == 3:
            self.settings_page.refresh_from_config()
        elif index == 4:
            self.train_page.refresh_preflight()
        elif index == 5:
            self.test_page.refresh_from_config()
        elif index == 6:
            self.guide_page.refresh_status()

    def start_new_project(self) -> None:
        """Flush unsaved changes on the current project, then reset to a clean new LoRA project on Step 1."""
        # CRITICAL: Never silently discard unsaved edits when starting a new project!
        if self._persist_enabled and (self._dirty or self.project_state.active_project_file is not None):
            self.flush_autosave()
        default_model = (
            ModelFamily.SDXL if (self.gpu_info.available and self.gpu_info.vram_total_gb >= 12.0) else ModelFamily.SD15
        )
        self.project_state.new_project(
            default_model,
            preset=QualityPreset.BEGINNER,
            project_name="new_lora_project",
            save_existing=False,  # already flushed above
        )
        self._dirty = False
        self.setup_page.reset_auto_sync_tracking()
        self._sync_all_pages()
        self._refresh_project_header()
        self.select_page(1)
        self.setup_page.focus_project_name()

    def load_run_config_into_studio(self, config_path: str) -> bool:
        """Flush current edits, reload a past run's config.json or project.json into the workspace, and jump to Step 3."""
        self.flush_autosave()
        if not self.project_state.load_config_file(config_path, remember=self._persist_enabled):
            return False
        self._dirty = False
        self.setup_page.reset_auto_sync_tracking()
        self._sync_all_pages()
        self._refresh_project_header()
        self.select_page(3)
        return True

    def try_lora_in_playground(self, lora_path: str) -> None:
        """Open Step 5 (Evaluate & Export) pre-loaded with the selected trained adapter."""
        self.test_page.set_lora_path(lora_path)
        self.select_page(5)

    def open_export_dialog(self, lora_path: str) -> None:
        """Open the 1-Click Export dialog for the selected trained LoRA."""
        dlg = ExportLoRADialog(
            lora_path,
            initial_dest=self.project_state.get_custom_export_dir(),
            on_dest_saved=self.project_state.set_custom_export_dir if self._persist_enabled else None,
            parent=self,
        )
        dlg.exec()

    def _on_training_completed(self, output_path: str) -> None:
        self.test_page.set_lora_path(output_path)
        if self._persist_enabled:
            self.project_state.save_current_project(remember=True)

    def _find_session_owner_project(self, session_dir: Path):
        out_roots = [Path(default_output_dir())]
        if self.config.output_dir:
            out_roots.append(Path(self.config.output_dir))
        extra_pfs = [Path(e["path"]) for e in self.project_state.recent_project_entries()]
        projects = scan_saved_projects(out_roots, extra_project_files=extra_pfs)
        return find_owning_project_for_dataset(session_dir, projects)

    def _current_project_owns_dataset(self, session_dir: Path) -> bool:
        try:
            sess_key = str(session_dir.expanduser().resolve()).lower()
        except OSError:
            sess_key = str(session_dir).strip().rstrip("/\\").lower()
        candidates = (
            self.config.all_voice_dataset_dirs()
            if self.config.get_modality() == Modality.VOICE
            else ([self.config.dataset_dir] if self.config.dataset_dir.strip() else [])
        )
        for d in candidates:
            try:
                d_key = str(Path(d).expanduser().resolve()).lower()
            except OSError:
                d_key = str(d).strip().rstrip("/\\").lower()
            if d_key == sess_key:
                return True
        return False

    def resume_builder_session(
        self,
        modality_value: str,
        session_path: str,
        *,
        attach_policy: str = "ask",
    ) -> None:
        """Launch the Guided Dataset Builder with a saved session, never silently hijacking an unrelated open project.

        `attach_policy`: `"ask"` (default interactive prompt when dataset belongs to another project or current project
        already has a different dataset), `"open_owner"`, `"attach_current"`, or `"cancel"`.
        """
        self.flush_autosave()
        sess_file = Path(session_path)
        sess_dir = sess_file.parent if sess_file.is_file() else sess_file

        already_attached = self._current_project_owns_dataset(sess_dir)
        owner = self._find_session_owner_project(sess_dir)
        cur_has_other_ds = bool(self.config.dataset_dir.strip()) and not already_attached
        owner_is_other = False
        if owner is not None:
            cur_pid = self.config.project_id.strip()
            cur_pfile = (
                str(self.project_state.active_project_file.resolve()).lower()
                if self.project_state.active_project_file is not None
                else ""
            )
            owner_pfile = str(owner.project_file.resolve()).lower()
            owner_is_other = (bool(cur_pid) and bool(owner.project_id) and cur_pid != owner.project_id) or (
                owner_pfile != cur_pfile
            )

        attach_to_current = already_attached or (owner is None and not cur_has_other_ds)

        if not attach_to_current:
            choice = attach_policy
            if choice == "ask":
                msg = QMessageBox(self)
                msg.setWindowTitle("Which Project Should Open This Dataset?")
                ds_name = sess_dir.name
                cur_name = self.config.project_name or "(current project)"
                if owner is not None and owner_is_other:
                    msg.setText(
                        f"The recording session '{ds_name}' belongs to project '{owner.project_name}', "
                        f"not your currently open project '{cur_name}'."
                    )
                    open_btn = msg.addButton(f"Open '{owner.project_name}' && Resume", QMessageBox.ButtonRole.AcceptRole)
                    attach_btn = msg.addButton(f"Attach to '{cur_name}'", QMessageBox.ButtonRole.ActionRole)
                    cancel_btn = msg.addButton(QMessageBox.StandardButton.Cancel)
                    msg.exec()
                    clicked = msg.clickedButton()
                    if clicked == open_btn:
                        choice = "open_owner"
                    elif clicked == attach_btn:
                        choice = "attach_current"
                    else:
                        choice = "cancel"
                else:
                    msg.setText(
                        f"Your currently open project '{cur_name}' already uses a different dataset "
                        f"('{Path(self.config.dataset_dir).name}').\n\n"
                        f"Do you want to edit '{ds_name}' without changing '{cur_name}', or attach '{ds_name}' to '{cur_name}'?"
                    )
                    edit_only_btn = msg.addButton("Edit Session Only (Keep Current Project)", QMessageBox.ButtonRole.AcceptRole)
                    attach_btn = msg.addButton(f"Attach to '{cur_name}'", QMessageBox.ButtonRole.ActionRole)
                    cancel_btn = msg.addButton(QMessageBox.StandardButton.Cancel)
                    msg.exec()
                    clicked = msg.clickedButton()
                    if clicked == edit_only_btn:
                        choice = "edit_only"
                    elif clicked == attach_btn:
                        choice = "attach_current"
                    else:
                        choice = "cancel"

            if choice == "cancel":
                return
            if choice == "open_owner" and owner is not None:
                if self.project_state.load_config_file(owner.project_file, remember=self._persist_enabled):
                    self._dirty = False
                    self.setup_page.reset_auto_sync_tracking()
                    self._sync_all_pages()
                    self._refresh_project_header()
                    attach_to_current = True
            elif choice == "attach_current":
                attach_to_current = True
            elif choice == "edit_only":
                attach_to_current = False

        try:
            mod = Modality(modality_value)
        except Exception:
            mod = self.config.get_modality()
        cur_model = self.config.get_model_family() if self.config.get_modality() == mod else None
        cur_preset = self.config.get_preset() if cur_model is not None else None

        dlg = DatasetBuilderDialog(
            mod,
            current_model=cur_model,
            current_preset=cur_preset,
            project_name=self.config.project_name if attach_to_current else sess_dir.name,
            initial_trigger_word=self.config.trigger_word,
            initial_speaker_name=self.config.speaker_name if attach_to_current else sess_dir.name,
            resume_session_path=sess_file,
            parent=self,
        )
        accepted = dlg.exec() == DatasetBuilderDialog.DialogCode.Accepted and dlg.result_data is not None
        if accepted and dlg.result_data is not None and attach_to_current:
            if self.config.get_modality() != mod:
                gpu_gb = self.gpu_info.vram_total_gb if self.gpu_info.available else 0.0
                self.project_state.set_modality(mod, gpu_vram_gb=gpu_gb)
            self.dataset_page.apply_builder_result(dlg.result_data)
            self._sync_all_pages()
            if self._persist_enabled:
                self.project_state.save_current_project(remember=True)
                self._dirty = False
            self._refresh_project_header()
            self.select_page(2)
        elif self.stack.currentIndex() == 0:
            self.projects_page.refresh_async()

    def _sync_all_pages(self) -> None:
        self._refresh_mode_pill()
        self._refresh_project_header()
        self.setup_page.refresh_from_config()
        self.dataset_page.refresh_from_config()
        self.settings_page.refresh_from_config()
        self.train_page.refresh_preflight()
        self.test_page.refresh_from_config()

    def _on_project_name_changed(self) -> None:
        """Lightweight sync when editing LoRA Name on Step 1 (never triggers disk scans per keystroke)."""
        self.dataset_page.sync_trigger_display()
        self.settings_page.refresh_from_config()
        self.train_page.schedule_preflight()
        self._schedule_autosave()

    def _on_dataset_or_settings_changed(self) -> None:
        self.setup_page.refresh_from_config()
        # Debounced so typing in Settings or Dataset never triggers synchronous scans per keystroke
        self.train_page.schedule_preflight()
        self._schedule_autosave()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._autosave_timer.stop()
        if self._persist_enabled and self.config.project_name.strip():
            try:
                self.project_state.save_current_project(remember=True)
            except Exception:
                pass
        self.settings_page.shutdown()
        self.train_page.shutdown()
        self.test_page.shutdown()
        self.projects_page.shutdown()
        super().closeEvent(event)
