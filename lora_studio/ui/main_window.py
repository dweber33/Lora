"""Main native desktop window with multi-modal sidebar navigation."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lora_studio import __app_name__, __version__
from lora_studio.core.config import TrainingConfig, default_output_dir
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset, get_modality_spec
from lora_studio.core.project_state import ProjectState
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

        # Active modality pill
        self.mode_pill = QLabel()
        self.mode_pill.setAlignment(Qt.AlignmentFlag.AlignCenter)
        sb_layout.addWidget(self.mode_pill)
        sb_layout.addSpacing(10)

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
        self.projects_page = ProjectsPage(self.config)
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
        self.projects_page.resume_session_requested.connect(self.resume_builder_session)
        self.projects_page.load_config_requested.connect(self.load_run_config_into_studio)
        self.projects_page.try_lora_requested.connect(self.try_lora_in_playground)
        self.projects_page.export_lora_requested.connect(self.open_export_dialog)

        self.setup_page.preset_applied.connect(self._sync_all_pages)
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
        install_scroll_wheel_guard(self)
        self.select_page(0)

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
        """Reset to a clean new LoRA project and jump straight to Step 1 (Project & Preset)."""
        default_model = (
            ModelFamily.SDXL if (self.gpu_info.available and self.gpu_info.vram_total_gb >= 12.0) else ModelFamily.SD15
        )
        self.project_state.new_project(default_model, preset=QualityPreset.BEGINNER, project_name="new_lora_project")
        self.setup_page.reset_auto_sync_tracking()
        self._sync_all_pages()
        self.select_page(1)
        self.setup_page.focus_project_name()

    def load_run_config_into_studio(self, config_path: str) -> bool:
        """Reload a past run's config.json or project.json into the workspace and jump to Step 3."""
        if not self.project_state.load_config_file(config_path, remember=self._persist_enabled):
            return False
        self.setup_page.reset_auto_sync_tracking()
        self._sync_all_pages()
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

    def resume_builder_session(self, modality_value: str, session_path: str) -> None:
        """Launch the Guided Dataset Builder straight into Stage 3 with a saved session restored."""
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
            project_name=self.config.project_name,
            initial_trigger_word=self.config.trigger_word,
            initial_speaker_name=self.config.speaker_name,
            resume_session_path=Path(session_path),
            parent=self,
        )
        accepted = dlg.exec() == DatasetBuilderDialog.DialogCode.Accepted and dlg.result_data is not None
        if accepted and dlg.result_data is not None:
            if self.config.get_modality() != mod:
                gpu_gb = self.gpu_info.vram_total_gb if self.gpu_info.available else 0.0
                self.project_state.set_modality(mod, gpu_vram_gb=gpu_gb)
            self.dataset_page.apply_builder_result(dlg.result_data)
            self._sync_all_pages()
            if self._persist_enabled:
                self.project_state.save_current_project(remember=True)
            self.select_page(2)
        elif self.stack.currentIndex() == 0:
            self.projects_page.refresh_async()

    def _sync_all_pages(self) -> None:
        self._refresh_mode_pill()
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

    def _on_dataset_or_settings_changed(self) -> None:
        self.setup_page.refresh_from_config()
        # Debounced so typing in Settings or Dataset never triggers synchronous scans per keystroke
        self.train_page.schedule_preflight()

    def closeEvent(self, event) -> None:  # noqa: N802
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
