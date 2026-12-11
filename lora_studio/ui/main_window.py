"""Main native desktop window with multi-modal sidebar navigation."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import List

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
from lora_studio.core.system_info import query_gpu_info
from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog
from lora_studio.ui.pages.dataset_page import DatasetPage
from lora_studio.ui.pages.guide_page import GuidePage
from lora_studio.ui.pages.projects_page import ProjectsPage
from lora_studio.ui.pages.settings_page import SettingsPage
from lora_studio.ui.pages.setup_page import SetupPage
from lora_studio.ui.pages.test_page import TestLoRAPage
from lora_studio.ui.pages.train_page import TrainPage


class MainWindow(QMainWindow):
    """Top-level native desktop window for LoRA Studio."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"{__app_name__} v{__version__} — Guided Image, Text & Voice LoRA Trainer")
        self.resize(1280, 840)
        self.setMinimumSize(1040, 700)

        self.gpu_info = query_gpu_info()
        default_model = (
            ModelFamily.SDXL if (self.gpu_info.available and self.gpu_info.vram_total_gb >= 12.0) else ModelFamily.SD15
        )
        self.config = TrainingConfig.from_preset(default_model, QualityPreset.BEGINNER)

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
        ws_hdr.setStyleSheet(
            "font-size: 10px; font-weight: 700; color: #64748B; letter-spacing: 0.8px; "
            "padding-left: 6px; background: transparent;"
        )
        sb_layout.addWidget(ws_hdr)

        nav_labels = [
            "◫  Projects && Stats",
            "1.  Project && Preset",
            "2.  Dataset && Labels",
            "3.  Tuning && Advanced",
            "4.  Train && Monitor",
            "5.  Try Your LoRA",
            "★  Learn && Setup",
        ]
        self._nav_buttons: List[QPushButton] = []
        for idx, text in enumerate(nav_labels):
            if idx == 1:
                sb_layout.addSpacing(10)
                step_hdr = QLabel("GUIDED WORKFLOW")
                step_hdr.setStyleSheet(
                    "font-size: 10px; font-weight: 700; color: #64748B; letter-spacing: 0.8px; "
                    "padding-left: 6px; background: transparent;"
                )
                sb_layout.addWidget(step_hdr)
            elif idx == 6:
                sb_layout.addSpacing(10)
                help_hdr = QLabel("HELP & ENGINE")
                help_hdr.setStyleSheet(
                    "font-size: 10px; font-weight: 700; color: #64748B; letter-spacing: 0.8px; "
                    "padding-left: 6px; background: transparent;"
                )
                sb_layout.addWidget(help_hdr)
            btn = QPushButton(text)
            btn.setObjectName("NavButton")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, page_idx=idx: self.select_page(page_idx))
            self._nav_buttons.append(btn)
            sb_layout.addWidget(btn)

        sb_layout.addStretch()

        # Bottom Hardware Pill
        gpu_card = QFrame()
        gpu_card.setObjectName("Card")
        gpu_layout = QVBoxLayout(gpu_card)
        gpu_layout.setContentsMargins(12, 10, 12, 10)
        gpu_layout.setSpacing(2)

        gpu_title = QLabel("HARDWARE")
        gpu_title.setStyleSheet("font-size: 10px; font-weight: 700; color: #64748B; background: transparent;")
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
        self.train_page.run_completed.connect(self.test_page.set_lora_path)
        self.guide_page.environment_updated.connect(self.train_page.invalidate_env_cache)

        # Prevent Train and Try Your LoRA from launching two simultaneous GPU workers
        self.test_page.set_gpu_busy_checker(
            lambda: "Training is currently running on Step 4." if self.train_page.is_running() else ""
        )
        self.train_page.set_gpu_busy_checker(
            lambda: "Try Your LoRA inference is currently running on Step 5." if self.test_page.is_running() else ""
        )

        self._refresh_mode_pill()
        self.select_page(0)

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
        existing_output_dir = self.config.output_dir or default_output_dir()
        fresh = TrainingConfig.from_preset(
            default_model,
            QualityPreset.BEGINNER,
            project_name="new_lora_project",
            trigger_word="ohwx_new_lora_project",
            dataset_dir="",
            output_dir=existing_output_dir,
        )
        fresh.speaker_name = "new_lora_project"
        for field_name, val in asdict(fresh).items():
            setattr(self.config, field_name, val)
        self.setup_page.reset_auto_sync_tracking()
        self._sync_all_pages()
        self.select_page(1)
        self.setup_page.focus_project_name()

    def load_run_config_into_studio(self, config_path: str) -> bool:
        """Reload a past run's config.json into Steps 1–4 and jump to Step 3 (Tuning & Advanced)."""
        p = Path(config_path)
        if not p.is_file():
            return False
        loaded = TrainingConfig.load_json(p)
        for field_name, val in asdict(loaded).items():
            setattr(self.config, field_name, val)
        self.setup_page.reset_auto_sync_tracking()
        self._sync_all_pages()
        self.select_page(3)
        return True

    def try_lora_in_playground(self, lora_path: str) -> None:
        """Open Step 5 (Try Your LoRA) pre-loaded with the selected trained adapter."""
        self.test_page.set_lora_path(lora_path)
        self.select_page(5)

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
                self.setup_page._on_modality_clicked(mod.value)
            self.dataset_page.apply_builder_result(dlg.result_data)
            self._sync_all_pages()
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
        self.train_page.shutdown()
        self.test_page.shutdown()
        self.projects_page.shutdown()
        super().closeEvent(event)
