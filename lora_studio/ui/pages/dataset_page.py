"""Step 2: Multi-Modal Dataset Studio (Images + Captions, Text JSONL Editor, Voice Clips + Transcripts)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QIcon, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.config import TrainingConfig
from lora_studio.core.dataset import (
    DatasetItem,
    DatasetSummary,
    HealthCheck,
    auto_generate_starter_captions,
    compute_dataset_checks,
    prepend_trigger_word,
    scan_dataset,
    write_caption,
)
from lora_studio.core.dataset_builder import default_datasets_dir
from lora_studio.core.presets import Modality
from lora_studio.core.text_dataset import (
    TextDatasetSummary,
    TextExample,
    create_starter_text_dataset,
    save_text_dataset,
    scan_text_dataset,
)
from lora_studio.core.voice_dataset import (
    VOICE_MIN_SAMPLE_RATE_OPTIONS,
    VoiceClip,
    VoiceDatasetSummary,
    auto_create_starter_transcripts,
    export_metadata_csv,
    resolve_expressive_tag_policy,
    scan_voice_dataset,
    write_transcript,
)
from lora_studio.ui.dataset_builder_dialog import DatasetBuilderDialog, VoiceAudioController
from lora_studio.ui.edu_widgets import DatasetInsightWidget
from lora_studio.ui.pages.test_page import WaveformPreviewWidget
from lora_studio.ui.theme import PALETTE
from lora_studio.ui.widgets import FolderDropZone


def _format_health_html(checks: List[HealthCheck]) -> str:
    color_map = {"ok": PALETTE["success"], "warn": PALETTE["warning"], "error": PALETTE["danger"]}
    icon_map = {"ok": "●", "warn": "▲", "error": "✕"}
    lines = []
    for chk in checks:
        color = color_map.get(chk.status, "#94A3B8")
        icon = icon_map.get(chk.status, "•")
        lines.append(
            f"<div style='margin-bottom:6px;'>"
            f"<span style='color:{color}; font-weight:700;'>{icon} {chk.title}</span><br/>"
            f"<span style='color:#94A3B8;'>{chk.detail}</span></div>"
        )
    return "".join(lines) or "Ready."


def _make_health_card(title_text: str) -> tuple[QFrame, QLabel]:
    card = QFrame()
    card.setObjectName("Card")
    layout = QVBoxLayout(card)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(6)
    heading = QLabel(title_text)
    heading.setObjectName("SectionTitle")
    layout.addWidget(heading)

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    body = QLabel("Select a dataset to run automatic readiness checks.")
    body.setWordWrap(True)
    body.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
    body.setStyleSheet("font-size: 12px; background: transparent;")
    scroll.setWidget(body)
    layout.addWidget(scroll, 1)
    return card, body


class DatasetPage(QWidget):
    """Step 2: Automatically switches between Image, Text (LLM), and Voice dataset managers."""

    dataset_changed = Signal()
    preset_recommended = Signal()
    next_requested = Signal()

    def __init__(self, config: TrainingConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config

        # Active summaries per modality
        self.summary: DatasetSummary = DatasetSummary(folder=None)
        self.text_summary: TextDatasetSummary = TextDatasetSummary(path=None)
        self.voice_summary: VoiceDatasetSummary = VoiceDatasetSummary(folder=None)

        self._current_image_item: Optional[DatasetItem] = None
        self._current_text_index: int = -1
        self._current_voice_clip: Optional[VoiceClip] = None
        self._syncing_voice_filters: bool = False
        self._syncing_voice_list: bool = False
        self._voice_cat_actions: dict[str, QAction] = {}
        self._thumb_cache: dict[tuple[str, int], QIcon] = {}
        self._loaded_image_folder: str = ""

        root = QVBoxLayout(self)
        root.setContentsMargins(28, 22, 28, 22)
        root.setSpacing(12)

        header_row = QHBoxLayout()
        header_col = QVBoxLayout()
        header_col.setSpacing(2)
        self.page_title = QLabel("Step 2 — Prepare Your Training Dataset")
        self.page_title.setObjectName("PageTitle")
        header_col.addWidget(self.page_title)

        self.page_subtitle = QLabel()
        self.page_subtitle.setObjectName("PageSubtitle")
        self.page_subtitle.setWordWrap(True)
        header_col.addWidget(self.page_subtitle)
        header_row.addLayout(header_col, 1)

        self.builder_btn = QPushButton("✨ Guided Dataset Builder")
        self.builder_btn.setObjectName("PrimaryButton")
        self.builder_btn.setToolTip(
            "Step-by-step novice wizard that walks you through building a great dataset for your exact goal."
        )
        self.builder_btn.clicked.connect(lambda _checked=False: self.open_dataset_builder())
        header_row.addWidget(self.builder_btn, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header_row)

        self.insight_widget = DatasetInsightWidget()
        root.addWidget(self.insight_widget)

        self.mode_stack = QStackedWidget()
        self.mode_stack.addWidget(self._build_image_panel())  # 0: IMAGE
        self.mode_stack.addWidget(self._build_text_panel())   # 1: TEXT
        self.mode_stack.addWidget(self._build_voice_panel())  # 2: VOICE
        root.addWidget(self.mode_stack, 1)

        footer = QHBoxLayout()
        footer.addStretch()
        next_btn = QPushButton("Next: Tuning && Advanced →")
        next_btn.setObjectName("PrimaryButton")
        next_btn.clicked.connect(self.next_requested.emit)
        footer.addWidget(next_btn)
        root.addLayout(footer)

        self.refresh_from_config()

    # ------------------------------------------------------------------
    # IMAGE PANEL (Index 0)
    # ------------------------------------------------------------------
    def _build_image_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        self.drop_zone = FolderDropZone()
        self.drop_zone.folder_dropped.connect(self._set_folder)
        layout.addWidget(self.drop_zone)

        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        self.folder_edit = QLineEdit()
        self.folder_edit.setPlaceholderText("Select a folder containing your training images...")
        self.folder_edit.editingFinished.connect(lambda: self._set_folder(self.folder_edit.text().strip()))
        path_row.addWidget(self.folder_edit, 1)

        browse_btn = QPushButton("Browse Folder…")
        browse_btn.setObjectName("SecondaryButton")
        browse_btn.clicked.connect(self._browse_image_folder)
        path_row.addWidget(browse_btn)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setObjectName("SecondaryButton")
        refresh_btn.clicked.connect(self.refresh_dataset)
        path_row.addWidget(refresh_btn)
        layout.addLayout(path_row)

        helper_card = QFrame()
        helper_card.setObjectName("Card")
        helper_row = QHBoxLayout(helper_card)
        helper_row.setContentsMargins(14, 10, 14, 10)
        helper_row.setSpacing(10)

        tw_label = QLabel("Trigger Word:")
        tw_label.setStyleSheet("font-weight: 600; background: transparent;")
        helper_row.addWidget(tw_label)

        self.trigger_edit = QLineEdit()
        self.trigger_edit.setFixedWidth(180)
        self.trigger_edit.setPlaceholderText("e.g. ohwx_dog")
        self.trigger_edit.textChanged.connect(self._on_trigger_changed)
        helper_row.addWidget(self.trigger_edit)

        self.auto_cap_btn = QPushButton("Auto-Fill Missing Captions")
        self.auto_cap_btn.setObjectName("SecondaryButton")
        self.auto_cap_btn.clicked.connect(self._auto_fill_captions)
        helper_row.addWidget(self.auto_cap_btn)

        self.prepend_btn = QPushButton("Prepend Trigger Word to All")
        self.prepend_btn.setObjectName("SecondaryButton")
        self.prepend_btn.clicked.connect(self._prepend_trigger)
        helper_row.addWidget(self.prepend_btn)
        helper_row.addStretch()
        layout.addWidget(helper_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        left_panel = QFrame()
        left_panel.setObjectName("Card")
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(12, 12, 12, 12)
        left_layout.setSpacing(8)

        self.count_label = QLabel("Images (0)")
        self.count_label.setObjectName("SectionTitle")
        left_layout.addWidget(self.count_label)

        self.image_list = QListWidget()
        self.image_list.setIconSize(QSize(56, 56))
        self.image_list.currentRowChanged.connect(self._on_image_selected)
        left_layout.addWidget(self.image_list, 1)
        splitter.addWidget(left_panel)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(12)

        editor_card = QFrame()
        editor_card.setObjectName("Card")
        ed_layout = QVBoxLayout(editor_card)
        ed_layout.setContentsMargins(14, 14, 14, 14)
        ed_layout.setSpacing(10)

        preview_row = QHBoxLayout()
        preview_row.setSpacing(14)

        self.preview_label = QLabel("Select an image to preview")
        self.preview_label.setFixedSize(140, 140)
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setStyleSheet(
            f"background-color: {PALETTE['bg_canvas']}; border: 1px solid {PALETTE['border']}; "
            f"border-radius: 8px; color: {PALETTE['text_muted']};"
        )
        preview_row.addWidget(self.preview_label)

        meta_col = QVBoxLayout()
        meta_col.setSpacing(6)
        self.selected_name = QLabel("No image selected")
        self.selected_name.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
        self.selected_name.setWordWrap(True)
        meta_col.addWidget(self.selected_name)

        self.selected_meta = QLabel("Click any photo on the left to inspect or edit its caption.")
        self.selected_meta.setObjectName("HelperText")
        self.selected_meta.setWordWrap(True)
        meta_col.addWidget(self.selected_meta)

        cap_tip = QLabel(
            "Tip: Describe the photo naturally — include your trigger word plus background/lighting so the AI separates your subject."
        )
        cap_tip.setStyleSheet("font-size: 11px; color: #93C5FD; background: transparent;")
        cap_tip.setWordWrap(True)
        meta_col.addWidget(cap_tip)
        meta_col.addStretch()
        preview_row.addLayout(meta_col, 1)
        ed_layout.addLayout(preview_row)

        cap_header = QHBoxLayout()
        cap_lbl = QLabel("Image Caption (.txt)")
        cap_lbl.setStyleSheet("font-weight: 600; background: transparent;")
        cap_header.addWidget(cap_lbl)
        cap_header.addStretch()

        self.save_cap_btn = QPushButton("Save Caption")
        self.save_cap_btn.setObjectName("PrimaryButton")
        self.save_cap_btn.setEnabled(False)
        self.save_cap_btn.clicked.connect(self._save_current_caption)
        cap_header.addWidget(self.save_cap_btn)
        ed_layout.addLayout(cap_header)

        self.caption_edit = QPlainTextEdit()
        self.caption_edit.setMaximumHeight(74)
        self.caption_edit.setPlaceholderText("e.g. ohwx_subject sitting in a sunny park, soft natural lighting")
        self.caption_edit.setEnabled(False)
        ed_layout.addWidget(self.caption_edit)

        right_layout.addWidget(editor_card)
        health_card, self.health_body = _make_health_card("Dataset Readiness Checklist")
        right_layout.addWidget(health_card, 1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)
        return panel

    # ------------------------------------------------------------------
    # TEXT / LLM PANEL (Index 1)
    # ------------------------------------------------------------------
    def _build_text_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        self.text_path_edit = QLineEdit()
        self.text_path_edit.setPlaceholderText("Select a .jsonl, .json, or .csv dataset file...")
        self.text_path_edit.editingFinished.connect(lambda: self._set_text_file(self.text_path_edit.text().strip()))
        path_row.addWidget(self.text_path_edit, 1)

        browse_btn = QPushButton("Browse File…")
        browse_btn.setObjectName("SecondaryButton")
        browse_btn.clicked.connect(self._browse_text_file)
        path_row.addWidget(browse_btn)

        starter_btn = QPushButton("Create Starter Dataset…")
        starter_btn.setObjectName("PrimaryButton")
        starter_btn.setToolTip("Creates a ready-to-edit 5-example .jsonl template so you can start right away.")
        starter_btn.clicked.connect(self._create_starter_text)
        path_row.addWidget(starter_btn)
        layout.addLayout(path_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        left_card = QFrame()
        left_card.setObjectName("Card")
        left_col = QVBoxLayout(left_card)
        left_col.setContentsMargins(12, 12, 12, 12)
        left_col.setSpacing(8)

        list_hdr = QHBoxLayout()
        self.text_count_label = QLabel("Examples (0)")
        self.text_count_label.setObjectName("SectionTitle")
        list_hdr.addWidget(self.text_count_label, 1)

        add_ex_btn = QPushButton("+ Add")
        add_ex_btn.setObjectName("SecondaryButton")
        add_ex_btn.clicked.connect(self._add_text_example)
        list_hdr.addWidget(add_ex_btn)

        del_ex_btn = QPushButton("Remove")
        del_ex_btn.setObjectName("SecondaryButton")
        del_ex_btn.clicked.connect(self._delete_text_example)
        list_hdr.addWidget(del_ex_btn)
        left_col.addLayout(list_hdr)

        self.text_list = QListWidget()
        self.text_list.currentRowChanged.connect(self._on_text_selected)
        left_col.addWidget(self.text_list, 1)
        splitter.addWidget(left_card)

        right_panel = QWidget()
        right_col = QVBoxLayout(right_panel)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(12)

        ed_card = QFrame()
        ed_card.setObjectName("Card")
        ed_layout = QVBoxLayout(ed_card)
        ed_layout.setContentsMargins(14, 14, 14, 14)
        ed_layout.setSpacing(8)

        top_bar = QHBoxLayout()
        ed_title = QLabel("Prompt → Ideal Response Editor")
        ed_title.setObjectName("SectionTitle")
        top_bar.addWidget(ed_title, 1)

        self.save_text_btn = QPushButton("Save Example to File")
        self.save_text_btn.setObjectName("PrimaryButton")
        self.save_text_btn.setEnabled(False)
        self.save_text_btn.clicked.connect(self._save_current_text_example)
        top_bar.addWidget(self.save_text_btn)
        ed_layout.addLayout(top_bar)

        lbl_sys = QLabel("System Instruction (optional)")
        lbl_sys.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8; background: transparent;")
        ed_layout.addWidget(lbl_sys)
        self.text_system_edit = QLineEdit()
        self.text_system_edit.setPlaceholderText("Leave blank to use the default system prompt from Step 3")
        self.text_system_edit.setEnabled(False)
        ed_layout.addWidget(self.text_system_edit)

        self.multiturn_note = QLabel("")
        self.multiturn_note.setStyleSheet("font-size: 11px; color: #6EE7B7; background: transparent;")
        self.multiturn_note.setVisible(False)
        ed_layout.addWidget(self.multiturn_note)

        lbl_p = QLabel("User Prompt / Question")
        lbl_p.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8; background: transparent;")
        ed_layout.addWidget(lbl_p)
        self.text_prompt_edit = QPlainTextEdit()
        self.text_prompt_edit.setMaximumHeight(80)
        self.text_prompt_edit.setEnabled(False)
        ed_layout.addWidget(self.text_prompt_edit)

        lbl_r = QLabel("Ideal Model Response")
        lbl_r.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8; background: transparent;")
        ed_layout.addWidget(lbl_r)
        self.text_response_edit = QPlainTextEdit()
        self.text_response_edit.setMaximumHeight(110)
        self.text_response_edit.setEnabled(False)
        ed_layout.addWidget(self.text_response_edit)

        right_col.addWidget(ed_card)
        text_health_card, self.text_health_body = _make_health_card("Text Dataset Readiness Checklist")
        right_col.addWidget(text_health_card, 1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)
        return panel

    # ------------------------------------------------------------------
    # VOICE / AUDIO PANEL (Index 2)
    # ------------------------------------------------------------------
    def _build_voice_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.voice_drop_zone = FolderDropZone()
        self.voice_drop_zone.setMaximumHeight(76)
        self.voice_drop_zone.title_label.setText("Drag & drop your voice audio clips folder here")
        self.voice_drop_zone.sub_label.setText(
            "Supports WAV (recommended), FLAC, MP3, OGG • Reads matching .txt transcripts or metadata.csv"
        )
        self.voice_drop_zone.folder_dropped.connect(self._set_voice_folder)
        layout.addWidget(self.voice_drop_zone)

        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        self.voice_folder_edit = QLineEdit()
        self.voice_folder_edit.setPlaceholderText("Select a folder containing short 3–15s spoken audio clips...")
        self.voice_folder_edit.editingFinished.connect(lambda: self._set_voice_folder(self.voice_folder_edit.text().strip()))
        path_row.addWidget(self.voice_folder_edit, 1)

        browse_btn = QPushButton("Browse Folder…")
        browse_btn.setObjectName("SecondaryButton")
        browse_btn.clicked.connect(self._browse_voice_folder)
        path_row.addWidget(browse_btn)

        auto_tx_btn = QPushButton("Auto-Fill Missing Transcripts")
        auto_tx_btn.setObjectName("SecondaryButton")
        auto_tx_btn.clicked.connect(self._auto_fill_transcripts)
        path_row.addWidget(auto_tx_btn)

        export_csv_btn = QPushButton("Export metadata.csv")
        export_csv_btn.setObjectName("SecondaryButton")
        export_csv_btn.clicked.connect(self._export_voice_csv)
        path_row.addWidget(export_csv_btn)
        layout.addLayout(path_row)

        # Multi-Dataset Support: Included Voice Datasets panel (Primary + Extra toggleable folders)
        self.voice_datasets_card = QFrame()
        self.voice_datasets_card.setObjectName("Card")
        vd_col = QVBoxLayout(self.voice_datasets_card)
        vd_col.setContentsMargins(12, 7, 12, 7)
        vd_col.setSpacing(4)

        vd_hdr_row = QHBoxLayout()
        vd_hdr_row.setSpacing(8)
        vd_title = QLabel("Included Voice Datasets")
        vd_title.setStyleSheet("font-size: 12px; font-weight: 700; color: #F1F5F9; background: transparent;")
        vd_hdr_row.addWidget(vd_title)

        self.voice_datasets_badge = QLabel("No folders added yet")
        self.voice_datasets_badge.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        vd_hdr_row.addWidget(self.voice_datasets_badge, 1)

        self.add_voice_folder_btn = QPushButton("+ Add Dataset Folder…")
        self.add_voice_folder_btn.setObjectName("SecondaryButton")
        self.add_voice_folder_btn.setToolTip(
            "Combine clips from multiple voice dataset folders (for example, your Studio Classic and Everyday Easy recordings) into one training run."
        )
        self.add_voice_folder_btn.clicked.connect(self._browse_extra_voice_folder)
        vd_hdr_row.addWidget(self.add_voice_folder_btn)
        vd_col.addLayout(vd_hdr_row)

        self.voice_datasets_rows_layout = QVBoxLayout()
        self.voice_datasets_rows_layout.setContentsMargins(0, 0, 0, 0)
        self.voice_datasets_rows_layout.setSpacing(4)
        vd_col.addLayout(self.voice_datasets_rows_layout)
        self._voice_folder_checkboxes: dict[str, QCheckBox] = {}
        layout.addWidget(self.voice_datasets_card)

        # Model-Aware + Manual Non-Destructive Dataset Filter Bar
        filter_card = QFrame()
        filter_card.setObjectName("Card")
        filter_col = QVBoxLayout(filter_card)
        filter_col.setContentsMargins(12, 7, 12, 7)
        filter_col.setSpacing(4)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(10)

        tag_lbl = QLabel("Expressive Tags:")
        tag_lbl.setStyleSheet("font-size: 12px; font-weight: 600; background: transparent;")
        filter_row.addWidget(tag_lbl)

        self.voice_tag_filter_combo = QComboBox()
        self.voice_tag_filter_combo.addItem("Auto (Model Default)", "auto")
        self.voice_tag_filter_combo.addItem("Include All (keep <gasp>/<laugh>)", "include")
        self.voice_tag_filter_combo.addItem("Exclude Tagged Clips", "exclude")
        self.voice_tag_filter_combo.setMinimumWidth(210)
        self.voice_tag_filter_combo.setToolTip(
            "Controls clips with inline non-verbal tags (<gasp>, <laugh>, <sigh>, etc.). "
            "Auto includes them for Orpheus 3B and skips them for VoxCPM2, SpeechT5, and Whisper — non-destructively."
        )
        self.voice_tag_filter_combo.currentIndexChanged.connect(self._on_voice_filter_controls_changed)
        filter_row.addWidget(self.voice_tag_filter_combo)

        sr_lbl = QLabel("Min Sample Rate:")
        sr_lbl.setStyleSheet("font-size: 12px; font-weight: 600; background: transparent;")
        filter_row.addWidget(sr_lbl)

        self.voice_sr_filter_combo = QComboBox()
        for sr_label, sr_val in VOICE_MIN_SAMPLE_RATE_OPTIONS:
            self.voice_sr_filter_combo.addItem(sr_label, sr_val)
        self.voice_sr_filter_combo.setMinimumWidth(175)
        self.voice_sr_filter_combo.setToolTip(
            "Filter out lower-rate clips (e.g. 16 kHz Bluetooth) to train on pure ≥ 24 kHz or 48 kHz recordings without duplicating folders."
        )
        self.voice_sr_filter_combo.currentIndexChanged.connect(self._on_voice_filter_controls_changed)
        filter_row.addWidget(self.voice_sr_filter_combo)

        self.voice_cat_filter_btn = QPushButton("Categories (All) ▾")
        self.voice_cat_filter_btn.setObjectName("SecondaryButton")
        self.voice_cat_filter_btn.setToolTip(
            "Include or exclude specific script categories from voice_session.json (non-destructive)."
        )
        self.voice_cat_menu = QMenu(self)
        self.voice_cat_filter_btn.setMenu(self.voice_cat_menu)
        self.voice_cat_filter_btn.setVisible(False)
        filter_row.addWidget(self.voice_cat_filter_btn)

        filter_row.addStretch()

        self.voice_filter_reset_btn = QPushButton("Reset to Model Default")
        self.voice_filter_reset_btn.setObjectName("SecondaryButton")
        self.voice_filter_reset_btn.setToolTip("Reset expressive tags, sample rate, categories, and manual clip checkboxes.")
        self.voice_filter_reset_btn.clicked.connect(self._reset_voice_filters)
        filter_row.addWidget(self.voice_filter_reset_btn)
        filter_col.addLayout(filter_row)

        self.voice_filter_summary_lbl = QLabel("No audio clips loaded")
        self.voice_filter_summary_lbl.setWordWrap(True)
        self.voice_filter_summary_lbl.setStyleSheet(
            "font-size: 12px; font-weight: 600; color: #93C5FD; background: transparent;"
        )
        filter_col.addWidget(self.voice_filter_summary_lbl)
        layout.addWidget(filter_card)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        left_card = QFrame()
        left_card.setObjectName("Card")
        left_col = QVBoxLayout(left_card)
        left_col.setContentsMargins(12, 12, 12, 12)
        left_col.setSpacing(8)

        self.voice_count_label = QLabel("Audio Clips (0)")
        self.voice_count_label.setObjectName("SectionTitle")
        left_col.addWidget(self.voice_count_label)

        self.voice_list = QListWidget()
        self.voice_list.currentRowChanged.connect(self._on_voice_selected)
        self.voice_list.itemChanged.connect(self._on_voice_item_checked)
        left_col.addWidget(self.voice_list, 1)
        splitter.addWidget(left_card)

        right_panel = QWidget()
        right_col = QVBoxLayout(right_panel)
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(12)

        ed_card = QFrame()
        ed_card.setObjectName("Card")
        ed_layout = QVBoxLayout(ed_card)
        ed_layout.setContentsMargins(14, 14, 14, 14)
        ed_layout.setSpacing(8)

        self._voice_preview_player = VoiceAudioController(self)
        self._voice_preview_player.playback_finished.connect(self._on_voice_preview_finished)

        top_bar = QHBoxLayout()
        top_bar.setSpacing(8)
        self.voice_clip_title = QLabel("No clip selected")
        self.voice_clip_title.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
        top_bar.addWidget(self.voice_clip_title, 1)

        self.play_voice_clip_btn = QPushButton("▶ Play Clip")
        self.play_voice_clip_btn.setObjectName("SecondaryButton")
        self.play_voice_clip_btn.setEnabled(False)
        self.play_voice_clip_btn.clicked.connect(self._toggle_voice_clip_preview)
        top_bar.addWidget(self.play_voice_clip_btn)

        self.save_voice_btn = QPushButton("Save Transcript")
        self.save_voice_btn.setObjectName("PrimaryButton")
        self.save_voice_btn.setEnabled(False)
        self.save_voice_btn.clicked.connect(self._save_current_transcript)
        top_bar.addWidget(self.save_voice_btn)
        ed_layout.addLayout(top_bar)

        self.voice_clip_meta = QLabel("Click an audio clip on the left to inspect duration, sample rate, and transcript.")
        self.voice_clip_meta.setObjectName("HelperText")
        self.voice_clip_meta.setWordWrap(True)
        ed_layout.addWidget(self.voice_clip_meta)

        self.voice_clip_waveform = WaveformPreviewWidget(PALETTE["accent"])
        self.voice_clip_waveform.setFixedHeight(44)
        ed_layout.addWidget(self.voice_clip_waveform)

        self.voice_transcript_edit = QPlainTextEdit()
        self.voice_transcript_edit.setMinimumHeight(88)
        self.voice_transcript_edit.setPlaceholderText("Exact spoken words in this audio clip...")
        self.voice_transcript_edit.setEnabled(False)
        ed_layout.addWidget(self.voice_transcript_edit, 1)

        right_col.addWidget(ed_card, 3)
        voice_health_card, self.voice_health_body = _make_health_card("Voice Dataset Readiness Checklist")
        voice_health_card.setMaximumHeight(175)
        right_col.addWidget(voice_health_card, 2)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        splitter.setMinimumHeight(280)
        layout.addWidget(splitter, 1)
        return panel

    def open_dataset_builder(self, resume_session_path: Optional[Path] = None) -> None:
        """Open the Guided Dataset Builder add-on for the active modality (optionally resuming a session)."""
        if isinstance(resume_session_path, bool):
            resume_session_path = None
        dlg = DatasetBuilderDialog(
            self.config.get_modality(),
            current_model=self.config.get_model_family(),
            current_preset=self.config.get_preset(),
            project_name=self.config.project_name,
            initial_trigger_word=self.config.trigger_word,
            initial_speaker_name=self.config.speaker_name,
            initial_dataset_dir=self.config.dataset_dir,
            resume_session_path=resume_session_path,
            parent=self,
        )
        if dlg.exec() != DatasetBuilderDialog.DialogCode.Accepted or dlg.result_data is None:
            return
        self.apply_builder_result(dlg.result_data)

    def sync_trigger_display(self) -> None:
        """Lightweight UI sync when Step 1 updates LoRA Name / trigger without re-scanning images on disk."""
        if self.trigger_edit.text() != self.config.trigger_word:
            self.trigger_edit.blockSignals(True)
            self.trigger_edit.setText(self.config.trigger_word)
            self.trigger_edit.blockSignals(False)

    def apply_builder_result(self, res) -> None:
        if res.apply_recommended_preset and res.recommended_model and res.recommended_preset:
            self.config.apply_preset(res.recommended_model, res.recommended_preset, update_base_model=True)
        self.config.dataset_dir = res.dataset_path
        if res.trigger_word:
            self.config.trigger_word = res.trigger_word
        if res.system_prompt:
            self.config.system_prompt = res.system_prompt
        if res.speaker_name:
            self.config.speaker_name = res.speaker_name
        # Auto-adjust Voice epochs for larger Medium / Pro datasets so total steps stay in the sweet spot!
        if self.config.get_modality() == Modality.VOICE and getattr(res, "voice_clip_count", 0) >= 120:
            from lora_studio.core.presets import recommend_voice_training_epochs

            rec = recommend_voice_training_epochs(
                self.config.get_model_family(),
                int(res.voice_clip_count),
                current_epochs=self.config.epochs,
                preset=self.config.get_preset(),
            )
            self.config.epochs = rec.recommended_epochs
            self.config.save_every_n_epochs = rec.recommended_save_every
        self.refresh_from_config()
        self.preset_recommended.emit()
        self.dataset_changed.emit()

    # ------------------------------------------------------------------
    # CROSS-MODALITY REFRESH
    # ------------------------------------------------------------------
    def refresh_from_config(self) -> None:
        modality = self.config.get_modality()
        if modality == Modality.IMAGE:
            self.mode_stack.setCurrentIndex(0)
            self.page_title.setText("Step 2 — Prepare Your Images & Captions")
            self.page_subtitle.setText(
                "Point LoRA Studio at a folder of 10–30 sharp, varied photos of your subject or style. "
                "Captions tell the AI what is in each image so it learns your subject cleanly."
            )
            self.folder_edit.setText(self.config.dataset_dir)
            if self.trigger_edit.text() != self.config.trigger_word:
                self.trigger_edit.blockSignals(True)
                self.trigger_edit.setText(self.config.trigger_word)
                self.trigger_edit.blockSignals(False)
            self.refresh_dataset()
        elif modality == Modality.TEXT:
            self.mode_stack.setCurrentIndex(1)
            self.page_title.setText("Step 2 — Prepare Your Text / LLM Dataset")
            self.page_subtitle.setText(
                "Load a JSONL, JSON, or CSV file of Prompt → Ideal Response pairs (or create a starter template in 1 click). "
                "You can inspect, add, and edit training examples right here."
            )
            self.text_path_edit.setText(self.config.dataset_dir)
            self.refresh_text_dataset()
        else:
            self.mode_stack.setCurrentIndex(2)
            self.page_title.setText("Step 2 — Prepare Your Voice Clips & Transcripts")
            self.page_subtitle.setText(
                "Load a folder of short 3–15 second speech clips (.wav recommended) with matching .txt transcripts or metadata.csv. "
                "Clean, consistent audio produces the clearest voice adaptation."
            )
            self.voice_folder_edit.setText(self.config.dataset_dir)
            self.refresh_voice_dataset()

    # ------------------------------------------------------------------
    # IMAGE HANDLERS
    # ------------------------------------------------------------------
    def _on_trigger_changed(self, text: str) -> None:
        self.config.trigger_word = text.strip()
        self._update_image_health()
        self.dataset_changed.emit()

    def _browse_image_folder(self) -> None:
        start = self.config.dataset_dir or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Select Training Images Folder", start)
        if folder:
            self._set_folder(folder)

    def _set_folder(self, folder: str) -> None:
        self.config.dataset_dir = folder
        self.folder_edit.setText(folder)
        self.refresh_dataset()
        self.dataset_changed.emit()

    def _load_scaled_icon(self, image_path: Path, size: int = 56) -> QIcon:
        """Fast EXIF-aware thumbnail decoder using QImageReader.setScaledSize + mtime cache."""
        try:
            mtime_ns = image_path.stat().st_mtime_ns
        except OSError:
            mtime_ns = 0
        key = (str(image_path), mtime_ns)
        cached = self._thumb_cache.get(key)
        if cached is not None:
            return cached

        reader = QImageReader(str(image_path))
        reader.setAutoTransform(True)
        orig_size = reader.size()
        if orig_size.isValid() and orig_size.width() > 0 and orig_size.height() > 0:
            scaled = orig_size.scaled(QSize(size, size), Qt.AspectRatioMode.KeepAspectRatio)
            reader.setScaledSize(scaled)
        img = reader.read()
        icon = QIcon(QPixmap.fromImage(img)) if not img.isNull() else QIcon()
        self._thumb_cache[key] = icon
        return icon

    def _load_scaled_pixmap(self, image_path: Path, size: int = 136) -> QPixmap:
        reader = QImageReader(str(image_path))
        reader.setAutoTransform(True)
        orig_size = reader.size()
        if orig_size.isValid() and orig_size.width() > 0 and orig_size.height() > 0:
            reader.setScaledSize(orig_size.scaled(QSize(size, size), Qt.AspectRatioMode.KeepAspectRatio))
        img = reader.read()
        return QPixmap.fromImage(img) if not img.isNull() else QPixmap()

    def refresh_dataset(self) -> None:
        self.summary = scan_dataset(
            self.config.dataset_dir,
            target_resolution=self.config.resolution,
            trigger_word=self.config.trigger_word,
        )
        self._loaded_image_folder = self.config.dataset_dir
        self.image_list.clear()
        self._current_image_item = None
        self.count_label.setText(f"Images ({self.summary.image_count}) — {self.summary.captioned_count} captioned")

        for item in self.summary.items:
            dot = "✓" if item.has_caption else "○"
            li = QListWidgetItem(f"{dot}  {item.filename}\n     {item.width}×{item.height}px")
            icon = self._load_scaled_icon(item.image_path, size=56)
            if not icon.isNull():
                li.setIcon(icon)
            self.image_list.addItem(li)

        if self.summary.items:
            self.image_list.setCurrentRow(0)
        else:
            self.preview_label.setPixmap(QPixmap())
            self.preview_label.setText("No images loaded")
            self.selected_name.setText("No image selected")
            self.selected_meta.setText("Drop a folder above or click 'Browse Folder…'.")
            self.caption_edit.clear()
            self.caption_edit.setEnabled(False)
            self.save_cap_btn.setEnabled(False)

        self._update_image_health()

    def _update_image_health(self) -> None:
        # Pure in-memory health recomputation — zero disk I/O on keystrokes or caption edits!
        if self.summary.folder is not None:
            self.summary.checks = compute_dataset_checks(
                self.summary.items,
                target_resolution=self.config.resolution,
                trigger_word=self.config.trigger_word,
            )
        self.health_body.setText(_format_health_html(self.summary.checks))
        self.insight_widget.update_image_stats(self.summary.items, self.config.trigger_word)

    def _on_image_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.summary.items):
            return
        item = self.summary.items[row]
        self._current_image_item = item
        self.selected_name.setText(item.filename)
        self.selected_meta.setText(f"{item.width} × {item.height} px  •  {item.file_size_bytes / 1024.0:.0f} KB")
        pix = self._load_scaled_pixmap(item.image_path, size=136)
        if not pix.isNull():
            self.preview_label.setPixmap(pix)
        self.caption_edit.setEnabled(True)
        self.save_cap_btn.setEnabled(True)
        self.caption_edit.setPlainText(item.caption)

    def _save_current_caption(self) -> None:
        if not self._current_image_item:
            return
        new_text = self.caption_edit.toPlainText().strip()
        write_caption(self._current_image_item.image_path, new_text)
        self._current_image_item.caption = new_text
        # Fast O(1) update of just the edited row — no full thumbnail rescan!
        row = self.image_list.currentRow()
        if 0 <= row < self.image_list.count():
            dot = "✓" if self._current_image_item.has_caption else "○"
            li = self.image_list.item(row)
            if li is not None:
                li.setText(
                    f"{dot}  {self._current_image_item.filename}\n     "
                    f"{self._current_image_item.width}×{self._current_image_item.height}px"
                )
        self.count_label.setText(f"Images ({self.summary.image_count}) — {self.summary.captioned_count} captioned")
        self._update_image_health()
        self.dataset_changed.emit()

    def _auto_fill_captions(self) -> None:
        if not self.config.dataset_dir or self.summary.image_count == 0:
            QMessageBox.information(self, "Select a Folder First", "Choose a dataset folder with images first.")
            return
        written = auto_generate_starter_captions(self.config.dataset_dir, trigger_word=self.config.trigger_word)
        self.refresh_dataset()
        self.dataset_changed.emit()
        QMessageBox.information(self, "Starter Captions Created", f"Created {written} starter caption file(s).")

    def _prepend_trigger(self) -> None:
        if not self.config.dataset_dir or self.summary.image_count == 0:
            QMessageBox.information(self, "Select a Folder First", "Choose a dataset folder with images first.")
            return
        if not self.config.trigger_word.strip():
            QMessageBox.information(self, "Enter a Trigger Word", "Type a trigger word first (e.g. 'ohwx_dog').")
            return
        updated = prepend_trigger_word(self.config.dataset_dir, self.config.trigger_word)
        self.refresh_dataset()
        self.dataset_changed.emit()
        QMessageBox.information(
            self, "Trigger Word Added", f"Updated {updated} caption file(s) with '{self.config.trigger_word}'."
        )

    # ------------------------------------------------------------------
    # TEXT / LLM HANDLERS
    # ------------------------------------------------------------------
    def _browse_text_file(self) -> None:
        start = self.config.dataset_dir or str(Path.cwd())
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Text / LLM Dataset", start, "Text Datasets (*.jsonl *.json *.csv);;All Files (*)"
        )
        if path:
            self._set_text_file(path)

    def _create_starter_text(self) -> None:
        slug = self.config.safe_project_slug()
        default_file = default_datasets_dir() / slug / f"{slug}.jsonl"
        path, _ = QFileDialog.getSaveFileName(
            self, "Create Starter JSONL Dataset", str(default_file), "JSON Lines (*.jsonl)"
        )
        if not path:
            return
        create_starter_text_dataset(path)
        self._set_text_file(path)

    def _set_text_file(self, path: str) -> None:
        self.config.dataset_dir = path
        self.text_path_edit.setText(path)
        self.refresh_text_dataset()
        self.dataset_changed.emit()

    def refresh_text_dataset(self) -> None:
        self.text_summary = scan_text_dataset(self.config.dataset_dir, max_seq_length=self.config.max_seq_length)
        self.text_list.clear()
        self._current_text_index = -1
        self.text_count_label.setText(
            f"Examples ({self.text_summary.example_count}) — ~{self.text_summary.avg_tokens} avg tok"
        )
        for idx, ex in enumerate(self.text_summary.items, start=1):
            dot = "✓" if ex.is_valid else "○"
            preview = (ex.prompt.splitlines()[0] if ex.prompt else "(empty prompt)")[:46]
            self.text_list.addItem(f"{dot}  #{idx}: {preview}\n     ~{ex.estimated_tokens} tokens")

        if self.text_summary.items:
            self.text_list.setCurrentRow(0)
        else:
            self.text_system_edit.clear()
            self.text_prompt_edit.clear()
            self.text_response_edit.clear()
            self.text_system_edit.setEnabled(False)
            self.text_prompt_edit.setEnabled(False)
            self.text_response_edit.setEnabled(False)
            self.save_text_btn.setEnabled(False)

        self.text_health_body.setText(_format_health_html(self.text_summary.checks))
        self.insight_widget.update_text_stats(self.text_summary.items, self.config.max_seq_length)

    def _on_text_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.text_summary.items):
            return
        self._current_text_index = row
        ex = self.text_summary.items[row]
        is_multi = ex.is_multi_turn
        self.multiturn_note.setVisible(is_multi)
        if is_multi:
            self.multiturn_note.setText(
                f"Multi-turn conversation ({len(ex.messages)} turns) — preserved intact during training & export."
            )
        self.text_system_edit.setEnabled(not is_multi)
        self.text_prompt_edit.setEnabled(not is_multi)
        self.text_response_edit.setEnabled(not is_multi)
        self.save_text_btn.setEnabled(not is_multi)
        self.text_system_edit.setText(ex.system)
        self.text_prompt_edit.setPlainText(ex.prompt)
        self.text_response_edit.setPlainText(ex.response)

    def _save_current_text_example(self) -> None:
        if self._current_text_index < 0 or not self.text_summary.path:
            return
        self.text_summary.items[self._current_text_index] = TextExample(
            system=self.text_system_edit.text().strip(),
            prompt=self.text_prompt_edit.toPlainText().strip(),
            response=self.text_response_edit.toPlainText().strip(),
        )
        target = self.text_summary.path
        if target.suffix.lower() != ".jsonl":
            target = target.with_suffix(".jsonl")
            self.config.dataset_dir = str(target)
            self.text_path_edit.setText(str(target))
        save_text_dataset(target, self.text_summary.items)
        row = self._current_text_index
        self.refresh_text_dataset()
        if 0 <= row < self.text_list.count():
            self.text_list.setCurrentRow(row)
        self.dataset_changed.emit()

    def _add_text_example(self) -> None:
        if not self.text_summary.path:
            QMessageBox.information(self, "Create or Select a File First", "Click 'Create Starter Dataset…' or browse a file first.")
            return
        self.text_summary.items.append(TextExample(prompt="New prompt here...", response="Ideal response here..."))
        target = self.text_summary.path.with_suffix(".jsonl")
        self.config.dataset_dir = str(target)
        save_text_dataset(target, self.text_summary.items)
        self.refresh_text_dataset()
        self.text_list.setCurrentRow(self.text_list.count() - 1)
        self.dataset_changed.emit()

    def _delete_text_example(self) -> None:
        row = self.text_list.currentRow()
        if row < 0 or not self.text_summary.path or row >= len(self.text_summary.items):
            return
        self.text_summary.items.pop(row)
        target = self.text_summary.path.with_suffix(".jsonl")
        save_text_dataset(target, self.text_summary.items)
        self.refresh_text_dataset()
        self.dataset_changed.emit()

    # ------------------------------------------------------------------
    # VOICE / AUDIO HANDLERS
    # ------------------------------------------------------------------
    def _browse_voice_folder(self) -> None:
        start = self.config.dataset_dir or str(default_datasets_dir())
        folder = QFileDialog.getExistingDirectory(self, "Select Voice Audio Clips Folder", start)
        if folder:
            self._set_voice_folder(folder)

    def _set_voice_folder(self, folder: str) -> None:
        self.config.dataset_dir = folder
        self.voice_folder_edit.setText(folder)
        self.refresh_voice_dataset()
        self.dataset_changed.emit()

    def _browse_extra_voice_folder(self) -> None:
        start = self.config.dataset_dir or str(default_datasets_dir())
        folder = QFileDialog.getExistingDirectory(self, "Add Another Voice Dataset Folder to Combine", start)
        if folder:
            self.add_extra_voice_folder(folder)

    def add_extra_voice_folder(self, folder: str) -> bool:
        """Attach an extra voice dataset folder (or set as primary if none selected yet)."""
        cleaned = str(folder or "").strip()
        if not cleaned:
            return False
        if not self.config.dataset_dir.strip():
            self._set_voice_folder(cleaned)
            return True
        norm_new = TrainingConfig._norm_dir_key(cleaned)
        existing_keys = {TrainingConfig._norm_dir_key(d) for d in self.config.all_voice_dataset_dirs()}
        if norm_new in existing_keys:
            # Ensure it's enabled if the user re-picked a previously disabled folder
            self.set_voice_folder_enabled(cleaned, True)
            return False
        self.config.extra_voice_dataset_dirs.append(cleaned)
        self.config.disabled_voice_dataset_dirs = [
            d for d in self.config.disabled_voice_dataset_dirs if TrainingConfig._norm_dir_key(d) != norm_new
        ]
        self.refresh_voice_dataset()
        self.dataset_changed.emit()
        return True

    def remove_extra_voice_folder(self, folder: str) -> None:
        norm_rm = TrainingConfig._norm_dir_key(folder)
        self.config.extra_voice_dataset_dirs = [
            d for d in self.config.extra_voice_dataset_dirs if TrainingConfig._norm_dir_key(d) != norm_rm
        ]
        self.config.disabled_voice_dataset_dirs = [
            d for d in self.config.disabled_voice_dataset_dirs if TrainingConfig._norm_dir_key(d) != norm_rm
        ]
        self.refresh_voice_dataset()
        self.dataset_changed.emit()

    def set_voice_folder_enabled(self, folder: str, enabled: bool) -> None:
        norm_key = TrainingConfig._norm_dir_key(folder)
        remaining = [
            d for d in self.config.disabled_voice_dataset_dirs if TrainingConfig._norm_dir_key(d) != norm_key
        ]
        if not enabled:
            remaining.append(str(folder))
        self.config.disabled_voice_dataset_dirs = remaining
        self.refresh_voice_dataset()
        self.dataset_changed.emit()

    def _rebuild_voice_datasets_panel(self) -> None:
        while self.voice_datasets_rows_layout.count():
            child = self.voice_datasets_rows_layout.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()
            elif child.layout():
                sub = child.layout()
                while sub.count():
                    sc = sub.takeAt(0)
                    if sc.widget():
                        sw = sc.widget()
                        sw.setParent(None)
                        sw.deleteLater()
        self._voice_folder_checkboxes.clear()

        stats = list(self.voice_summary.folder_stats)
        if not stats:
            self.voice_datasets_badge.setText(
                "Pick a primary voice folder above, or click '+ Add Dataset Folder…' to combine multiple voice datasets."
            )
            return

        enabled_cnt = sum(1 for fs in stats if fs.enabled and fs.exists)
        total_cnt = len(stats)
        if total_cnt == 1:
            self.voice_datasets_badge.setText(
                f"{enabled_cnt} of 1 folder active — add another folder anytime to combine datasets"
            )
        else:
            self.voice_datasets_badge.setText(
                f"{enabled_cnt} of {total_cnt} folders combined for this run"
            )

        for fs in stats:
            row_w = QWidget()
            row_w.setStyleSheet("background: transparent;")
            row_l = QHBoxLayout(row_w)
            row_l.setContentsMargins(2, 1, 2, 1)
            row_l.setSpacing(8)

            role_tag = "Primary" if fs.is_primary else "Extra"
            cb = QCheckBox(f"{fs.label}  [{role_tag}]")
            cb.setChecked(fs.enabled)
            cb.setToolTip(str(fs.folder))
            cb.setStyleSheet(
                "font-size: 12px; font-weight: 600; color: #E2E8F0;"
                if fs.enabled
                else "font-size: 12px; color: #64748B;"
            )
            folder_str = str(fs.folder)
            cb.toggled.connect(lambda checked=False, f=folder_str: self.set_voice_folder_enabled(f, checked))
            self._voice_folder_checkboxes[folder_str] = cb
            row_l.addWidget(cb)

            if not fs.exists:
                meta_txt = "⚠ Folder not found"
                meta_col = "#FCA5A5"
            elif not fs.enabled:
                meta_txt = f"Unchecked ({fs.total_clips} clips • {fs.total_minutes:.1f} min skipped)"
                meta_col = "#64748B"
            else:
                meta_txt = f"{fs.active_clips}/{fs.total_clips} active clips • {fs.active_minutes:.1f} min"
                meta_col = "#6EE7B7" if fs.active_clips > 0 else "#FDE68A"

            meta_lbl = QLabel(meta_txt)
            meta_lbl.setStyleSheet(f"font-size: 11px; color: {meta_col}; background: transparent;")
            row_l.addWidget(meta_lbl, 1)

            if not fs.is_primary:
                rm_btn = QPushButton("Remove")
                rm_btn.setObjectName("SecondaryButton")
                rm_btn.setFixedHeight(26)
                rm_btn.setMinimumWidth(68)
                rm_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                rm_btn.setToolTip(f"Remove '{fs.label}' from this run (does not delete any files on disk).")
                rm_btn.clicked.connect(lambda _c=False, f=folder_str: self.remove_extra_voice_folder(f))
                row_l.addWidget(rm_btn)

            self.voice_datasets_rows_layout.addWidget(row_w)

    def _sync_voice_filter_controls(self) -> None:
        """Sync Step 2 filter dropdowns & category menu from TrainingConfig + scanned categories."""
        self._syncing_voice_filters = True
        try:
            _eff, auto_label, _note = resolve_expressive_tag_policy(
                self.config.model_family,
                self.config.voice_expressive_tag_filter,
            )
            self.voice_tag_filter_combo.setItemText(0, auto_label)
            tag_idx = self.voice_tag_filter_combo.findData(self.config.voice_expressive_tag_filter)
            self.voice_tag_filter_combo.setCurrentIndex(tag_idx if tag_idx >= 0 else 0)

            sr_idx = self.voice_sr_filter_combo.findData(int(self.config.voice_min_sample_rate or 0))
            self.voice_sr_filter_combo.setCurrentIndex(sr_idx if sr_idx >= 0 else 0)

            avail_cats = list(self.voice_summary.available_categories)
            self.voice_cat_menu.clear()
            self._voice_cat_actions.clear()
            if avail_cats:
                excl_set = set(self.config.voice_excluded_categories)
                for ckey, clbl in avail_cats:
                    act = QAction(clbl, self.voice_cat_menu)
                    act.setCheckable(True)
                    act.setChecked(ckey not in excl_set)
                    act.triggered.connect(lambda checked=False, k=ckey: self._on_voice_category_toggled(k, checked))
                    self.voice_cat_menu.addAction(act)
                    self._voice_cat_actions[ckey] = act
                active_cat_cnt = sum(1 for k, _ in avail_cats if k not in excl_set)
                lbl = (
                    "Categories (All) ▾"
                    if active_cat_cnt == len(avail_cats)
                    else f"Categories ({active_cat_cnt}/{len(avail_cats)}) ▾"
                )
                self.voice_cat_filter_btn.setText(lbl)
                self.voice_cat_filter_btn.setVisible(True)
            else:
                self.voice_cat_filter_btn.setVisible(False)
        finally:
            self._syncing_voice_filters = False

    def _on_voice_filter_controls_changed(self, _idx: int = 0) -> None:
        if self._syncing_voice_filters:
            return
        tag_mode = self.voice_tag_filter_combo.currentData()
        if tag_mode is not None:
            self.config.voice_expressive_tag_filter = str(tag_mode)
        min_sr = self.voice_sr_filter_combo.currentData()
        if min_sr is not None:
            self.config.voice_min_sample_rate = int(min_sr)
        self.refresh_voice_dataset()
        self.dataset_changed.emit()

    def _on_voice_category_toggled(self, cat_key: str, included: bool) -> None:
        if self._syncing_voice_filters:
            return
        excl = [c for c in self.config.voice_excluded_categories if c != cat_key]
        if not included:
            excl.append(cat_key)
        self.config.voice_excluded_categories = sorted(set(excl))
        self.refresh_voice_dataset()
        self.dataset_changed.emit()

    def _reset_voice_filters(self) -> None:
        self.config.reset_voice_filters()
        self.refresh_voice_dataset()
        self.dataset_changed.emit()

    def _on_voice_item_checked(self, item: QListWidgetItem) -> None:
        if self._syncing_voice_list:
            return
        clip_key = item.data(Qt.ItemDataRole.UserRole)
        if not clip_key:
            return
        checked = item.checkState() == Qt.CheckState.Checked
        key_str = str(clip_key).replace("\\", "/")
        bare_name = Path(key_str).name.lower()
        excl = [
            f
            for f in self.config.voice_excluded_clips
            if str(f).replace("\\", "/").lower() != key_str.lower()
            and not ("/" not in str(f).replace("\\", "/") and str(f).lower() == bare_name and len(self.voice_summary.folder_stats) <= 1)
        ]
        if not checked:
            excl.append(key_str)
        self.config.voice_excluded_clips = sorted(set(excl))
        row = self.voice_list.currentRow()
        self.refresh_voice_dataset(preserve_row=row)
        self.dataset_changed.emit()

    def refresh_voice_dataset(self, preserve_row: int = -1) -> None:
        self.voice_summary = scan_voice_dataset(
            self.config.dataset_dir,
            target_sample_rate=self.config.sample_rate,
            max_audio_seconds=self.config.max_audio_seconds,
            model_family=self.config.model_family,
            expressive_tag_filter=self.config.voice_expressive_tag_filter,
            min_sample_rate=self.config.voice_min_sample_rate,
            excluded_categories=self.config.voice_excluded_categories,
            excluded_clips=self.config.voice_excluded_clips,
            extra_folders=self.config.extra_voice_dataset_dirs,
            disabled_folders=self.config.disabled_voice_dataset_dirs,
        )
        self._rebuild_voice_datasets_panel()
        self._sync_voice_filter_controls()
        # Collapse the drop zone once clips/folders are loaded so the clip list & transcript box get full room
        self.voice_drop_zone.setVisible(len(self.voice_summary.folder_stats) == 0)

        multi_folder = len(self.voice_summary.folder_stats) > 1
        self._syncing_voice_list = True
        try:
            self.voice_list.clear()
            self._current_voice_clip = None
            active_sec = self.voice_summary.active_duration_sec
            folder_suffix = f" ({self.voice_summary.enabled_folder_count} folders)" if self.voice_summary.enabled_folder_count > 1 else ""
            self.voice_count_label.setText(
                f"Audio Clips ({self.voice_summary.active_clip_count}/{self.voice_summary.clip_count} active{folder_suffix}) "
                f"— {self.voice_summary.active_transcribed_count} transcribed • {active_sec:.1f}s"
            )

            excl_qual = {str(f).replace("\\", "/").lower() for f in self.config.voice_excluded_clips if "/" in str(f).replace("\\", "/")}
            excl_bare = {str(f).lower() for f in self.config.voice_excluded_clips if "/" not in str(f).replace("\\", "/")}
            for clip in self.voice_summary.items:
                dot = "✓" if clip.has_transcript else "○"
                sr_txt = f"{clip.sample_rate / 1000.0:.1f} kHz" if clip.sample_rate else "unknown Hz"
                dur_txt = f"{clip.duration_sec:.1f}s" if clip.duration_sec else "?"
                src_part = f"[{clip.source_label}] " if (multi_folder and clip.source_label) else ""
                cat_part = f" • {clip.category_label}" if clip.category_label else ""
                if clip.included:
                    row_txt = f"{dot}  {src_part}{clip.filename}\n     {dur_txt} • {sr_txt}{cat_part}"
                else:
                    reason_str = ", ".join(clip.exclude_reasons)
                    row_txt = f"⊘  {src_part}{clip.filename}  [Excluded: {reason_str}]\n     {dur_txt} • {sr_txt}{cat_part}"

                li = QListWidgetItem(row_txt)
                li.setFlags(li.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                store_key = clip.clip_key if multi_folder else clip.filename
                li.setData(Qt.ItemDataRole.UserRole, store_key)
                is_man_excl = clip.clip_key.lower() in excl_qual or clip.filename.lower() in excl_bare
                li.setCheckState(
                    Qt.CheckState.Unchecked if is_man_excl else Qt.CheckState.Checked
                )
                if not clip.included:
                    li.setForeground(QColor("#64748B"))
                self.voice_list.addItem(li)
        finally:
            self._syncing_voice_list = False

        stats = self.voice_summary.filter_stats
        if stats is not None:
            self.voice_filter_summary_lbl.setText(stats.format_summary_banner())
            color = "#FDE68A" if stats.active_clips == 0 and stats.total_clips > 0 else (
                "#93C5FD" if stats.excluded_total > 0 else "#6EE7B7"
            )
            self.voice_filter_summary_lbl.setStyleSheet(
                f"font-size: 12px; font-weight: 600; color: {color}; background: transparent;"
            )
        else:
            self.voice_filter_summary_lbl.setText("No audio clips loaded")

        if self.voice_summary.items:
            target_row = preserve_row if 0 <= preserve_row < len(self.voice_summary.items) else 0
            self.voice_list.setCurrentRow(target_row)
        else:
            self._voice_preview_player.stop_playback()
            self.voice_clip_title.setText("No clip selected")
            self.voice_clip_meta.setText("Drop a folder of .wav audio clips above or click 'Browse Folder…'.")
            self.voice_clip_waveform.clear("Select a clip to preview waveform")
            self.play_voice_clip_btn.setEnabled(False)
            self.play_voice_clip_btn.setText("▶ Play Clip")
            self.voice_transcript_edit.clear()
            self.voice_transcript_edit.setEnabled(False)
            self.save_voice_btn.setEnabled(False)

        self.voice_health_body.setText(_format_health_html(self.voice_summary.checks))
        self.insight_widget.update_voice_stats(self.voice_summary.active_items, self.config.max_audio_seconds)

    def _toggle_voice_clip_preview(self) -> None:
        if self._voice_preview_player.is_playing:
            self._voice_preview_player.stop_playback()
            self.play_voice_clip_btn.setText("▶ Play Clip")
            return
        if not self._current_voice_clip or not self._current_voice_clip.audio_path.is_file():
            return
        self.play_voice_clip_btn.setText("■ Stop")
        if not self._voice_preview_player.play_wav(self._current_voice_clip.audio_path):
            self.play_voice_clip_btn.setText("▶ Play Clip")
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._current_voice_clip.audio_path.resolve())))

    def _on_voice_preview_finished(self) -> None:
        self.play_voice_clip_btn.setText("▶ Play Clip")

    def _on_voice_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.voice_summary.items):
            return
        self._voice_preview_player.stop_playback()
        self.play_voice_clip_btn.setText("▶ Play Clip")
        clip = self.voice_summary.items[row]
        self._current_voice_clip = clip
        status_tag = "" if clip.included else f"  [Excluded: {', '.join(clip.exclude_reasons)}]"
        self.voice_clip_title.setText(f"{clip.filename}{status_tag}")
        ch_lbl = "Mono" if clip.channels == 1 else f"{clip.channels}ch" if clip.channels else "?"
        src_txt = f"  •  Folder: {clip.source_label}" if (len(self.voice_summary.folder_stats) > 1 and clip.source_label) else ""
        cat_txt = f"  •  Category: {clip.category_label}" if clip.category_label else ""
        tag_txt = f"  •  Tags: {', '.join(clip.inline_tags)}" if clip.inline_tags else ""
        self.voice_clip_meta.setText(
            f"Duration: {clip.duration_sec:.2f}s  •  Sample Rate: {clip.sample_rate or '?'} Hz  •  {ch_lbl}  •  "
            f"{clip.file_size_bytes / 1024.0:.0f} KB{src_txt}{cat_txt}{tag_txt}"
        )
        self.play_voice_clip_btn.setEnabled(clip.audio_path.is_file())
        if clip.audio_path.is_file() and clip.audio_path.suffix.lower() == ".wav":
            self.voice_clip_waveform.load_wav(clip.audio_path)
        else:
            self.voice_clip_waveform.clear("Waveform preview available for .wav clips")
        self.voice_transcript_edit.setEnabled(True)
        self.save_voice_btn.setEnabled(True)
        self.voice_transcript_edit.setPlainText(clip.transcript)

    def _save_current_transcript(self) -> None:
        if not self._current_voice_clip:
            return
        write_transcript(self._current_voice_clip.audio_path, self.voice_transcript_edit.toPlainText().strip())
        row = self.voice_list.currentRow()
        self.refresh_voice_dataset()
        if 0 <= row < self.voice_list.count():
            self.voice_list.setCurrentRow(row)
        self.dataset_changed.emit()

    def _auto_fill_transcripts(self) -> None:
        if not self.config.dataset_dir or self.voice_summary.clip_count == 0:
            QMessageBox.information(self, "Select a Folder First", "Choose a folder containing audio clips first.")
            return
        written = auto_create_starter_transcripts(self.config.dataset_dir)
        self.refresh_voice_dataset()
        self.dataset_changed.emit()
        QMessageBox.information(self, "Starter Transcripts Created", f"Created {written} starter .txt transcript(s).")

    def _export_voice_csv(self) -> None:
        if not self.config.dataset_dir or self.voice_summary.clip_count == 0:
            QMessageBox.information(self, "Select a Folder First", "Choose a folder containing audio clips first.")
            return
        csv_path = export_metadata_csv(self.config.dataset_dir)
        QMessageBox.information(self, "Exported metadata.csv", f"Saved standard metadata file to:\n{csv_path}")
