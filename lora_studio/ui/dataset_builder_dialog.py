"""Interactive Guided Dataset Builder wizard add-on for novices (Image, Text, and Voice)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.dataset_builder import (
    GoalBlueprint,
    build_text_scaffold,
    compose_guided_caption,
    create_voice_workspace,
    default_datasets_dir,
    generate_voice_recording_script,
    get_blueprint,
    get_blueprints_for_modality,
    prepare_image_dataset,
    suggest_trigger_word,
)
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset, get_modality_spec, get_model_spec, get_preset_spec
from lora_studio.core.text_dataset import TextExample, save_text_dataset
from lora_studio.ui.theme import PALETTE
from lora_studio.ui.widgets import SelectableCard


@dataclass
class DatasetBuilderResult:
    dataset_path: str
    modality: Modality
    trigger_word: str = ""
    system_prompt: str = ""
    speaker_name: str = ""
    apply_recommended_preset: bool = False
    recommended_model: Optional[ModelFamily] = None
    recommended_preset: Optional[QualityPreset] = None


class DatasetBuilderDialog(QDialog):
    """3-stage Guided Dataset Builder helping novices go from an idea to a training-ready dataset."""

    def __init__(self, modality: Modality, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.modality = modality
        self.result_data: Optional[DatasetBuilderResult] = None

        self._blueprints = get_blueprints_for_modality(modality)
        self._selected_bp: GoalBlueprint = self._blueprints[0]
        self._goal_cards: Dict[str, SelectableCard] = {}

        # Image builder state
        self._selected_photo_sources: List[Path] = []
        self._tag_buttons: List[QPushButton] = []
        self._built_image_dir: Optional[Path] = None

        # Text flashcard builder state
        self._text_cards: List[TextExample] = []
        self._text_card_idx: int = 0
        self._built_text_file: Optional[Path] = None

        # Voice teleprompter state
        self._voice_script_lines: List[str] = []
        self._voice_line_idx: int = 0
        self._built_voice_dir: Optional[Path] = None

        mod_spec = get_modality_spec(modality)
        self.setWindowTitle(f"Guided Dataset Builder — {mod_spec.name}")
        self.resize(1040, 740)
        self.setMinimumSize(900, 640)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Header + 3-step breadcrumb pills
        hdr_row = QHBoxLayout()
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel(f"Guided Dataset Builder — {mod_spec.name}")
        title.setObjectName("PageTitle")
        hdr_col.addWidget(title)

        sub = QLabel(
            "Tell LoRA Studio what you're trying to accomplish and follow the guided coach to build a clean, high-performing dataset."
        )
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        hdr_col.addWidget(sub)
        hdr_row.addLayout(hdr_col, 1)
        root.addLayout(hdr_row)

        step_bar = QHBoxLayout()
        step_bar.setSpacing(8)
        self._step_pills: List[QPushButton] = []
        for idx, label in enumerate(
            ("1. Choose Your Goal", "2. Blueprint && Golden Rules", "3. Build && Prepare Dataset")
        ):
            pill = QPushButton(label)
            pill.setObjectName("NavButton")
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.clicked.connect(lambda _c=False, i=idx: self.go_to_stage(i))
            self._step_pills.append(pill)
            step_bar.addWidget(pill, 1)
        root.addLayout(step_bar)

        # Main 3-stage stack
        self.stage_stack = QStackedWidget()
        self.stage_stack.addWidget(self._build_stage_goal())
        self.stage_stack.addWidget(self._build_stage_coach())
        self.stage_stack.addWidget(self._build_stage_prepare())
        root.addWidget(self.stage_stack, 1)

        # Footer navigation
        footer = QHBoxLayout()
        self.back_btn = QPushButton("← Back")
        self.back_btn.setObjectName("SecondaryButton")
        self.back_btn.clicked.connect(self._on_back)
        footer.addWidget(self.back_btn)

        footer.addStretch()

        cancel_btn = QPushButton("Close")
        cancel_btn.setObjectName("SecondaryButton")
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        self.next_btn = QPushButton("Next: View Blueprint →")
        self.next_btn.setObjectName("PrimaryButton")
        self.next_btn.clicked.connect(self._on_next)
        footer.addWidget(self.next_btn)

        self.finish_btn = QPushButton("Use This Dataset in LoRA Studio ✓")
        self.finish_btn.setObjectName("PrimaryButton")
        self.finish_btn.setVisible(False)
        self.finish_btn.setEnabled(False)
        self.finish_btn.clicked.connect(self._on_finish)
        footer.addWidget(self.finish_btn)
        root.addLayout(footer)

        self._select_goal(self._selected_bp.id)
        self.go_to_stage(0)

    # ------------------------------------------------------------------
    # STAGE 1: PICK YOUR GOAL
    # ------------------------------------------------------------------
    def _build_stage_goal(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        scroll.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(12)

        intro = QLabel("What are you trying to teach the AI? Pick the closest goal below:")
        intro.setObjectName("SectionTitle")
        layout.addWidget(intro)

        grid = QGridLayout()
        grid.setSpacing(12)
        mod_accent = get_modality_spec(self.modality).accent_hex
        for idx, bp in enumerate(self._blueprints):
            mspec = get_model_spec(bp.recommended_model)
            pspec = get_preset_spec(bp.recommended_preset)
            card = SelectableCard(
                key=bp.id,
                title=bp.title,
                badge=bp.badge,
                subtitle=bp.summary,
                body=f"Target: {bp.ideal_count_label}",
                footer=f"Suggested recipe: {mspec.short_name} • {pspec.name}",
                accent_hex=mod_accent,
            )
            card.clicked.connect(self._select_goal)
            self._goal_cards[bp.id] = card
            grid.addWidget(card, idx // 2, idx % 2)
        layout.addLayout(grid)
        layout.addStretch()
        return scroll

    # ------------------------------------------------------------------
    # STAGE 2: PERSONALIZED COACH, SHOT-LIST & DO/DON'T RULES
    # ------------------------------------------------------------------
    def _build_stage_coach(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        scroll.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(12)

        self.coach_banner = QFrame()
        self.coach_banner.setObjectName("InfoBanner")
        cb_lay = QVBoxLayout(self.coach_banner)
        cb_lay.setContentsMargins(16, 12, 16, 12)
        cb_lay.setSpacing(4)
        self.coach_title = QLabel()
        self.coach_title.setStyleSheet("font-size: 15px; font-weight: 700; background: transparent;")
        cb_lay.addWidget(self.coach_title)
        self.coach_summary = QLabel()
        self.coach_summary.setWordWrap(True)
        self.coach_summary.setStyleSheet("font-size: 12px; color: #CBD5E1; background: transparent;")
        cb_lay.addWidget(self.coach_summary)
        layout.addWidget(self.coach_banner)

        # Interactive coverage checklist
        chk_card = QFrame()
        chk_card.setObjectName("Card")
        self.checklist_layout = QVBoxLayout(chk_card)
        self.checklist_layout.setContentsMargins(16, 14, 16, 14)
        self.checklist_layout.setSpacing(8)
        layout.addWidget(chk_card)

        # Side-by-side Do's and Don'ts
        rules_row = QHBoxLayout()
        rules_row.setSpacing(12)

        do_card = QFrame()
        do_card.setObjectName("SuccessBanner")
        do_lay = QVBoxLayout(do_card)
        do_lay.setContentsMargins(14, 12, 14, 12)
        do_lay.setSpacing(6)
        do_hdr = QLabel("✓  Do This for Great Results")
        do_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #6EE7B7; background: transparent;")
        do_lay.addWidget(do_hdr)
        self.dos_label = QLabel()
        self.dos_label.setWordWrap(True)
        self.dos_label.setStyleSheet("font-size: 12px; color: #E2E8F0; background: transparent;")
        do_lay.addWidget(self.dos_label)
        do_lay.addStretch()
        rules_row.addWidget(do_card, 1)

        dont_card = QFrame()
        dont_card.setObjectName("WarningBanner")
        dont_lay = QVBoxLayout(dont_card)
        dont_lay.setContentsMargins(14, 12, 14, 12)
        dont_lay.setSpacing(6)
        dont_hdr = QLabel("✕  Common Beginner Pitfalls to Avoid")
        dont_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #FDE68A; background: transparent;")
        dont_lay.addWidget(dont_hdr)
        self.donts_label = QLabel()
        self.donts_label.setWordWrap(True)
        self.donts_label.setStyleSheet("font-size: 12px; color: #E2E8F0; background: transparent;")
        dont_lay.addWidget(self.donts_label)
        dont_lay.addStretch()
        rules_row.addWidget(dont_card, 1)
        layout.addLayout(rules_row)

        self.apply_preset_check = QCheckBox()
        self.apply_preset_check.setChecked(True)
        layout.addWidget(self.apply_preset_check)
        layout.addStretch()
        return scroll

    # ------------------------------------------------------------------
    # STAGE 3: BUILD & PREPARE DATASET (MODALITY-TAILORED)
    # ------------------------------------------------------------------
    def _build_stage_prepare(self) -> QWidget:
        if self.modality == Modality.IMAGE:
            return self._build_prepare_image()
        if self.modality == Modality.TEXT:
            return self._build_prepare_text()
        return self._build_prepare_voice()

    def _build_prepare_image(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        scroll.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(12)

        # Subject & Trigger Word card
        id_card = QFrame()
        id_card.setObjectName("Card")
        id_grid = QGridLayout(id_card)
        id_grid.setContentsMargins(16, 14, 16, 14)
        id_grid.setSpacing(10)

        id_grid.addWidget(QLabel("Subject / Style Name:"), 0, 0)
        self.img_subject_edit = QLineEdit()
        self.img_subject_edit.setPlaceholderText("e.g. Baxter, Sarah, Watercolor")
        self.img_subject_edit.textChanged.connect(self._on_img_subject_changed)
        id_grid.addWidget(self.img_subject_edit, 0, 1)

        gen_tw_btn = QPushButton("Auto-Generate Trigger Word")
        gen_tw_btn.setObjectName("SecondaryButton")
        gen_tw_btn.clicked.connect(self._generate_trigger)
        id_grid.addWidget(gen_tw_btn, 0, 2)

        id_grid.addWidget(QLabel("Trigger Word:"), 1, 0)
        self.img_trigger_edit = QLineEdit("ohwx_subject")
        self.img_trigger_edit.textChanged.connect(self._refresh_caption_preview)
        id_grid.addWidget(self.img_trigger_edit, 1, 1)

        id_grid.addWidget(QLabel("Base Class Word:"), 2, 0)
        self.img_class_edit = QLineEdit("person")
        self.img_class_edit.setPlaceholderText("e.g. person, dog, sneaker, style")
        self.img_class_edit.textChanged.connect(self._refresh_caption_preview)
        id_grid.addWidget(self.img_class_edit, 2, 1)

        id_grid.addWidget(QLabel("Destination Folder:"), 3, 0)
        self.img_out_edit = QLineEdit(str(default_datasets_dir() / "my_image_dataset"))
        id_grid.addWidget(self.img_out_edit, 3, 1)
        out_browse = QPushButton("Browse…")
        out_browse.setObjectName("SecondaryButton")
        out_browse.clicked.connect(self._browse_img_out)
        id_grid.addWidget(out_browse, 3, 2)
        layout.addWidget(id_card)

        # Quick clickable caption chips
        tags_card = QFrame()
        tags_card.setObjectName("Card")
        self.tags_layout = QVBoxLayout(tags_card)
        self.tags_layout.setContentsMargins(16, 12, 16, 12)
        self.tags_layout.setSpacing(8)
        layout.addWidget(tags_card)

        # Raw photos import & auto-prep options
        src_card = QFrame()
        src_card.setObjectName("Card")
        src_lay = QVBoxLayout(src_card)
        src_lay.setContentsMargins(16, 14, 16, 14)
        src_lay.setSpacing(10)

        src_hdr = QHBoxLayout()
        src_lbl = QLabel("Import & Auto-Prepare Photos (originals are never modified)")
        src_lbl.setObjectName("SectionTitle")
        src_hdr.addWidget(src_lbl, 1)

        pick_files_btn = QPushButton("Select Photos…")
        pick_files_btn.setObjectName("SecondaryButton")
        pick_files_btn.clicked.connect(self._pick_photo_files)
        src_hdr.addWidget(pick_files_btn)

        pick_folder_btn = QPushButton("Select Photo Folder…")
        pick_folder_btn.setObjectName("SecondaryButton")
        pick_folder_btn.clicked.connect(self._pick_photo_folder)
        src_hdr.addWidget(pick_folder_btn)
        src_lay.addLayout(src_hdr)

        self.src_summary_label = QLabel("No raw photos selected yet. Pick photos or a folder above.")
        self.src_summary_label.setObjectName("HelperText")
        src_lay.addWidget(self.src_summary_label)

        opt_row = QHBoxLayout()
        self.resize_check = QCheckBox("Auto-resize huge photos (max 1536px)")
        self.resize_check.setChecked(True)
        opt_row.addWidget(self.resize_check)

        self.dedup_check = QCheckBox("Skip exact duplicate files")
        self.dedup_check.setChecked(True)
        opt_row.addWidget(self.dedup_check)

        opt_row.addStretch()
        self.build_img_btn = QPushButton("Build && Prepare Image Dataset")
        self.build_img_btn.setObjectName("PrimaryButton")
        self.build_img_btn.clicked.connect(self._run_image_prep)
        opt_row.addWidget(self.build_img_btn)
        src_lay.addLayout(opt_row)

        self.img_report_label = QLabel("")
        self.img_report_label.setWordWrap(True)
        self.img_report_label.setStyleSheet("font-size: 12px; color: #6EE7B7; background: transparent;")
        src_lay.addWidget(self.img_report_label)
        layout.addWidget(src_card)
        layout.addStretch()
        return scroll

    def _build_prepare_text(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(12)

        setup_card = QFrame()
        setup_card.setObjectName("Card")
        grid = QGridLayout(setup_card)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setSpacing(10)

        grid.addWidget(QLabel("Topic / Domain:"), 0, 0)
        self.txt_topic_edit = QLineEdit()
        self.txt_topic_edit.setPlaceholderText("e.g. home espresso brewing, woodworking, Python support")
        grid.addWidget(self.txt_topic_edit, 0, 1)

        grid.addWidget(QLabel("Desired Voice / Tone:"), 0, 2)
        self.txt_tone_edit = QLineEdit("clear, friendly, concise")
        grid.addWidget(self.txt_tone_edit, 0, 3)

        grid.addWidget(QLabel("Save JSONL File As:"), 1, 0)
        self.txt_out_edit = QLineEdit(str(default_datasets_dir() / "my_text_dataset.jsonl"))
        grid.addWidget(self.txt_out_edit, 1, 1, 1, 2)

        gen_btn = QPushButton("Generate Guided Flashcards")
        gen_btn.setObjectName("PrimaryButton")
        gen_btn.clicked.connect(self._generate_text_cards)
        grid.addWidget(gen_btn, 1, 3)
        layout.addWidget(setup_card)

        # Interactive Flashcard Coach
        fc_card = QFrame()
        fc_card.setObjectName("Card")
        fc_lay = QVBoxLayout(fc_card)
        fc_lay.setContentsMargins(16, 14, 16, 14)
        fc_lay.setSpacing(8)

        fc_top = QHBoxLayout()
        self.fc_counter_lbl = QLabel("Click 'Generate Guided Flashcards' above to start writing examples.")
        self.fc_counter_lbl.setObjectName("SectionTitle")
        fc_top.addWidget(self.fc_counter_lbl, 1)

        self.fc_prev_btn = QPushButton("← Prev Card")
        self.fc_prev_btn.setObjectName("SecondaryButton")
        self.fc_prev_btn.setEnabled(False)
        self.fc_prev_btn.clicked.connect(lambda: self._step_text_card(-1))
        fc_top.addWidget(self.fc_prev_btn)

        self.fc_next_btn = QPushButton("Next Card →")
        self.fc_next_btn.setObjectName("SecondaryButton")
        self.fc_next_btn.setEnabled(False)
        self.fc_next_btn.clicked.connect(lambda: self._step_text_card(1))
        fc_top.addWidget(self.fc_next_btn)

        self.fc_add_btn = QPushButton("+ Add Card")
        self.fc_add_btn.setObjectName("SecondaryButton")
        self.fc_add_btn.setEnabled(False)
        self.fc_add_btn.clicked.connect(self._add_blank_text_card)
        fc_top.addWidget(self.fc_add_btn)
        fc_lay.addLayout(fc_top)

        fc_lay.addWidget(QLabel("Question / User Prompt:"))
        self.fc_prompt_edit = QPlainTextEdit()
        self.fc_prompt_edit.setMaximumHeight(72)
        self.fc_prompt_edit.setEnabled(False)
        fc_lay.addWidget(self.fc_prompt_edit)

        fc_lay.addWidget(QLabel("Write Your Ideal Model Answer (in your exact target tone):"))
        self.fc_response_edit = QPlainTextEdit()
        self.fc_response_edit.setMinimumHeight(110)
        self.fc_response_edit.setEnabled(False)
        fc_lay.addWidget(self.fc_response_edit)

        save_row = QHBoxLayout()
        self.txt_status_lbl = QLabel("")
        self.txt_status_lbl.setStyleSheet("font-size: 12px; color: #6EE7B7; background: transparent;")
        save_row.addWidget(self.txt_status_lbl, 1)

        self.save_jsonl_btn = QPushButton("Save Dataset File (.jsonl)")
        self.save_jsonl_btn.setObjectName("PrimaryButton")
        self.save_jsonl_btn.setEnabled(False)
        self.save_jsonl_btn.clicked.connect(self._save_built_text_dataset)
        save_row.addWidget(self.save_jsonl_btn)
        fc_lay.addLayout(save_row)

        layout.addWidget(fc_card, 1)
        return panel

    def _build_prepare_voice(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(12)

        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        grid = QGridLayout(cfg_card)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setSpacing(10)

        grid.addWidget(QLabel("Speaker / Voice Name:"), 0, 0)
        self.v_speaker_edit = QLineEdit("my_voice")
        grid.addWidget(self.v_speaker_edit, 0, 1)

        grid.addWidget(QLabel("Script Length (clips):"), 0, 2)
        self.v_count_spin = QSpinBox()
        self.v_count_spin.setRange(5, 80)
        self.v_count_spin.setValue(30)
        grid.addWidget(self.v_count_spin, 0, 3)

        grid.addWidget(QLabel("Custom Words / Jargon (optional):"), 1, 0)
        self.v_terms_edit = QLineEdit()
        self.v_terms_edit.setPlaceholderText("Comma-separated names or terms you want Whisper/TTS to master")
        grid.addWidget(self.v_terms_edit, 1, 1, 1, 3)

        grid.addWidget(QLabel("Dataset Folder:"), 2, 0)
        self.v_out_edit = QLineEdit(str(default_datasets_dir() / "my_voice_dataset"))
        grid.addWidget(self.v_out_edit, 2, 1, 1, 2)

        gen_v_btn = QPushButton("Build Voice Workspace && Script")
        gen_v_btn.setObjectName("PrimaryButton")
        gen_v_btn.clicked.connect(self._run_voice_workspace_build)
        grid.addWidget(gen_v_btn, 2, 3)
        layout.addWidget(cfg_card)

        # On-screen Teleprompter
        tp_card = QFrame()
        tp_card.setObjectName("Card")
        tp_lay = QVBoxLayout(tp_card)
        tp_lay.setContentsMargins(18, 16, 18, 16)
        tp_lay.setSpacing(12)

        tp_top = QHBoxLayout()
        self.tp_counter_lbl = QLabel("On-Screen Recording Teleprompter")
        self.tp_counter_lbl.setObjectName("SectionTitle")
        tp_top.addWidget(self.tp_counter_lbl, 1)

        self.tp_prev_btn = QPushButton("← Prev Line")
        self.tp_prev_btn.setObjectName("SecondaryButton")
        self.tp_prev_btn.setEnabled(False)
        self.tp_prev_btn.clicked.connect(lambda: self._step_voice_line(-1))
        tp_top.addWidget(self.tp_prev_btn)

        self.tp_next_btn = QPushButton("Next Line →")
        self.tp_next_btn.setObjectName("SecondaryButton")
        self.tp_next_btn.setEnabled(False)
        self.tp_next_btn.clicked.connect(lambda: self._step_voice_line(1))
        tp_top.addWidget(self.tp_next_btn)

        self.tp_open_btn = QPushButton("Open Recording Folder")
        self.tp_open_btn.setObjectName("SecondaryButton")
        self.tp_open_btn.setEnabled(False)
        self.tp_open_btn.clicked.connect(self._open_voice_folder)
        tp_top.addWidget(self.tp_open_btn)
        tp_lay.addLayout(tp_top)

        self.tp_filename_lbl = QLabel("Click 'Build Voice Workspace & Script' above to generate your ready-to-record script and pre-matched .txt transcripts.")
        self.tp_filename_lbl.setStyleSheet("font-size: 12px; color: #C4B5FD; font-weight: 600; background: transparent;")
        self.tp_filename_lbl.setWordWrap(True)
        tp_lay.addWidget(self.tp_filename_lbl)

        self.tp_sentence_lbl = QLabel("Your teleprompter lines will appear here in large clear text.")
        self.tp_sentence_lbl.setWordWrap(True)
        self.tp_sentence_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tp_sentence_lbl.setMinimumHeight(130)
        self.tp_sentence_lbl.setStyleSheet(
            "background-color: #0B1120; border: 1px solid #26344C; border-radius: 10px; "
            "padding: 20px; font-size: 19px; font-weight: 600; color: #F8FAFC;"
        )
        tp_lay.addWidget(self.tp_sentence_lbl, 1)

        self.v_status_lbl = QLabel("")
        self.v_status_lbl.setWordWrap(True)
        self.v_status_lbl.setStyleSheet("font-size: 12px; color: #6EE7B7; background: transparent;")
        tp_lay.addWidget(self.v_status_lbl)

        layout.addWidget(tp_card, 1)
        return panel

    # ------------------------------------------------------------------
    # NAVIGATION & GOAL SELECTION
    # ------------------------------------------------------------------
    def _select_goal(self, bp_id: str) -> None:
        self._selected_bp = get_blueprint(bp_id)
        for gid, card in self._goal_cards.items():
            card.set_selected(gid == bp_id)
        self._populate_coach_stage()
        self._populate_prepare_stage_defaults()

    def _populate_coach_stage(self) -> None:
        bp = self._selected_bp
        mspec = get_model_spec(bp.recommended_model)
        pspec = get_preset_spec(bp.recommended_preset)

        self.coach_title.setText(f"Blueprint: {bp.title} ({bp.ideal_count_label})")
        self.coach_summary.setText(bp.summary)
        self.apply_preset_check.setText(
            f"Also apply recommended recipe ({mspec.short_name} — {pspec.name}) when loading this dataset".replace("&", "&&")
        )

        # Rebuild interactive checklist
        while self.checklist_layout.count():
            child = self.checklist_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        hdr = QLabel("Interactive Coverage Checklist (check off items as you gather them)")
        hdr.setObjectName("SectionTitle")
        self.checklist_layout.addWidget(hdr)

        for item in bp.checklist:
            cb = QCheckBox(f"{item.title} — {item.target_hint}".replace("&", "&&"))
            cb.setStyleSheet("font-weight: 600; color: #F1F5F9; background: transparent;")
            self.checklist_layout.addWidget(cb)
            why = QLabel(f"      Why it helps: {item.why_it_matters}")
            why.setWordWrap(True)
            why.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent; padding-bottom: 4px;")
            self.checklist_layout.addWidget(why)

        self.dos_label.setText("\n".join(f"• {d}" for d in bp.dos))
        self.donts_label.setText("\n".join(f"• {d}" for d in bp.donts))

    def _populate_prepare_stage_defaults(self) -> None:
        bp = self._selected_bp
        if self.modality == Modality.IMAGE:
            self.img_class_edit.setText(bp.default_class_word)
            self._rebuild_caption_tag_chips(bp)
            self._refresh_caption_preview()
        elif self.modality == Modality.VOICE and hasattr(self, "v_count_spin"):
            self.v_count_spin.setValue(60 if bp.id == "voice_tts" else 30)

    def _rebuild_caption_tag_chips(self, bp: GoalBlueprint) -> None:
        while self.tags_layout.count():
            child = self.tags_layout.takeAt(0)
            if child.widget():
                child.widget().deleteLater()
            elif child.layout():
                sub = child.layout()
                while sub.count():
                    s_child = sub.takeAt(0)
                    if s_child.widget():
                        s_child.widget().deleteLater()
        self._tag_buttons.clear()

        hdr = QLabel("Optional Starter Caption Tags (click any chips to include in starter captions)")
        hdr.setObjectName("SectionTitle")
        self.tags_layout.addWidget(hdr)

        for group_name, tags in bp.caption_tag_groups.items():
            row = QHBoxLayout()
            row.setSpacing(6)
            glbl = QLabel(f"{group_name}:")
            glbl.setFixedWidth(86)
            glbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8; background: transparent;")
            row.addWidget(glbl)
            for tag in tags:
                btn = QPushButton(tag)
                btn.setCheckable(True)
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setStyleSheet(
                    "QPushButton { background-color: #0F172A; color: #CBD5E1; border: 1px solid #334155; "
                    "border-radius: 12px; padding: 4px 10px; font-size: 11px; }"
                    "QPushButton:checked { background-color: #1D4ED8; color: #FFFFFF; border-color: #60A5FA; font-weight: 600; }"
                )
                btn.toggled.connect(self._refresh_caption_preview)
                self._tag_buttons.append(btn)
                row.addWidget(btn)
            row.addStretch()
            self.tags_layout.addLayout(row)

        self.caption_preview_lbl = QLabel()
        self.caption_preview_lbl.setWordWrap(True)
        self.caption_preview_lbl.setStyleSheet("font-size: 12px; color: #93C5FD; padding-top: 4px; background: transparent;")
        self.tags_layout.addWidget(self.caption_preview_lbl)

    def go_to_stage(self, idx: int) -> None:
        self.stage_stack.setCurrentIndex(idx)
        for i, pill in enumerate(self._step_pills):
            pill.setProperty("active", "true" if i == idx else "false")
            pill.style().unpolish(pill)
            pill.style().polish(pill)

        self.back_btn.setEnabled(idx > 0)
        self.next_btn.setVisible(idx < 2)
        self.finish_btn.setVisible(idx == 2)
        if idx == 0:
            self.next_btn.setText("Next: View Blueprint →")
        elif idx == 1:
            self.next_btn.setText("Next: Build && Prepare Dataset →")

    def _on_back(self) -> None:
        cur = self.stage_stack.currentIndex()
        if cur > 0:
            self.go_to_stage(cur - 1)

    def _on_next(self) -> None:
        cur = self.stage_stack.currentIndex()
        if cur < 2:
            self.go_to_stage(cur + 1)

    # ------------------------------------------------------------------
    # IMAGE BUILDER ACTIONS
    # ------------------------------------------------------------------
    def _on_img_subject_changed(self, text: str) -> None:
        slug = suggest_trigger_word(text, self._selected_bp.default_class_word)
        self.img_out_edit.setText(str(default_datasets_dir() / slug))

    def _generate_trigger(self) -> None:
        tw = suggest_trigger_word(self.img_subject_edit.text(), self._selected_bp.default_class_word)
        self.img_trigger_edit.setText(tw)
        self.img_out_edit.setText(str(default_datasets_dir() / tw))

    def _refresh_caption_preview(self) -> None:
        if not hasattr(self, "caption_preview_lbl"):
            return
        selected_tags = [b.text() for b in self._tag_buttons if b.isChecked()]
        preview = compose_guided_caption(
            self.img_trigger_edit.text(),
            class_word=self.img_class_edit.text(),
            tags=selected_tags,
        )
        self.caption_preview_lbl.setText(f"Starter caption preview: \"{preview}\"")

    def _browse_img_out(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose Destination Dataset Folder", str(default_datasets_dir()))
        if folder:
            self.img_out_edit.setText(folder)

    def _pick_photo_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Select Training Photos",
            str(Path.home()),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if files:
            self._selected_photo_sources = [Path(f) for f in files]
            self.src_summary_label.setText(f"Selected {len(self._selected_photo_sources)} photo file(s) ready to prepare.")

    def _pick_photo_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Raw Photos Folder", str(Path.home()))
        if folder:
            self._selected_photo_sources = [Path(folder)]
            self.src_summary_label.setText(f"Selected folder: {folder}")

    def _run_image_prep(self) -> None:
        if not self._selected_photo_sources:
            QMessageBox.information(self, "Select Photos First", "Pick photos or a source folder first.")
            return
        out_dir = Path(self.img_out_edit.text().strip() or str(default_datasets_dir() / "my_dataset"))
        tags = [b.text() for b in self._tag_buttons if b.isChecked()]
        report = prepare_image_dataset(
            self._selected_photo_sources,
            out_dir,
            trigger_word=self.img_trigger_edit.text().strip(),
            class_word=self.img_class_edit.text().strip(),
            default_tags=tags,
            max_long_edge=1536 if self.resize_check.isChecked() else 0,
            skip_duplicates=self.dedup_check.isChecked(),
        )
        self._built_image_dir = report.output_dir
        summary = (
            f"Prepared {report.copied_count} image(s) + {report.captions_written} starter captions in {report.output_dir}. "
            f"(EXIF rotated: {report.rotated_exif_count}, resized: {report.resized_count}, "
            f"duplicates skipped: {report.skipped_duplicates}, tiny skipped: {report.skipped_tiny})"
        )
        self.img_report_label.setText(summary)
        self.finish_btn.setEnabled(report.copied_count > 0)

    # ------------------------------------------------------------------
    # TEXT FLASHCARD BUILDER ACTIONS
    # ------------------------------------------------------------------
    def _generate_text_cards(self) -> None:
        self._text_cards = build_text_scaffold(
            self._selected_bp.id,
            persona_or_tone=self.txt_tone_edit.text(),
            topic_domain=self.txt_topic_edit.text(),
        )
        self._text_card_idx = 0
        self.fc_prompt_edit.setEnabled(True)
        self.fc_response_edit.setEnabled(True)
        self.fc_prev_btn.setEnabled(True)
        self.fc_next_btn.setEnabled(True)
        self.fc_add_btn.setEnabled(True)
        self.save_jsonl_btn.setEnabled(True)
        self._show_text_card(0)

    def _stash_current_text_card(self) -> None:
        if 0 <= self._text_card_idx < len(self._text_cards):
            cur = self._text_cards[self._text_card_idx]
            cur.prompt = self.fc_prompt_edit.toPlainText().strip()
            cur.response = self.fc_response_edit.toPlainText().strip()

    def _show_text_card(self, idx: int) -> None:
        if not self._text_cards:
            return
        self._text_card_idx = max(0, min(len(self._text_cards) - 1, idx))
        card = self._text_cards[self._text_card_idx]
        answered = sum(1 for c in self._text_cards if c.is_valid)
        self.fc_counter_lbl.setText(
            f"Flashcard {self._text_card_idx + 1} of {len(self._text_cards)}  •  {answered} answered"
        )
        self.fc_prompt_edit.setPlainText(card.prompt)
        tone = self.txt_tone_edit.text().strip() or "clear, friendly"
        topic = self.txt_topic_edit.text().strip() or "your topic"
        self.fc_response_edit.setPlaceholderText(
            f"Type your ideal {tone} answer about {topic} here (unanswered cards are skipped on save)..."
        )
        self.fc_response_edit.setPlainText(card.response)

    def _step_text_card(self, delta: int) -> None:
        self._stash_current_text_card()
        self._show_text_card(self._text_card_idx + delta)

    def _add_blank_text_card(self) -> None:
        self._stash_current_text_card()
        sys_txt = self._text_cards[0].system if self._text_cards else ""
        self._text_cards.append(TextExample(system=sys_txt, prompt="", response=""))
        self._show_text_card(len(self._text_cards) - 1)

    def _save_built_text_dataset(self) -> None:
        self._stash_current_text_card()
        valid = [c for c in self._text_cards if c.is_valid]
        if not valid:
            QMessageBox.information(
                self,
                "Write at Least One Answer",
                "Fill in an ideal answer on at least one flashcard before saving (empty cards are skipped).",
            )
            return
        target = Path(self.txt_out_edit.text().strip() or str(default_datasets_dir() / "my_text_dataset.jsonl"))
        saved = save_text_dataset(target, valid)
        self._built_text_file = saved
        skipped = len(self._text_cards) - len(valid)
        skip_note = f" ({skipped} unanswered card(s) skipped)" if skipped else ""
        self.txt_status_lbl.setText(f"Saved {len(valid)} completed training example(s){skip_note} to {saved}")
        self.finish_btn.setEnabled(True)

    # ------------------------------------------------------------------
    # VOICE TELEPROMPTER & WORKSPACE ACTIONS
    # ------------------------------------------------------------------
    def _run_voice_workspace_build(self) -> None:
        terms = [t.strip() for t in self.v_terms_edit.text().split(",") if t.strip()]
        self._voice_script_lines = generate_voice_recording_script(
            num_lines=self.v_count_spin.value(),
            custom_terms=terms,
        )
        out_dir = Path(self.v_out_edit.text().strip() or str(default_datasets_dir() / "my_voice_dataset"))
        speaker = self.v_speaker_edit.text().strip() or "my_voice"
        script_file, count = create_voice_workspace(out_dir, self._voice_script_lines, speaker_name=speaker)
        self._built_voice_dir = out_dir
        self._voice_line_idx = 0

        self.tp_prev_btn.setEnabled(True)
        self.tp_next_btn.setEnabled(True)
        self.tp_open_btn.setEnabled(True)
        self.finish_btn.setEnabled(True)
        self._show_voice_line(0)
        self.v_status_lbl.setText(
            f"Created voice workspace at {out_dir} with {count} pre-matched .txt transcripts, metadata.csv, and {script_file.name}."
        )

    def _show_voice_line(self, idx: int) -> None:
        if not self._voice_script_lines:
            return
        self._voice_line_idx = max(0, min(len(self._voice_script_lines) - 1, idx))
        slug = (self.v_speaker_edit.text().strip().lower().replace(" ", "_")) or "my_voice"
        clip_fname = f"{slug}_{self._voice_line_idx + 1:03d}.wav"
        self.tp_counter_lbl.setText(f"Teleprompter — Line {self._voice_line_idx + 1} of {len(self._voice_script_lines)}")
        self.tp_filename_lbl.setText(f"Record & save as:  {clip_fname}  (transcript already created!)")
        self.tp_sentence_lbl.setText(self._voice_script_lines[self._voice_line_idx])

    def _step_voice_line(self, delta: int) -> None:
        self._show_voice_line(self._voice_line_idx + delta)

    def _open_voice_folder(self) -> None:
        if self._built_voice_dir and self._built_voice_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._built_voice_dir.resolve())))

    # ------------------------------------------------------------------
    # FINISH
    # ------------------------------------------------------------------
    def _on_finish(self) -> None:
        bp = self._selected_bp
        if self.modality == Modality.IMAGE and self._built_image_dir:
            self.result_data = DatasetBuilderResult(
                dataset_path=str(self._built_image_dir),
                modality=Modality.IMAGE,
                trigger_word=self.img_trigger_edit.text().strip(),
                apply_recommended_preset=self.apply_preset_check.isChecked(),
                recommended_model=bp.recommended_model,
                recommended_preset=bp.recommended_preset,
            )
            self.accept()
        elif self.modality == Modality.TEXT and self._built_text_file:
            sys_prompt = self._text_cards[0].system if self._text_cards else ""
            self.result_data = DatasetBuilderResult(
                dataset_path=str(self._built_text_file),
                modality=Modality.TEXT,
                system_prompt=sys_prompt,
                apply_recommended_preset=self.apply_preset_check.isChecked(),
                recommended_model=bp.recommended_model,
                recommended_preset=bp.recommended_preset,
            )
            self.accept()
        elif self.modality == Modality.VOICE and self._built_voice_dir:
            self.result_data = DatasetBuilderResult(
                dataset_path=str(self._built_voice_dir),
                modality=Modality.VOICE,
                speaker_name=self.v_speaker_edit.text().strip() or "custom_voice",
                apply_recommended_preset=self.apply_preset_check.isChecked(),
                recommended_model=bp.recommended_model,
                recommended_preset=bp.recommended_preset,
            )
            self.accept()
