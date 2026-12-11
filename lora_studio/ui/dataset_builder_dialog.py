"""Interactive Guided Dataset Builder wizard add-on with Shot-by-Shot Coach, Per-Photo Studio & Crop Preview."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QRectF, QSize, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.dataset_builder import (
    GoalBlueprint,
    PhotoDraft,
    analyze_photo_drafts,
    apply_base_caption_to_unedited,
    build_text_scaffold,
    compose_guided_caption,
    compute_coverage_progress,
    compute_square_crop_box,
    create_voice_workspace,
    default_datasets_dir,
    generate_voice_recording_script,
    get_blueprint,
    get_blueprints_for_modality,
    prepare_image_dataset_from_drafts,
    suggest_trigger_word,
)
from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    QualityPreset,
    get_modality_spec,
    get_model_spec,
    get_preset_spec,
)
from lora_studio.core.text_dataset import TextExample, save_text_dataset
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


class CropPreviewWidget(QFrame):
    """Displays an EXIF-upright photo with a live square crop overlay (Top / Center / Bottom)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(185, 185)
        self.setStyleSheet("background-color: #0B1120; border: 1px solid #26344C; border-radius: 8px;")
        self._pixmap: Optional[QPixmap] = None
        self._orig_w: int = 0
        self._orig_h: int = 0
        self._align: str = "center"
        self._show_crop: bool = True

    def set_photo(self, path: Optional[Path], align: str = "center", show_crop: bool = True) -> None:
        self._align = align
        self._show_crop = show_crop
        if path is None or not path.exists():
            self._pixmap = None
            self._orig_w = 0
            self._orig_h = 0
            self.update()
            return

        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        sz = reader.size()
        if sz.isValid() and sz.width() > 0 and sz.height() > 0:
            self._orig_w, self._orig_h = sz.width(), sz.height()
            reader.setScaledSize(sz.scaled(QSize(176, 176), Qt.AspectRatioMode.KeepAspectRatio))
        img = reader.read()
        if not img.isNull():
            self._pixmap = QPixmap.fromImage(img)
            if self._orig_w == 0:
                self._orig_w, self._orig_h = img.width(), img.height()
        else:
            self._pixmap = None
        self.update()

    def set_align(self, align: str, show_crop: bool = True) -> None:
        self._align = align
        self._show_crop = show_crop
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor("#64748B"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select a photo\nto preview crop")
            return

        pw, ph = self._pixmap.width(), self._pixmap.height()
        x0 = (self.width() - pw) / 2.0
        y0 = (self.height() - ph) / 2.0
        painter.drawPixmap(int(x0), int(y0), self._pixmap)

        if not self._show_crop or pw <= 0 or ph <= 0:
            return

        left, top, right, bottom = compute_square_crop_box(pw, ph, align=self._align)
        crop_rect = QRectF(x0 + left, y0 + top, right - left, bottom - top)

        # Darken cropped-out regions so the user sees immediately if a forehead/head would be cut off
        mask = QColor(8, 12, 24, 175)
        if top > 0:
            painter.fillRect(QRectF(x0, y0, pw, top), mask)
        if bottom < ph:
            painter.fillRect(QRectF(x0, y0 + bottom, pw, ph - bottom), mask)
        if left > 0:
            painter.fillRect(QRectF(x0, y0 + top, left, bottom - top), mask)
        if right < pw:
            painter.fillRect(QRectF(x0 + right, y0 + top, pw - right, bottom - top), mask)

        # Crisp crop square border + subtle guide crosshair
        painter.setPen(QPen(QColor("#3B82F6"), 2.0))
        painter.drawRect(crop_rect)
        painter.setPen(QPen(QColor(147, 197, 253, 90), 1.0, Qt.PenStyle.DashLine))
        third_w = crop_rect.width() / 3.0
        third_h = crop_rect.height() / 3.0
        painter.drawLine(crop_rect.left() + third_w, crop_rect.top(), crop_rect.left() + third_w, crop_rect.bottom())
        painter.drawLine(crop_rect.left() + 2 * third_w, crop_rect.top(), crop_rect.left() + 2 * third_w, crop_rect.bottom())
        painter.drawLine(crop_rect.left(), crop_rect.top() + third_h, crop_rect.right(), crop_rect.top() + third_h)
        painter.drawLine(crop_rect.left(), crop_rect.top() + 2 * third_h, crop_rect.right(), crop_rect.top() + 2 * third_h)


class DatasetBuilderDialog(QDialog):
    """3-stage Guided Dataset Builder helping novices go from an idea to a training-ready dataset."""

    def __init__(
        self,
        modality: Modality,
        current_model: Optional[ModelFamily] = None,
        current_preset: Optional[QualityPreset] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.modality = modality
        self.current_model = current_model
        self.current_preset = current_preset
        self.result_data: Optional[DatasetBuilderResult] = None

        self._blueprints = get_blueprints_for_modality(modality)
        self._selected_bp: GoalBlueprint = self._blueprints[0]
        self._goal_cards: Dict[str, SelectableCard] = {}

        # Per-photo interactive coach state (Image mode)
        self._photo_drafts: List[PhotoDraft] = []
        self._current_photo_idx: int = -1
        self._syncing_photo_ui: bool = False
        self._thumb_cache: Dict[str, QIcon] = {}
        self._shot_cat_buttons: Dict[str, QPushButton] = {}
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
        self.resize(1120, 790)
        self.setMinimumSize(960, 680)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel(f"Guided Dataset Builder — {mod_spec.name}")
        title.setObjectName("PageTitle")
        hdr_col.addWidget(title)

        sub = QLabel(
            "Tell LoRA Studio what you're trying to accomplish, follow the shot-by-shot blueprint, and prepare each training item interactively."
        )
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        hdr_col.addWidget(sub)
        root.addLayout(hdr_col)

        step_bar = QHBoxLayout()
        step_bar.setSpacing(8)
        self._step_pills: List[QPushButton] = []
        for idx, label in enumerate(
            ("1. Choose Your Goal", "2. Shot-by-Shot Guide && Rules", "3. Interactive Dataset Coach")
        ):
            pill = QPushButton(label)
            pill.setObjectName("NavButton")
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.clicked.connect(lambda _c=False, i=idx: self.go_to_stage(i))
            self._step_pills.append(pill)
            step_bar.addWidget(pill, 1)
        root.addLayout(step_bar)

        self.stage_stack = QStackedWidget()
        self.stage_stack.addWidget(self._build_stage_goal())
        self.stage_stack.addWidget(self._build_stage_coach())
        self.stage_stack.addWidget(self._build_stage_prepare())
        root.addWidget(self.stage_stack, 1)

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

        self.next_btn = QPushButton("Next: View Shot-by-Shot Guide →")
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
    # STAGE 2: CONCRETE SHOT-BY-SHOT GUIDE, GOLDEN RULES & GOOD VS WEAK CAPTIONS
    # ------------------------------------------------------------------
    def _build_stage_coach(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        scroll.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(2, 6, 2, 12)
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

        # Concrete Shot-by-Shot Plan (or Checklist for Text/Voice)
        shot_card = QFrame()
        shot_card.setObjectName("Card")
        self.checklist_layout = QVBoxLayout(shot_card)
        self.checklist_layout.setContentsMargins(16, 14, 16, 14)
        self.checklist_layout.setSpacing(8)
        layout.addWidget(shot_card)

        # Golden Rules of Captioning & Variety
        self.golden_card = QFrame()
        self.golden_card.setObjectName("Card")
        g_lay = QVBoxLayout(self.golden_card)
        g_lay.setContentsMargins(16, 14, 16, 14)
        g_lay.setSpacing(6)
        g_hdr = QLabel("★  Golden Rules of Captioning & Variety")
        g_hdr.setStyleSheet("font-size: 14px; font-weight: 700; color: #93C5FD; background: transparent;")
        g_lay.addWidget(g_hdr)
        self.golden_body = QLabel()
        self.golden_body.setWordWrap(True)
        self.golden_body.setStyleSheet("font-size: 12px; color: #E2E8F0; line-height: 1.45; background: transparent;")
        g_lay.addWidget(self.golden_body)
        layout.addWidget(self.golden_card)

        # Concrete Good vs Weak Caption Comparison Box (Image blueprints)
        self.caption_cmp_row = QWidget()
        self.caption_cmp_row.setStyleSheet("background: transparent;")
        cmp_lay = QHBoxLayout(self.caption_cmp_row)
        cmp_lay.setContentsMargins(0, 0, 0, 0)
        cmp_lay.setSpacing(12)

        good_cap_card = QFrame()
        good_cap_card.setObjectName("SuccessBanner")
        gcl = QVBoxLayout(good_cap_card)
        gcl.setContentsMargins(14, 12, 14, 12)
        gcl.setSpacing(6)
        gch = QLabel("✓  Good Caption Example")
        gch.setStyleSheet("font-size: 13px; font-weight: 700; color: #6EE7B7; background: transparent;")
        gcl.addWidget(gch)
        self.good_cap_quote = QLabel()
        self.good_cap_quote.setWordWrap(True)
        self.good_cap_quote.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 12px; color: #F8FAFC; background: rgba(0,0,0,0.22); "
            "border-radius: 6px; padding: 8px;"
        )
        gcl.addWidget(self.good_cap_quote)
        self.good_cap_why = QLabel()
        self.good_cap_why.setWordWrap(True)
        self.good_cap_why.setStyleSheet("font-size: 11px; color: #CBD5E1; background: transparent;")
        gcl.addWidget(self.good_cap_why)
        gcl.addStretch()
        cmp_lay.addWidget(good_cap_card, 1)

        weak_cap_card = QFrame()
        weak_cap_card.setObjectName("ErrorBanner")
        wcl = QVBoxLayout(weak_cap_card)
        wcl.setContentsMargins(14, 12, 14, 12)
        wcl.setSpacing(6)
        wch = QLabel("✕  Weak Caption Example (Avoid)")
        wch.setStyleSheet("font-size: 13px; font-weight: 700; color: #FCA5A5; background: transparent;")
        wcl.addWidget(wch)
        self.weak_cap_quote = QLabel()
        self.weak_cap_quote.setWordWrap(True)
        self.weak_cap_quote.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 12px; color: #F8FAFC; background: rgba(0,0,0,0.22); "
            "border-radius: 6px; padding: 8px;"
        )
        wcl.addWidget(self.weak_cap_quote)
        self.weak_cap_why = QLabel()
        self.weak_cap_why.setWordWrap(True)
        self.weak_cap_why.setStyleSheet("font-size: 11px; color: #CBD5E1; background: transparent;")
        wcl.addWidget(self.weak_cap_why)
        wcl.addStretch()
        cmp_lay.addWidget(weak_cap_card, 1)
        layout.addWidget(self.caption_cmp_row)

        # Side-by-side Do's and Don'ts
        rules_row = QHBoxLayout()
        rules_row.setSpacing(12)

        do_card = QFrame()
        do_card.setObjectName("SuccessBanner")
        do_lay = QVBoxLayout(do_card)
        do_lay.setContentsMargins(14, 12, 14, 12)
        do_lay.setSpacing(6)
        do_hdr = QLabel("✓  Quick Wins")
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
        dont_hdr = QLabel("✕  Pitfalls to Avoid")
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
        layout.addWidget(self.apply_preset_check)
        layout.addStretch()
        return scroll

    # ------------------------------------------------------------------
    # STAGE 3: INTERACTIVE DATASET COACH (MODALITY-TAILORED)
    # ------------------------------------------------------------------
    def _build_stage_prepare(self) -> QWidget:
        if self.modality == Modality.IMAGE:
            return self._build_prepare_image()
        if self.modality == Modality.TEXT:
            return self._build_prepare_text()
        return self._build_prepare_voice()

    def _build_prepare_image(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        # Row 1: Compact Identity + Source/Destination strip
        top_card = QFrame()
        top_card.setObjectName("Card")
        tg = QGridLayout(top_card)
        tg.setContentsMargins(12, 10, 12, 10)
        tg.setHorizontalSpacing(10)
        tg.setVerticalSpacing(6)

        tg.addWidget(QLabel("Subject / Style:"), 0, 0)
        self.img_subject_edit = QLineEdit()
        self.img_subject_edit.setPlaceholderText("e.g. Baxter, Sarah")
        self.img_subject_edit.textChanged.connect(self._on_img_subject_changed)
        tg.addWidget(self.img_subject_edit, 0, 1)

        gen_tw_btn = QPushButton("Auto Trigger")
        gen_tw_btn.setObjectName("SecondaryButton")
        gen_tw_btn.clicked.connect(self._generate_trigger)
        tg.addWidget(gen_tw_btn, 0, 2)

        tg.addWidget(QLabel("Trigger Word:"), 0, 3)
        self.img_trigger_edit = QLineEdit("ohwx_subject")
        tg.addWidget(self.img_trigger_edit, 0, 4)

        tg.addWidget(QLabel("Class:"), 0, 5)
        self.img_class_edit = QLineEdit("person")
        self.img_class_edit.setFixedWidth(95)
        tg.addWidget(self.img_class_edit, 0, 6)

        tg.addWidget(QLabel("Save To:"), 1, 0)
        self.img_out_edit = QLineEdit(str(default_datasets_dir() / "my_image_dataset"))
        tg.addWidget(self.img_out_edit, 1, 1, 1, 3)

        out_browse = QPushButton("Browse…")
        out_browse.setObjectName("SecondaryButton")
        out_browse.clicked.connect(self._browse_img_out)
        tg.addWidget(out_browse, 1, 4)

        pick_files_btn = QPushButton("+ Add Photos…")
        pick_files_btn.setObjectName("PrimaryButton")
        pick_files_btn.clicked.connect(self._pick_photo_files)
        tg.addWidget(pick_files_btn, 1, 5)

        pick_folder_btn = QPushButton("+ Add Folder…")
        pick_folder_btn.setObjectName("SecondaryButton")
        pick_folder_btn.clicked.connect(self._pick_photo_folder)
        tg.addWidget(pick_folder_btn, 1, 6)
        layout.addWidget(top_card)

        # Row 2: Live Coverage Progress Bar
        self.coverage_card = QFrame()
        self.coverage_card.setObjectName("InfoBanner")
        cov_col = QVBoxLayout(self.coverage_card)
        cov_col.setContentsMargins(12, 8, 12, 8)
        cov_col.setSpacing(4)
        self.coverage_pills_row = QHBoxLayout()
        self.coverage_pills_row.setSpacing(8)
        cov_col.addLayout(self.coverage_pills_row)
        self.coverage_missing_lbl = QLabel("Import raw photos above, then tag each photo's shot category to track live coverage.")
        self.coverage_missing_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1; background: transparent;")
        self.coverage_missing_lbl.setWordWrap(True)
        cov_col.addWidget(self.coverage_missing_lbl)
        layout.addWidget(self.coverage_card)

        # Row 3: Interactive Split Per-Photo Coach (Left: Thumbnail Strip | Right: Crop Preview + Per-Photo Chips)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left panel: Thumbnail strip + prev/next + fallback fill button
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_col = QVBoxLayout(left_card)
        left_col.setContentsMargins(10, 10, 10, 10)
        left_col.setSpacing(6)

        self.photo_strip_hdr = QLabel("Imported Photos (0)")
        self.photo_strip_hdr.setObjectName("SectionTitle")
        left_col.addWidget(self.photo_strip_hdr)

        self.photo_list = QListWidget()
        self.photo_list.setIconSize(QSize(48, 48))
        self.photo_list.currentRowChanged.connect(self._on_photo_selected)
        left_col.addWidget(self.photo_list, 1)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.prev_photo_btn = QPushButton("← Prev")
        self.prev_photo_btn.setObjectName("SecondaryButton")
        self.prev_photo_btn.setEnabled(False)
        self.prev_photo_btn.clicked.connect(lambda: self._step_photo(-1))
        nav_row.addWidget(self.prev_photo_btn)

        self.next_photo_btn = QPushButton("Next →")
        self.next_photo_btn.setObjectName("SecondaryButton")
        self.next_photo_btn.setEnabled(False)
        self.next_photo_btn.clicked.connect(lambda: self._step_photo(1))
        nav_row.addWidget(self.next_photo_btn)
        left_col.addLayout(nav_row)

        self.fill_unedited_btn = QPushButton("Fill Unedited Photos with Base Trigger + Class")
        self.fill_unedited_btn.setObjectName("SecondaryButton")
        self.fill_unedited_btn.setEnabled(False)
        self.fill_unedited_btn.clicked.connect(self._apply_base_to_unedited)
        left_col.addWidget(self.fill_unedited_btn)

        splitter.addWidget(left_card)

        # Right panel: Scrollable per-photo inspector
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_inner = QFrame()
        right_inner.setObjectName("Card")
        right_scroll.setWidget(right_inner)
        r_col = QVBoxLayout(right_inner)
        r_col.setContentsMargins(14, 12, 14, 12)
        r_col.setSpacing(10)

        # Top right: CropPreviewWidget + Metadata/Quality Alerts + Crop Alignment
        preview_row = QHBoxLayout()
        preview_row.setSpacing(14)

        self.crop_preview = CropPreviewWidget()
        preview_row.addWidget(self.crop_preview)

        meta_col = QVBoxLayout()
        meta_col.setSpacing(6)

        hdr_meta_row = QHBoxLayout()
        self.cur_photo_name = QLabel("No photo loaded")
        self.cur_photo_name.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
        hdr_meta_row.addWidget(self.cur_photo_name, 1)

        self.include_photo_check = QCheckBox("Include this photo")
        self.include_photo_check.setEnabled(False)
        self.include_photo_check.toggled.connect(self._on_include_toggled)
        hdr_meta_row.addWidget(self.include_photo_check)
        meta_col.addLayout(hdr_meta_row)

        self.cur_photo_stats = QLabel("Click '+ Add Photos…' or '+ Add Folder…' above to begin.")
        self.cur_photo_stats.setObjectName("HelperText")
        self.cur_photo_stats.setWordWrap(True)
        meta_col.addWidget(self.cur_photo_stats)

        self.cur_photo_warnings = QLabel("")
        self.cur_photo_warnings.setWordWrap(True)
        self.cur_photo_warnings.setStyleSheet("font-size: 11px; color: #FDE68A; background: transparent;")
        meta_col.addWidget(self.cur_photo_warnings)

        # Crop Alignment Selector
        crop_row = QHBoxLayout()
        crop_row.setSpacing(6)
        crop_lbl = QLabel("Square Crop:")
        crop_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8;")
        crop_row.addWidget(crop_lbl)

        self._crop_btn_group = QButtonGroup(self)
        self._crop_buttons: Dict[str, QPushButton] = {}
        for key, lbl in (("top", "Top-Weighted (Portraits)"), ("center", "Center"), ("bottom", "Bottom")):
            btn = QPushButton(lbl)
            btn.setCheckable(True)
            btn.setEnabled(False)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background-color: #0F172A; color: #CBD5E1; border: 1px solid #334155; "
                "border-radius: 6px; padding: 4px 8px; font-size: 11px; }"
                "QPushButton:checked { background-color: #1D4ED8; color: #FFFFFF; border-color: #60A5FA; font-weight: 600; }"
            )
            btn.clicked.connect(lambda _c=False, k=key: self._on_crop_align_changed(k))
            self._crop_btn_group.addButton(btn)
            self._crop_buttons[key] = btn
            crop_row.addWidget(btn)
        crop_row.addStretch()
        meta_col.addLayout(crop_row)
        meta_col.addStretch()

        preview_row.addLayout(meta_col, 1)
        r_col.addLayout(preview_row)

        # Shot Category Row
        self.shot_cat_row_widget = QWidget()
        self.shot_cat_row_widget.setStyleSheet("background: transparent;")
        self.shot_cat_layout = QHBoxLayout(self.shot_cat_row_widget)
        self.shot_cat_layout.setContentsMargins(0, 0, 0, 0)
        self.shot_cat_layout.setSpacing(6)
        r_col.addWidget(self.shot_cat_row_widget)

        # Per-photo clickable caption chips container
        self.tags_container = QWidget()
        self.tags_container.setStyleSheet("background: transparent;")
        self.tags_layout = QVBoxLayout(self.tags_container)
        self.tags_layout.setContentsMargins(0, 0, 0, 0)
        self.tags_layout.setSpacing(5)
        r_col.addWidget(self.tags_container)

        # Unique per-photo caption editor
        cap_lbl = QLabel("This Photo's Unique Caption (.txt):")
        cap_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #93C5FD;")
        r_col.addWidget(cap_lbl)

        self.photo_caption_edit = QPlainTextEdit()
        self.photo_caption_edit.setMaximumHeight(64)
        self.photo_caption_edit.setEnabled(False)
        self.photo_caption_edit.setPlaceholderText("Click tags above or type custom details (clothes, lighting, background)...")
        self.photo_caption_edit.textChanged.connect(self._on_photo_caption_typed)
        r_col.addWidget(self.photo_caption_edit)

        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        layout.addWidget(splitter, 1)

        # Bottom Export Bar
        export_card = QFrame()
        export_card.setObjectName("Card")
        exp_lay = QVBoxLayout(export_card)
        exp_lay.setContentsMargins(12, 8, 12, 8)
        exp_lay.setSpacing(4)

        opt_row = QHBoxLayout()
        self.apply_crop_check = QCheckBox("Apply square crop alignment when exporting (recommended for portraits)")
        self.apply_crop_check.setChecked(True)
        self.apply_crop_check.toggled.connect(self._refresh_current_crop_preview)
        opt_row.addWidget(self.apply_crop_check)

        self.resize_check = QCheckBox("Auto-resize huge photos (max 1536px)")
        self.resize_check.setChecked(True)
        opt_row.addWidget(self.resize_check)

        opt_row.addStretch()
        self.build_img_btn = QPushButton("Export Prepared Dataset (0 photos)")
        self.build_img_btn.setObjectName("PrimaryButton")
        self.build_img_btn.setEnabled(False)
        self.build_img_btn.clicked.connect(self._run_image_prep)
        opt_row.addWidget(self.build_img_btn)
        exp_lay.addLayout(opt_row)

        self.img_report_label = QLabel("")
        self.img_report_label.setWordWrap(True)
        self.img_report_label.setStyleSheet("font-size: 12px; color: #6EE7B7; background: transparent;")
        exp_lay.addWidget(self.img_report_label)
        layout.addWidget(export_card)

        return panel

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

        self.tp_filename_lbl = QLabel(
            "Click 'Build Voice Workspace & Script' above to generate your ready-to-record script and pre-matched .txt transcripts."
        )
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
    # GOAL SELECTION & COACH POPULATION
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

        self.coach_title.setText(f"Shot-by-Shot Plan: {bp.title} ({bp.ideal_count_label})")
        self.coach_summary.setText(bp.summary)

        # Do NOT overwrite an already-selected compatible model by default (e.g. user picked Flux.1!)
        has_compatible_model = (
            self.current_model is not None and get_model_spec(self.current_model).modality == self.modality
        )
        if has_compatible_model and self.current_model is not None:
            cur_spec = get_model_spec(self.current_model)
            self.apply_preset_check.setChecked(False)
            self.apply_preset_check.setText(
                f"Switch model from {cur_spec.short_name} to suggested recipe ({mspec.short_name} — {pspec.name})".replace("&", "&&")
            )
        else:
            self.apply_preset_check.setChecked(True)
            self.apply_preset_check.setText(
                f"Also apply suggested recipe ({mspec.short_name} — {pspec.name}) when loading this dataset".replace("&", "&&")
            )

        # Rebuild Stage 2 Shot-by-Shot Guide (concrete numbered shots for Image, checklist for Text/Voice)
        while self.checklist_layout.count():
            child = self.checklist_layout.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()

        if bp.shot_categories:
            hdr = QLabel("Concrete Shot-by-Shot Guide (check off shots as you capture or gather them)")
            hdr.setObjectName("SectionTitle")
            self.checklist_layout.addWidget(hdr)

            for cat in bp.shot_categories:
                cat_hdr = QLabel(f"{cat.label} — Target: {cat.target_count} photo(s)")
                cat_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #93C5FD; padding-top: 6px;")
                self.checklist_layout.addWidget(cat_hdr)

                why = QLabel(f"Why it matters: {cat.why_it_matters}")
                why.setWordWrap(True)
                why.setStyleSheet("font-size: 11px; color: #94A3B8; padding-bottom: 2px;")
                self.checklist_layout.addWidget(why)

                for shot in cat.concrete_shots:
                    cb = QCheckBox(shot.replace("&", "&&"))
                    cb.setStyleSheet("font-size: 12px; color: #E2E8F0;")
                    self.checklist_layout.addWidget(cb)
        else:
            hdr = QLabel("Interactive Coverage Checklist (check off items as you gather them)")
            hdr.setObjectName("SectionTitle")
            self.checklist_layout.addWidget(hdr)
            for item in bp.checklist:
                cb = QCheckBox(f"{item.title} — {item.target_hint}".replace("&", "&&"))
                cb.setStyleSheet("font-weight: 600; color: #F1F5F9;")
                self.checklist_layout.addWidget(cb)
                why = QLabel(f"      Why it helps: {item.why_it_matters}")
                why.setWordWrap(True)
                why.setStyleSheet("font-size: 11px; color: #94A3B8; padding-bottom: 4px;")
                self.checklist_layout.addWidget(why)

        # Golden Rules
        if bp.golden_rules:
            self.golden_card.setVisible(True)
            self.golden_body.setText("\n\n".join(f"• {rule}" for rule in bp.golden_rules))
        else:
            self.golden_card.setVisible(False)

        # Good vs Weak Caption comparison box
        if bp.caption_example is not None:
            self.caption_cmp_row.setVisible(True)
            self.good_cap_quote.setText(f'"{bp.caption_example.good_caption}"')
            self.good_cap_why.setText(bp.caption_example.good_why)
            self.weak_cap_quote.setText(f'"{bp.caption_example.weak_caption}"')
            self.weak_cap_why.setText(bp.caption_example.weak_why)
        else:
            self.caption_cmp_row.setVisible(False)

        self.dos_label.setText("\n".join(f"• {d}" for d in bp.dos))
        self.donts_label.setText("\n".join(f"• {d}" for d in bp.donts))

    def _populate_prepare_stage_defaults(self) -> None:
        bp = self._selected_bp
        if self.modality == Modality.IMAGE:
            self.img_class_edit.setText(bp.default_class_word)
            self._rebuild_shot_category_buttons(bp)
            self._rebuild_caption_tag_chips(bp)
            self._refresh_coverage_bar()
        elif self.modality == Modality.VOICE and hasattr(self, "v_count_spin"):
            self.v_count_spin.setValue(60 if bp.id == "voice_tts" else 30)

    def _rebuild_shot_category_buttons(self, bp: GoalBlueprint) -> None:
        while self.shot_cat_layout.count():
            child = self.shot_cat_layout.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()
        self._shot_cat_buttons.clear()

        lbl = QLabel("Shot Category:")
        lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8;")
        self.shot_cat_layout.addWidget(lbl)

        for cat in bp.shot_categories:
            btn = QPushButton(cat.label.replace("&", "&&"))
            btn.setCheckable(True)
            btn.setEnabled(bool(self._photo_drafts))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background-color: #0F172A; color: #CBD5E1; border: 1px solid #334155; "
                "border-radius: 6px; padding: 4px 10px; font-size: 11px; }"
                "QPushButton:checked { background-color: #059669; color: #FFFFFF; border-color: #34D399; font-weight: 600; }"
            )
            btn.clicked.connect(lambda _c=False, k=cat.key: self._on_shot_category_clicked(k))
            self._shot_cat_buttons[cat.key] = btn
            self.shot_cat_layout.addWidget(btn)
        self.shot_cat_layout.addStretch()

    def _rebuild_caption_tag_chips(self, bp: GoalBlueprint) -> None:
        while self.tags_layout.count():
            child = self.tags_layout.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()
            elif child.layout():
                sub = child.layout()
                while sub.count():
                    s_child = sub.takeAt(0)
                    if s_child.widget():
                        sw = s_child.widget()
                        sw.setParent(None)
                        sw.deleteLater()
        self._tag_buttons.clear()

        hdr = QLabel("Per-Photo Caption Chips (click chips that match THIS photo):")
        hdr.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8;")
        self.tags_layout.addWidget(hdr)

        for group_name, tags in bp.caption_tag_groups.items():
            row = QHBoxLayout()
            row.setSpacing(5)
            glbl = QLabel(f"{group_name}:")
            glbl.setFixedWidth(78)
            glbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #94A3B8;")
            row.addWidget(glbl)
            for tag in tags:
                btn = QPushButton(tag)
                btn.setCheckable(True)
                btn.setEnabled(bool(self._photo_drafts))
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setStyleSheet(
                    "QPushButton { background-color: #0F172A; color: #CBD5E1; border: 1px solid #334155; "
                    "border-radius: 11px; padding: 3px 9px; font-size: 11px; }"
                    "QPushButton:checked { background-color: #1D4ED8; color: #FFFFFF; border-color: #60A5FA; font-weight: 600; }"
                )
                btn.toggled.connect(self._on_photo_tag_toggled)
                self._tag_buttons.append(btn)
                row.addWidget(btn)
            row.addStretch()
            self.tags_layout.addLayout(row)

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
            self.next_btn.setText("Next: View Shot-by-Shot Guide →")
        elif idx == 1:
            self.next_btn.setText("Next: Interactive Dataset Coach →")

    def _on_back(self) -> None:
        cur = self.stage_stack.currentIndex()
        if cur > 0:
            self.go_to_stage(cur - 1)

    def _on_next(self) -> None:
        cur = self.stage_stack.currentIndex()
        if cur < 2:
            self.go_to_stage(cur + 1)

    # ------------------------------------------------------------------
    # IMAGE PER-PHOTO COACH ACTIONS
    # ------------------------------------------------------------------
    def _on_img_subject_changed(self, text: str) -> None:
        slug = suggest_trigger_word(text, self._selected_bp.default_class_word)
        self.img_out_edit.setText(str(default_datasets_dir() / slug))

    def _generate_trigger(self) -> None:
        tw = suggest_trigger_word(self.img_subject_edit.text(), self._selected_bp.default_class_word)
        self.img_trigger_edit.setText(tw)
        self.img_out_edit.setText(str(default_datasets_dir() / tw))
        if self._photo_drafts:
            apply_base_caption_to_unedited(self._photo_drafts, tw, self.img_class_edit.text())
            if 0 <= self._current_photo_idx < len(self._photo_drafts):
                self._load_photo_into_editor(self._current_photo_idx)

    def _browse_img_out(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose Destination Dataset Folder", str(default_datasets_dir()))
        if folder:
            self.img_out_edit.setText(folder)

    def _pick_photo_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Training Photos", str(Path.home()), "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if files:
            self.load_photo_sources([Path(f) for f in files])

    def _pick_photo_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Raw Photos Folder", str(Path.home()))
        if folder:
            self.load_photo_sources([Path(folder)])

    def load_photo_sources(self, sources: List[Path]) -> None:
        """Analyze raw photo sources into interactive per-photo drafts with quality alerts."""
        prefer_top = self._selected_bp.id in ("image_person", "image_pet")
        self._photo_drafts = analyze_photo_drafts(
            sources,
            trigger_word=self.img_trigger_edit.text().strip(),
            class_word=self.img_class_edit.text().strip(),
            prefer_top_crop_for_portraits=prefer_top,
        )
        self._current_photo_idx = -1
        self._rebuild_photo_list()

        has_photos = len(self._photo_drafts) > 0
        self.prev_photo_btn.setEnabled(has_photos)
        self.next_photo_btn.setEnabled(has_photos)
        self.fill_unedited_btn.setEnabled(has_photos)
        for btn in self._shot_cat_buttons.values():
            btn.setEnabled(has_photos)
        for btn in self._tag_buttons:
            btn.setEnabled(has_photos)
        for btn in self._crop_buttons.values():
            btn.setEnabled(has_photos)

        if has_photos:
            self.photo_list.setCurrentRow(0)
        else:
            self.crop_preview.set_photo(None)
            self.cur_photo_name.setText("No readable photos found")
            self.cur_photo_stats.setText("Select PNG, JPG, JPEG, WebP, or BMP files.")
            self.cur_photo_warnings.setText("")
            self.include_photo_check.setEnabled(False)
            self.photo_caption_edit.setEnabled(False)

        self._refresh_coverage_bar()
        self._refresh_export_button_label()

    def _load_thumb_icon(self, path: Path) -> QIcon:
        key = str(path)
        if key in self._thumb_cache:
            return self._thumb_cache[key]
        reader = QImageReader(key)
        reader.setAutoTransform(True)
        sz = reader.size()
        if sz.isValid() and sz.width() > 0 and sz.height() > 0:
            reader.setScaledSize(sz.scaled(QSize(48, 48), Qt.AspectRatioMode.KeepAspectRatio))
        img = reader.read()
        icon = QIcon(QPixmap.fromImage(img)) if not img.isNull() else QIcon()
        self._thumb_cache[key] = icon
        return icon

    def _format_photo_row_label(self, draft: PhotoDraft) -> str:
        if not draft.include:
            prefix = "✕"
        elif draft.caption_edited:
            prefix = "✓"
        else:
            prefix = "○"
        cat_label = ""
        if draft.shot_category:
            for c in self._selected_bp.shot_categories:
                if c.key == draft.shot_category:
                    cat_label = f" [{c.label}]"
                    break
        warn_flag = " ⚠" if draft.warnings else ""
        return f"{prefix} {draft.filename}{warn_flag}\n   {draft.width}×{draft.height}{cat_label}"

    def _rebuild_photo_list(self) -> None:
        self.photo_list.clear()
        included = sum(1 for d in self._photo_drafts if d.include)
        self.photo_strip_hdr.setText(f"Photos ({included}/{len(self._photo_drafts)} included)")
        for draft in self._photo_drafts:
            li = QListWidgetItem(self._format_photo_row_label(draft))
            icon = self._load_thumb_icon(draft.source_path)
            if not icon.isNull():
                li.setIcon(icon)
            self.photo_list.addItem(li)

    def _refresh_single_photo_row(self, idx: int) -> None:
        if 0 <= idx < len(self._photo_drafts) and idx < self.photo_list.count():
            li = self.photo_list.item(idx)
            if li is not None:
                li.setText(self._format_photo_row_label(self._photo_drafts[idx]))
        included = sum(1 for d in self._photo_drafts if d.include)
        self.photo_strip_hdr.setText(f"Photos ({included}/{len(self._photo_drafts)} included)")

    def _on_photo_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._photo_drafts):
            return
        self._load_photo_into_editor(row)

    def _load_photo_into_editor(self, row: int) -> None:
        self._syncing_photo_ui = True
        try:
            self._current_photo_idx = row
            draft = self._photo_drafts[row]
            self.cur_photo_name.setText(f"Photo {row + 1}/{len(self._photo_drafts)}: {draft.filename}")
            self.cur_photo_stats.setText(
                f"{draft.width} × {draft.height} px  •  Sharpness: {draft.blur_score:.0f}  •  Brightness: {draft.brightness:.0f}/255"
            )
            if draft.warnings:
                self.cur_photo_warnings.setStyleSheet("font-size: 11px; color: #FDE68A; background: transparent;")
                self.cur_photo_warnings.setText("\n".join(f"⚠ {w}" for w in draft.warnings))
            else:
                self.cur_photo_warnings.setStyleSheet("font-size: 11px; color: #6EE7B7; background: transparent;")
                self.cur_photo_warnings.setText("● Quality checks passed — sharp, well-lit, and clean resolution.")

            self.include_photo_check.setEnabled(True)
            self.include_photo_check.setChecked(draft.include)

            self.crop_preview.set_photo(
                draft.source_path, align=draft.crop_align, show_crop=self.apply_crop_check.isChecked()
            )
            for k, btn in self._crop_buttons.items():
                btn.setChecked(k == draft.crop_align)

            for k, btn in self._shot_cat_buttons.items():
                btn.setChecked(k == draft.shot_category)

            selected_set = set(draft.selected_tags)
            for btn in self._tag_buttons:
                btn.setChecked(btn.text() in selected_set)

            self.photo_caption_edit.setEnabled(True)
            self.photo_caption_edit.setPlainText(draft.caption)
        finally:
            self._syncing_photo_ui = False

    def _step_photo(self, delta: int) -> None:
        if not self._photo_drafts:
            return
        nxt = max(0, min(len(self._photo_drafts) - 1, self._current_photo_idx + delta))
        self.photo_list.setCurrentRow(nxt)

    def _on_include_toggled(self, checked: bool) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        self._photo_drafts[self._current_photo_idx].include = checked
        self._refresh_single_photo_row(self._current_photo_idx)
        self._refresh_coverage_bar()
        self._refresh_export_button_label()

    def _on_crop_align_changed(self, align: str) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        self._photo_drafts[self._current_photo_idx].crop_align = align
        self.crop_preview.set_align(align, show_crop=self.apply_crop_check.isChecked())

    def _refresh_current_crop_preview(self) -> None:
        if 0 <= self._current_photo_idx < len(self._photo_drafts):
            d = self._photo_drafts[self._current_photo_idx]
            self.crop_preview.set_align(d.crop_align, show_crop=self.apply_crop_check.isChecked())

    def _on_shot_category_clicked(self, cat_key: str) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        draft = self._photo_drafts[self._current_photo_idx]
        # Toggle off if clicked again; otherwise assign single category
        new_val = "" if draft.shot_category == cat_key else cat_key
        draft.shot_category = new_val
        self._syncing_photo_ui = True
        for k, btn in self._shot_cat_buttons.items():
            btn.setChecked(k == new_val)
        self._syncing_photo_ui = False
        self._refresh_single_photo_row(self._current_photo_idx)
        self._refresh_coverage_bar()

    def _on_photo_tag_toggled(self) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        draft = self._photo_drafts[self._current_photo_idx]
        draft.selected_tags = [b.text() for b in self._tag_buttons if b.isChecked()]
        draft.caption = compose_guided_caption(
            self.img_trigger_edit.text(),
            class_word=self.img_class_edit.text(),
            tags=draft.selected_tags,
        )
        draft.caption_edited = True
        self._syncing_photo_ui = True
        self.photo_caption_edit.setPlainText(draft.caption)
        self._syncing_photo_ui = False
        self._refresh_single_photo_row(self._current_photo_idx)

    def _on_photo_caption_typed(self) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        draft = self._photo_drafts[self._current_photo_idx]
        draft.caption = self.photo_caption_edit.toPlainText().strip()
        draft.caption_edited = True
        self._refresh_single_photo_row(self._current_photo_idx)

    def _apply_base_to_unedited(self) -> None:
        if not self._photo_drafts:
            return
        updated = apply_base_caption_to_unedited(
            self._photo_drafts,
            self.img_trigger_edit.text().strip(),
            self.img_class_edit.text().strip(),
        )
        if 0 <= self._current_photo_idx < len(self._photo_drafts):
            self._load_photo_into_editor(self._current_photo_idx)
        self.img_report_label.setText(
            f"Updated {updated} unedited photo(s) with base trigger + class word (customized captions were preserved)."
        )

    def _refresh_coverage_bar(self) -> None:
        while self.coverage_pills_row.count():
            child = self.coverage_pills_row.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()

        progress = compute_coverage_progress(self._selected_bp, self._photo_drafts)
        missing_parts: List[str] = []
        for item in progress:
            met = item.current >= item.target
            bg = "rgba(16, 185, 129, 45)" if met else "rgba(59, 130, 246, 38)"
            fg = "#6EE7B7" if met else "#93C5FD"
            border = "#10B981" if met else "#3B82F6"
            pill = QLabel(f"{item.label}: {item.current}/{item.target}")
            pill.setStyleSheet(
                f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
                "border-radius: 9px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
            )
            self.coverage_pills_row.addWidget(pill)
            if item.remaining > 0:
                missing_parts.append(f"{item.remaining} more {item.label}")

        self.coverage_pills_row.addStretch()

        if not self._photo_drafts:
            self.coverage_missing_lbl.setText(
                "Import raw photos above, then tag each photo's Shot Category & Caption Chips to build a balanced dataset."
            )
        elif missing_parts:
            untagged = sum(1 for d in self._photo_drafts if d.include and not d.shot_category)
            extra = f" ({untagged} included photo(s) still unassigned)" if untagged else ""
            self.coverage_missing_lbl.setText(f"Still needed for ideal coverage: {', '.join(missing_parts)}.{extra}")
        else:
            self.coverage_missing_lbl.setText("● Ideal shot coverage reached across every category! Ready to export.")

    def _refresh_export_button_label(self) -> None:
        included = sum(1 for d in self._photo_drafts if d.include)
        self.build_img_btn.setText(f"Export Prepared Dataset ({included} photos)")
        self.build_img_btn.setEnabled(included > 0)

    def _run_image_prep(self) -> None:
        if not self._photo_drafts:
            QMessageBox.information(self, "Add Photos First", "Click '+ Add Photos…' or '+ Add Folder…' first.")
            return
        out_dir = Path(self.img_out_edit.text().strip() or str(default_datasets_dir() / "my_dataset"))
        report = prepare_image_dataset_from_drafts(
            self._photo_drafts,
            out_dir,
            trigger_word=self.img_trigger_edit.text().strip(),
            class_word=self.img_class_edit.text().strip(),
            apply_square_crop=self.apply_crop_check.isChecked(),
            max_long_edge=1536 if self.resize_check.isChecked() else 0,
        )
        self._built_image_dir = report.output_dir
        summary = (
            f"Exported {report.copied_count} image(s) + {report.captions_written} unique captions → {report.output_dir}. "
            f"(EXIF rotated: {report.rotated_exif_count}, square-cropped: {report.cropped_count}, "
            f"resized: {report.resized_count}, skipped: {report.skipped_duplicates + report.skipped_tiny + report.skipped_excluded})"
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
