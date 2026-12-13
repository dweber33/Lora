"""Step 3: Tuning & Advanced Settings — Base Model override, Output Folder, HF Token, Previews, Profiles & Hyperparameters."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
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
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.concept_library import get_concept, render_concept_tooltip
from lora_studio.core.config import FIELD_EXPLANATIONS, TrainingConfig
from lora_studio.core.presets import Modality, ModelFamily, get_modality_spec, get_model_spec, get_preset_spec
from lora_studio.core.system_info import detect_hf_token, save_hf_token, validate_hf_token_format
from lora_studio.ui.edu_widgets import LoRAAnatomyWidget, LRScheduleWidget
from lora_studio.ui.hf_token_dialog import HFTokenGuideDialog, _TokenVerifyWorker
from lora_studio.ui.theme import PALETTE
from lora_studio.ui.widgets import install_scroll_wheel_guard


def _explained_block(
    field_key: str,
    widget: QWidget,
    registry: list | None = None,
    default_registry: dict | None = None,
    on_reset=None,
) -> QWidget:
    """Wrap any form input with its 3-depth concept-backed label, subtitle, hover tip, and optional default hint."""
    exp = FIELD_EXPLANATIONS[field_key]
    box = QWidget()
    box.setStyleSheet("background: transparent;")
    col = QVBoxLayout(box)
    col.setContentsMargins(0, 2, 0, 6)
    col.setSpacing(3)

    title_row = QHBoxLayout()
    title_row.setSpacing(6)
    lbl = QLabel(exp.label)
    lbl.setStyleSheet("font-weight: 600; color: #F1F5F9; background: transparent;")
    title_row.addWidget(lbl)

    info_badge = QLabel("?")
    info_badge.setFixedSize(18, 18)
    info_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
    info_badge.setStyleSheet(
        "background-color: #1E3A5F; color: #93C5FD; border-radius: 9px; "
        "font-size: 11px; font-weight: 700;"
    )
    tip_text = render_concept_tooltip(field_key, "simple") or f"{exp.plain_english}\n\nTip: {exp.tip}"
    info_badge.setToolTip(tip_text)
    title_row.addWidget(info_badge)
    title_row.addStretch()

    if default_registry is not None:
        def_badge = QLabel("")
        def_badge.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        title_row.addWidget(def_badge)

        rst_btn = QPushButton("↺")
        rst_btn.setFixedSize(22, 20)
        rst_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        rst_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        rst_btn.setToolTip("Reset this setting back to its preset default")
        rst_btn.setStyleSheet(
            "QPushButton { background-color: rgba(245, 158, 11, 35); color: #FDE68A; "
            "border: 1px solid #F59E0B; border-radius: 5px; font-size: 11px; font-weight: 700; padding: 0px; }"
            "QPushButton:hover { background-color: rgba(245, 158, 11, 70); color: #FFFFFF; }"
        )
        rst_btn.setVisible(False)
        if on_reset is not None:
            rst_btn.clicked.connect(lambda _c=False, k=field_key: on_reset(k))
        title_row.addWidget(rst_btn)
        default_registry[field_key] = (def_badge, rst_btn)

    col.addLayout(title_row)

    concept = get_concept(field_key)
    short_lbl = QLabel(concept.simple if concept else exp.short_help)
    short_lbl.setWordWrap(True)
    short_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
    col.addWidget(short_lbl)

    widget.setToolTip(tip_text)
    col.addWidget(widget)
    if registry is not None:
        registry.append((field_key, short_lbl, info_badge, widget))
    return box


class SettingsPage(QWidget):
    """Step 3: Tuning & Advanced settings adapting cleanly to Image, Text, and Voice."""

    config_changed = Signal()
    config_loaded = Signal()
    hf_token_changed = Signal(str)
    next_requested = Signal()

    def __init__(self, config: TrainingConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._syncing = False
        self._learning_depth = "simple"
        self._explained_refs: list = []
        self._default_hints: dict = {}
        self._hf_verify_worker: _TokenVerifyWorker | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        container = QWidget()
        scroll.setWidget(container)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(28, 24, 28, 28)
        layout.setSpacing(16)

        # Header + Save/Load project buttons
        header_row = QHBoxLayout()
        header_col = QVBoxLayout()
        title = QLabel("Step 3 — Tuning & Advanced Settings")
        title.setObjectName("PageTitle")
        header_col.addWidget(title)

        subtitle = QLabel(
            "Customize your base checkpoint, output folder, Hugging Face token, preview prompts, and hyperparameters. "
            "Your LoRA Name is configured on Step 1; hover any '?' icon for a plain-English explanation."
        )
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        header_col.addWidget(subtitle)
        header_row.addLayout(header_col, 1)

        load_btn = QPushButton("Load Profile…")
        load_btn.setObjectName("SecondaryButton")
        load_btn.clicked.connect(self._load_profile)
        header_row.addWidget(load_btn)

        save_btn = QPushButton("Save Profile…")
        save_btn.setObjectName("SecondaryButton")
        save_btn.clicked.connect(self._save_profile)
        header_row.addWidget(save_btn)
        layout.addLayout(header_row)

        # Card 1: Core Overrides & Modality Tuning
        basics_card = QFrame()
        basics_card.setObjectName("Card")
        basics_layout = QGridLayout(basics_card)
        basics_layout.setContentsMargins(18, 16, 18, 16)
        basics_layout.setHorizontalSpacing(18)
        basics_layout.setVerticalSpacing(10)

        # Row 0: Modality-specific companion tuning field (full width)
        self.trigger_word_edit = QLineEdit()
        self.trigger_word_edit.textChanged.connect(self._write_back)
        self.trigger_block = _explained_block("trigger_word", self.trigger_word_edit)
        basics_layout.addWidget(self.trigger_block, 0, 0, 1, 2)

        self.system_prompt_edit = QLineEdit()
        self.system_prompt_edit.textChanged.connect(self._write_back)
        self.system_prompt_block = _explained_block("system_prompt", self.system_prompt_edit)
        basics_layout.addWidget(self.system_prompt_block, 0, 0, 1, 2)

        speaker_wrap = QWidget()
        speaker_wrap.setStyleSheet("background: transparent;")
        speaker_col = QVBoxLayout(speaker_wrap)
        speaker_col.setContentsMargins(0, 0, 0, 0)
        speaker_col.setSpacing(6)

        self.speaker_name_edit = QLineEdit()
        self.speaker_name_edit.textChanged.connect(self._on_speaker_name_text_changed)
        speaker_col.addWidget(self.speaker_name_edit)

        # Orpheus 3B Base Speaker Anchor quick-pick helper
        self.orpheus_anchor_widget = QWidget()
        self.orpheus_anchor_widget.setStyleSheet("background: transparent;")
        oa_col = QVBoxLayout(self.orpheus_anchor_widget)
        oa_col.setContentsMargins(0, 0, 0, 0)
        oa_col.setSpacing(4)

        oa_row = QHBoxLayout()
        oa_row.setContentsMargins(0, 0, 0, 0)
        oa_row.setSpacing(8)
        oa_lbl = QLabel("Orpheus Base Speaker Anchor:")
        oa_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #93C5FD; background: transparent;")
        oa_row.addWidget(oa_lbl)

        self.orpheus_anchor_combo = QComboBox()
        self._orpheus_anchor_voices = (
            ("Custom name (type above)", ""),
            ("Male — dan (built-in Orpheus anchor)", "dan"),
            ("Male — leo (built-in Orpheus anchor)", "leo"),
            ("Male — zac (built-in Orpheus anchor)", "zac"),
            ("Female — tara (built-in Orpheus anchor)", "tara"),
            ("Female — leah (built-in Orpheus anchor)", "leah"),
            ("Female — jess (built-in Orpheus anchor)", "jess"),
            ("Female — mia (built-in Orpheus anchor)", "mia"),
            ("Female — zoe (built-in Orpheus anchor)", "zoe"),
        )
        for lbl, val in self._orpheus_anchor_voices:
            self.orpheus_anchor_combo.addItem(lbl, val)
        self.orpheus_anchor_combo.currentIndexChanged.connect(self._on_orpheus_anchor_selected)
        oa_row.addWidget(self.orpheus_anchor_combo, 1)
        oa_col.addLayout(oa_row)

        oa_note = QLabel(
            "Tip: Anchoring to a matching built-in Orpheus voice (e.g. 'dan', 'leo', or 'zac' for a male voice; "
            "'tara' or 'leah' for a female voice) before training avoids fighting Orpheus's female-leaning default prior."
        )
        oa_note.setWordWrap(True)
        oa_note.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        oa_col.addWidget(oa_note)

        self.orpheus_anchor_widget.setVisible(False)
        speaker_col.addWidget(self.orpheus_anchor_widget)

        self.speaker_block = _explained_block("speaker_name", speaker_wrap)
        basics_layout.addWidget(self.speaker_block, 0, 0, 1, 2)

        # Base model row with local checkpoint picker
        base_wrap = QWidget()
        base_wrap.setStyleSheet("background: transparent;")
        base_row = QHBoxLayout(base_wrap)
        base_row.setContentsMargins(0, 0, 0, 0)
        base_row.setSpacing(6)
        self.base_model_edit = QLineEdit()
        self.base_model_edit.textChanged.connect(self._write_back)
        base_row.addWidget(self.base_model_edit, 1)

        browse_ckpt = QPushButton("Local File…")
        browse_ckpt.setObjectName("SecondaryButton")
        browse_ckpt.clicked.connect(self._browse_base_model)
        base_row.addWidget(browse_ckpt)

        reset_base = QPushButton("Default")
        reset_base.setObjectName("SecondaryButton")
        reset_base.clicked.connect(self._reset_base_model)
        base_row.addWidget(reset_base)
        basics_layout.addWidget(_explained_block("base_model", base_wrap), 1, 0, 1, 2)

        # Output folder row
        out_wrap = QWidget()
        out_wrap.setStyleSheet("background: transparent;")
        out_row = QHBoxLayout(out_wrap)
        out_row.setContentsMargins(0, 0, 0, 0)
        out_row.setSpacing(6)
        self.output_dir_edit = QLineEdit()
        self.output_dir_edit.textChanged.connect(self._write_back)
        out_row.addWidget(self.output_dir_edit, 1)

        browse_out = QPushButton("Browse…")
        browse_out.setObjectName("SecondaryButton")
        browse_out.clicked.connect(self._browse_output_dir)
        out_row.addWidget(browse_out)
        basics_layout.addWidget(_explained_block("output_dir", out_wrap), 2, 0, 1, 2)

        # Optional Hugging Face Token (model-aware status + 2-minute Step-by-Step Guide + Live Verify)
        hf_wrap = QWidget()
        hf_wrap.setStyleSheet("background: transparent;")
        hf_col = QVBoxLayout(hf_wrap)
        hf_col.setContentsMargins(0, 0, 0, 0)
        hf_col.setSpacing(6)

        hf_row = QHBoxLayout()
        hf_row.setContentsMargins(0, 0, 0, 0)
        hf_row.setSpacing(6)
        self.hf_token_edit = QLineEdit()
        self.hf_token_edit.setEchoMode(QLineEdit.EchoMode.Password)
        existing_tok = detect_hf_token()
        self.hf_token_edit.setPlaceholderText(
            "✓ Existing Hugging Face login detected (leave blank or paste new hf_... token)"
            if existing_tok
            else "hf_... (free 'Read' token — only needed for gated models like FLUX.1-dev or Llama 3.2)"
        )
        self.hf_token_edit.textChanged.connect(self._on_hf_token_text_changed)
        hf_row.addWidget(self.hf_token_edit, 1)

        self.hf_guide_btn = QPushButton("How to Get Token…")
        self.hf_guide_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hf_guide_btn.setStyleSheet(
            f"QPushButton {{ background-color: {PALETTE['accent']}; color: #FFFFFF; border: none; "
            "border-radius: 8px; padding: 8px 14px; font-weight: 600; font-size: 13px; }"
            f"QPushButton:hover {{ background-color: {PALETTE['accent_hover']}; }}"
        )
        self.hf_guide_btn.setToolTip("2-minute step-by-step guide showing the exact clicks on Hugging Face (Read token + license).")
        self.hf_guide_btn.clicked.connect(self._open_hf_token_guide)
        hf_row.addWidget(self.hf_guide_btn)

        self.hf_verify_btn = QPushButton("Verify")
        self.hf_verify_btn.setObjectName("SecondaryButton")
        self.hf_verify_btn.setToolTip("Test your Hugging Face token and check gated model license access.")
        self.hf_verify_btn.clicked.connect(self._verify_hf_token_live)
        hf_row.addWidget(self.hf_verify_btn)

        save_hf_btn = QPushButton("Remember Token")
        save_hf_btn.setObjectName("SecondaryButton")
        save_hf_btn.setToolTip("Saves token privately to ~/.cache/huggingface/token (never inside config.json).")
        save_hf_btn.clicked.connect(self._save_hf_token)
        hf_row.addWidget(save_hf_btn)
        hf_col.addLayout(hf_row)

        self.hf_status_lbl = QLabel("")
        self.hf_status_lbl.setWordWrap(True)
        self.hf_status_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_muted']}; background: transparent;")
        hf_col.addWidget(self.hf_status_lbl)

        basics_layout.addWidget(_explained_block("hf_token", hf_wrap), 3, 0, 1, 2)

        # Optional Checkpoint Preview Prompts (Image mode)
        self.sample_prompts_edit = QPlainTextEdit()
        self.sample_prompts_edit.setMaximumHeight(68)
        self.sample_prompts_edit.setPlaceholderText(
            "Optional: one prompt per line to render sample images at every checkpoint (e.g. ohwx_subject studio portrait)"
        )
        self.sample_prompts_edit.textChanged.connect(self._write_back)
        self.sample_prompts_block = _explained_block("sample_prompts", self.sample_prompts_edit)
        basics_layout.addWidget(self.sample_prompts_block, 4, 0, 1, 2)

        layout.addWidget(basics_card)

        # Preset summary & collapsible Advanced toggle
        adv_header_card = QFrame()
        adv_header_card.setObjectName("InfoBanner")
        adv_header_layout = QHBoxLayout(adv_header_card)
        adv_header_layout.setContentsMargins(16, 12, 16, 12)

        self.preset_summary_label = QLabel()
        self.preset_summary_label.setWordWrap(True)
        self.preset_summary_label.setStyleSheet("font-size: 12px; color: #E2E8F0; background: transparent;")
        adv_header_layout.addWidget(self.preset_summary_label, 1)

        self.toggle_adv_btn = QPushButton("Show Advanced Settings ▾")
        self.toggle_adv_btn.setObjectName("SecondaryButton")
        self.toggle_adv_btn.setCheckable(True)
        self.toggle_adv_btn.toggled.connect(self._toggle_advanced)
        adv_header_layout.addWidget(self.toggle_adv_btn)
        layout.addWidget(adv_header_card)

        # Live interactive educational visuals (LoRA Anatomy + LR Schedule Preview)
        viz_row = QHBoxLayout()
        viz_row.setSpacing(12)
        self.lora_anatomy_widget = LoRAAnatomyWidget()
        self.lr_schedule_widget = LRScheduleWidget()
        viz_row.addWidget(self.lora_anatomy_widget, 1)
        viz_row.addWidget(self.lr_schedule_widget, 1)
        layout.addLayout(viz_row)

        # Collapsible Advanced Card
        self.adv_card = QFrame()
        self.adv_card.setObjectName("Card")
        self.adv_card.setVisible(False)
        adv_grid = QGridLayout(self.adv_card)
        adv_grid.setContentsMargins(18, 16, 18, 16)
        adv_grid.setHorizontalSpacing(18)
        adv_grid.setVerticalSpacing(10)

        # Row 0: Preset Defaults Status & One-Click Reset Bar
        defaults_bar = QFrame()
        defaults_bar.setObjectName("SubCard")
        db_row = QHBoxLayout(defaults_bar)
        db_row.setContentsMargins(12, 8, 12, 8)
        db_row.setSpacing(10)
        self.adv_defaults_status_lbl = QLabel("All Advanced Settings match preset defaults.")
        self.adv_defaults_status_lbl.setWordWrap(True)
        self.adv_defaults_status_lbl.setStyleSheet("font-size: 12px; color: #6EE7B7; background: transparent;")
        db_row.addWidget(self.adv_defaults_status_lbl, 1)

        self.reset_adv_btn = QPushButton("↺ Reset Advanced to Defaults")
        self.reset_adv_btn.setObjectName("SecondaryButton")
        self.reset_adv_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.reset_adv_btn.setToolTip(
            "Restore all Advanced hyperparameters back to your active Model + Preset defaults "
            "(keeps Base Model, Output Folder, HF Token, Trigger/Speaker, and Prompts untouched)."
        )
        self.reset_adv_btn.clicked.connect(self.reset_advanced_to_defaults)
        db_row.addWidget(self.reset_adv_btn)
        adv_grid.addWidget(defaults_bar, 0, 0, 1, 2)

        self.rank_spin = QSpinBox()
        self.rank_spin.setRange(1, 128)
        self.rank_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block("lora_rank", self.rank_spin, self._explained_refs, self._default_hints, self.reset_advanced_field),
            1,
            0,
        )

        self.alpha_spin = QSpinBox()
        self.alpha_spin.setRange(1, 256)
        self.alpha_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block("lora_alpha", self.alpha_spin, self._explained_refs, self._default_hints, self.reset_advanced_field),
            1,
            1,
        )

        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(6)
        self.lr_spin.setRange(0.000001, 0.01)
        self.lr_spin.setSingleStep(0.00002)
        self.lr_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block("learning_rate", self.lr_spin, self._explained_refs, self._default_hints, self.reset_advanced_field),
            2,
            0,
        )

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 100)
        self.epochs_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block("epochs", self.epochs_spin, self._explained_refs, self._default_hints, self.reset_advanced_field),
            2,
            1,
        )

        # Modality-specific primary sizing row (row 3, col 0)
        self.resolution_combo = QComboBox()
        for res in (512, 768, 1024):
            self.resolution_combo.addItem(f"{res} × {res} px", res)
        self.resolution_combo.currentIndexChanged.connect(self._write_back)
        self.resolution_block = _explained_block(
            "resolution", self.resolution_combo, self._explained_refs, self._default_hints, self.reset_advanced_field
        )
        adv_grid.addWidget(self.resolution_block, 3, 0)

        self.seq_len_combo = QComboBox()
        for seq in (512, 1024, 2048, 4096):
            self.seq_len_combo.addItem(f"{seq} tokens", seq)
        self.seq_len_combo.currentIndexChanged.connect(self._write_back)
        self.seq_len_block = _explained_block(
            "max_seq_length", self.seq_len_combo, self._explained_refs, self._default_hints, self.reset_advanced_field
        )
        adv_grid.addWidget(self.seq_len_block, 3, 0)

        self.sample_rate_combo = QComboBox()
        for sr in (16000, 22050, 24000, 48000):
            self.sample_rate_combo.addItem(f"{sr} Hz", sr)
        self.sample_rate_combo.currentIndexChanged.connect(self._write_back)
        self.sample_rate_block = _explained_block(
            "sample_rate", self.sample_rate_combo, self._explained_refs, self._default_hints, self.reset_advanced_field
        )
        adv_grid.addWidget(self.sample_rate_block, 3, 0)

        # Row 3, col 1: Save Every N Epochs
        self.save_every_spin = QSpinBox()
        self.save_every_spin.setRange(0, 50)
        self.save_every_spin.setSpecialValueText("Final only")
        self.save_every_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block("save_every_n_epochs", self.save_every_spin, self._explained_refs, self._default_hints, self.reset_advanced_field),
            3,
            1,
        )

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 16)
        self.batch_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block("batch_size", self.batch_spin, self._explained_refs, self._default_hints, self.reset_advanced_field),
            4,
            0,
        )

        self.grad_accum_spin = QSpinBox()
        self.grad_accum_spin.setRange(1, 32)
        self.grad_accum_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block(
                "gradient_accumulation_steps",
                self.grad_accum_spin,
                self._explained_refs,
                self._default_hints,
                self.reset_advanced_field,
            ),
            4,
            1,
        )

        self.precision_combo = QComboBox()
        for prec in ("bf16", "fp16", "fp32"):
            self.precision_combo.addItem(prec.upper(), prec)
        self.precision_combo.currentIndexChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block("mixed_precision", self.precision_combo, self._explained_refs, self._default_hints, self.reset_advanced_field),
            5,
            0,
        )

        self.scheduler_combo = QComboBox()
        for sched in ("cosine", "constant_with_warmup", "linear"):
            self.scheduler_combo.addItem(sched, sched)
        self.scheduler_combo.currentIndexChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block("lr_scheduler", self.scheduler_combo, self._explained_refs, self._default_hints, self.reset_advanced_field),
            5,
            1,
        )

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9999999)
        self.seed_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(
            _explained_block("seed", self.seed_spin, self._explained_refs, self._default_hints, self.reset_advanced_field),
            6,
            0,
        )

        self.max_audio_spin = QSpinBox()
        self.max_audio_spin.setRange(5, 60)
        self.max_audio_spin.setSuffix(" sec")
        self.max_audio_spin.valueChanged.connect(self._write_back)
        self.max_audio_block = _explained_block(
            "max_audio_seconds", self.max_audio_spin, self._explained_refs, self._default_hints, self.reset_advanced_field
        )
        adv_grid.addWidget(self.max_audio_block, 7, 0)

        self.whisper_lang_combo = QComboBox()
        for code, label in (
            ("en", "English (en)"),
            ("", "Auto-detect / Multilingual"),
            ("es", "Spanish (es)"),
            ("fr", "French (fr)"),
            ("de", "German (de)"),
            ("it", "Italian (it)"),
            ("pt", "Portuguese (pt)"),
            ("ja", "Japanese (ja)"),
            ("ko", "Korean (ko)"),
            ("zh", "Chinese (zh)"),
            ("nl", "Dutch (nl)"),
            ("pl", "Polish (pl)"),
            ("ru", "Russian (ru)"),
            ("ar", "Arabic (ar)"),
            ("hi", "Hindi (hi)"),
        ):
            self.whisper_lang_combo.addItem(label, code)
        self.whisper_lang_combo.currentIndexChanged.connect(self._write_back)
        self.whisper_lang_block = _explained_block(
            "whisper_language", self.whisper_lang_combo, self._explained_refs, self._default_hints, self.reset_advanced_field
        )
        adv_grid.addWidget(self.whisper_lang_block, 8, 0)

        toggles_box = QWidget()
        toggles_box.setStyleSheet("background: transparent;")
        toggles_col = QVBoxLayout(toggles_box)
        toggles_col.setContentsMargins(0, 14, 0, 0)
        toggles_col.setSpacing(10)

        def _toggle_row(field_key: str, chk: QCheckBox) -> QWidget:
            wrap = QWidget()
            wrap.setStyleSheet("background: transparent;")
            r = QHBoxLayout(wrap)
            r.setContentsMargins(0, 0, 0, 0)
            r.setSpacing(6)
            r.addWidget(chk, 1)
            badge = QLabel("")
            badge.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
            r.addWidget(badge)
            rst = QPushButton("↺")
            rst.setFixedSize(22, 20)
            rst.setCursor(Qt.CursorShape.PointingHandCursor)
            rst.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            rst.setToolTip("Reset this toggle back to its preset default")
            rst.setStyleSheet(
                "QPushButton { background-color: rgba(245, 158, 11, 35); color: #FDE68A; "
                "border: 1px solid #F59E0B; border-radius: 5px; font-size: 11px; font-weight: 700; padding: 0px; }"
                "QPushButton:hover { background-color: rgba(245, 158, 11, 70); color: #FFFFFF; }"
            )
            rst.setVisible(False)
            rst.clicked.connect(lambda _c=False, k=field_key: self.reset_advanced_field(k))
            r.addWidget(rst)
            self._default_hints[field_key] = (badge, rst)
            return wrap

        self.grad_ckpt_check = QCheckBox("Enable Gradient Checkpointing (Recommended VRAM Saver)")
        self.grad_ckpt_check.setToolTip(FIELD_EXPLANATIONS["gradient_checkpointing"].plain_english)
        self.grad_ckpt_check.toggled.connect(self._write_back)
        self.grad_ckpt_row = _toggle_row("gradient_checkpointing", self.grad_ckpt_check)
        toggles_col.addWidget(self.grad_ckpt_row)

        self.flip_check = QCheckBox("Random Horizontal Flip (mirror training images)")
        self.flip_check.setToolTip("Avoid turning this on if your subject has text, logos, or asymmetrical features.")
        self.flip_check.toggled.connect(self._write_back)
        self.flip_row = _toggle_row("random_flip", self.flip_check)
        toggles_col.addWidget(self.flip_row)

        self.qlora_check = QCheckBox("Use 4-Bit NF4 Quantization / QLoRA (fits Flux.1, 7B LLMs && Orpheus 3B in 8–16 GB VRAM)")
        self.qlora_check.setToolTip(FIELD_EXPLANATIONS["use_4bit_qlora"].plain_english)
        self.qlora_check.toggled.connect(self._write_back)
        self.qlora_row = _toggle_row("use_4bit_qlora", self.qlora_check)
        toggles_col.addWidget(self.qlora_row)

        adv_grid.addWidget(toggles_box, 6, 1, 3, 1)

        layout.addWidget(self.adv_card)

        # Footer action
        footer = QHBoxLayout()
        footer.addStretch()
        next_btn = QPushButton("Next: Train && Monitor →")
        next_btn.setObjectName("PrimaryButton")
        next_btn.clicked.connect(self.next_requested.emit)
        footer.addWidget(next_btn)
        layout.addLayout(footer)
        layout.addStretch()

        self.refresh_from_config()
        install_scroll_wheel_guard(self)

    def set_learning_depth(self, depth: str) -> None:
        self._learning_depth = depth
        for key, short_lbl, badge, widget in self._explained_refs:
            concept = get_concept(key)
            if concept is not None:
                short_lbl.setText(concept.text_for_depth(depth))
            tip = render_concept_tooltip(key, depth)
            if tip:
                badge.setToolTip(tip)
                widget.setToolTip(tip)

    def _toggle_advanced(self, checked: bool) -> None:
        self.adv_card.setVisible(checked)
        self._update_toggle_adv_button_text()

    def _update_toggle_adv_button_text(self) -> None:
        checked = self.toggle_adv_btn.isChecked()
        mod_cnt = len(self.modified_advanced_fields())
        suffix = f" ({mod_cnt} modified)" if mod_cnt > 0 else ""
        self.toggle_adv_btn.setText(
            f"Hide Advanced Settings{suffix} ▴" if checked else f"Show Advanced Settings{suffix} ▾"
        )

    def get_preset_defaults(self) -> TrainingConfig:
        """Return a fresh TrainingConfig populated with the active Model + Preset defaults."""
        return TrainingConfig.from_preset(self.config.get_model_family(), self.config.get_preset())

    def _applicable_advanced_fields(self) -> list[str]:
        modality = self.config.get_modality()
        family = self.config.get_model_family()
        is_img = modality == Modality.IMAGE
        is_txt = modality == Modality.TEXT
        is_voice = modality == Modality.VOICE
        is_whisper = family in (ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM)
        show_qlora = is_txt or get_model_spec(family).supports_qlora

        fields = [
            "lora_rank",
            "lora_alpha",
            "learning_rate",
            "epochs",
            "save_every_n_epochs",
            "batch_size",
            "gradient_accumulation_steps",
            "mixed_precision",
            "lr_scheduler",
            "seed",
            "gradient_checkpointing",
        ]
        if is_img:
            fields.extend(["resolution", "random_flip"])
        if is_txt:
            fields.append("max_seq_length")
        if is_voice:
            fields.extend(["sample_rate", "max_audio_seconds"])
        if is_whisper:
            fields.append("whisper_language")
        if show_qlora:
            fields.append("use_4bit_qlora")
        return fields

    @staticmethod
    def _values_differ(field_key: str, current_val, default_val) -> bool:
        if field_key == "learning_rate":
            return abs(float(current_val) - float(default_val)) > 1e-9
        return current_val != default_val

    @staticmethod
    def _format_default_value(field_key: str, val) -> str:
        if field_key == "learning_rate":
            return f"{float(val):.1e}"
        if field_key == "resolution":
            return f"{val}px"
        if field_key == "max_seq_length":
            return f"{val} tok"
        if field_key == "sample_rate":
            return f"{val} Hz"
        if field_key == "max_audio_seconds":
            return f"{val}s"
        if field_key == "save_every_n_epochs":
            return "Final only" if int(val) == 0 else str(val)
        if field_key == "mixed_precision":
            return str(val).upper()
        if field_key == "whisper_language":
            return str(val) if val else "Auto"
        if isinstance(val, bool):
            return "ON" if val else "OFF"
        return str(val)

    def modified_advanced_fields(self) -> list[str]:
        """Return the list of visible Advanced setting keys that currently differ from the active preset default."""
        defaults = self.get_preset_defaults()
        modified: list[str] = []
        for key in self._applicable_advanced_fields():
            if self._values_differ(key, getattr(self.config, key), getattr(defaults, key)):
                modified.append(key)
        return modified

    def _refresh_default_hints(self) -> None:
        defaults = self.get_preset_defaults()
        mspec = get_model_spec(self.config.get_model_family())
        pspec = get_preset_spec(self.config.get_preset())
        applicable = set(self._applicable_advanced_fields())
        modified_keys: list[str] = []

        for key, (badge, rst_btn) in self._default_hints.items():
            cur_val = getattr(self.config, key)
            def_val = getattr(defaults, key)
            def_str = self._format_default_value(key, def_val)
            is_mod = self._values_differ(key, cur_val, def_val)
            if is_mod and key in applicable:
                modified_keys.append(key)

            if is_mod:
                badge.setText(f"Modified • Default: {def_str}")
                badge.setStyleSheet(
                    "font-size: 11px; font-weight: 700; color: #FDE68A; "
                    "background-color: rgba(245, 158, 11, 28); border: 1px solid rgba(245, 158, 11, 110); "
                    "border-radius: 6px; padding: 1px 6px;"
                )
                rst_btn.setVisible(True)
                rst_btn.setToolTip(f"Reset to preset default ({def_str})")
            else:
                badge.setText(f"Default: {def_str}")
                badge.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
                rst_btn.setVisible(False)

        n_mod = len(modified_keys)
        if n_mod == 0:
            self.adv_defaults_status_lbl.setStyleSheet("font-size: 12px; color: #6EE7B7; background: transparent;")
            self.adv_defaults_status_lbl.setText(
                f"✓ All Advanced Settings match {mspec.short_name} — {pspec.name} defaults."
            )
            self.reset_adv_btn.setEnabled(False)
        else:
            self.adv_defaults_status_lbl.setStyleSheet(
                "font-size: 12px; font-weight: 600; color: #FDE68A; background: transparent;"
            )
            self.adv_defaults_status_lbl.setText(
                f"● {n_mod} setting(s) modified from {mspec.short_name} — {pspec.name} defaults "
                "(amber badges show each original default; click ↺ to revert one or Reset All)."
            )
            self.reset_adv_btn.setEnabled(True)
        self._update_toggle_adv_button_text()

    def reset_advanced_field(self, field_key: str) -> None:
        """Restore a single Advanced setting back to the active Model + Preset default."""
        defaults = self.get_preset_defaults()
        if not hasattr(defaults, field_key):
            return
        setattr(self.config, field_key, getattr(defaults, field_key))
        self.refresh_from_config()
        self.config_changed.emit()

    def reset_advanced_to_defaults(self) -> None:
        """Restore ALL Advanced hyperparameters back to the active Model + Preset defaults."""
        defaults = self.get_preset_defaults()
        for key in self._default_hints:
            if hasattr(defaults, key):
                setattr(self.config, key, getattr(defaults, key))
        self.refresh_from_config()
        self.config_changed.emit()

    def refresh_from_config(self) -> None:
        self._syncing = True
        try:
            modality = self.config.get_modality()
            family = self.config.get_model_family()
            is_img = modality == Modality.IMAGE
            is_txt = modality == Modality.TEXT
            is_voice = modality == Modality.VOICE
            is_whisper = family in (ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM)

            self.trigger_block.setVisible(is_img)
            # Sample previews supported on SD 1.5 & SDXL (Flux unloads VAE/T5 to save VRAM)
            self.sample_prompts_block.setVisible(is_img and family != ModelFamily.FLUX)
            self.system_prompt_block.setVisible(is_txt)
            self.speaker_block.setVisible(is_voice)
            self.orpheus_anchor_widget.setVisible(family == ModelFamily.ORPHEUS_3B)
            self.max_audio_spin.setMaximum(30 if is_whisper else 60)

            self.resolution_block.setVisible(is_img)
            self.seq_len_block.setVisible(is_txt)
            self.sample_rate_block.setVisible(is_voice)
            self.max_audio_block.setVisible(is_voice)
            self.whisper_lang_block.setVisible(is_whisper)
            self.flip_row.setVisible(is_img)
            self.qlora_row.setVisible(is_txt or get_model_spec(self.config.get_model_family()).supports_qlora)

            self.trigger_word_edit.setText(self.config.trigger_word)
            self.system_prompt_edit.setText(self.config.system_prompt)
            self.speaker_name_edit.setText(self.config.speaker_name)
            self._sync_orpheus_anchor_combo(self.config.speaker_name)
            self.base_model_edit.setText(self.config.base_model)
            self.output_dir_edit.setText(self.config.output_dir)
            joined_prompts = "\n".join(self.config.sample_prompts)
            if self.sample_prompts_edit.toPlainText() != joined_prompts:
                self.sample_prompts_edit.setPlainText(joined_prompts)

            self.rank_spin.setValue(self.config.lora_rank)
            self.alpha_spin.setValue(self.config.lora_alpha)
            self.lr_spin.setValue(self.config.learning_rate)
            self.epochs_spin.setValue(self.config.epochs)
            self.save_every_spin.setValue(self.config.save_every_n_epochs)
            self.batch_spin.setValue(self.config.batch_size)
            self.grad_accum_spin.setValue(self.config.gradient_accumulation_steps)
            self.seed_spin.setValue(self.config.seed)
            self.max_audio_spin.setValue(self.config.max_audio_seconds)
            self.grad_ckpt_check.setChecked(self.config.gradient_checkpointing)
            self.flip_check.setChecked(self.config.random_flip)
            self.qlora_check.setChecked(self.config.use_4bit_qlora)

            for combo, val in (
                (self.resolution_combo, self.config.resolution),
                (self.seq_len_combo, self.config.max_seq_length),
                (self.sample_rate_combo, self.config.sample_rate),
                (self.whisper_lang_combo, self.config.whisper_language),
                (self.precision_combo, self.config.mixed_precision),
                (self.scheduler_combo, self.config.lr_scheduler),
            ):
                idx = combo.findData(val)
                if idx >= 0:
                    combo.setCurrentIndex(idx)

            self._update_preset_summary()
            self._refresh_default_hints()
            self._refresh_hf_status_hint()
        finally:
            self._syncing = False

    def _sync_orpheus_anchor_combo(self, speaker_name: str) -> None:
        if not hasattr(self, "orpheus_anchor_combo"):
            return
        low = (speaker_name or "").strip().lower()
        idx = self.orpheus_anchor_combo.findData(low)
        self.orpheus_anchor_combo.blockSignals(True)
        self.orpheus_anchor_combo.setCurrentIndex(idx if idx > 0 else 0)
        self.orpheus_anchor_combo.blockSignals(False)

    def _on_speaker_name_text_changed(self, text: str) -> None:
        if not self._syncing:
            self._sync_orpheus_anchor_combo(text)
            self._write_back()

    def _on_orpheus_anchor_selected(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        anchor = str(self.orpheus_anchor_combo.itemData(idx) or "").strip()
        if anchor and self.speaker_name_edit.text().strip() != anchor:
            self.speaker_name_edit.setText(anchor)

    def _update_preset_summary(self) -> None:
        mod_spec = get_modality_spec(self.config.get_modality())
        mspec = get_model_spec(self.config.get_model_family())
        pspec = get_preset_spec(self.config.get_preset())
        modality = self.config.get_modality()
        if modality == Modality.IMAGE:
            extra = f"{self.config.resolution}px" + (" • 4-Bit NF4" if self.config.use_4bit_qlora else "")
        elif modality == Modality.TEXT:
            extra = f"{self.config.max_seq_length} tokens • {'4-Bit QLoRA' if self.config.use_4bit_qlora else 'LoRA'}"
        else:
            q_part = " • 4-Bit QLoRA" if self.config.use_4bit_qlora else ""
            extra = f"{self.config.sample_rate} Hz • max {self.config.max_audio_seconds}s{q_part}"
        self.preset_summary_label.setText(
            f"<b>Project:</b> {self.config.project_name or '(unnamed)'}  •  "
            f"<b>Preset ({mod_spec.name}):</b> {mspec.short_name} — {pspec.name}<br/>"
            f"Rank {self.config.lora_rank} • Alpha {self.config.lora_alpha} • "
            f"LR {self.config.learning_rate:.1e} • {self.config.epochs} Epochs • "
            f"{extra} • {self.config.mixed_precision.upper()}"
        )
        self.lora_anatomy_widget.update_anatomy(
            self.config.get_model_family(),
            self.config.lora_rank,
            self.config.lora_alpha,
        )
        est_items = 20 if modality == Modality.IMAGE else (200 if modality == Modality.TEXT else 60)
        est_steps = max(10, self.config.estimate_total_steps(est_items))
        self.lr_schedule_widget.update_schedule(
            self.config.learning_rate,
            self.config.lr_scheduler,
            self.config.lr_warmup_steps,
            est_steps,
        )

    def _write_back(self) -> None:
        if self._syncing:
            return
        self.config.trigger_word = self.trigger_word_edit.text().strip()
        self.config.system_prompt = self.system_prompt_edit.text().strip()
        self.config.speaker_name = self.speaker_name_edit.text().strip()
        self.config.base_model = self.base_model_edit.text().strip()
        self.config.output_dir = self.output_dir_edit.text().strip()
        self.config.sample_prompts = [
            ln.strip() for ln in self.sample_prompts_edit.toPlainText().splitlines() if ln.strip()
        ]
        self.config.lora_rank = self.rank_spin.value()
        self.config.lora_alpha = self.alpha_spin.value()
        self.config.learning_rate = self.lr_spin.value()
        self.config.epochs = self.epochs_spin.value()
        self.config.save_every_n_epochs = self.save_every_spin.value()
        self.config.batch_size = self.batch_spin.value()
        self.config.gradient_accumulation_steps = self.grad_accum_spin.value()
        self.config.seed = self.seed_spin.value()
        self.config.max_audio_seconds = self.max_audio_spin.value()
        self.config.gradient_checkpointing = self.grad_ckpt_check.isChecked()
        self.config.random_flip = self.flip_check.isChecked()
        self.config.use_4bit_qlora = self.qlora_check.isChecked()

        if self.resolution_combo.currentData() is not None:
            self.config.resolution = int(self.resolution_combo.currentData())
        if self.seq_len_combo.currentData() is not None:
            self.config.max_seq_length = int(self.seq_len_combo.currentData())
        if self.sample_rate_combo.currentData() is not None:
            self.config.sample_rate = int(self.sample_rate_combo.currentData())
        if self.whisper_lang_combo.currentData() is not None:
            self.config.whisper_language = str(self.whisper_lang_combo.currentData())
        if self.precision_combo.currentData() is not None:
            self.config.mixed_precision = str(self.precision_combo.currentData())
        if self.scheduler_combo.currentData() is not None:
            self.config.lr_scheduler = str(self.scheduler_combo.currentData())

        self._update_preset_summary()
        self._refresh_default_hints()
        self.config_changed.emit()

    def _on_hf_token_text_changed(self, txt: str) -> None:
        self.hf_token_changed.emit(txt.strip())
        self._refresh_hf_status_hint()

    def _refresh_hf_status_hint(self) -> None:
        mspec = get_model_spec(self.config.get_model_family())
        has_tok = bool(self.hf_token_edit.text().strip() or detect_hf_token())
        if not mspec.requires_hf_token:
            self.hf_status_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['success_soft']}; background: transparent;")
            self.hf_status_lbl.setText(
                f"✓ Not needed for {mspec.short_name} (open model) — you can leave this blank."
            )
        elif has_tok:
            self.hf_status_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['accent_soft']}; background: transparent;")
            self.hf_status_lbl.setText(
                f"✓ Token ready for {mspec.short_name}. Click 'Verify' to confirm you also accepted its license on Hugging Face."
            )
        else:
            self.hf_status_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['warning_soft']}; background: transparent;")
            self.hf_status_lbl.setText(
                f"⚠ Required for {mspec.short_name} (gated model) — needs a free 'Read' token (starting with hf_) "
                "plus accepting its license. Click 'How to Get Token…' for exact clicks."
            )

    def _open_hf_token_guide(self) -> None:
        mspec = get_model_spec(self.config.get_model_family())
        dlg = HFTokenGuideDialog(
            model_name=mspec.short_name,
            model_repo=self.config.base_model or mspec.default_repo_id,
            requires_token=mspec.requires_hf_token,
            current_token=self.hf_token_edit.text().strip(),
            parent=self,
        )
        if dlg.exec() == HFTokenGuideDialog.DialogCode.Accepted and dlg.saved_token:
            self.hf_token_edit.setText(dlg.saved_token)
            self.hf_token_changed.emit(dlg.saved_token)
        self._refresh_hf_status_hint()

    def _verify_hf_token_live(self) -> None:
        if self._hf_verify_worker is not None and self._hf_verify_worker.isRunning():
            return
        tok = self.hf_token_edit.text().strip() or (detect_hf_token() or "")
        ok_fmt, fmt_msg = validate_hf_token_format(tok)
        if not ok_fmt:
            self.hf_status_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['warning_soft']}; background: transparent;")
            self.hf_status_lbl.setText(fmt_msg)
            return
        mspec = get_model_spec(self.config.get_model_family())
        self.hf_verify_btn.setEnabled(False)
        self.hf_status_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['accent_soft']}; background: transparent;")
        self.hf_status_lbl.setText("Verifying token with Hugging Face…")
        worker = _TokenVerifyWorker(
            tok,
            model_repo=(self.config.base_model or mspec.default_repo_id) if mspec.requires_hf_token else "",
            parent=self,
        )
        worker.finished_result.connect(self._on_hf_verify_done)
        self._hf_verify_worker = worker
        worker.start()

    def _on_hf_verify_done(self, res: dict) -> None:
        self.hf_verify_btn.setEnabled(True)
        if res.get("ok") and not res.get("needs_license"):
            color = PALETTE["success_soft"]
        elif res.get("needs_license"):
            color = PALETTE["warning_soft"]
        else:
            color = PALETTE["danger_soft"]
        self.hf_status_lbl.setStyleSheet(f"font-size: 11px; color: {color}; background: transparent;")
        self.hf_status_lbl.setText(str(res.get("message", "")))

    def _save_hf_token(self) -> None:
        tok = self.hf_token_edit.text().strip()
        if not tok:
            QMessageBox.information(
                self,
                "Enter a Token First",
                "Paste your Hugging Face Read token (starts with 'hf_') first, or click 'How to Get Token…' for a 2-minute walkthrough.",
            )
            return
        ok_fmt, fmt_msg = validate_hf_token_format(tok)
        if not ok_fmt:
            QMessageBox.warning(self, "Check Token Format", fmt_msg)
            return
        dest = save_hf_token(tok)
        self.hf_token_changed.emit(tok)
        self._refresh_hf_status_hint()
        QMessageBox.information(
            self,
            "Token Saved",
            f"Saved token to standard Hugging Face cache:\n{dest}\n(Never stored inside project config.json files.)",
        )

    def _browse_base_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Local Base Checkpoint",
            str(Path.home()),
            "Model Files (*.safetensors *.ckpt *.bin);;All Files (*)",
        )
        if path:
            self.base_model_edit.setText(path)

    def _reset_base_model(self) -> None:
        mspec = get_model_spec(self.config.get_model_family())
        self.base_model_edit.setText(mspec.default_repo_id)

    def _browse_output_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self,
            "Select Output Folder",
            self.config.output_dir or str(Path.cwd()),
        )
        if folder:
            self.output_dir_edit.setText(folder)

    def _save_profile(self) -> None:
        default_name = f"{self.config.project_name or 'lora_profile'}.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Training Profile", str(Path.cwd() / default_name), "LoRA Studio Profile (*.json)"
        )
        if path:
            self.config.save_json(path)
            QMessageBox.information(self, "Profile Saved", f"Saved training profile to:\n{path}")

    def _load_profile(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Training Profile", str(Path.cwd()), "LoRA Studio Profile (*.json)"
        )
        if not path:
            return
        try:
            loaded = TrainingConfig.load_json(path)
        except Exception as exc:
            QMessageBox.warning(self, "Could Not Load Profile", f"Failed to read profile:\n{exc}")
            return

        for key, value in loaded.to_dict().items():
            setattr(self.config, key, value)
        self.refresh_from_config()
        self.config_loaded.emit()

    def shutdown(self) -> None:
        if self._hf_verify_worker is not None and self._hf_verify_worker.isRunning():
            self._hf_verify_worker.wait(1500)
