"""Step 1: Project Name, Modality (Image / Text / Voice), Base Model, and Guided Preset."""

from __future__ import annotations

from typing import Dict

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.config import FIELD_EXPLANATIONS, TrainingConfig
from lora_studio.core.dataset_builder import default_datasets_dir, suggest_trigger_word
from lora_studio.core.presets import (
    MODALITY_SPECS,
    PRESET_SPECS,
    Modality,
    ModelFamily,
    QualityPreset,
    default_model_for_modality,
    estimate_effective_vram_gb,
    evaluate_vram_fit,
    get_modality_spec,
    get_model_spec,
    get_models_for_modality,
    get_preset_params,
)
from lora_studio.core.system_info import GpuInfo
from lora_studio.ui.edu_widgets import VRAMBreakdownWidget
from lora_studio.ui.widgets import SelectableCard


class SetupPage(QWidget):
    """Step 1: Project name, multi-modal selector (Image / Text / Voice), model picker, and guided presets."""

    project_name_changed = Signal()
    preset_applied = Signal()
    next_requested = Signal()

    def __init__(self, config: TrainingConfig, gpu_info: GpuInfo, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.gpu_info = gpu_info
        self._modality_cards: Dict[Modality, SelectableCard] = {}
        self._model_cards: Dict[ModelFamily, SelectableCard] = {}
        self._preset_cards: Dict[QualityPreset, SelectableCard] = {}
        self._rendered_modality: Modality | None = None
        self._show_details: bool = False
        self._syncing_name: bool = False
        self._last_auto_trigger: str = config.trigger_word
        self._last_auto_speaker: str = config.speaker_name

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)

        container = QWidget()
        scroll.setWidget(container)
        layout = QVBoxLayout(container)
        layout.setContentsMargins(24, 18, 24, 20)
        layout.setSpacing(10)

        # Header + Expand Details toggle
        hdr_row = QHBoxLayout()
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel("Step 1 — Project Name, Model & Guided Preset")
        title.setObjectName("PageTitle")
        hdr_col.addWidget(title)

        subtitle = QLabel(
            "Name your project and confirm your auto-detected GPU recipe — or expand details to compare every model and preset."
        )
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        hdr_col.addWidget(subtitle)
        hdr_row.addLayout(hdr_col, 1)

        self.details_toggle_btn = QPushButton("Show Card Details ▾")
        self.details_toggle_btn.setObjectName("SecondaryButton")
        self.details_toggle_btn.setCheckable(True)
        self.details_toggle_btn.setChecked(False)
        self.details_toggle_btn.toggled.connect(self._on_details_toggled)
        hdr_row.addWidget(self.details_toggle_btn, 0, Qt.AlignmentFlag.AlignTop)
        layout.addLayout(hdr_row)

        # 1. Project Name Card (upfront naming synced to Builder + Outputs)
        name_heading = QLabel("1. Name Your LoRA Project")
        name_heading.setObjectName("SectionTitle")
        layout.addWidget(name_heading)

        name_card = QFrame()
        name_card.setObjectName("Card")
        name_lay = QVBoxLayout(name_card)
        name_lay.setContentsMargins(14, 10, 14, 10)
        name_lay.setSpacing(4)

        exp = FIELD_EXPLANATIONS["project_name"]
        name_row = QHBoxLayout()
        name_row.setSpacing(10)

        name_lbl = QLabel("LoRA Name:")
        name_lbl.setStyleSheet("font-size: 13px; font-weight: 700; color: #F1F5F9; background: transparent;")
        name_row.addWidget(name_lbl)

        info_badge = QLabel("?")
        info_badge.setFixedSize(18, 18)
        info_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info_badge.setStyleSheet(
            "background-color: #1E3A5F; color: #93C5FD; border-radius: 9px; "
            "font-size: 11px; font-weight: 700;"
        )
        info_badge.setToolTip(f"{exp.plain_english}\n\nTip: {exp.tip}")
        name_row.addWidget(info_badge)

        self.project_name_edit = QLineEdit()
        self.project_name_edit.setPlaceholderText("e.g. daniel_portrait, espresso_coach, narrator_voice")
        self.project_name_edit.setToolTip(f"{exp.plain_english}\n\nTip: {exp.tip}")
        self.project_name_edit.textChanged.connect(self._on_project_name_edited)
        name_row.addWidget(self.project_name_edit, 1)
        name_lay.addLayout(name_row)

        self.project_sync_preview = QLabel()
        self.project_sync_preview.setWordWrap(True)
        self.project_sync_preview.setStyleSheet("font-size: 11px; color: #93C5FD; background: transparent;")
        name_lay.addWidget(self.project_sync_preview)

        layout.addWidget(name_card)

        # 2. Modality selector
        mod_heading = QLabel("2. What Kind of LoRA Are You Training?")
        mod_heading.setObjectName("SectionTitle")
        layout.addWidget(mod_heading)

        mod_row = QHBoxLayout()
        mod_row.setSpacing(12)
        for mod_id, mspec in MODALITY_SPECS.items():
            card = SelectableCard(
                key=mod_id.value,
                title=mspec.name,
                badge=mspec.short_name,
                subtitle=mspec.tagline,
                body=f"Dataset: {mspec.dataset_hint}",
                footer=f"Output: {mspec.output_hint}",
                accent_hex=mspec.accent_hex,
                compact=not self._show_details,
            )
            card.clicked.connect(self._on_modality_clicked)
            self._modality_cards[mod_id] = card
            mod_row.addWidget(card, 1)
        layout.addLayout(mod_row)

        # 3. Model family section (dynamically populated per modality)
        self.model_heading = QLabel("3. Choose Your Base Model")
        self.model_heading.setObjectName("SectionTitle")
        layout.addWidget(self.model_heading)

        self.model_grid = QGridLayout()
        self.model_grid.setContentsMargins(0, 0, 0, 0)
        self.model_grid.setSpacing(12)
        layout.addLayout(self.model_grid)

        # 4. Preset section
        preset_heading = QLabel("4. Choose Your Guided Preset")
        preset_heading.setObjectName("SectionTitle")
        layout.addWidget(preset_heading)

        preset_row = QHBoxLayout()
        preset_row.setSpacing(12)
        for preset_id, pspec in PRESET_SPECS.items():
            card = SelectableCard(
                key=preset_id.value,
                title=pspec.name,
                badge=pspec.badge,
                subtitle=pspec.tagline,
                body=f"{pspec.plain_english}\n\nWhen to pick this: {pspec.when_to_use}",
                footer=" ",
                accent_hex=pspec.accent_hex,
                compact=not self._show_details,
            )
            card.clicked.connect(self._on_preset_clicked)
            self._preset_cards[preset_id] = card
            preset_row.addWidget(card, 1)
        layout.addLayout(preset_row)

        # Hardware fit & plain-English summary banner
        self.vram_banner = QFrame()
        self.vram_banner.setObjectName("InfoBanner")
        banner_layout = QVBoxLayout(self.vram_banner)
        banner_layout.setContentsMargins(16, 12, 16, 12)
        banner_layout.setSpacing(4)

        self.vram_headline = QLabel()
        self.vram_headline.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
        self.vram_headline.setWordWrap(True)
        banner_layout.addWidget(self.vram_headline)

        self.vram_advice = QLabel()
        self.vram_advice.setStyleSheet("font-size: 12px; color: #CBD5E1; background: transparent;")
        self.vram_advice.setWordWrap(True)
        banner_layout.addWidget(self.vram_advice)

        self.preset_breakdown = QLabel()
        self.preset_breakdown.setStyleSheet("font-size: 12px; color: #93C5FD; background: transparent; padding-top: 4px;")
        self.preset_breakdown.setWordWrap(True)
        banner_layout.addWidget(self.preset_breakdown)

        self.vram_breakdown = VRAMBreakdownWidget()
        banner_layout.addWidget(self.vram_breakdown)

        layout.addWidget(self.vram_banner)

        # Footer action row
        footer_row = QHBoxLayout()
        footer_row.addStretch()
        self.next_btn = QPushButton("Next: Prepare Your Dataset →")
        self.next_btn.setObjectName("PrimaryButton")
        self.next_btn.clicked.connect(self.next_requested.emit)
        footer_row.addWidget(self.next_btn)
        layout.addLayout(footer_row)
        layout.addStretch()

        self.refresh_from_config()

    def set_learning_depth(self, depth: str) -> None:
        self.vram_breakdown.set_depth(depth)

    def focus_project_name(self) -> None:
        self.project_name_edit.setFocus()
        self.project_name_edit.selectAll()

    def reset_auto_sync_tracking(self) -> None:
        self._last_auto_trigger = self.config.trigger_word
        self._last_auto_speaker = self.config.speaker_name

    def _on_project_name_edited(self, raw_text: str) -> None:
        if self._syncing_name:
            return
        cleaned = raw_text.strip()
        self.config.project_name = cleaned
        slug = self.config.safe_project_slug()
        auto_trigger = suggest_trigger_word(cleaned, "subject") if cleaned else "ohwx_subject"
        auto_speaker = slug if cleaned else "custom_voice"

        if self.config.trigger_word in ("", "ohwx_subject", "ohwx_new_lora_project", self._last_auto_trigger):
            self.config.trigger_word = auto_trigger
            self._last_auto_trigger = auto_trigger
        if self.config.speaker_name in ("", "custom_voice", "new_lora_project", self._last_auto_speaker):
            self.config.speaker_name = auto_speaker
            self._last_auto_speaker = auto_speaker

        self._update_project_sync_preview()
        self.project_name_changed.emit()

    def _update_project_sync_preview(self) -> None:
        if not self.config.project_name.strip():
            self.project_sync_preview.setStyleSheet("font-size: 11px; color: #FDE68A; background: transparent;")
            self.project_sync_preview.setText(
                "Enter a short LoRA Name — used as the default Dataset Builder folder, trigger/speaker name, and Step 4 output folder."
            )
            return
        slug = self.config.safe_project_slug()
        ds_base = default_datasets_dir()
        out_path = self.config.project_output_path()
        mod = self.config.get_modality()
        self.project_sync_preview.setStyleSheet("font-size: 11px; color: #93C5FD; background: transparent;")
        if mod == Modality.IMAGE:
            self.project_sync_preview.setText(
                f"Auto-synced → Trigger: {self.config.trigger_word}  •  Builder Folder: {ds_base / slug}  •  Outputs: {out_path}"
            )
        elif mod == Modality.TEXT:
            self.project_sync_preview.setText(
                f"Auto-synced → Builder File: {ds_base / slug / (slug + '.jsonl')}  •  Outputs: {out_path}"
            )
        else:
            self.project_sync_preview.setText(
                f"Auto-synced → Speaker: {self.config.speaker_name}  •  Builder Folder: {ds_base / slug}  •  Outputs: {out_path}"
            )

    def _on_details_toggled(self, checked: bool) -> None:
        self._show_details = checked
        self.details_toggle_btn.setText("Hide Card Details ▴" if checked else "Show Card Details ▾")
        for card in list(self._modality_cards.values()) + list(self._model_cards.values()) + list(self._preset_cards.values()):
            card.set_details_visible(checked)

    def _rebuild_model_cards(self, modality: Modality) -> None:
        while self.model_grid.count():
            child = self.model_grid.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()
        self._model_cards.clear()

        mod_spec = get_modality_spec(modality)
        models = get_models_for_modality(modality)
        cols = 2 if len(models) > 3 else max(1, len(models))
        self.model_heading.setText(f"3. Choose Your {mod_spec.short_name} Base Model")
        for idx, spec in enumerate(models):
            card = SelectableCard(
                key=spec.id.value,
                title=spec.name,
                badge=spec.badge_meta,
                subtitle=spec.summary,
                body=f"Best for: {spec.best_for}\n\n{spec.beginner_note}",
                footer=f"Default model: {spec.default_repo_id}",
                accent_hex=mod_spec.accent_hex,
                compact=not self._show_details,
            )
            card.clicked.connect(self._on_model_clicked)
            self._model_cards[spec.id] = card
            self.model_grid.addWidget(card, idx // cols, idx % cols)
        for c in range(3):
            self.model_grid.setColumnStretch(c, 1 if c < cols else 0)
        self._rendered_modality = modality

    def _on_modality_clicked(self, key: str) -> None:
        new_mod = Modality(key)
        if new_mod == self.config.get_modality():
            return
        gpu_gb = self.gpu_info.vram_total_gb if self.gpu_info.available else 0.0
        default_model = default_model_for_modality(new_mod, gpu_gb)
        self.config.dataset_dir = ""  # Clear previous modality's dataset path cleanly
        self.config.apply_preset(default_model, self.config.get_preset(), update_base_model=True)
        self.refresh_from_config()
        self.preset_applied.emit()

    def _on_model_clicked(self, key: str) -> None:
        model = ModelFamily(key)
        self.config.apply_preset(model, self.config.get_preset(), update_base_model=True)
        self.refresh_from_config()
        self.preset_applied.emit()

    def _on_preset_clicked(self, key: str) -> None:
        preset = QualityPreset(key)
        self.config.apply_preset(self.config.get_model_family(), preset, update_base_model=False)
        self.refresh_from_config()
        self.preset_applied.emit()

    def refresh_from_config(self) -> None:
        current_mod = self.config.get_modality()
        current_model = self.config.get_model_family()
        current_preset = self.config.get_preset()

        if self.project_name_edit.text() != self.config.project_name:
            self._syncing_name = True
            self.project_name_edit.setText(self.config.project_name)
            self._syncing_name = False
        self._update_project_sync_preview()

        if self._rendered_modality != current_mod:
            self._rebuild_model_cards(current_mod)

        for mid, card in self._modality_cards.items():
            card.set_selected(mid == current_mod)

        for fam, card in self._model_cards.items():
            card.set_selected(fam == current_model)

        for pid, card in self._preset_cards.items():
            hp = get_preset_params(current_model, pid)
            card.set_selected(pid == current_preset)
            if current_mod == Modality.IMAGE:
                extra = f"{hp.resolution}px" + (" • 4-bit NF4" if hp.use_4bit_qlora else "")
            elif current_mod == Modality.TEXT:
                extra = f"{hp.max_seq_length} tok" + (" • QLoRA" if hp.use_4bit_qlora else "")
            else:
                extra = f"{hp.sample_rate // 1000} kHz" + (" • 4-bit QLoRA" if hp.use_4bit_qlora else "")
            card.set_footer(
                f"Rank {hp.lora_rank} • LR {hp.learning_rate:.0e} • {hp.epochs} ep • {extra} • "
                f"~{hp.estimated_vram_gb:.1f} GB VRAM • {hp.estimated_time_hint}"
            )

        mspec = get_model_spec(current_model)
        eff_vram = estimate_effective_vram_gb(current_model, current_preset, self.config.use_4bit_qlora)
        gpu_gb = self.gpu_info.vram_total_gb if self.gpu_info.available else None
        status, headline, advice = evaluate_vram_fit(gpu_gb, eff_vram)

        banner_name = {
            "great": "SuccessBanner",
            "tight": "WarningBanner",
            "too_low": "ErrorBanner",
            "unknown": "InfoBanner",
        }[status]
        self.vram_banner.setObjectName(banner_name)
        self.vram_banner.style().unpolish(self.vram_banner)
        self.vram_banner.style().polish(self.vram_banner)

        gpu_prefix = f"Detected GPU: {self.gpu_info.name} — " if self.gpu_info.available else ""
        self.vram_headline.setText(f"{gpu_prefix}{headline}")
        self.vram_advice.setText(advice)

        if current_mod == Modality.IMAGE:
            q_note = ", 4-Bit NF4 Quantization ON" if self.config.use_4bit_qlora else ""
            detail_part = f"Resolution {self.config.resolution}px{q_note}"
            self.next_btn.setText("Next: Add Your Training Images →")
        elif current_mod == Modality.TEXT:
            qlora_lbl = "4-Bit QLoRA ON" if self.config.use_4bit_qlora else "Standard LoRA"
            detail_part = f"Max Length {self.config.max_seq_length} tokens, {qlora_lbl}"
            self.next_btn.setText("Next: Prepare Your Text Dataset →")
        else:
            q_note = ", 4-Bit QLoRA ON" if self.config.use_4bit_qlora else ""
            tier_hint = (
                " • Smart Epochs: ~60 clips→6–8 ep, ~200→4–5 ep, 400+→2–3 ep"
                if current_model in (ModelFamily.ORPHEUS_3B, ModelFamily.VOXCPM2)
                else ""
            )
            detail_part = f"Sample Rate {self.config.sample_rate} Hz, Max Clip {self.config.max_audio_seconds}s{q_note}{tier_hint}"
            self.next_btn.setText("Next: Prepare Your Voice Clips →")

        self.preset_breakdown.setText(
            f"Active recipe ({mspec.short_name} • {PRESET_SPECS[current_preset].name}): "
            f"{detail_part}, LoRA Rank {self.config.lora_rank} (Alpha {self.config.lora_alpha}), "
            f"Learning Rate {self.config.learning_rate:.1e}, {self.config.epochs} Epochs, "
            f"Precision {self.config.mixed_precision.upper()}."
        )
        self.vram_breakdown.update_estimate(
            current_model,
            current_preset,
            use_4bit_qlora=self.config.use_4bit_qlora,
            gradient_checkpointing=self.config.gradient_checkpointing,
            rank=self.config.lora_rank,
            batch_size=self.config.batch_size,
            gpu_vram_gb=gpu_gb,
        )
