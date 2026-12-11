"""Step 1: Choose Base Image Model & Guided Preset with plain-English explanations."""

from __future__ import annotations

from typing import Dict

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.config import TrainingConfig
from lora_studio.core.presets import (
    MODEL_SPECS,
    PRESET_SPECS,
    ModelFamily,
    QualityPreset,
    evaluate_vram_fit,
    get_model_spec,
    get_preset_params,
)
from lora_studio.core.system_info import GpuInfo
from lora_studio.ui.widgets import SelectableCard


class SetupPage(QWidget):
    """Step 1: Model family and guided quality preset selector."""

    preset_applied = Signal()
    next_requested = Signal()

    def __init__(self, config: TrainingConfig, gpu_info: GpuInfo, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.gpu_info = gpu_info
        self._model_cards: Dict[ModelFamily, SelectableCard] = {}
        self._preset_cards: Dict[QualityPreset, SelectableCard] = {}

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
        layout.setSpacing(18)

        # Header
        title = QLabel("Step 1 — Choose Your Model & Guided Preset")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        subtitle = QLabel(
            "Pick which image generator you want to train a LoRA for, then choose a preset. "
            "LoRA Studio fills in safe, proven settings automatically — no guesswork required."
        )
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        # Model family section
        model_heading = QLabel("1. Which Image Model Are You Training For?")
        model_heading.setObjectName("SectionTitle")
        layout.addWidget(model_heading)

        model_row = QHBoxLayout()
        model_row.setSpacing(12)
        for family, spec in MODEL_SPECS.items():
            card = SelectableCard(
                key=family.value,
                title=spec.name,
                badge=f"{spec.resolution}px • {spec.min_vram_gb:.0f}+ GB VRAM",
                subtitle=spec.summary,
                body=f"Best for: {spec.best_for}\n\n{spec.beginner_note}",
                footer=f"Default model: {spec.default_repo_id}",
                accent_hex="#3B82F6",
            )
            card.clicked.connect(self._on_model_clicked)
            self._model_cards[family] = card
            model_row.addWidget(card, 1)
        layout.addLayout(model_row)

        # Preset section
        preset_heading = QLabel("2. Choose Your Guided Preset")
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

        layout.addWidget(self.vram_banner)

        # Footer action row
        footer_row = QHBoxLayout()
        footer_row.addStretch()
        next_btn = QPushButton("Next: Add Your Training Images →")
        next_btn.setObjectName("PrimaryButton")
        next_btn.clicked.connect(self.next_requested.emit)
        footer_row.addWidget(next_btn)
        layout.addLayout(footer_row)
        layout.addStretch()

        self.refresh_from_config()

    def _on_model_clicked(self, key: str) -> None:
        model = ModelFamily(key)
        preset = self.config.get_preset()
        self.config.apply_preset(model, preset, update_base_model=True)
        self.refresh_from_config()
        self.preset_applied.emit()

    def _on_preset_clicked(self, key: str) -> None:
        model = self.config.get_model_family()
        preset = QualityPreset(key)
        self.config.apply_preset(model, preset, update_base_model=False)
        self.refresh_from_config()
        self.preset_applied.emit()

    def refresh_from_config(self) -> None:
        current_model = self.config.get_model_family()
        current_preset = self.config.get_preset()

        for fam, card in self._model_cards.items():
            card.set_selected(fam == current_model)

        for pid, card in self._preset_cards.items():
            hp = get_preset_params(current_model, pid)
            card.set_selected(pid == current_preset)
            card.set_footer(
                f"Rank {hp.lora_rank} • LR {hp.learning_rate:.0e} • {hp.epochs} epochs • "
                f"~{hp.estimated_vram_gb:.1f} GB VRAM • {hp.estimated_time_hint}"
            )

        hp = get_preset_params(current_model, current_preset)
        mspec = get_model_spec(current_model)
        gpu_gb = self.gpu_info.vram_total_gb if self.gpu_info.available else None
        status, headline, advice = evaluate_vram_fit(gpu_gb, hp.estimated_vram_gb)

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
        self.preset_breakdown.setText(
            f"Active recipe ({mspec.short_name} • {PRESET_SPECS[current_preset].name}): "
            f"Resolution {self.config.resolution}px, LoRA Rank {self.config.lora_rank} (Alpha {self.config.lora_alpha}), "
            f"Learning Rate {self.config.learning_rate:.1e}, {self.config.epochs} Epochs, "
            f"Precision {self.config.mixed_precision.upper()}, "
            f"Memory Saver {'ON' if self.config.gradient_checkpointing else 'OFF'}."
        )
