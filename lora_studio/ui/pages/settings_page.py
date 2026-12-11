"""Step 3: Project basics, Save/Load config, and collapsible Advanced Settings with plain-English help."""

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
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.config import FIELD_EXPLANATIONS, TrainingConfig
from lora_studio.core.presets import get_model_spec, get_preset_spec


def _explained_block(field_key: str, widget: QWidget) -> QWidget:
    """Wrap any form input with its plain-English label, subtitle, and hover tip."""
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
    info_badge.setToolTip(f"{exp.plain_english}\n\nTip: {exp.tip}")
    title_row.addWidget(info_badge)
    title_row.addStretch()
    col.addLayout(title_row)

    short_lbl = QLabel(exp.short_help)
    short_lbl.setWordWrap(True)
    short_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
    col.addWidget(short_lbl)

    widget.setToolTip(f"{exp.plain_english}\n\nTip: {exp.tip}")
    col.addWidget(widget)
    return box


class SettingsPage(QWidget):
    """Step 3: Friendly project settings with optional collapsible advanced controls."""

    config_changed = Signal()
    config_loaded = Signal()
    next_requested = Signal()

    def __init__(self, config: TrainingConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._syncing = False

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
        title = QLabel("Step 3 — Project & Training Settings")
        title.setObjectName("PageTitle")
        header_col.addWidget(title)

        subtitle = QLabel(
            "Name your LoRA and confirm where it will be saved. Hover any '?' icon for a plain-English explanation."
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

        # Card 1: Project Basics
        basics_card = QFrame()
        basics_card.setObjectName("Card")
        basics_layout = QGridLayout(basics_card)
        basics_layout.setContentsMargins(18, 16, 18, 16)
        basics_layout.setHorizontalSpacing(18)
        basics_layout.setVerticalSpacing(10)

        self.project_name_edit = QLineEdit()
        self.project_name_edit.textChanged.connect(self._write_back)
        basics_layout.addWidget(_explained_block("project_name", self.project_name_edit), 0, 0)

        self.trigger_word_edit = QLineEdit()
        self.trigger_word_edit.textChanged.connect(self._write_back)
        basics_layout.addWidget(_explained_block("trigger_word", self.trigger_word_edit), 0, 1)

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

        # Collapsible Advanced Card
        self.adv_card = QFrame()
        self.adv_card.setObjectName("Card")
        self.adv_card.setVisible(False)
        adv_grid = QGridLayout(self.adv_card)
        adv_grid.setContentsMargins(18, 16, 18, 16)
        adv_grid.setHorizontalSpacing(18)
        adv_grid.setVerticalSpacing(10)

        self.rank_spin = QSpinBox()
        self.rank_spin.setRange(1, 128)
        self.rank_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("lora_rank", self.rank_spin), 0, 0)

        self.alpha_spin = QSpinBox()
        self.alpha_spin.setRange(1, 128)
        self.alpha_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("lora_alpha", self.alpha_spin), 0, 1)

        self.lr_spin = QDoubleSpinBox()
        self.lr_spin.setDecimals(6)
        self.lr_spin.setRange(0.000001, 0.01)
        self.lr_spin.setSingleStep(0.00002)
        self.lr_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("learning_rate", self.lr_spin), 1, 0)

        self.epochs_spin = QSpinBox()
        self.epochs_spin.setRange(1, 100)
        self.epochs_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("epochs", self.epochs_spin), 1, 1)

        self.resolution_combo = QComboBox()
        for res in (512, 768, 1024):
            self.resolution_combo.addItem(f"{res} × {res} px", res)
        self.resolution_combo.currentIndexChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("resolution", self.resolution_combo), 2, 0)

        self.save_every_spin = QSpinBox()
        self.save_every_spin.setRange(0, 50)
        self.save_every_spin.setSpecialValueText("Final only")
        self.save_every_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("save_every_n_epochs", self.save_every_spin), 2, 1)

        self.batch_spin = QSpinBox()
        self.batch_spin.setRange(1, 16)
        self.batch_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("batch_size", self.batch_spin), 3, 0)

        self.grad_accum_spin = QSpinBox()
        self.grad_accum_spin.setRange(1, 32)
        self.grad_accum_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("gradient_accumulation_steps", self.grad_accum_spin), 3, 1)

        self.precision_combo = QComboBox()
        for prec in ("bf16", "fp16", "fp32"):
            self.precision_combo.addItem(prec.upper(), prec)
        self.precision_combo.currentIndexChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("mixed_precision", self.precision_combo), 4, 0)

        self.scheduler_combo = QComboBox()
        for sched in ("cosine", "constant_with_warmup", "linear"):
            self.scheduler_combo.addItem(sched, sched)
        self.scheduler_combo.currentIndexChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("lr_scheduler", self.scheduler_combo), 4, 1)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 9999999)
        self.seed_spin.valueChanged.connect(self._write_back)
        adv_grid.addWidget(_explained_block("seed", self.seed_spin), 5, 0)

        toggles_box = QWidget()
        toggles_box.setStyleSheet("background: transparent;")
        toggles_col = QVBoxLayout(toggles_box)
        toggles_col.setContentsMargins(0, 16, 0, 0)
        toggles_col.setSpacing(10)

        self.grad_ckpt_check = QCheckBox("Enable Gradient Checkpointing (Recommended VRAM Saver)")
        self.grad_ckpt_check.setToolTip(FIELD_EXPLANATIONS["gradient_checkpointing"].plain_english)
        self.grad_ckpt_check.toggled.connect(self._write_back)
        toggles_col.addWidget(self.grad_ckpt_check)

        self.flip_check = QCheckBox("Random Horizontal Flip (mirror images for extra variety)")
        self.flip_check.setToolTip(
            "Avoid turning this on if your subject has text, logos, or asymmetrical features."
        )
        self.flip_check.toggled.connect(self._write_back)
        toggles_col.addWidget(self.flip_check)
        adv_grid.addWidget(toggles_box, 5, 1)

        layout.addWidget(self.adv_card)

        # Footer action
        footer = QHBoxLayout()
        footer.addStretch()
        next_btn = QPushButton("Next: Train & Monitor →")
        next_btn.setObjectName("PrimaryButton")
        next_btn.clicked.connect(self.next_requested.emit)
        footer.addWidget(next_btn)
        layout.addLayout(footer)
        layout.addStretch()

        self.refresh_from_config()

    def _toggle_advanced(self, checked: bool) -> None:
        self.adv_card.setVisible(checked)
        self.toggle_adv_btn.setText("Hide Advanced Settings ▴" if checked else "Show Advanced Settings ▾")

    def refresh_from_config(self) -> None:
        self._syncing = True
        try:
            self.project_name_edit.setText(self.config.project_name)
            self.trigger_word_edit.setText(self.config.trigger_word)
            self.base_model_edit.setText(self.config.base_model)
            self.output_dir_edit.setText(self.config.output_dir)

            self.rank_spin.setValue(self.config.lora_rank)
            self.alpha_spin.setValue(self.config.lora_alpha)
            self.lr_spin.setValue(self.config.learning_rate)
            self.epochs_spin.setValue(self.config.epochs)
            self.save_every_spin.setValue(self.config.save_every_n_epochs)
            self.batch_spin.setValue(self.config.batch_size)
            self.grad_accum_spin.setValue(self.config.gradient_accumulation_steps)
            self.seed_spin.setValue(self.config.seed)
            self.grad_ckpt_check.setChecked(self.config.gradient_checkpointing)
            self.flip_check.setChecked(self.config.random_flip)

            res_idx = self.resolution_combo.findData(self.config.resolution)
            if res_idx >= 0:
                self.resolution_combo.setCurrentIndex(res_idx)

            prec_idx = self.precision_combo.findData(self.config.mixed_precision)
            if prec_idx >= 0:
                self.precision_combo.setCurrentIndex(prec_idx)

            sched_idx = self.scheduler_combo.findData(self.config.lr_scheduler)
            if sched_idx >= 0:
                self.scheduler_combo.setCurrentIndex(sched_idx)

            self._update_preset_summary()
        finally:
            self._syncing = False

    def _update_preset_summary(self) -> None:
        mspec = get_model_spec(self.config.get_model_family())
        pspec = get_preset_spec(self.config.get_preset())
        self.preset_summary_label.setText(
            f"<b>Preset Active:</b> {mspec.short_name} — {pspec.name}<br/>"
            f"Rank {self.config.lora_rank} • Alpha {self.config.lora_alpha} • "
            f"LR {self.config.learning_rate:.1e} • {self.config.epochs} Epochs • "
            f"{self.config.resolution}px • {self.config.mixed_precision.upper()} • "
            f"Memory Saver {'ON' if self.config.gradient_checkpointing else 'OFF'}"
        )

    def _write_back(self) -> None:
        if self._syncing:
            return
        self.config.project_name = self.project_name_edit.text().strip()
        self.config.trigger_word = self.trigger_word_edit.text().strip()
        self.config.base_model = self.base_model_edit.text().strip()
        self.config.output_dir = self.output_dir_edit.text().strip()
        self.config.lora_rank = self.rank_spin.value()
        self.config.lora_alpha = self.alpha_spin.value()
        self.config.learning_rate = self.lr_spin.value()
        self.config.epochs = self.epochs_spin.value()
        self.config.save_every_n_epochs = self.save_every_spin.value()
        self.config.batch_size = self.batch_spin.value()
        self.config.gradient_accumulation_steps = self.grad_accum_spin.value()
        self.config.seed = self.seed_spin.value()
        self.config.gradient_checkpointing = self.grad_ckpt_check.isChecked()
        self.config.random_flip = self.flip_check.isChecked()

        res_val = self.resolution_combo.currentData()
        if res_val is not None:
            self.config.resolution = int(res_val)
        prec_val = self.precision_combo.currentData()
        if prec_val is not None:
            self.config.mixed_precision = str(prec_val)
        sched_val = self.scheduler_combo.currentData()
        if sched_val is not None:
            self.config.lr_scheduler = str(sched_val)

        self._update_preset_summary()
        self.config_changed.emit()

    def _browse_base_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Local Base Checkpoint",
            str(Path.home()),
            "Model Checkpoints (*.safetensors *.ckpt);;All Files (*)",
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
            self,
            "Save Training Profile",
            str(Path.cwd() / default_name),
            "LoRA Studio Profile (*.json)",
        )
        if path:
            self.config.save_json(path)
            QMessageBox.information(self, "Profile Saved", f"Saved training profile to:\n{path}")

    def _load_profile(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load Training Profile",
            str(Path.cwd()),
            "LoRA Studio Profile (*.json)",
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
