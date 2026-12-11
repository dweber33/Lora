"""Step 2: Dataset folder browser, thumbnail preview, caption editor, and readiness checks."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.config import TrainingConfig
from lora_studio.core.dataset import (
    DatasetItem,
    DatasetSummary,
    auto_generate_starter_captions,
    prepend_trigger_word,
    scan_dataset,
    write_caption,
)
from lora_studio.ui.theme import PALETTE
from lora_studio.ui.widgets import FolderDropZone


class DatasetPage(QWidget):
    """Step 2: Manage training images, write/auto-fill captions, and verify dataset health."""

    dataset_changed = Signal()
    next_requested = Signal()

    def __init__(self, config: TrainingConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self.summary: DatasetSummary = DatasetSummary(folder=None)
        self._current_item: Optional[DatasetItem] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(14)

        # Header
        title = QLabel("Step 2 — Prepare Your Images & Captions")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        subtitle = QLabel(
            "Point LoRA Studio at a folder of 10-30 sharp, varied photos of your subject or style. "
            "Captions tell the AI what is in each image so it learns your subject cleanly."
        )
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        # Drop zone + folder picker row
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
        browse_btn.clicked.connect(self._browse_folder)
        path_row.addWidget(browse_btn)

        refresh_btn = QPushButton("Refresh")
        refresh_btn.setObjectName("SecondaryButton")
        refresh_btn.clicked.connect(self.refresh_dataset)
        path_row.addWidget(refresh_btn)
        layout.addLayout(path_row)

        # Quick caption helpers bar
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
        self.trigger_edit.setPlaceholderText("e.g. ohwx dog")
        self.trigger_edit.textChanged.connect(self._on_trigger_changed)
        helper_row.addWidget(self.trigger_edit)

        self.auto_cap_btn = QPushButton("Auto-Fill Missing Captions")
        self.auto_cap_btn.setObjectName("SecondaryButton")
        self.auto_cap_btn.setToolTip(
            "Creates starter .txt caption files for any uncaptioned image using your trigger word and filename."
        )
        self.auto_cap_btn.clicked.connect(self._auto_fill_captions)
        helper_row.addWidget(self.auto_cap_btn)

        self.prepend_btn = QPushButton("Prepend Trigger Word to All")
        self.prepend_btn.setObjectName("SecondaryButton")
        self.prepend_btn.setToolTip(
            "Ensures every caption starts with your trigger word so the model learns to respond to it."
        )
        self.prepend_btn.clicked.connect(self._prepend_trigger)
        helper_row.addWidget(self.prepend_btn)
        helper_row.addStretch()
        layout.addWidget(helper_card)

        # Main splitter: left thumbnail list | right preview + caption editor + health
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left: image gallery list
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

        # Right: preview + caption editor + dataset readiness checklist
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
            "background-color: #0B1120; border: 1px solid #26344C; border-radius: 8px; color: #64748B;"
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
            "Tip: Describe what's in the photo naturally — include your trigger word, "
            "plus background/lighting/clothing so the AI separates your subject from the background."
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
        self.caption_edit.setPlaceholderText("e.g. ohwx_subject sitting in a sunny park, soft natural lighting, portrait photo")
        self.caption_edit.setEnabled(False)
        ed_layout.addWidget(self.caption_edit)

        right_layout.addWidget(editor_card)

        # Health checklist card
        health_card = QFrame()
        health_card.setObjectName("Card")
        health_layout = QVBoxLayout(health_card)
        health_layout.setContentsMargins(14, 12, 14, 12)
        health_layout.setSpacing(6)

        health_title = QLabel("Dataset Readiness Checklist")
        health_title.setObjectName("SectionTitle")
        health_layout.addWidget(health_title)

        health_scroll = QScrollArea()
        health_scroll.setWidgetResizable(True)
        health_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.health_body = QLabel("Choose a folder to run automatic readiness checks.")
        self.health_body.setWordWrap(True)
        self.health_body.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.health_body.setStyleSheet("font-size: 12px; background: transparent;")
        health_scroll.setWidget(self.health_body)
        health_layout.addWidget(health_scroll, 1)

        right_layout.addWidget(health_card, 1)

        splitter.addWidget(right_panel)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 3)
        layout.addWidget(splitter, 1)

        # Footer action
        footer = QHBoxLayout()
        footer.addStretch()
        next_btn = QPushButton("Next: Review Settings →")
        next_btn.setObjectName("PrimaryButton")
        next_btn.clicked.connect(self.next_requested.emit)
        footer.addWidget(next_btn)
        layout.addLayout(footer)

        self.refresh_from_config()

    def refresh_from_config(self) -> None:
        self.folder_edit.setText(self.config.dataset_dir)
        if self.trigger_edit.text() != self.config.trigger_word:
            self.trigger_edit.blockSignals(True)
            self.trigger_edit.setText(self.config.trigger_word)
            self.trigger_edit.blockSignals(False)
        self.refresh_dataset()

    def _on_trigger_changed(self, text: str) -> None:
        self.config.trigger_word = text.strip()
        self._update_health_panel()
        self.dataset_changed.emit()

    def _browse_folder(self) -> None:
        start = self.config.dataset_dir or str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "Select Training Images Folder", start)
        if folder:
            self._set_folder(folder)

    def _set_folder(self, folder: str) -> None:
        self.config.dataset_dir = folder
        self.folder_edit.setText(folder)
        self.refresh_dataset()
        self.dataset_changed.emit()

    def refresh_dataset(self) -> None:
        self.summary = scan_dataset(
            self.config.dataset_dir,
            target_resolution=self.config.resolution,
            trigger_word=self.config.trigger_word,
        )
        self.image_list.clear()
        self._current_item = None
        self.count_label.setText(
            f"Images ({self.summary.image_count}) — {self.summary.captioned_count} captioned"
        )

        for item in self.summary.items:
            status_dot = "✓" if item.has_caption else "○"
            label = f"{status_dot}  {item.filename}\n     {item.width}×{item.height}px"
            list_item = QListWidgetItem(label)
            pix = QPixmap(str(item.image_path))
            if not pix.isNull():
                list_item.setIcon(
                    QIcon(
                        pix.scaled(
                            56,
                            56,
                            Qt.AspectRatioMode.KeepAspectRatio,
                            Qt.TransformationMode.SmoothTransformation,
                        )
                    )
                )
            self.image_list.addItem(list_item)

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

        self._update_health_panel()

    def _update_health_panel(self) -> None:
        if self.config.dataset_dir:
            self.summary = scan_dataset(
                self.config.dataset_dir,
                target_resolution=self.config.resolution,
                trigger_word=self.config.trigger_word,
            )
        lines = []
        color_map = {"ok": PALETTE["success"], "warn": PALETTE["warning"], "error": PALETTE["danger"]}
        icon_map = {"ok": "●", "warn": "▲", "error": "✕"}
        for chk in self.summary.checks:
            color = color_map.get(chk.status, "#94A3B8")
            icon = icon_map.get(chk.status, "•")
            lines.append(
                f"<div style='margin-bottom:6px;'>"
                f"<span style='color:{color}; font-weight:700;'>{icon} {chk.title}</span><br/>"
                f"<span style='color:#94A3B8;'>{chk.detail}</span></div>"
            )
        self.health_body.setText("".join(lines) or "Ready.")

    def _on_image_selected(self, row: int) -> None:
        if row < 0 or row >= len(self.summary.items):
            return
        item = self.summary.items[row]
        self._current_item = item
        self.selected_name.setText(item.filename)
        size_kb = item.file_size_bytes / 1024.0
        self.selected_meta.setText(f"{item.width} × {item.height} px  •  {size_kb:.0f} KB")

        pix = QPixmap(str(item.image_path))
        if not pix.isNull():
            self.preview_label.setPixmap(
                pix.scaled(
                    136,
                    136,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )
        self.caption_edit.setEnabled(True)
        self.save_cap_btn.setEnabled(True)
        self.caption_edit.setPlainText(item.caption)

    def _save_current_caption(self) -> None:
        if not self._current_item:
            return
        text = self.caption_edit.toPlainText().strip()
        write_caption(self._current_item.image_path, text)
        self._current_item.caption = text
        row = self.image_list.currentRow()
        self.refresh_dataset()
        if 0 <= row < self.image_list.count():
            self.image_list.setCurrentRow(row)
        self.dataset_changed.emit()

    def _auto_fill_captions(self) -> None:
        if not self.config.dataset_dir or self.summary.image_count == 0:
            QMessageBox.information(self, "Select a Folder First", "Please choose a dataset folder with images first.")
            return
        written = auto_generate_starter_captions(
            self.config.dataset_dir,
            trigger_word=self.config.trigger_word,
        )
        self.refresh_dataset()
        self.dataset_changed.emit()
        QMessageBox.information(
            self,
            "Starter Captions Created",
            f"Created {written} starter caption file(s). Click any image to customize its description.",
        )

    def _prepend_trigger(self) -> None:
        if not self.config.dataset_dir or self.summary.image_count == 0:
            QMessageBox.information(self, "Select a Folder First", "Please choose a dataset folder with images first.")
            return
        if not self.config.trigger_word.strip():
            QMessageBox.information(self, "Enter a Trigger Word", "Type a trigger word first (e.g. 'ohwx_dog').")
            return
        updated = prepend_trigger_word(self.config.dataset_dir, self.config.trigger_word)
        self.refresh_dataset()
        self.dataset_changed.emit()
        QMessageBox.information(
            self,
            "Trigger Word Added",
            f"Updated {updated} caption file(s) with trigger word '{self.config.trigger_word}'.",
        )
