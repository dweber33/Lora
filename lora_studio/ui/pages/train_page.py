"""Step 4: Multi-modal Live Training Dashboard with non-blocking GPU polling, race-safe Stop & Save, and tqdm streaming."""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QProcess, QProcessEnvironment, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QImageReader, QPixmap, QTextCursor
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.concept_library import estimate_run_disk_mb
from lora_studio.core.config import FIELD_EXPLANATIONS, TrainingConfig
from lora_studio.core.dataset import scan_dataset
from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    estimate_voice_time_hint,
    get_modality_spec,
    get_model_spec,
    get_preset_params,
    get_preset_spec,
    recommend_voice_training_epochs,
)
from lora_studio.core.system_info import EnvironmentStatus, GpuInfo, detect_hf_token, inspect_environment, query_gpu_info
from lora_studio.core.text_dataset import scan_text_dataset
from lora_studio.core.trainer import parse_event_line
from lora_studio.core.voice_dataset import scan_voice_dataset
from lora_studio.ui.edu_widgets import VRAMBreakdownWidget
from lora_studio.ui.theme import PALETTE
from lora_studio.ui.widgets import (
    EpochSummaryChartWidget,
    GradNormChartWidget,
    LossChartWidget,
    LRScheduleChartWidget,
    MetricCard,
)


def _format_eta(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 60:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m"


class TrainPage(QWidget):
    """Step 4: Start/stop training across Image, Text, and Voice LoRAs with live telemetry."""

    jump_to_page = Signal(int)
    run_completed = Signal(str)
    _gpu_polled = Signal(object)

    def __init__(self, config: TrainingConfig, initial_gpu: GpuInfo | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._hf_token: str = ""
        self._process: Optional[QProcess] = None
        self._cancel_flag_path: Optional[Path] = None
        self._save_cancel_flag_path: Optional[Path] = None
        self._temp_config_path: Optional[Path] = None
        self._last_output_dir: Optional[Path] = None
        self._stdout_buffer = ""
        self._received_terminal_event = False
        self._last_line_was_cr = False
        self._gpu_poll_in_flight = False
        self._cached_gpu: GpuInfo = initial_gpu or GpuInfo()
        self._cached_env: Optional[EnvironmentStatus] = None
        self._gpu_busy_checker: Optional[Callable[[], str]] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(10)

        title = QLabel("Step 4 — Train & Monitor")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        subtitle = QLabel(
            "Review your readiness summary, then start training. "
            "Training runs in an isolated background process so stopping or finishing always frees 100% of your GPU memory."
        )
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        self.preflight_banner = QFrame()
        self.preflight_banner.setObjectName("InfoBanner")
        pf_layout = QHBoxLayout(self.preflight_banner)
        pf_layout.setContentsMargins(14, 10, 14, 10)
        pf_layout.setSpacing(10)

        self.preflight_text = QLabel()
        self.preflight_text.setWordWrap(True)
        self.preflight_text.setStyleSheet(f"font-size: 12px; color: {PALETTE['text_secondary']}; background: transparent;")
        pf_layout.addWidget(self.preflight_text, 1)

        self.fix_btn = QPushButton("Fix Issue")
        self.fix_btn.setObjectName("SecondaryButton")
        self.fix_btn.setVisible(False)
        self.fix_btn.clicked.connect(self._on_fix_clicked)
        self._fix_target_page = 1
        self._pending_voice_epoch_rec = None
        pf_layout.addWidget(self.fix_btn)
        layout.addWidget(self.preflight_banner)

        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        ctrl_row = QHBoxLayout(ctrl_card)
        ctrl_row.setContentsMargins(12, 9, 12, 9)
        ctrl_row.setSpacing(8)

        self.start_btn = QPushButton("▶  Start Training")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.start_btn.clicked.connect(self.start_training)
        ctrl_row.addWidget(self.start_btn)

        self.stop_save_btn = QPushButton("💾 Stop && Save")
        self.stop_save_btn.setObjectName("SecondaryButton")
        self.stop_save_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.stop_save_btn.setToolTip("Stops after the current step and saves the trained LoRA weights so far.")
        self.stop_save_btn.setEnabled(False)
        self.stop_save_btn.clicked.connect(self.stop_and_save_training)
        ctrl_row.addWidget(self.stop_save_btn)

        self.stop_btn = QPushButton("■ Stop")
        self.stop_btn.setObjectName("DangerButton")
        self.stop_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.stop_btn.setToolTip("Stops immediately without saving final weights.")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_training)
        ctrl_row.addWidget(self.stop_btn)

        self.dry_run_check = QCheckBox("Dry-Run Mode")
        self.dry_run_check.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.dry_run_check.setToolTip(FIELD_EXPLANATIONS["dry_run"].plain_english)
        self.dry_run_check.toggled.connect(self._on_dry_run_toggled)
        ctrl_row.addWidget(self.dry_run_check)

        ctrl_row.addStretch(1)

        self.open_notebook_btn = QPushButton("Lab Notebook")
        self.open_notebook_btn.setObjectName("SecondaryButton")
        self.open_notebook_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.open_notebook_btn.setToolTip("Open this run's auto-generated HTML Lab Notebook with charts and concept notes.")
        self.open_notebook_btn.setEnabled(False)
        self.open_notebook_btn.clicked.connect(self._open_lab_notebook)
        ctrl_row.addWidget(self.open_notebook_btn)

        self.open_out_btn = QPushButton("Output Folder")
        self.open_out_btn.setObjectName("SecondaryButton")
        self.open_out_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.open_out_btn.clicked.connect(self._open_output_folder)
        ctrl_row.addWidget(self.open_out_btn)
        layout.addWidget(ctrl_card)

        # Errors-that-teach panel (shown automatically if a run hits CUDA Out of Memory)
        self.oom_teach_card = QFrame()
        self.oom_teach_card.setObjectName("ErrorBanner")
        self.oom_teach_card.setVisible(False)
        oom_col = QVBoxLayout(self.oom_teach_card)
        oom_col.setContentsMargins(14, 10, 14, 10)
        oom_col.setSpacing(6)
        self.oom_teach_lbl = QLabel()
        self.oom_teach_lbl.setWordWrap(True)
        self.oom_teach_lbl.setStyleSheet("font-size: 12px; color: #FECACA; background: transparent;")
        oom_col.addWidget(self.oom_teach_lbl)
        self.oom_vram_bar = VRAMBreakdownWidget()
        oom_col.addWidget(self.oom_vram_bar)
        layout.addWidget(self.oom_teach_card)

        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.stage_card = MetricCard("Status", "Ready", "Waiting to start")
        self.progress_card = MetricCard("Progress", "0 / 0", "ETA: —")
        self.loss_card = MetricCard("Training Loss", "—", "Lower is better")
        self.gpu_card = MetricCard("GPU & VRAM", "Idle", "Polls in background")

        kpi_row.addWidget(self.stage_card, 1)
        kpi_row.addWidget(self.progress_card, 1)
        kpi_row.addWidget(self.loss_card, 1)
        kpi_row.addWidget(self.gpu_card, 1)
        layout.addLayout(kpi_row)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Idle — 0%")
        layout.addWidget(self.progress_bar)

        # Vertical splitter prevents chart / log overlap even at minimum window height (1040x700)
        monitor_splitter = QSplitter(Qt.Orientation.Vertical)
        monitor_splitter.setChildrenCollapsible(False)

        top_monitor = QWidget()
        top_monitor_lay = QVBoxLayout(top_monitor)
        top_monitor_lay.setContentsMargins(0, 0, 0, 0)
        top_monitor_lay.setSpacing(8)

        self.telemetry_tabs = QTabWidget()
        self.telemetry_tabs.setDocumentMode(True)
        self.telemetry_tabs.setMinimumHeight(140)

        self.loss_chart = LossChartWidget()
        self.loss_chart.setMinimumHeight(110)
        self.grad_norm_chart = GradNormChartWidget(max_grad_norm=self.config.max_grad_norm)
        self.grad_norm_chart.setMinimumHeight(110)
        self.lr_chart = LRScheduleChartWidget()
        self.lr_chart.setMinimumHeight(110)
        self.epoch_summary_chart = EpochSummaryChartWidget()
        self.epoch_summary_chart.setMinimumHeight(110)

        self.telemetry_tabs.addTab(self.loss_chart, "Loss && Validation")
        self.telemetry_tabs.addTab(self.grad_norm_chart, "Gradient Norm (||g||₂)")
        self.telemetry_tabs.addTab(self.lr_chart, "Learning Rate")
        self.telemetry_tabs.addTab(self.epoch_summary_chart, "Epoch Summary")
        top_monitor_lay.addWidget(self.telemetry_tabs, 1)

        # Live Checkpoint Preview Gallery (appears automatically as preview samples arrive)
        self.preview_gallery_card = QFrame()
        self.preview_gallery_card.setObjectName("Card")
        self.preview_gallery_card.setVisible(False)
        pg_lay = QVBoxLayout(self.preview_gallery_card)
        pg_lay.setContentsMargins(10, 6, 10, 6)
        pg_lay.setSpacing(4)

        pg_hdr_row = QHBoxLayout()
        self.preview_gallery_hdr = QLabel("Live Checkpoint Previews (0)")
        self.preview_gallery_hdr.setObjectName("SectionTitle")
        pg_hdr_row.addWidget(self.preview_gallery_hdr, 1)
        pg_hint = QLabel("Click any preview to open full-size")
        pg_hint.setObjectName("MutedText")
        pg_hdr_row.addWidget(pg_hint)
        pg_lay.addLayout(pg_hdr_row)

        pg_scroll = QScrollArea()
        pg_scroll.setWidgetResizable(True)
        pg_scroll.setFixedHeight(88)
        pg_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        pg_inner = QWidget()
        pg_inner.setStyleSheet("background: transparent;")
        self.preview_strip_layout = QHBoxLayout(pg_inner)
        self.preview_strip_layout.setContentsMargins(0, 0, 0, 0)
        self.preview_strip_layout.setSpacing(8)
        self.preview_strip_layout.addStretch()
        pg_scroll.setWidget(pg_inner)
        pg_lay.addWidget(pg_scroll)
        self._preview_count = 0
        top_monitor_lay.addWidget(self.preview_gallery_card)
        monitor_splitter.addWidget(top_monitor)

        log_container = QWidget()
        log_container.setMinimumHeight(96)
        log_col = QVBoxLayout(log_container)
        log_col.setContentsMargins(0, 4, 0, 0)
        log_col.setSpacing(6)

        log_header = QHBoxLayout()
        log_lbl = QLabel("Live Training Log")
        log_lbl.setObjectName("SectionTitle")
        log_header.addWidget(log_lbl)
        log_header.addStretch()
        clear_log_btn = QPushButton("Clear Log")
        clear_log_btn.setObjectName("CompactSecondary")
        clear_log_btn.clicked.connect(lambda: self.log_view.clear())
        log_header.addWidget(clear_log_btn)
        log_col.addLayout(log_header)

        self.log_view = QPlainTextEdit()
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(64)
        self.log_view.setStyleSheet("font-family: Consolas, 'Cascadia Mono', monospace; font-size: 12px;")
        log_col.addWidget(self.log_view, 1)
        monitor_splitter.addWidget(log_container)

        monitor_splitter.setStretchFactor(0, 3)
        monitor_splitter.setStretchFactor(1, 2)
        layout.addWidget(monitor_splitter, 1)

        # Background non-blocking GPU telemetry polling (ONLY runs when this page is visible!)
        self._gpu_polled.connect(self._apply_gpu_info)
        self._gpu_timer = QTimer(self)
        self._gpu_timer.setInterval(2500)
        self._gpu_timer.timeout.connect(self._trigger_async_gpu_poll)

        # Debounced preflight timer (prevents synchronous disk/env scans on rapid edits)
        self._preflight_debounce = QTimer(self)
        self._preflight_debounce.setSingleShot(True)
        self._preflight_debounce.setInterval(200)
        self._preflight_debounce.timeout.connect(self.refresh_preflight)

        self._apply_gpu_info(self._cached_gpu)
        self.refresh_preflight()

    def set_hf_token(self, token: str) -> None:
        self._hf_token = token.strip()

    def invalidate_env_cache(self) -> None:
        self._cached_env = None
        self.refresh_preflight()

    def schedule_preflight(self) -> None:
        self._preflight_debounce.start()

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._trigger_async_gpu_poll()
        self._gpu_timer.start()

    def hideEvent(self, event) -> None:  # noqa: N802
        self._gpu_timer.stop()
        super().hideEvent(event)

    def _trigger_async_gpu_poll(self) -> None:
        if self._gpu_poll_in_flight:
            return
        self._gpu_poll_in_flight = True

        def _worker():
            info = query_gpu_info()
            self._gpu_polled.emit(info)

        threading.Thread(target=_worker, daemon=True).start()

    def _apply_gpu_info(self, gpu: GpuInfo) -> None:
        self._gpu_poll_in_flight = False
        self._cached_gpu = gpu
        if gpu.available:
            self.gpu_card.set_metric(
                f"{gpu.vram_used_gb:.1f} / {gpu.vram_total_gb:.1f} GB",
                f"{gpu.name} • {gpu.utilization_pct}% util • {gpu.temperature_c}°C",
            )
        else:
            self.gpu_card.set_metric("No NVIDIA GPU", "CPU / Dry-Run mode only")

    def is_running(self) -> bool:
        return self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning

    def _on_dry_run_toggled(self, checked: bool) -> None:
        self.config.dry_run = checked
        self.refresh_preflight()

    def _on_fix_clicked(self) -> None:
        if self._pending_voice_epoch_rec is not None:
            rec = self._pending_voice_epoch_rec
            self._pending_voice_epoch_rec = None
            self.config.epochs = rec.recommended_epochs
            self.config.save_every_n_epochs = rec.recommended_save_every
            self.refresh_preflight()
            return
        self.jump_to_page.emit(self._fix_target_page)

    def _active_item_count_and_label(self) -> tuple[int, str]:
        modality = self.config.get_modality()
        if modality == Modality.IMAGE:
            ds = scan_dataset(self.config.dataset_dir, target_resolution=self.config.resolution, trigger_word=self.config.trigger_word)
            return ds.image_count, f"{ds.image_count} image(s)"
        if modality == Modality.TEXT:
            ds = scan_text_dataset(self.config.dataset_dir, max_seq_length=self.config.max_seq_length)
            return ds.example_count, f"{ds.example_count} text example(s)"
        ds = scan_voice_dataset(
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
        folder_note = f" across {ds.enabled_folder_count} folders" if ds.enabled_folder_count > 1 else ""
        if ds.clip_count > ds.active_clip_count:
            excl = ds.clip_count - ds.active_clip_count
            return ds.active_clip_count, f"{ds.active_clip_count}/{ds.clip_count} audio clip(s){folder_note} ({excl} filtered)"
        return ds.active_clip_count, f"{ds.active_clip_count} audio clip(s){folder_note}"

    def refresh_preflight(self) -> None:
        self.dry_run_check.blockSignals(True)
        self.dry_run_check.setChecked(self.config.dry_run)
        self.dry_run_check.blockSignals(False)

        modality = self.config.get_modality()
        item_count, item_label = self._active_item_count_and_label()
        issues = self.config.validate(item_count=item_count)
        errors = [i for i in issues if i.level == "error"]
        warnings = [i for i in issues if i.level == "warning"]

        if self._cached_env is None:
            self._cached_env = inspect_environment(gpu_override=self._cached_gpu)
        missing_pkgs = [] if self.config.dry_run else self._cached_env.missing_packages_for(
            modality,
            require_qlora=self.config.use_4bit_qlora,
            require_snac=(self.config.get_model_family() == ModelFamily.ORPHEUS_3B),
            require_voxcpm=(self.config.get_model_family() == ModelFamily.VOXCPM2),
        )

        mod_spec = get_modality_spec(modality)
        mspec = get_model_spec(self.config.get_model_family())
        pspec = get_preset_spec(self.config.get_preset())
        hp = get_preset_params(self.config.get_model_family(), self.config.get_preset())
        est_steps = self.config.estimate_total_steps(item_count, val_fraction=0.10)
        est_disk_mb = estimate_run_disk_mb(
            self.config.get_model_family(),
            self.config.lora_rank,
            self.config.epochs,
            self.config.save_every_n_epochs,
        )
        time_hint = (
            estimate_voice_time_hint(
                self.config.get_model_family(),
                self.config.get_preset(),
                item_count,
                self.config.epochs,
            )
            if modality == Modality.VOICE
            else hp.estimated_time_hint
        )

        summary_line = (
            f"<b>Plan ({mod_spec.name}):</b> {self.config.project_name or '(unnamed)'} • "
            f"{mspec.short_name} ({pspec.name}) • "
            f"{item_label} • ~{est_steps} steps • Est. {time_hint} • ~{est_disk_mb:.0f} MB disk • "
            f"Output: <code>{self.config.project_output_path()}</code>"
        )

        self._pending_voice_epoch_rec = None
        voice_epoch_rec = (
            recommend_voice_training_epochs(
                self.config.get_model_family(),
                item_count,
                current_epochs=self.config.epochs,
                preset=self.config.get_preset(),
            )
            if modality == Modality.VOICE and item_count >= 120
            else None
        )

        if errors:
            first = errors[0]
            self._set_banner_style("ErrorBanner")
            self.preflight_text.setText(
                f"{summary_line}<br/>"
                f"<span style='color:#FCA5A5;'><b>Action needed:</b> {first.message} {first.suggestion}</span>"
            )
            self.fix_btn.setVisible(True)
            if first.field == "project_name":
                self.fix_btn.setText("Go to Step 1 (Project Name)")
                self._fix_target_page = 1
            elif first.field == "dataset_dir":
                self.fix_btn.setText("Go to Step 2 (Dataset)")
                self._fix_target_page = 2
            else:
                self.fix_btn.setText("Go to Step 3 (Tuning)")
                self._fix_target_page = 3
            self.start_btn.setEnabled(False)
        elif missing_pkgs:
            self._set_banner_style("WarningBanner")
            self.preflight_text.setText(
                f"{summary_line}<br/>"
                f"<span style='color:#FDE68A;'><b>Missing training packages:</b> {', '.join(missing_pkgs)}. "
                "Install them in <b>Learn & Setup</b> for GPU training, "
                "or enable <b>Practice / Dry-Run Mode</b> to test right now.</span>"
            )
            self.fix_btn.setVisible(True)
            self.fix_btn.setText("Open Learn && Setup")
            self._fix_target_page = 6
            self.start_btn.setEnabled(not self.is_running())
        elif mspec.requires_hf_token and (not self.config.dry_run) and not (self._hf_token or detect_hf_token()):
            self._set_banner_style("WarningBanner")
            self.preflight_text.setText(
                f"{summary_line}<br/>"
                f"<span style='color:#FDE68A;'><b>Gated model notice:</b> {mspec.short_name} requires a Hugging Face token. "
                "Enter one on Step 3 (Tuning & Advanced) or run <code>hf auth login</code>.</span>"
            )
            self.fix_btn.setVisible(True)
            self.fix_btn.setText("Enter HF Token")
            self._fix_target_page = 3
            self.start_btn.setEnabled(not self.is_running())
        elif voice_epoch_rec is not None and voice_epoch_rec.should_adjust:
            self._pending_voice_epoch_rec = voice_epoch_rec
            self._set_banner_style("WarningBanner")
            self.preflight_text.setText(
                f"{summary_line}<br/>"
                f"<span style='color:#FDE68A;'><b>Large Voice Dataset ({voice_epoch_rec.tier_label}):</b> "
                f"{voice_epoch_rec.reason} (Currently {self.config.epochs} epochs → recommended {voice_epoch_rec.recommended_epochs} epochs).</span>"
            )
            self.fix_btn.setVisible(True)
            self.fix_btn.setText(f"Apply Recommended ({voice_epoch_rec.recommended_epochs} ep)")
            self.start_btn.setEnabled(not self.is_running())
        elif warnings:
            self._set_banner_style("WarningBanner")
            warn_text = " • ".join(w.message for w in warnings[:2])
            self.preflight_text.setText(
                f"{summary_line}<br/>"
                f"<span style='color:#FDE68A;'><b>Tip:</b> {warn_text}</span>"
            )
            self.fix_btn.setVisible(False)
            self.start_btn.setEnabled(not self.is_running())
        else:
            self._set_banner_style("SuccessBanner")
            mode_note = (
                "Practice Dry-Run ready (instant workflow test)."
                if self.config.dry_run
                else f"All checks passed — ready to train your {mod_spec.name}!"
            )
            self.preflight_text.setText(
                f"{summary_line}<br/>"
                f"<span style='color:#6EE7B7;'><b>Ready:</b> {mode_note}</span>"
            )
            self.fix_btn.setVisible(False)
            self.start_btn.setEnabled(not self.is_running())

    def _set_banner_style(self, obj_name: str) -> None:
        self.preflight_banner.setObjectName(obj_name)
        self.preflight_banner.style().unpolish(self.preflight_banner)
        self.preflight_banner.style().polish(self.preflight_banner)

    def _append_log(self, text: str, replace_last: bool = False) -> None:
        if replace_last and self._last_line_was_cr:
            cursor = self.log_view.textCursor()
            cursor.movePosition(QTextCursor.MoveOperation.End)
            cursor.select(QTextCursor.SelectionType.LineUnderCursor)
            cursor.removeSelectedText()
            cursor.insertText(text)
            self.log_view.setTextCursor(cursor)
        else:
            self.log_view.appendPlainText(text)
        self._last_line_was_cr = replace_last

    def set_gpu_busy_checker(self, checker: Optional[Callable[[], str]]) -> None:
        self._gpu_busy_checker = checker

    def start_training(self) -> None:
        if self.is_running():
            return

        if self._gpu_busy_checker is not None:
            busy_reason = self._gpu_busy_checker()
            if busy_reason:
                QMessageBox.warning(
                    self,
                    "GPU Busy",
                    f"{busy_reason}\n\nWait for it to finish or cancel it before starting training.",
                )
                return

        item_count, _ = self._active_item_count_and_label()
        errors = [i for i in self.config.validate(item_count=item_count) if i.level == "error"]
        if errors:
            QMessageBox.warning(self, "Cannot Start Yet", errors[0].message)
            return

        run_id = uuid.uuid4().hex[:10]
        tmp_dir = Path(tempfile.gettempdir()) / "lora_studio_runs"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        self._temp_config_path = tmp_dir / f"run_config_{run_id}.json"
        self._cancel_flag_path = tmp_dir / f"cancel_{run_id}.flag"
        self._save_cancel_flag_path = tmp_dir / f"save_cancel_{run_id}.flag"
        self.config.save_json(self._temp_config_path)

        self.loss_chart.clear()
        self.grad_norm_chart.clear()
        self.grad_norm_chart.set_max_grad_norm(self.config.max_grad_norm)
        self.lr_chart.clear()
        self.epoch_summary_chart.clear()
        self._clear_preview_gallery()
        self.oom_teach_card.setVisible(False)
        self.open_notebook_btn.setEnabled(False)
        self.log_view.clear()
        self._stdout_buffer = ""
        self._received_terminal_event = False
        self._last_line_was_cr = False
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("Starting…")
        self.stage_card.set_metric("Starting", "Launching isolated trainer worker", PALETTE["accent"])
        self.progress_card.set_metric("0 / ?", "Calculating ETA…")
        self.loss_card.set_metric("—", "Waiting for first step")
        self._last_output_dir = self.config.project_output_path()

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)

        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        if self._hf_token:
            env.insert("HF_TOKEN", self._hf_token)
            env.insert("HUGGING_FACE_HUB_TOKEN", self._hf_token)
        proc.setProcessEnvironment(env)

        proc.readyReadStandardOutput.connect(lambda p=proc: self._on_process_output(p))
        proc.errorOccurred.connect(lambda err, p=proc: self._on_process_error(p, err))
        proc.finished.connect(lambda code, status, p=proc: self._on_process_finished(p, code, status))
        self._process = proc

        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.stop_save_btn.setEnabled(True)
        self.dry_run_check.setEnabled(False)

        mode_str = "Practice Dry-Run" if self.config.dry_run else f"{self.config.modality.upper()} GPU Training"
        self._append_log(f"[LoRA Studio] Launching packaged worker (`python -m lora_studio.worker`, {mode_str})...")
        proc.start(
            sys.executable,
            [
                "-u",
                "-m",
                "lora_studio.worker",
                "--config",
                str(self._temp_config_path),
                "--cancel-flag",
                str(self._cancel_flag_path),
                "--save-cancel-flag",
                str(self._save_cancel_flag_path),
            ],
        )

    def stop_training(self) -> None:
        if not self.is_running() or self._process is None:
            return
        target_proc = self._process
        self._append_log("[LoRA Studio] Stop requested — waiting for safe step boundary...")
        self.stage_card.set_metric("Stopping…", "Cleaning up GPU memory", PALETTE["warning"])
        self.stop_btn.setEnabled(False)
        self.stop_save_btn.setEnabled(False)
        if self._cancel_flag_path:
            self._cancel_flag_path.write_text("stop", encoding="utf-8")
        # Bind fallback strictly to THIS process instance so it can never kill a future run!
        QTimer.singleShot(6000, lambda p=target_proc: self._force_stop_if_needed(p))

    def stop_and_save_training(self) -> None:
        if not self.is_running() or self._process is None:
            return
        self._append_log("[LoRA Studio] Stop & Save requested — finishing current step and saving weights...")
        self.stage_card.set_metric("Saving…", "Writing current LoRA weights before exit", PALETTE["warning"])
        self.stop_btn.setEnabled(False)
        self.stop_save_btn.setEnabled(False)
        if self._save_cancel_flag_path:
            self._save_cancel_flag_path.write_text("save_and_stop", encoding="utf-8")

    def _force_stop_if_needed(self, target_proc: QProcess) -> None:
        if self._process is target_proc and target_proc.state() != QProcess.ProcessState.NotRunning:
            self._append_log("[LoRA Studio] Force-stopping unresponsive worker process...")
            # On Windows, console Python ignores QProcess.terminate(); kill() reliably ends the process.
            if sys.platform == "win32":
                target_proc.kill()
            else:
                target_proc.terminate()

    def _on_process_output(self, proc: QProcess) -> None:
        if proc is not self._process:
            return
        chunk = bytes(proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._stdout_buffer += chunk

        # Stream both newline-terminated lines AND carriage-return (`\r`) tqdm download bars live!
        while True:
            nl_idx = self._stdout_buffer.find("\n")
            cr_idx = self._stdout_buffer.find("\r")
            if nl_idx == -1 and cr_idx == -1:
                break
            if cr_idx != -1 and (nl_idx == -1 or cr_idx < nl_idx):
                if cr_idx + 1 < len(self._stdout_buffer) and self._stdout_buffer[cr_idx + 1] == "\n":
                    line = self._stdout_buffer[:cr_idx]
                    self._stdout_buffer = self._stdout_buffer[cr_idx + 2 :]
                    self._handle_line(line, is_cr=False)
                else:
                    line = self._stdout_buffer[:cr_idx]
                    self._stdout_buffer = self._stdout_buffer[cr_idx + 1 :]
                    self._handle_line(line, is_cr=True)
            else:
                line = self._stdout_buffer[:nl_idx]
                self._stdout_buffer = self._stdout_buffer[nl_idx + 1 :]
                self._handle_line(line, is_cr=False)

    def _handle_line(self, line: str, is_cr: bool = False) -> None:
        evt = parse_event_line(line)
        if evt is None:
            if line.strip():
                self._append_log(line.rstrip(), replace_last=is_cr)
            return

        etype = evt.get("event")
        if etype == "stage":
            stage = str(evt.get("stage", "Working..."))
            self.stage_card.set_metric("Running", stage, PALETTE["accent"])
            self._append_log(f"[Stage] {stage}")
        elif etype == "log":
            self._append_log(f"[Info] {evt.get('message', '')}")
        elif etype == "progress":
            step = int(evt.get("step", 0))
            total = max(1, int(evt.get("total_steps", 1)))
            epoch = int(evt.get("epoch", 1))
            total_epochs = int(evt.get("total_epochs", 1))
            loss = float(evt.get("loss", 0.0))
            smoothed = float(evt.get("smoothed_loss", loss))
            lr = float(evt.get("lr", 0.0))
            eta = float(evt.get("eta_seconds", 0.0))

            pct = min(100, int(round((step / total) * 100)))
            self.progress_bar.setValue(pct)
            self.progress_bar.setFormat(f"Epoch {epoch}/{total_epochs} — Step {step}/{total} ({pct}%)")
            self.progress_card.set_metric(f"{step} / {total}", f"Epoch {epoch}/{total_epochs} • ETA {_format_eta(eta)}")
            self.loss_card.set_metric(f"{smoothed:.4f}", f"Raw {loss:.3f} • LR {lr:.2e}")
            self.loss_chart.add_point(step, loss)
            self.lr_chart.add_point(step, lr)
            self.epoch_summary_chart.add_train_step(epoch, loss)
            self._append_log(f"Step {step}/{total} (Epoch {epoch}/{total_epochs}) | loss={loss:.4f} (trend {smoothed:.4f}) | lr={lr:.2e}")
        elif etype == "metrics":
            step = int(evt.get("step", 0))
            gn = float(evt.get("grad_norm", 0.0))
            clipped = bool(evt.get("clipped", False))
            self.loss_chart.add_metric(step, gn, clipped)
            self.grad_norm_chart.add_point(step, gn, clipped)
        elif etype == "val_metrics":
            step = int(evt.get("step", 0))
            ep = int(evt.get("epoch", 1))
            vloss = float(evt.get("val_loss", 0.0))
            self.loss_chart.add_val_point(step, ep, vloss)
            self.epoch_summary_chart.add_val_epoch(ep, vloss)
            self._append_log(f"[Validation] Epoch {ep} (Step {step}) | held-out val_loss={vloss:.4f}")
        elif etype == "checkpoint":
            self._append_log(f"[Checkpoint Saved] Epoch {evt.get('epoch', '?')} → {evt.get('path', '')}")
        elif etype == "sample":
            sample_path = str(evt.get("path", ""))
            epoch_val = evt.get("epoch", "?")
            prompt_txt = str(evt.get("prompt", ""))
            self._append_log(f"[Sample Preview] Epoch {epoch_val} → {sample_path}")
            if sample_path:
                self.add_preview_thumbnail(Path(sample_path), epoch_label=f"Epoch {epoch_val}", prompt=prompt_txt)
        elif etype == "completed":
            self._received_terminal_event = True
            out_dir = evt.get("output_dir", "")
            out_file = evt.get("output_file", "")
            dry = bool(evt.get("dry_run", False))
            early = bool(evt.get("stopped_early_saved", False))
            if out_dir:
                self._last_output_dir = Path(out_dir)
                if (self._last_output_dir / "lab_notebook.html").is_file():
                    self.open_notebook_btn.setEnabled(True)
            self.progress_bar.setValue(100 if not early else self.progress_bar.value())
            self.progress_bar.setFormat("Stopped & Saved ✓" if early else "Completed — 100%")
            self.stage_card.set_metric(
                "Saved ✓" if early else "Done ✓",
                "Stopped early & saved!" if early else ("Practice run finished!" if dry else "LoRA adapter saved!"),
                PALETTE["success"],
            )
            self._append_log(f"[Completed] Saved to: {out_file or out_dir}")
            if out_file or out_dir:
                self.run_completed.emit(str(out_file or out_dir))
        elif etype == "cancelled":
            self._received_terminal_event = True
            msg = evt.get("message", "Training stopped by user.")
            self.stage_card.set_metric("Stopped", msg, PALETTE["warning"])
            self._append_log(f"[Stopped] {msg}")
        elif etype == "error":
            self._received_terminal_event = True
            msg = str(evt.get("message", "Unknown training error."))
            self.stage_card.set_metric("Error", "Check log below for details", PALETTE["danger"])
            self._append_log(f"[Error] {msg}")
            if "out of memory" in msg.lower() or "outofmemoryerror" in msg.lower():
                self._show_oom_teaching_banner()

    def _show_oom_teaching_banner(self) -> None:
        gpu_gb = self._cached_gpu.vram_total_gb if self._cached_gpu.available else None
        bd = self.oom_vram_bar.update_estimate(
            self.config.get_model_family(),
            self.config.get_preset(),
            use_4bit_qlora=self.config.use_4bit_qlora,
            gradient_checkpointing=self.config.gradient_checkpointing,
            rank=self.config.lora_rank,
            batch_size=self.config.batch_size,
            gpu_vram_gb=gpu_gb,
        )
        self.oom_teach_lbl.setText(
            f"<b>GPU ran out of memory (OOM) — here is why &amp; what to change on Step 3:</b> {bd.takeaway}"
        )
        self.oom_teach_card.setVisible(True)

    def _open_lab_notebook(self) -> None:
        if self._last_output_dir and (self._last_output_dir / "lab_notebook.html").is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str((self._last_output_dir / "lab_notebook.html").resolve())))

    def _on_process_error(self, proc: QProcess, err) -> None:
        """Handle worker launch/runtime failures cleanly without clobbering already-completed runs."""
        if proc is not self._process:
            return
        # Drain any pending stdout first in case `completed` arrived right before teardown
        try:
            self._on_process_output(proc)
        except Exception:
            pass
        if self._stdout_buffer.strip():
            self._handle_line(self._stdout_buffer)
            self._stdout_buffer = ""

        # Ignore benign post-completion teardown crashes (e.g. Windows CUDA DLL exit 0xC0000005)
        if self._received_terminal_event and err == QProcess.ProcessError.Crashed:
            return

        self._process = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.stop_save_btn.setEnabled(False)
        self.dry_run_check.setEnabled(True)
        if err == QProcess.ProcessError.FailedToStart:
            self.stage_card.set_metric("Launch Error", "Worker failed to start", PALETTE["danger"])
            self._append_log(f"[Error] Could not launch worker process ({err}): {proc.errorString()}")
        else:
            self.stage_card.set_metric("Worker Crashed", "Training process exited unexpectedly", PALETTE["danger"])
            self._append_log(f"[Error] Worker process stopped unexpectedly ({err}): {proc.errorString()}")
        self.refresh_preflight()

    def _on_process_finished(self, proc: QProcess, exit_code: int, _exit_status) -> None:
        if proc is not self._process:
            return
        if self._stdout_buffer.strip():
            self._handle_line(self._stdout_buffer)
            self._stdout_buffer = ""

        self._process = None
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.stop_save_btn.setEnabled(False)
        self.dry_run_check.setEnabled(True)

        if exit_code != 0 and not self._received_terminal_event and self.stage_card.value_label.text() not in ("Error", "Stopped", "Done ✓", "Saved ✓"):
            self.stage_card.set_metric("Exited", f"Process exited with code {exit_code}", PALETTE["danger"])

        self.refresh_preflight()

    def _clear_preview_gallery(self) -> None:
        while self.preview_strip_layout.count():
            child = self.preview_strip_layout.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()
        self.preview_strip_layout.addStretch()
        self._preview_count = 0
        self.preview_gallery_hdr.setText("Live Checkpoint Previews (0)")
        self.preview_gallery_card.setVisible(False)

    def add_preview_thumbnail(self, img_path: Path, epoch_label: str = "", prompt: str = "") -> None:
        """Render a checkpoint preview image live in the Step 4 gallery strip."""
        if not img_path.is_file():
            return
        reader = QImageReader(str(img_path))
        reader.setAutoTransform(True)
        sz = reader.size()
        if sz.isValid() and sz.width() > 0 and sz.height() > 0:
            reader.setScaledSize(sz.scaled(QSize(76, 76), Qt.AspectRatioMode.KeepAspectRatio))
        img = reader.read()
        if img.isNull():
            return

        tile = QFrame()
        tile.setObjectName("SubCard")
        t_lay = QVBoxLayout(tile)
        t_lay.setContentsMargins(6, 5, 6, 5)
        t_lay.setSpacing(3)

        img_btn = QPushButton()
        img_btn.setFlat(True)
        img_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        img_btn.setFixedSize(62, 62)
        img_btn.setIcon(QPixmap.fromImage(img))
        img_btn.setIconSize(QSize(58, 58))
        tip = f"{epoch_label}\n{prompt}\nClick to open full-size: {img_path.name}" if prompt else f"{epoch_label} — Click to open {img_path.name}"
        img_btn.setToolTip(tip)
        img_btn.setStyleSheet(
            f"QPushButton {{ background: {PALETTE['bg_canvas']}; border: 1px solid {PALETTE['border']}; border-radius: 6px; padding: 0px; }}"
            f"QPushButton:hover {{ border-color: {PALETTE['accent']}; }}"
        )
        img_btn.clicked.connect(lambda _c=False, p=img_path: QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.resolve()))))
        t_lay.addWidget(img_btn, 0, Qt.AlignmentFlag.AlignCenter)

        cap = QLabel(epoch_label or img_path.stem)
        cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
        cap.setStyleSheet(f"font-size: 11px; font-weight: 600; color: {PALETTE['accent_soft']}; background: transparent;")
        t_lay.addWidget(cap)

        insert_pos = max(0, self.preview_strip_layout.count() - 1)
        self.preview_strip_layout.insertWidget(insert_pos, tile)
        self._preview_count += 1
        self.preview_gallery_hdr.setText(f"Live Checkpoint Previews ({self._preview_count})")
        self.preview_gallery_card.setVisible(True)

    def _open_output_folder(self) -> None:
        target = self._last_output_dir or self.config.project_output_path()
        if not target.exists():
            target = Path(self.config.output_dir or Path.home())
        target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target.resolve())))

    def shutdown(self) -> None:
        self._gpu_timer.stop()
        self._preflight_debounce.stop()
        if self.is_running() and self._process is not None:
            proc = self._process
            self.stop_training()
            proc.waitForFinished(3000)
            if proc.state() != QProcess.ProcessState.NotRunning:
                proc.kill()
