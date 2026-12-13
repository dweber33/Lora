"""Projects & Runs Stats Dashboard — resumable dataset sessions, run history, comparison & disk storage."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import QObject, QSize, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImageReader, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.config import TrainingConfig, default_output_dir
from lora_studio.core.dataset_builder import default_datasets_dir
from lora_studio.core.presets import Modality, get_modality_spec
from lora_studio.core.project_state import load_app_state
from lora_studio.core.project_tracker import (
    DashboardSnapshot,
    DatasetSessionRecord,
    SavedProjectRecord,
    TrainingRunRecord,
    delete_training_run,
    format_bytes,
    format_duration,
    format_timestamp_short,
    scan_dashboard_snapshot,
)
from lora_studio.ui.theme import PALETTE
from lora_studio.ui.widgets import BadgePill, MetricCard


class _DashboardScanWorker(QThread):
    """Scans outputs, dataset sessions, and Hugging Face cache off the UI thread."""

    finished_snapshot = Signal(object)  # DashboardSnapshot

    def __init__(
        self,
        output_roots: List[Path],
        dataset_roots: List[Path],
        hf_cache_dir: Optional[Path] = None,
        extra_project_files: Optional[List[Path]] = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._output_roots = output_roots
        self._dataset_roots = dataset_roots
        self._hf_cache_dir = hf_cache_dir
        self._extra_project_files = list(extra_project_files or [])

    def run(self) -> None:
        snap = scan_dashboard_snapshot(
            output_roots=self._output_roots,
            dataset_roots=self._dataset_roots,
            hf_cache_dir=self._hf_cache_dir,
            extra_project_files=self._extra_project_files,
        )
        self.finished_snapshot.emit(snap)


def _clear_layout(layout) -> None:
    while layout.count():
        child = layout.takeAt(0)
        if child.widget():
            w = child.widget()
            w.setParent(None)
            w.deleteLater()
        elif child.layout():
            _clear_layout(child.layout())


class ProjectsPage(QWidget):
    """Project-first landing hub leading with Your LoRAs visual cards, resumable sessions & run history."""

    new_project_requested = Signal()
    open_project_requested = Signal(str)         # project.json path
    resume_session_requested = Signal(str, str)  # modality_value, session_path
    load_config_requested = Signal(str)          # config.json path
    try_lora_requested = Signal(str)             # adapter / safetensors path
    export_lora_requested = Signal(str)          # adapter / safetensors path

    def __init__(
        self,
        config: TrainingConfig,
        *,
        extra_output_roots: Optional[List[Path]] = None,
        extra_dataset_roots: Optional[List[Path]] = None,
        hf_cache_override: Optional[Path] = None,
        app_state_path: Optional[Path] = None,
        include_recent_projects: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.config = config
        self._extra_output_roots: List[Path] = list(extra_output_roots or [])
        self._extra_dataset_roots: List[Path] = list(extra_dataset_roots or [])
        self._hf_cache_override: Optional[Path] = hf_cache_override
        self._app_state_path: Optional[Path] = app_state_path
        self._include_recent_projects: bool = bool(include_recent_projects)

        self._snapshot: DashboardSnapshot = DashboardSnapshot()
        self._filtered_runs: List[TrainingRunRecord] = []
        self._active_filter: str = "all"
        self._scan_worker: Optional[_DashboardScanWorker] = None
        self._retired_workers: List[_DashboardScanWorker] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        page_scroll = QScrollArea()
        page_scroll.setWidgetResizable(True)
        page_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        root.addWidget(page_scroll)

        page_inner = QWidget()
        page_scroll.setWidget(page_inner)
        layout = QVBoxLayout(page_inner)
        layout.setContentsMargins(24, 18, 24, 22)
        layout.setSpacing(12)

        # Top Title + Primary "+ New LoRA Project" CTA + Modality Filter Bar
        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(12)
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel("Your LoRA Projects")
        title.setObjectName("PageTitle")
        hdr_col.addWidget(title)

        sub = QLabel(
            "Open any LoRA to try, export, or retrain it — or resume a saved dataset recording session in 1 click."
        )
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        hdr_col.addWidget(sub)
        hdr_row.addLayout(hdr_col, 1)

        right_controls = QVBoxLayout()
        right_controls.setSpacing(6)

        cta_row = QHBoxLayout()
        cta_row.setSpacing(8)
        cta_row.addStretch()

        self.refresh_btn = QPushButton("↻ Refresh")
        self.refresh_btn.setObjectName("SecondaryButton")
        self.refresh_btn.clicked.connect(self.refresh_async)
        cta_row.addWidget(self.refresh_btn)

        self.new_project_btn = QPushButton("+ New LoRA Project")
        self.new_project_btn.setObjectName("PrimaryButton")
        self.new_project_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.new_project_btn.setToolTip("Start a clean new LoRA project on Step 1 (Project & Preset)")
        self.new_project_btn.clicked.connect(self.new_project_requested.emit)
        cta_row.addWidget(self.new_project_btn)
        right_controls.addLayout(cta_row)

        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        filter_row.addStretch()
        self._filter_buttons: Dict[str, QPushButton] = {}
        for key, lbl in (("all", "All"), ("image", "Image"), ("text", "Text"), ("voice", "Voice")):
            btn = QPushButton(lbl)
            btn.setObjectName("FilterChip")
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _c=False, k=key: self.set_modality_filter(k))
            self._filter_buttons[key] = btn
            filter_row.addWidget(btn)
        right_controls.addLayout(filter_row)

        hdr_row.addLayout(right_controls)
        layout.addLayout(hdr_row)

        # Hero Section: "Your LoRAs" Visual Card Gallery (sample thumbnail, trigger word, Try / Export / Retrain)
        loras_card = QFrame()
        loras_card.setObjectName("Card")
        loras_outer = QVBoxLayout(loras_card)
        loras_outer.setContentsMargins(14, 12, 14, 12)
        loras_outer.setSpacing(8)

        loras_hdr_row = QHBoxLayout()
        self.loras_hdr_lbl = QLabel("Your Projects & LoRAs (0)")
        self.loras_hdr_lbl.setObjectName("SectionTitle")
        loras_hdr_row.addWidget(self.loras_hdr_lbl, 1)
        loras_hint = QLabel("All saved projects (trained or in progress) — 1-click Open, Try, Export, or Retrain")
        loras_hint.setObjectName("MutedText")
        loras_hdr_row.addWidget(loras_hint)
        loras_outer.addLayout(loras_hdr_row)

        self.loras_grid = QGridLayout()
        self.loras_grid.setContentsMargins(0, 0, 0, 0)
        self.loras_grid.setSpacing(10)
        loras_outer.addLayout(self.loras_grid)
        layout.addWidget(loras_card)

        # Row 2: In-Progress Dataset Sessions Card
        sess_card = QFrame()
        sess_card.setObjectName("Card")
        sess_outer = QVBoxLayout(sess_card)
        sess_outer.setContentsMargins(14, 10, 14, 10)
        sess_outer.setSpacing(6)

        sess_hdr_row = QHBoxLayout()
        self.sessions_hdr_lbl = QLabel("In-Progress Dataset Sessions (0)")
        self.sessions_hdr_lbl.setObjectName("SectionTitle")
        sess_hdr_row.addWidget(self.sessions_hdr_lbl, 1)
        sess_hint = QLabel("Auto-saved from Step 2's Guided Dataset Builder")
        sess_hint.setObjectName("MutedText")
        sess_hdr_row.addWidget(sess_hint)
        sess_outer.addLayout(sess_hdr_row)

        self.sessions_layout = QVBoxLayout()
        self.sessions_layout.setContentsMargins(0, 0, 0, 0)
        self.sessions_layout.setSpacing(6)
        sess_outer.addLayout(self.sessions_layout)
        layout.addWidget(sess_card)

        # Row 3: Compact Workspace Summary Strip (secondary to Your LoRAs)
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(10)
        self.kpi_projects = MetricCard("PROJECTS & RUNS", "0 proj • 0 runs", "Scanning local folders…")
        self.kpi_adapters = MetricCard("TRAINED LORAS READY", "0 ready", ".safetensors & PEFT adapters")
        self.kpi_sessions = MetricCard("IN-PROGRESS SESSIONS", "0 saved", "Resumable drafts")
        self.kpi_storage = MetricCard("DISK STORAGE", "0 B", "Outputs • Datasets • HF Cache")
        for card in (self.kpi_projects, self.kpi_adapters, self.kpi_sessions, self.kpi_storage):
            kpi_row.addWidget(card, 1)
        layout.addLayout(kpi_row)

        # Row 4: Training Runs History Table + Side-by-Side Run Comparison
        splitter = QSplitter(Qt.Orientation.Vertical)
        splitter.setChildrenCollapsible(False)

        # Top panel: Training Runs & History table + Action buttons
        runs_card = QFrame()
        runs_card.setObjectName("Card")
        runs_col = QVBoxLayout(runs_card)
        runs_col.setContentsMargins(12, 10, 12, 10)
        runs_col.setSpacing(8)

        runs_hdr_row = QHBoxLayout()
        self.runs_hdr_lbl = QLabel("Training Runs & History (0)")
        self.runs_hdr_lbl.setObjectName("SectionTitle")
        runs_hdr_row.addWidget(self.runs_hdr_lbl, 1)
        self.scan_status_lbl = QLabel("")
        self.scan_status_lbl.setObjectName("MutedText")
        runs_hdr_row.addWidget(self.scan_status_lbl)
        runs_col.addLayout(runs_hdr_row)

        self.runs_table = QTableWidget(0, 10)
        self.runs_table.setMinimumHeight(140)
        self.runs_table.setHorizontalHeaderLabels(
            ["Project", "Mode", "Model & Preset", "Items", "Ep / Steps", "Final Loss", "Duration", "Ckpts", "Status", "Size • Date"]
        )
        self.runs_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.runs_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.runs_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.runs_table.verticalHeader().setVisible(False)
        self.runs_table.setAlternatingRowColors(False)
        self.runs_table.setStyleSheet(
            f"QTableWidget {{ background-color: {PALETTE['bg_canvas']}; border: 1px solid {PALETTE['border']}; border-radius: 8px; "
            f"gridline-color: {PALETTE['border_subtle']}; color: {PALETTE['text_secondary']}; font-size: 12px; }}"
            "QTableWidget::item { padding: 5px 8px; }"
            f"QTableWidget::item:selected {{ background-color: #1D3557; color: {PALETTE['text_primary']}; }}"
            f"QHeaderView::section {{ background-color: #111827; color: {PALETTE['text_muted']}; border: none; "
            f"border-bottom: 1px solid {PALETTE['border']}; padding: 6px; font-size: 11px; font-weight: 700; }}"
        )
        hh = self.runs_table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        hh.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hh.setMinimumSectionSize(54)
        self.runs_table.itemSelectionChanged.connect(self._on_run_selection_changed)
        runs_col.addWidget(self.runs_table, 1)

        # 1-Click Run Actions Bar
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.load_cfg_btn = QPushButton("Load Config into Studio")
        self.load_cfg_btn.setObjectName("PrimaryButton")
        self.load_cfg_btn.setEnabled(False)
        self.load_cfg_btn.clicked.connect(self._on_load_config_clicked)
        act_row.addWidget(self.load_cfg_btn)

        self.try_lora_btn = QPushButton("Try This LoRA →")
        self.try_lora_btn.setObjectName("SuccessButton")
        self.try_lora_btn.setEnabled(False)
        self.try_lora_btn.clicked.connect(self._on_try_lora_clicked)
        act_row.addWidget(self.try_lora_btn)

        self.export_run_btn = QPushButton("Export…")
        self.export_run_btn.setObjectName("SecondaryButton")
        self.export_run_btn.setEnabled(False)
        self.export_run_btn.clicked.connect(self._on_export_run_clicked)
        act_row.addWidget(self.export_run_btn)

        self.open_dir_btn = QPushButton("Open Folder")
        self.open_dir_btn.setObjectName("SecondaryButton")
        self.open_dir_btn.setEnabled(False)
        self.open_dir_btn.clicked.connect(self._on_open_folder_clicked)
        act_row.addWidget(self.open_dir_btn)

        act_row.addStretch()

        self.delete_run_btn = QPushButton("Move to Recycle Bin")
        self.delete_run_btn.setObjectName("DangerButton")
        self.delete_run_btn.setEnabled(False)
        self.delete_run_btn.clicked.connect(self._on_delete_run_clicked)
        act_row.addWidget(self.delete_run_btn)
        runs_col.addLayout(act_row)

        splitter.addWidget(runs_card)

        # Bottom panel: Side-by-Side Project Run Comparison
        cmp_card = QFrame()
        cmp_card.setObjectName("Card")
        cmp_outer = QVBoxLayout(cmp_card)
        cmp_outer.setContentsMargins(12, 10, 12, 10)
        cmp_outer.setSpacing(6)

        cmp_hdr_row = QHBoxLayout()
        self.cmp_hdr_lbl = QLabel("Side-by-Side Run Comparison")
        self.cmp_hdr_lbl.setObjectName("SectionTitle")
        cmp_hdr_row.addWidget(self.cmp_hdr_lbl)
        self.cmp_sub_lbl = QLabel("Select any run above to compare all runs in that project side-by-side.")
        self.cmp_sub_lbl.setObjectName("MutedText")
        cmp_hdr_row.addWidget(self.cmp_sub_lbl, 1, Qt.AlignmentFlag.AlignRight)
        cmp_outer.addLayout(cmp_hdr_row)

        self.compare_grid = QGridLayout()
        self.compare_grid.setContentsMargins(0, 0, 0, 0)
        self.compare_grid.setSpacing(10)
        cmp_outer.addLayout(self.compare_grid)

        splitter.addWidget(cmp_card)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

    # ------------------------------------------------------------------
    # SCANNING (ASYNC FOR UI + SYNC FOR TESTS)
    # ------------------------------------------------------------------
    def _collect_roots(self) -> tuple[List[Path], List[Path]]:
        out_roots = [Path(default_output_dir())]
        if self.config.output_dir:
            out_roots.append(Path(self.config.output_dir))
        out_roots.extend(self._extra_output_roots)

        ds_roots = [default_datasets_dir()]
        if self.config.dataset_dir:
            p = Path(self.config.dataset_dir)
            ds_roots.append(p if p.is_dir() else p.parent)
        ds_roots.extend(self._extra_dataset_roots)
        return out_roots, ds_roots

    def _collect_recent_project_files(self) -> List[Path]:
        if not self._include_recent_projects and self._app_state_path is None:
            return []
        state = load_app_state(self._app_state_path)
        return [Path(str(p)) for p in (state.get("recent_projects") or []) if str(p or "").strip()]

    def refresh_async(self) -> None:
        """Scan outputs, dataset sessions, and HF cache on a background QThread (never blocks UI)."""
        if self._scan_worker is not None and self._scan_worker.isRunning():
            return
        self.refresh_btn.setEnabled(False)
        self.scan_status_lbl.setText("Scanning folders in background…")
        out_roots, ds_roots = self._collect_roots()
        worker = _DashboardScanWorker(
            out_roots,
            ds_roots,
            hf_cache_dir=self._hf_cache_override,
            extra_project_files=self._collect_recent_project_files(),
            parent=self,
        )
        worker.finished_snapshot.connect(lambda snap, w=worker: self._on_scan_finished(w, snap))
        self._scan_worker = worker
        worker.start()

    def _on_scan_finished(self, worker: _DashboardScanWorker, snap: DashboardSnapshot) -> None:
        if worker in self._retired_workers:
            self._retired_workers.remove(worker)
        if worker is not self._scan_worker:
            worker.deleteLater()
            return
        self._scan_worker = None
        worker.deleteLater()
        self.refresh_btn.setEnabled(True)
        self.scan_status_lbl.setText("")
        self.apply_snapshot(snap)

    def refresh_sync(self) -> DashboardSnapshot:
        """Synchronous scan helper for automated tests (supersedes any older in-flight async scan)."""
        if self._scan_worker is not None and self._scan_worker.isRunning():
            self._retired_workers.append(self._scan_worker)
        self._scan_worker = None
        self.refresh_btn.setEnabled(True)
        self.scan_status_lbl.setText("")
        out_roots, ds_roots = self._collect_roots()
        snap = scan_dashboard_snapshot(
            output_roots=out_roots,
            dataset_roots=ds_roots,
            hf_cache_dir=self._hf_cache_override,
            extra_project_files=self._collect_recent_project_files(),
        )
        self.apply_snapshot(snap)
        return snap

    def apply_snapshot(self, snap: DashboardSnapshot) -> None:
        self._snapshot = snap
        self._update_kpis()
        self._render_your_loras_cards()
        self._render_sessions()
        self._render_runs_table()

    def set_modality_filter(self, filter_key: str) -> None:
        self._active_filter = filter_key
        for k, btn in self._filter_buttons.items():
            btn.setChecked(k == filter_key)
        self._render_your_loras_cards()
        self._render_sessions()
        self._render_runs_table()

    # ------------------------------------------------------------------
    # RENDERING
    # ------------------------------------------------------------------
    def _update_kpis(self) -> None:
        s = self._snapshot
        self.kpi_projects.set_metric(
            f"{s.total_projects} proj • {s.total_runs} runs",
            f"{s.real_gpu_runs} GPU  •  {s.dry_runs} Dry-Run",
            PALETTE["accent"],
        )
        self.kpi_adapters.set_metric(
            f"{s.ready_adapters_count} ready",
            ".safetensors & PEFT adapters",
            PALETTE["success"] if s.ready_adapters_count else "#94A3B8",
        )
        if s.sessions:
            top = s.sessions[0]
            sub_sess = f"{top.modality.title()}: {top.progress_label}"
        else:
            sub_sess = "No saved sessions yet"
        self.kpi_sessions.set_metric(
            f"{s.in_progress_sessions_count} saved",
            sub_sess,
            "#C4B5FD" if s.sessions else "#94A3B8",
        )
        st = s.storage
        self.kpi_storage.set_metric(
            format_bytes(st.total_bytes),
            f"Out {format_bytes(st.outputs_bytes)} • Data {format_bytes(st.datasets_bytes)} • HF({st.hf_cached_models_count}) {format_bytes(st.hf_cache_bytes)}",
            "#38BDF8",
        )

    def _render_your_loras_cards(self) -> None:
        """Render hero 'Your Projects & LoRAs' visual cards (includes BOTH trained LoRAs and untrained saved projects!)."""
        _clear_layout(self.loras_grid)
        visible_runs = [
            r for r in self._snapshot.runs
            if self._active_filter == "all" or r.modality == self._active_filter
        ]
        visible_projects = [
            p for p in self._snapshot.projects
            if self._active_filter == "all" or p.modality == self._active_filter
        ]

        # Build unified card descriptors: saved projects first (trained OR untrained!), plus any run-only legacy projects
        by_run_project: Dict[str, List[TrainingRunRecord]] = {}
        for r in visible_runs:
            by_run_project.setdefault(r.project_name, []).append(r)

        card_entries: List[tuple[Optional[SavedProjectRecord], List[TrainingRunRecord], str]] = []
        covered_run_projects: set[str] = set()
        for proj in visible_projects:
            matched: List[TrainingRunRecord] = []
            try:
                pdir_key = str(proj.project_dir.resolve()).lower()
            except OSError:
                pdir_key = str(proj.project_dir).lower()
            for r in visible_runs:
                try:
                    rpar_key = str(r.run_dir.parent.resolve()).lower()
                except OSError:
                    rpar_key = str(r.run_dir.parent).lower()
                if rpar_key == pdir_key or r.project_name == proj.project_name:
                    matched.append(r)
                    covered_run_projects.add(r.project_name)
            card_entries.append((proj, matched, proj.project_name))

        for pname, pruns in by_run_project.items():
            if pname not in covered_run_projects:
                card_entries.append((None, pruns, pname))

        self.loras_hdr_lbl.setText(f"Your Projects & LoRAs ({len(card_entries)})")
        if not card_entries:
            empty_card = QFrame()
            empty_card.setObjectName("SubCard")
            ec = QHBoxLayout(empty_card)
            ec.setContentsMargins(14, 12, 14, 12)
            ec.setSpacing(12)
            lbl = QLabel(
                "<b>No LoRA projects yet.</b><br/>"
                f"<span style='color:{PALETTE['text_muted']};'>Click '+ New LoRA Project' to name your first LoRA, "
                "build a guided dataset, and launch training.</span>"
            )
            lbl.setWordWrap(True)
            ec.addWidget(lbl, 1)
            btn = QPushButton("+ Start First LoRA →")
            btn.setObjectName("PrimaryButton")
            btn.clicked.connect(self.new_project_requested.emit)
            ec.addWidget(btn)
            self.loras_grid.addWidget(empty_card, 0, 0, 1, 3)
            return

        for idx, (proj, pruns, pname) in enumerate(card_entries[:9]):
            hero: Optional[TrainingRunRecord] = None
            if pruns:
                real_runs = [r for r in pruns if r.is_adapter_ready]
                pool = real_runs or pruns
                hero = min(
                    pool,
                    key=lambda r: (
                        0 if r.best_val_loss is not None else 1,
                        r.best_val_loss if r.best_val_loss is not None else (r.final_loss if r.final_loss is not None else 9999.0),
                    ),
                )
            mod_val = proj.modality if proj is not None else (hero.modality if hero is not None else Modality.IMAGE.value)
            model_badge = proj.model_short_name if proj is not None else (hero.model_short_name if hero is not None else "LoRA")
            try:
                accent = get_modality_spec(Modality(mod_val)).accent_hex
            except Exception:
                accent = PALETTE["accent"]

            card = QFrame()
            card.setObjectName("SubCard")
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(12, 10, 12, 10)
            c_lay.setSpacing(8)

            top_row = QHBoxLayout()
            top_row.setSpacing(10)

            thumb_lbl = QLabel()
            thumb_lbl.setFixedSize(56, 56)
            thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            loaded_thumb = False
            if hero is not None and hero.sample_images:
                reader = QImageReader(str(hero.sample_images[0]))
                reader.setAutoTransform(True)
                sz = reader.size()
                if sz.isValid() and sz.width() > 0 and sz.height() > 0:
                    reader.setScaledSize(sz.scaled(QSize(54, 54), Qt.AspectRatioMode.KeepAspectRatio))
                img = reader.read()
                if not img.isNull():
                    thumb_lbl.setPixmap(QPixmap.fromImage(img))
                    thumb_lbl.setStyleSheet(
                        f"border: 1px solid {PALETTE['border']}; border-radius: 7px; background: {PALETTE['bg_canvas']};"
                    )
                    loaded_thumb = True
            if not loaded_thumb:
                emblem = {"image": "IMG", "text": "LLM", "voice": "VOX"}.get(mod_val, "LORA")
                thumb_lbl.setText(emblem)
                thumb_lbl.setStyleSheet(
                    f"background-color: {PALETTE['bg_card']}; color: {accent}; border: 1px solid {accent}; "
                    "border-radius: 7px; font-size: 13px; font-weight: 700;"
                )
            top_row.addWidget(thumb_lbl)

            info_col = QVBoxLayout()
            info_col.setSpacing(2)
            name_row = QHBoxLayout()
            name_row.setSpacing(6)
            p_lbl = QLabel(pname)
            p_lbl.setStyleSheet(f"font-size: 13px; font-weight: 700; color: {PALETTE['text_primary']}; background: transparent;")
            name_row.addWidget(p_lbl, 1)
            name_row.addWidget(BadgePill(model_badge, accent))
            info_col.addLayout(name_row)

            if hero is not None:
                if mod_val == Modality.IMAGE.value and hero.trigger_word:
                    sub_line = f"Trigger: <b>{hero.trigger_word}</b>"
                elif mod_val == Modality.VOICE.value and hero.speaker_name:
                    sub_line = f"Voice: <b>{hero.speaker_name}</b> • {len(pruns)} run(s)"
                else:
                    sub_line = f"{hero.status} • {len(pruns)} run(s)"
                if hero.best_epoch is not None and hero.best_val_loss is not None:
                    loss_bit = f" • ★ Best Ep {hero.best_epoch} (val {hero.best_val_loss:.4f})"
                elif hero.best_epoch is not None and hero.final_loss is not None:
                    loss_bit = f" • ★ Best Ep {hero.best_epoch} ({hero.final_loss:.4f})"
                elif hero.final_loss is not None:
                    loss_bit = f" • Best {hero.final_loss:.4f}"
                else:
                    loss_bit = ""
                meta_txt = f"{sub_line}{loss_bit}"
            else:
                ds_dirs = proj.all_dataset_dirs() if proj is not None else []
                ds_bit = f"{len(ds_dirs)} dataset(s)" if ds_dirs else "No dataset yet"
                upd_bit = f" • Saved {format_timestamp_short(proj.updated_at)}" if (proj and proj.updated_at) else ""
                meta_txt = f"Draft (0 runs) • {ds_bit}{upd_bit}"

            meta_lbl = QLabel(meta_txt)
            meta_lbl.setWordWrap(True)
            meta_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_muted']}; background: transparent;")
            info_col.addWidget(meta_lbl)
            top_row.addLayout(info_col, 1)
            c_lay.addLayout(top_row)

            btn_row = QHBoxLayout()
            btn_row.setSpacing(6)

            if proj is not None:
                open_b = QPushButton("Open Project")
                open_b.setObjectName("CompactAction")
                open_b.setCursor(Qt.CursorShape.PointingHandCursor)
                open_b.clicked.connect(lambda _c=False, pf=str(proj.project_file): self.open_project_requested.emit(pf))
                btn_row.addWidget(open_b)

            if hero is not None:
                target_path = str(hero.output_file if (hero.output_file and hero.output_file.exists()) else hero.run_dir)
                try_b = QPushButton("Try →")
                try_b.setObjectName("CompactSuccess")
                try_b.setCursor(Qt.CursorShape.PointingHandCursor)
                try_b.clicked.connect(lambda _c=False, tp=target_path: self.try_lora_requested.emit(tp))
                btn_row.addWidget(try_b)

                exp_b = QPushButton("Export…")
                exp_b.setObjectName("CompactSecondary")
                exp_b.setCursor(Qt.CursorShape.PointingHandCursor)
                exp_b.clicked.connect(lambda _c=False, tp=target_path: self.export_lora_requested.emit(tp))
                btn_row.addWidget(exp_b)

                if proj is None:
                    retrain_b = QPushButton("Retrain")
                    retrain_b.setObjectName("CompactAction")
                    retrain_b.setCursor(Qt.CursorShape.PointingHandCursor)
                    has_cfg = bool(hero.config_path and hero.config_path.is_file())
                    retrain_b.setEnabled(has_cfg)
                    if has_cfg:
                        retrain_b.clicked.connect(lambda _c=False, cp=str(hero.config_path): self.load_config_requested.emit(cp))
                    btn_row.addWidget(retrain_b)

            btn_row.addStretch()
            c_lay.addLayout(btn_row)

            self.loras_grid.addWidget(card, idx // 3, idx % 3)

    def _render_sessions(self) -> None:
        _clear_layout(self.sessions_layout)
        visible = [
            sess
            for sess in self._snapshot.sessions
            if self._active_filter == "all" or sess.modality == self._active_filter
        ]
        self.sessions_hdr_lbl.setText(f"In-Progress Dataset Sessions ({len(visible)})")

        if not visible:
            empty = QLabel(
                "No saved builder sessions matching this filter. Click '+ New LoRA Project' above or open Step 2 → Guided Dataset Builder to auto-save Voice, Image, or Text progress."
            )
            empty.setWordWrap(True)
            empty.setObjectName("MutedText")
            self.sessions_layout.addWidget(empty)
            return

        for sess in visible:
            row_frame = QFrame()
            row_frame.setStyleSheet(
                "QFrame { background-color: #0B1120; border: 1px solid #26344C; border-radius: 8px; }"
            )
            r_lay = QHBoxLayout(row_frame)
            r_lay.setContentsMargins(10, 7, 10, 7)
            r_lay.setSpacing(10)

            try:
                accent = get_modality_spec(Modality(sess.modality)).accent_hex
            except Exception:
                accent = "#3B82F6"

            badge = QLabel(sess.modality.upper())
            badge.setFixedWidth(54)
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setStyleSheet(
                f"background-color: rgba(30, 41, 59, 190); color: {accent}; border: 1px solid {accent}; "
                "border-radius: 6px; padding: 2px 6px; font-size: 10px; font-weight: 700;"
            )
            r_lay.addWidget(badge)

            title_lbl = QLabel(sess.title)
            title_lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #F8FAFC; border: none; background: transparent;")
            title_lbl.setMinimumWidth(140)
            r_lay.addWidget(title_lbl, 2)

            pbar = QProgressBar()
            pbar.setRange(0, 100)
            pbar.setValue(sess.percent)
            pbar.setFormat(sess.progress_label)
            pbar.setFixedHeight(20)
            pbar.setMinimumWidth(180)
            r_lay.addWidget(pbar, 3)

            upd_lbl = QLabel(format_timestamp_short(sess.updated_at))
            upd_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; border: none; background: transparent;")
            upd_lbl.setFixedWidth(108)
            r_lay.addWidget(upd_lbl)

            resume_btn = QPushButton("Resume in Builder →")
            resume_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            resume_btn.setStyleSheet(
                "QPushButton { background-color: #2563EB; color: #FFFFFF; border: 1px solid #3B82F6; "
                "border-radius: 7px; padding: 5px 12px; font-size: 12px; font-weight: 700; }"
                "QPushButton:hover { background-color: #1D4ED8; }"
            )
            resume_btn.clicked.connect(
                lambda _c=False, m=sess.modality, p=str(sess.session_path): self.resume_session_requested.emit(m, p)
            )
            r_lay.addWidget(resume_btn)
            self.sessions_layout.addWidget(row_frame)

        self.sessions_layout.addStretch()

    def _render_runs_table(self) -> None:
        visible = [
            r
            for r in self._snapshot.runs
            if self._active_filter == "all" or r.modality == self._active_filter
        ]
        # Group visually by project name (newest project first, runs within project newest first)
        proj_order: Dict[str, int] = {}
        for r in visible:
            if r.project_name not in proj_order:
                proj_order[r.project_name] = len(proj_order)
        visible.sort(key=lambda r: (proj_order[r.project_name], r.timestamp), reverse=False)
        # Keep runs newest-first inside each project group
        grouped: List[TrainingRunRecord] = []
        for pname in sorted(proj_order.keys(), key=lambda k: proj_order[k]):
            p_runs = [r for r in visible if r.project_name == pname]
            p_runs.sort(key=lambda r: r.timestamp, reverse=True)
            grouped.extend(p_runs)

        self._filtered_runs = grouped
        self.runs_hdr_lbl.setText(f"Training Runs & History ({len(grouped)})")
        best_by_proj = self._snapshot.best_loss_by_project()

        self.runs_table.setRowCount(len(grouped))
        for row_idx, run in enumerate(grouped):
            is_best = (
                run.final_loss is not None
                and run.project_name in best_by_proj
                and abs(run.final_loss - best_by_proj[run.project_name]) < 1e-7
            )
            loss_str = (
                f"★ {run.final_loss:.4f}" if (run.final_loss is not None and is_best)
                else f"{run.final_loss:.4f}" if run.final_loss is not None
                else "—"
            )
            vals = [
                run.project_name,
                run.modality.title(),
                f"{run.model_short_name} ({run.preset_label})",
                str(run.items) if run.items else "—",
                f"{run.epochs}ep / {run.total_steps}st",
                loss_str,
                format_duration(run.elapsed_seconds),
                str(run.checkpoint_count),
                run.status,
                f"{format_bytes(run.size_bytes)} • {format_timestamp_short(run.timestamp)}",
            ]
            for col_idx, txt in enumerate(vals):
                item = QTableWidgetItem(txt)
                if col_idx == 5 and is_best:
                    item.setForeground(QColor("#6EE7B7"))
                elif col_idx == 8:
                    if run.status == "Completed":
                        item.setForeground(QColor("#6EE7B7"))
                    elif run.status == "Stopped & Saved":
                        item.setForeground(QColor("#FDE68A"))
                    else:
                        item.setForeground(QColor("#94A3B8"))
                self.runs_table.setItem(row_idx, col_idx, item)

        if grouped:
            self.runs_table.selectRow(0)
            self._update_selected_run_panels(grouped[0])
        else:
            self._update_selected_run_panels(None)

    def selected_run(self) -> Optional[TrainingRunRecord]:
        row = self.runs_table.currentRow()
        if 0 <= row < len(self._filtered_runs):
            return self._filtered_runs[row]
        return None

    def _on_run_selection_changed(self) -> None:
        self._update_selected_run_panels(self.selected_run())

    def _update_selected_run_panels(self, run: Optional[TrainingRunRecord]) -> None:
        has_run = run is not None
        self.load_cfg_btn.setEnabled(bool(run and run.config_path and run.config_path.is_file()))
        self.try_lora_btn.setEnabled(has_run)
        self.export_run_btn.setEnabled(has_run)
        self.open_dir_btn.setEnabled(has_run)
        self.delete_run_btn.setEnabled(has_run)

        _clear_layout(self.compare_grid)
        if run is None:
            self.cmp_hdr_lbl.setText("Side-by-Side Run Comparison & Quick Resume")
            self.cmp_sub_lbl.setText("Select any training run above to compare runs in that project side-by-side.")
            empty_card = QFrame()
            empty_card.setStyleSheet(
                "QFrame { background-color: #0B1120; border: 1px dashed #334155; border-radius: 10px; }"
            )
            ec_lay = QHBoxLayout(empty_card)
            ec_lay.setContentsMargins(16, 14, 16, 14)
            ec_lay.setSpacing(12)
            ec_txt = QLabel(
                "<b>Ready to train a LoRA?</b><br/>"
                "<span style='color:#94A3B8;'>Click '+ New LoRA Project' to name your project, pick Image, Text, or Voice, "
                "and build a dataset step-by-step.</span>"
            )
            ec_txt.setWordWrap(True)
            ec_txt.setStyleSheet("font-size: 12px; color: #E2E8F0; border: none; background: transparent;")
            ec_lay.addWidget(ec_txt, 1)

            ec_btn = QPushButton("+ New LoRA Project →")
            ec_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            ec_btn.setStyleSheet(
                "QPushButton { background-color: #2563EB; color: #FFFFFF; border: 1px solid #60A5FA; "
                "border-radius: 7px; padding: 7px 14px; font-size: 12px; font-weight: 700; }"
                "QPushButton:hover { background-color: #1D4ED8; }"
            )
            ec_btn.clicked.connect(self.new_project_requested.emit)
            ec_lay.addWidget(ec_btn)
            self.compare_grid.addWidget(empty_card, 0, 0, 1, 3)
            return

        project_runs = self._snapshot.runs_for_project(run.project_name)
        best_loss = self._snapshot.best_loss_by_project().get(run.project_name)
        self.cmp_hdr_lbl.setText(f"Run Comparison — {run.project_name} ({len(project_runs)} run(s))")
        if len(project_runs) > 1:
            self.cmp_sub_lbl.setText(
                "Compare Rank, Learning Rate, Epochs, Final Loss, and sample previews across runs to pick your best LoRA."
            )
        else:
            self.cmp_sub_lbl.setText(
                "Run another experiment with the same LoRA Name to compare hyperparameters, loss, and sample previews side-by-side."
            )

        for idx, prun in enumerate(project_runs[:6]):
            is_best = (
                prun.final_loss is not None
                and best_loss is not None
                and abs(prun.final_loss - best_loss) < 1e-7
                and len(project_runs) > 1
            )
            is_selected = prun.run_dir == run.run_dir
            border = "#10B981" if is_best else ("#3B82F6" if is_selected else "#26344C")

            card = QFrame()
            card.setStyleSheet(
                f"QFrame {{ background-color: #0B1120; border: 1px solid {border}; border-radius: 9px; }}"
            )
            c_lay = QVBoxLayout(card)
            c_lay.setContentsMargins(10, 8, 10, 8)
            c_lay.setSpacing(5)

            top_r = QHBoxLayout()
            name_lbl = QLabel(prun.run_name)
            name_lbl.setStyleSheet("font-size: 11px; font-weight: 700; color: #F8FAFC; border: none; background: transparent;")
            top_r.addWidget(name_lbl, 1)

            if is_best:
                best_pill = QLabel("★ Best Loss")
                best_pill.setStyleSheet(
                    "background-color: rgba(16, 185, 129, 50); color: #6EE7B7; border: 1px solid #10B981; "
                    "border-radius: 7px; padding: 1px 6px; font-size: 10px; font-weight: 700;"
                )
                top_r.addWidget(best_pill)
            c_lay.addLayout(top_r)

            loss_txt = f"{prun.final_loss:.4f}" if prun.final_loss is not None else "—"
            best_txt = f"{prun.best_loss:.4f}" if prun.best_loss is not None else "—"

            body_row = QHBoxLayout()
            body_row.setSpacing(10)

            metrics_lbl = QLabel(
                f"<b>{prun.model_short_name}</b> • {prun.status} • {format_duration(prun.elapsed_seconds)}<br/>"
                f"Rank <b>{prun.lora_rank}</b> (α {prun.lora_alpha}) • LR <b>{prun.learning_rate:.1e}</b> • <b>{prun.epochs}ep</b> ({prun.total_steps}st)<br/>"
                f"Final Loss: <b style='color:#6EE7B7;'>{loss_txt}</b> • Best: <b>{best_txt}</b>"
            )
            metrics_lbl.setWordWrap(True)
            metrics_lbl.setMinimumHeight(54)
            metrics_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1; border: none; background: transparent;")
            body_row.addWidget(metrics_lbl, 1)

            if prun.sample_images:
                thumb_row = QHBoxLayout()
                thumb_row.setSpacing(5)
                for img_path in prun.sample_images[:2]:
                    reader = QImageReader(str(img_path))
                    reader.setAutoTransform(True)
                    sz = reader.size()
                    if sz.isValid() and sz.width() > 0 and sz.height() > 0:
                        reader.setScaledSize(sz.scaled(QSize(52, 52), Qt.AspectRatioMode.KeepAspectRatio))
                    img = reader.read()
                    if not img.isNull():
                        tlbl = QLabel()
                        tlbl.setPixmap(QPixmap.fromImage(img))
                        tlbl.setFixedSize(54, 54)
                        tlbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                        tlbl.setToolTip(img_path.name)
                        tlbl.setStyleSheet("border: 1px solid #334155; border-radius: 5px; background: #020617;")
                        thumb_row.addWidget(tlbl)
                body_row.addLayout(thumb_row)
            c_lay.addLayout(body_row)

            # 1-Click Resume / Edit & Try LoRA actions right on each run card
            card_acts = QHBoxLayout()
            card_acts.setSpacing(6)

            resume_run_btn = QPushButton("Resume / Edit")
            resume_run_btn.setObjectName("CompactAction")
            resume_run_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            has_cfg = bool(prun.config_path and prun.config_path.is_file())
            resume_run_btn.setEnabled(has_cfg)
            if has_cfg:
                resume_run_btn.clicked.connect(
                    lambda _c=False, cp=str(prun.config_path): self.load_config_requested.emit(cp)
                )
            card_acts.addWidget(resume_run_btn)

            try_card_btn = QPushButton("Try LoRA →")
            try_card_btn.setObjectName("CompactSuccess")
            try_card_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            target_path = str(prun.output_file if (prun.output_file and prun.output_file.exists()) else prun.run_dir)
            try_card_btn.clicked.connect(
                lambda _c=False, tp=target_path: self.try_lora_requested.emit(tp)
            )
            card_acts.addWidget(try_card_btn)
            card_acts.addStretch()
            c_lay.addLayout(card_acts)

            c_lay.addStretch()
            self.compare_grid.addWidget(card, idx // 3, idx % 3)

    # ------------------------------------------------------------------
    # 1-CLICK RUN ACTIONS
    # ------------------------------------------------------------------
    def _on_load_config_clicked(self) -> None:
        run = self.selected_run()
        if run and run.config_path and run.config_path.is_file():
            self.load_config_requested.emit(str(run.config_path))

    def _on_try_lora_clicked(self) -> None:
        run = self.selected_run()
        if run is None:
            return
        target = run.output_file if (run.output_file and run.output_file.exists()) else run.run_dir
        self.try_lora_requested.emit(str(target))

    def _on_export_run_clicked(self) -> None:
        run = self.selected_run()
        if run is None:
            return
        target = run.output_file if (run.output_file and run.output_file.exists()) else run.run_dir
        self.export_lora_requested.emit(str(target))

    def _on_open_folder_clicked(self) -> None:
        run = self.selected_run()
        if run and run.run_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(run.run_dir.resolve())))

    def _on_delete_run_clicked(self) -> None:
        run = self.selected_run()
        if run is None:
            return
        reply = QMessageBox.question(
            self,
            "Move Run to Recycle Bin?",
            f"Move this training run folder to the Recycle Bin?\n{run.run_dir}\n\n"
            f"Size: {format_bytes(run.size_bytes)} • Project: {run.project_name}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        if delete_training_run(run.run_dir):
            self.refresh_async()

    def shutdown(self) -> None:
        workers = list(self._retired_workers)
        if self._scan_worker is not None:
            workers.append(self._scan_worker)
        for w in workers:
            if w.isRunning():
                w.wait(2000)
        self._retired_workers.clear()
