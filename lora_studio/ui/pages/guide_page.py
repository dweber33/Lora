"""Learn & Setup page: Multi-modal hardware/ML checker, 1-click installer, and LoRA Field Guide."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QProcess, Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.concept_library import list_concepts
from lora_studio.core.dependencies import CUDA_TORCH_INDEX_URL, ML_CORE_PACKAGES, TORCH_PACKAGES
from lora_studio.core.system_info import inspect_environment
from lora_studio.ui.edu_widgets import ConceptCard, DepthSwitchBar
from lora_studio.ui.mic_guide_dialog import MicGuideDialog
from lora_studio.ui.theme import PALETTE


GLOSSARY_CARDS = [
    (
        "Image vs Text (LLM) vs Voice LoRAs — What's Different?",
        "All three use the same core LoRA math (freezing a huge pretrained model and training tiny adapter layers), "
        "but each uses its own dataset format and training objective:\n"
        "• Images (SD 1.5, SDXL, Flux): 10–30 photos + .txt captions → .safetensors for ComfyUI / A1111 / Forge.\n"
        "• Text / LLMs (Qwen 2.5, Llama 3.2): JSONL/CSV Prompt → Response examples → PEFT adapter for Transformers / vLLM / Ollama.\n"
        "• Voice / Audio (VoxCPM2 48 kHz, Orpheus 3B 24 kHz, SpeechT5, Whisper): 3–15s clean .wav clips + exact transcripts → Voice LoRA adapter.",
    ),
    (
        "Tips for Image LoRAs (Trigger Words & Captions)",
        "Use 10–30 sharp, varied photos showing different angles, lighting, and backgrounds. Pick a unique Trigger Word "
        "(like 'ohwx_dog') and describe the background/lighting in each .txt caption so the AI learns your subject without "
        "gluing the background into your trigger word.",
    ),
    (
        "Tips for Text / LLM LoRAs (JSONL & 4-Bit QLoRA)",
        "Quality and consistency beat huge noisy files. Start with 50–500 clean Prompt → Ideal Response examples using "
        "Step 2's built-in editor. On 12–16 GB GPUs, 3B models train smoothly in bf16 while 7B models shine with 4-bit QLoRA.",
    ),
    (
        "Tips for Voice / Audio LoRAs (Clean Clips & Transcripts)",
        "Audio cleanliness is everything: record in a quiet room without echo or background music, slice recordings into "
        "short 3–12 second sentences (.wav), and make sure every .txt transcript (or metadata.csv row) matches every spoken word.",
    ),
    (
        "Reading Loss & Avoiding Overfitting",
        "Watch the live Loss curve trend downward steadily. If results barely reflect your dataset, try the Balanced preset "
        "or a few more epochs. If outputs look over-cooked, repetitive, or copy training examples verbatim, test an earlier "
        "saved checkpoint from your Output Folder or lower the Learning Rate.",
    ),
]


class GuidePage(QWidget):
    """Hardware & ML Dependency checker, 1-click installer, and 3-Depth Interactive Concepts Explorer."""

    environment_updated = Signal()
    concept_explored = Signal(str, int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._install_proc: Optional[QProcess] = None
        self._install_stage = 0
        self._learning_depth = "simple"
        self._active_category = "All"
        self._explored_ids: set[str] = set()
        self._concept_cards: list[ConceptCard] = []
        self._category_btns: dict[str, QPushButton] = {}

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

        title = QLabel("Learn & Environment Setup")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        subtitle = QLabel(
            "Check your GPU and multi-modal training packages (Image, Text, Voice), install the CUDA PyTorch engine "
            "in one click, or read the plain-English LoRA guide."
        )
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        env_card = QFrame()
        env_card.setObjectName("Card")
        env_layout = QVBoxLayout(env_card)
        env_layout.setContentsMargins(18, 16, 18, 16)
        env_layout.setSpacing(12)

        top_row = QHBoxLayout()
        env_title = QLabel("System & GPU Training Engine Status")
        env_title.setObjectName("SectionTitle")
        top_row.addWidget(env_title, 1)

        refresh_btn = QPushButton("Re-Check System")
        refresh_btn.setObjectName("SecondaryButton")
        refresh_btn.clicked.connect(self.refresh_status)
        top_row.addWidget(refresh_btn)

        self.mic_guide_btn = QPushButton("🎙 Mic & Recording Guide")
        self.mic_guide_btn.setObjectName("SecondaryButton")
        self.mic_guide_btn.setToolTip(
            "Inspect your microphone's true hardware sample rate (16 kHz Bluetooth vs. 48 kHz wired USB) and read plain-English recording tips."
        )
        self.mic_guide_btn.clicked.connect(self._open_mic_guide)
        top_row.addWidget(self.mic_guide_btn)

        self.install_btn = QPushButton("Install / Update GPU Training Engine")
        self.install_btn.setObjectName("PrimaryButton")
        self.install_btn.clicked.connect(self._start_engine_install)
        top_row.addWidget(self.install_btn)
        env_layout.addLayout(top_row)

        self.hw_summary = QLabel()
        self.hw_summary.setWordWrap(True)
        self.hw_summary.setStyleSheet("font-size: 13px; color: #E2E8F0; background: transparent;")
        env_layout.addWidget(self.hw_summary)

        self.pkg_grid = QGridLayout()
        self.pkg_grid.setHorizontalSpacing(16)
        self.pkg_grid.setVerticalSpacing(6)
        env_layout.addLayout(self.pkg_grid)

        self.install_log = QPlainTextEdit()
        self.install_log.setReadOnly(True)
        self.install_log.setMaximumHeight(150)
        self.install_log.setVisible(False)
        self.install_log.setStyleSheet("font-family: Consolas, 'Cascadia Mono', monospace; font-size: 11px;")
        env_layout.addWidget(self.install_log)

        layout.addWidget(env_card)

        # Interactive 3-Depth Concepts Explorer (reads directly from concepts.yaml)
        concepts_all = list_concepts()
        self._total_concepts = len(concepts_all)

        exp_hdr_row = QHBoxLayout()
        guide_heading = QLabel("Interactive LoRA Concepts Library (3 Depths)")
        guide_heading.setObjectName("SectionTitle")
        exp_hdr_row.addWidget(guide_heading)

        self.progress_pill = QLabel(f"0 of {self._total_concepts} concepts explored")
        self.progress_pill.setStyleSheet(
            f"background-color: #1D3557; color: {PALETTE['accent_soft']}; border: 1px solid #3B82F6; "
            "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
        )
        exp_hdr_row.addWidget(self.progress_pill)
        exp_hdr_row.addStretch()

        self.guide_depth_switch = DepthSwitchBar(self._learning_depth)
        self.guide_depth_switch.depth_changed.connect(self.set_learning_depth)
        exp_hdr_row.addWidget(self.guide_depth_switch)
        layout.addLayout(exp_hdr_row)

        # Category filter chips
        cat_row = QHBoxLayout()
        cat_row.setSpacing(6)
        categories = ["All"] + sorted({c.category for c in concepts_all})
        for cat in categories:
            cbtn = QPushButton(cat)
            cbtn.setObjectName("FilterChip")
            cbtn.setCheckable(True)
            cbtn.setChecked(cat == "All")
            cbtn.setCursor(Qt.CursorShape.PointingHandCursor)
            cbtn.clicked.connect(lambda _chk=False, k=cat: self._set_category_filter(k))
            self._category_btns[cat] = cbtn
            cat_row.addWidget(cbtn)
        cat_row.addStretch()
        layout.addLayout(cat_row)

        for concept in concepts_all:
            card = ConceptCard(concept, initial_depth=self._learning_depth)
            card.explored.connect(self._on_card_explored)
            self._concept_cards.append(card)
            layout.addWidget(card)

        layout.addStretch()
        self.refresh_status()

    def _set_category_filter(self, category: str) -> None:
        self._active_category = category
        for cat, btn in self._category_btns.items():
            btn.blockSignals(True)
            btn.setChecked(cat == category)
            btn.blockSignals(False)
        for card in self._concept_cards:
            card.setVisible(category == "All" or card.concept.category == category)

    def _on_card_explored(self, concept_id: str) -> None:
        self._explored_ids.add(concept_id)
        self.set_explored_progress(len(self._explored_ids), self._total_concepts)
        self.concept_explored.emit(concept_id, self._total_concepts)

    def set_explored_ids(self, ids: list[str]) -> None:
        self._explored_ids = set(ids)
        self.set_explored_progress(len(self._explored_ids), self._total_concepts)

    def set_explored_progress(self, count: int, total: int) -> None:
        self.progress_pill.setText(f"{count} of {max(1, total)} concepts explored")

    def set_learning_depth(self, depth: str) -> None:
        self._learning_depth = depth
        self.guide_depth_switch.set_depth(depth, emit_signal=False)
        for card in self._concept_cards:
            card.set_depth(depth)

    def _open_mic_guide(self) -> None:
        dlg = MicGuideDialog(parent=self)
        dlg.exec()

    def refresh_status(self) -> None:
        env = inspect_environment()
        gpu_text = (
            f"<b>{env.gpu.name}</b> ({env.gpu.vram_total_gb:.1f} GB VRAM, Driver {env.gpu.driver_version})"
            if env.gpu.available
            else "<b>No NVIDIA GPU detected</b>"
        )
        engine_badge = (
            "<span style='color:#10B981; font-weight:700;'>● Training Engine Ready (Image, Text & Voice)</span>"
            if env.ml_packages_installed
            else "<span style='color:#F59E0B; font-weight:700;'>▲ Training Engine Not Installed Yet (click Install above)</span>"
        )
        self.hw_summary.setText(
            f"GPU: {gpu_text}<br/>"
            f"System: {env.os_name} • Python {env.python_version} • "
            f"{env.ram_total_gb:.0f} GB RAM • {env.disk_free_gb:.1f} GB Disk Free<br/>"
            f"Status: {engine_badge}"
        )

        while self.pkg_grid.count():
            child = self.pkg_grid.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        optional_pkgs = {"soundfile", "torchaudio", "speechbrain"}
        for idx, (pkg, ver) in enumerate(env.packages.items()):
            row = idx // 3
            col = idx % 3
            if ver:
                color = PALETTE["success"]
                status_txt = f"v{ver}"
            elif pkg == "speechbrain":
                color = PALETTE["text_muted"]
                status_txt = "Needed for SpeechT5 voice"
            elif pkg in optional_pkgs:
                color = PALETTE["text_muted"]
                status_txt = "Optional"
            elif pkg == "bitsandbytes":
                color = PALETTE["text_muted"]
                status_txt = "Needed for 4-bit QLoRA/Flux"
            else:
                color = PALETTE["warning"]
                status_txt = "Not installed"
            lbl = QLabel(f"<span style='color:{color};'>●</span> <b>{pkg}</b>: {status_txt}")
            lbl.setStyleSheet("font-size: 12px; background: transparent;")
            self.pkg_grid.addWidget(lbl, row, col)

    def _start_engine_install(self) -> None:
        if self._install_proc is not None and self._install_proc.state() != QProcess.ProcessState.NotRunning:
            return

        self.install_btn.setEnabled(False)
        self.install_log.setVisible(True)
        self.install_log.clear()
        self._install_stage = 1
        self.install_log.appendPlainText(
            "[Setup] Step 1/2: Installing PyTorch, TorchVision, and TorchAudio with NVIDIA CUDA (cu130)..."
        )

        self._install_proc = QProcess(self)
        self._install_proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._install_proc.readyReadStandardOutput.connect(self._on_install_output)
        self._install_proc.finished.connect(self._on_install_finished)

        self._install_proc.start(
            sys.executable,
            ["-m", "pip", "install", *TORCH_PACKAGES, "--index-url", CUDA_TORCH_INDEX_URL],
        )

    def _on_install_output(self) -> None:
        if not self._install_proc:
            return
        text = bytes(self._install_proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        if text:
            self.install_log.appendPlainText(text.rstrip())

    def _on_install_finished(self, exit_code: int, _status) -> None:
        if self._install_stage == 1:
            if exit_code != 0:
                self.install_log.appendPlainText(
                    "[Setup] CUDA cu130 wheel unavailable on this Python; trying standard PyTorch..."
                )
                self._install_stage = 15
                self._install_proc.start(sys.executable, ["-m", "pip", "install", *TORCH_PACKAGES])
                return
            self._start_stage_two()
            return

        if self._install_stage == 15:
            self._start_stage_two()
            return

        self.install_btn.setEnabled(True)
        if exit_code == 0:
            self.install_log.appendPlainText("\n[Setup] All multi-modal training packages installed successfully!")
        else:
            self.install_log.appendPlainText(f"\n[Setup] Installer exited with code {exit_code}.")
        self.refresh_status()
        self.environment_updated.emit()

    def _start_stage_two(self) -> None:
        self._install_stage = 2
        self.install_log.appendPlainText(
            "\n[Setup] Step 2/2: Installing Diffusers, PEFT, Transformers, Accelerate, Safetensors, SoundFile, SciPy, and bitsandbytes..."
        )
        self._install_proc.start(sys.executable, ["-m", "pip", "install", *ML_CORE_PACKAGES])
