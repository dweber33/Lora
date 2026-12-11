"""Learn & Setup page: Hardware/ML readiness checker, 1-click engine installer, and LoRA Field Guide."""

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

from lora_studio.core.system_info import inspect_environment
from lora_studio.ui.theme import PALETTE


GLOSSARY_CARDS = [
    (
        "What is a LoRA?",
        "A LoRA (Low-Rank Adaptation) is a lightweight add-on file (typically 15–150 MB) that teaches a "
        "large image model a new face, object, character, or art style — without retraining the entire multi-gigabyte model.",
    ),
    (
        "How many photos do I need?",
        "Start with 10 to 30 sharp, varied photos. Show your subject from different angles, lighting, and backgrounds. "
        "Avoid blurry screenshots, watermarks, or repeating the exact same pose over and over.",
    ),
    (
        "What is a Trigger Word & why write Captions?",
        "A Trigger Word (like 'ohwx_cat' or 'sks_style') is the secret keyword you type in prompts to activate your LoRA. "
        "Captions (.txt files matching each photo) describe everything else in the image — lighting, clothes, background — "
        "so the AI learns ONLY your subject instead of gluing the background into your trigger word.",
    ),
    (
        "Understanding Loss, Overfitting & Underfitting",
        "During training, the Loss curve should gradually trend downward. If your finished LoRA barely looks like your subject, "
        "it's underfit (try more epochs or Balanced preset). If generated images copy your training photos or look overly contrasty, "
        "it's overfit — try an earlier saved checkpoint or lower the Learning Rate.",
    ),
    (
        "How do I use my finished .safetensors LoRA?",
        "Copy the .safetensors file from your Output Folder into:\n"
        "• ComfyUI → ComfyUI/models/loras/ (add a 'Load LoRA' node)\n"
        "• Automatic1111 / Forge → models/Lora/ (type <lora:your_name:0.8> + your trigger word)\n"
        "Start with LoRA strength 0.7–0.9 and adjust to taste!",
    ),
]


class GuidePage(QWidget):
    """Hardware & ML Dependency checker, 1-click installer, and Plain-English LoRA Guide."""

    environment_updated = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._install_proc: Optional[QProcess] = None
        self._install_stage = 0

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
            "Check your GPU and training packages, install the CUDA PyTorch engine in one click, "
            "or read the plain-English LoRA quick guide."
        )
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        # System & ML engine card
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
        self.install_log.setStyleSheet(
            "font-family: Consolas, 'Cascadia Mono', monospace; font-size: 11px;"
        )
        env_layout.addWidget(self.install_log)

        layout.addWidget(env_card)

        # Beginner's Plain-English Guide
        guide_heading = QLabel("Plain-English LoRA Field Guide")
        guide_heading.setObjectName("SectionTitle")
        layout.addWidget(guide_heading)

        for card_title, card_body in GLOSSARY_CARDS:
            card = QFrame()
            card.setObjectName("Card")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(16, 14, 16, 14)
            cl.setSpacing(6)

            t = QLabel(card_title)
            t.setStyleSheet("font-size: 14px; font-weight: 700; color: #93C5FD; background: transparent;")
            cl.addWidget(t)

            b = QLabel(card_body)
            b.setWordWrap(True)
            b.setStyleSheet("font-size: 13px; color: #CBD5E1; background: transparent; line-height: 1.4;")
            cl.addWidget(b)
            layout.addWidget(card)

        layout.addStretch()
        self.refresh_status()

    def refresh_status(self) -> None:
        env = inspect_environment()
        gpu_text = (
            f"<b>{env.gpu.name}</b> ({env.gpu.vram_total_gb:.1f} GB VRAM, Driver {env.gpu.driver_version})"
            if env.gpu.available
            else "<b>No NVIDIA GPU detected</b>"
        )
        engine_badge = (
            "<span style='color:#10B981; font-weight:700;'>● Training Engine Ready</span>"
            if env.ml_packages_installed
            else "<span style='color:#F59E0B; font-weight:700;'>▲ Training Engine Not Installed Yet (click Install above)</span>"
        )
        self.hw_summary.setText(
            f"GPU: {gpu_text}<br/>"
            f"System: {env.os_name} • Python {env.python_version} • "
            f"{env.ram_total_gb:.0f} GB RAM • {env.disk_free_gb:.1f} GB Disk Free<br/>"
            f"Status: {engine_badge}"
        )

        # Rebuild package status grid
        while self.pkg_grid.count():
            child = self.pkg_grid.takeAt(0)
            if child.widget():
                child.widget().deleteLater()

        items = list(env.packages.items())
        for idx, (pkg, ver) in enumerate(items):
            row = idx // 3
            col = idx % 3
            color = PALETTE["success"] if ver else PALETTE["warning"]
            status_txt = f"v{ver}" if ver else "Not installed"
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
            "[Setup] Step 1/2: Installing PyTorch + TorchVision with NVIDIA CUDA (cu130)..."
        )

        self._install_proc = QProcess(self)
        self._install_proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self._install_proc.readyReadStandardOutput.connect(self._on_install_output)
        self._install_proc.finished.connect(self._on_install_finished)

        self._install_proc.start(
            sys.executable,
            [
                "-m",
                "pip",
                "install",
                "torch",
                "torchvision",
                "--index-url",
                "https://download.pytorch.org/whl/cu130",
            ],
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
                self._install_proc.start(sys.executable, ["-m", "pip", "install", "torch", "torchvision"])
                return
            self._start_stage_two()
            return

        if self._install_stage == 15:
            self._start_stage_two()
            return

        self.install_btn.setEnabled(True)
        if exit_code == 0:
            self.install_log.appendPlainText("\n[Setup] All training packages installed successfully!")
        else:
            self.install_log.appendPlainText(f"\n[Setup] Installer exited with code {exit_code}.")
        self.refresh_status()
        self.environment_updated.emit()

    def _start_stage_two(self) -> None:
        self._install_stage = 2
        req_ml = Path(__file__).resolve().parents[2] / "requirements-ml.txt"
        self.install_log.appendPlainText(
            "\n[Setup] Step 2/2: Installing Diffusers, PEFT, Transformers, Accelerate, and Safetensors..."
        )
        self._install_proc.start(sys.executable, ["-m", "pip", "install", "-r", str(req_ml)])
