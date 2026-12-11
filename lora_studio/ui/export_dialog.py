"""1-Click Export Dialog for copying trained LoRAs to ComfyUI, A1111, Forge, Ollama, or Python scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.config import TrainingConfig
from lora_studio.core.export_tools import detect_external_lora_dirs, export_lora_package
from lora_studio.core.presets import Modality, get_model_spec
from lora_studio.ui.theme import PALETTE


class ExportLoRADialog(QDialog):
    """Beginner-friendly 1-click export dialog for Image, Text, and Voice LoRAs."""

    def __init__(
        self,
        source_path: str | Path,
        *,
        config: Optional[TrainingConfig] = None,
        initial_dest: str = "",
        on_dest_saved: Optional[Callable[[str], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.source_path = Path(source_path)
        self.config = config
        self._on_dest_saved = on_dest_saved
        self.last_export_result: Optional[dict] = None

        run_dir = self.source_path if self.source_path.is_dir() else self.source_path.parent
        if self.config is None and (run_dir / "config.json").is_file():
            try:
                self.config = TrainingConfig.load_json(run_dir / "config.json")
            except Exception:
                self.config = None

        modality = self.config.get_modality() if self.config else Modality.IMAGE
        slug = self.config.safe_project_slug() if self.config else self.source_path.stem
        model_short = get_model_spec(self.config.get_model_family()).short_name if self.config else "LoRA"

        self.setWindowTitle(f"Export LoRA — {slug}")
        self.setMinimumWidth(560)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        title = QLabel(f"Export '{slug}' to Your Tools")
        title.setObjectName("PageTitle")
        root.addWidget(title)

        if modality == Modality.IMAGE:
            tw = (self.config.trigger_word if self.config else "") or "ohwx_subject"
            desc = (
                f"<b>{model_short} Image LoRA</b> • Trigger Word: <code>{tw}</code><br/>"
                "Copies your <code>.safetensors</code> file plus a trigger-word usage cheat sheet directly into your "
                "ComfyUI, Automatic1111, Forge, or custom LoRA folder."
            )
        elif modality == Modality.TEXT:
            desc = (
                f"<b>{model_short} Text / LLM LoRA</b><br/>"
                "Exports your PEFT adapter folder alongside a ready-to-use <b>Ollama Modelfile</b> and "
                "<b>README_MODEL_CARD.md</b> with Python loading code."
            )
        else:
            desc = (
                f"<b>{model_short} Voice / Audio LoRA</b><br/>"
                "Exports your PEFT voice adapter (and SpeechT5 speaker embedding) alongside a ready-to-run "
                "<b>use_my_voice.py</b> quick-start script."
            )

        info_card = QFrame()
        info_card.setObjectName("InfoBanner")
        ic_lay = QVBoxLayout(info_card)
        ic_lay.setContentsMargins(14, 10, 14, 10)
        info_lbl = QLabel(desc)
        info_lbl.setWordWrap(True)
        info_lbl.setStyleSheet(f"font-size: 12px; color: {PALETTE['text_secondary']}; background: transparent;")
        ic_lay.addWidget(info_lbl)
        root.addWidget(info_card)

        # Quick-detect external tools (Image mode)
        detected = detect_external_lora_dirs() if modality == Modality.IMAGE else []
        if detected:
            det_lbl = QLabel("Detected Local Tools (click to select destination):")
            det_lbl.setObjectName("SectionTitle")
            root.addWidget(det_lbl)

            det_row = QHBoxLayout()
            det_row.setSpacing(8)
            for item in detected[:4]:
                btn = QPushButton(f"📁 {item['tool']}")
                btn.setObjectName("SecondaryButton")
                btn.setToolTip(item["path"])
                btn.clicked.connect(lambda _c=False, p=item["path"]: self.dest_edit.setText(p))
                det_row.addWidget(btn)
            det_row.addStretch()
            root.addLayout(det_row)

        dest_lbl = QLabel("Export Destination Folder:")
        dest_lbl.setObjectName("SectionTitle")
        root.addWidget(dest_lbl)

        dest_row = QHBoxLayout()
        dest_row.setSpacing(8)
        default_dest = initial_dest or (detected[0]["path"] if detected else str(Path.home() / "LoRA_Studio_Exports"))
        self.dest_edit = QLineEdit(default_dest)
        dest_row.addWidget(self.dest_edit, 1)

        browse_btn = QPushButton("Browse…")
        browse_btn.setObjectName("SecondaryButton")
        browse_btn.clicked.connect(self._browse_dest)
        dest_row.addWidget(browse_btn)
        root.addLayout(dest_row)

        self.result_lbl = QLabel("")
        self.result_lbl.setWordWrap(True)
        self.result_lbl.setStyleSheet(f"font-size: 12px; color: {PALETTE['success_soft']}; background: transparent;")
        root.addWidget(self.result_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.open_dest_btn = QPushButton("Open Export Folder")
        self.open_dest_btn.setObjectName("SecondaryButton")
        self.open_dest_btn.setEnabled(False)
        self.open_dest_btn.clicked.connect(self._open_dest)
        btn_row.addWidget(self.open_dest_btn)

        btn_row.addStretch()

        close_btn = QPushButton("Close")
        close_btn.setObjectName("SecondaryButton")
        close_btn.clicked.connect(self.reject)
        btn_row.addWidget(close_btn)

        self.export_btn = QPushButton("Export LoRA Package")
        self.export_btn.setObjectName("SuccessButton")
        self.export_btn.clicked.connect(self._run_export)
        btn_row.addWidget(self.export_btn)
        root.addLayout(btn_row)

    def _browse_dest(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose Export Destination Folder", self.dest_edit.text().strip() or str(Path.home()))
        if folder:
            self.dest_edit.setText(folder)

    def _run_export(self) -> None:
        dest = self.dest_edit.text().strip()
        if not dest:
            QMessageBox.warning(self, "Choose Destination", "Please select an export folder first.")
            return
        try:
            res = export_lora_package(self.source_path, dest, config=self.config)
        except Exception as exc:
            QMessageBox.warning(self, "Export Failed", f"Could not export LoRA:\n{exc}")
            return

        self.last_export_result = res
        if self._on_dest_saved is not None:
            self._on_dest_saved(dest)
        self.open_dest_btn.setEnabled(True)
        self.result_lbl.setText(
            f"✓ Exported {len(res['files'])} file(s) cleanly to:\n{res['primary_output']}"
        )

    def _open_dest(self) -> None:
        dest = Path(self.dest_edit.text().strip())
        if dest.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(dest.resolve())))
