"""Step 5: 'Try Your LoRA' playground — side-by-side Base vs Trained LoRA testing in an isolated worker."""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from PySide6.QtCore import QProcess, QProcessEnvironment, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.config import TrainingConfig
from lora_studio.core.inference import InferenceRequest, resolve_lora_run_metadata
from lora_studio.core.presets import Modality, ModelFamily, get_model_spec
from lora_studio.core.trainer import parse_event_line
from lora_studio.ui.theme import PALETTE


class TestLoRAPage(QWidget):
    """Step 5: Test any trained Image, Text, or Voice LoRA side-by-side against the base model."""

    def __init__(self, config: TrainingConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._hf_token: str = ""
        self._process: Optional[QProcess] = None
        self._stdout_buffer = ""
        self._last_lora_audio: Optional[Path] = None
        self._last_base_audio: Optional[Path] = None
        self._detected_run_meta: Optional[Dict[str, Any]] = None
        self._gpu_busy_checker: Optional[Callable[[], str]] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(28, 22, 28, 22)
        layout.setSpacing(14)

        title = QLabel("Step 5 — Try Your LoRA (Base vs LoRA Comparison)")
        title.setObjectName("PageTitle")
        layout.addWidget(title)

        subtitle = QLabel(
            "Test your trained LoRA right inside LoRA Studio! Compare outputs side-by-side against the base model "
            "and dial in your ideal LoRA Strength before exporting to ComfyUI, Ollama, or Whisper."
        )
        subtitle.setObjectName("PageSubtitle")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        # Controls card
        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        cfg_col = QVBoxLayout(cfg_card)
        cfg_col.setContentsMargins(16, 14, 16, 14)
        cfg_col.setSpacing(10)

        # LoRA path row
        lora_row = QHBoxLayout()
        lora_row.addWidget(QLabel("Trained LoRA Path:"))
        self.lora_path_edit = QLineEdit()
        self.lora_path_edit.setPlaceholderText("Auto-fills after training, or browse a .safetensors file / adapter folder...")
        self.lora_path_edit.textChanged.connect(self._on_lora_path_changed)
        lora_row.addWidget(self.lora_path_edit, 1)

        browse_file_btn = QPushButton("Browse File…")
        browse_file_btn.setObjectName("SecondaryButton")
        browse_file_btn.clicked.connect(self._browse_lora_file)
        lora_row.addWidget(browse_file_btn)

        browse_dir_btn = QPushButton("Browse Folder…")
        browse_dir_btn.setObjectName("SecondaryButton")
        browse_dir_btn.clicked.connect(self._browse_lora_dir)
        lora_row.addWidget(browse_dir_btn)
        cfg_col.addLayout(lora_row)

        self.detected_meta_lbl = QLabel("")
        self.detected_meta_lbl.setStyleSheet("font-size: 11px; color: #93C5FD; background: transparent;")
        self.detected_meta_lbl.setWordWrap(True)
        cfg_col.addWidget(self.detected_meta_lbl)

        # Prompt / Audio input row
        self.prompt_row_widget = QWidget()
        self.prompt_row_widget.setStyleSheet("background: transparent;")
        pr_lay = QHBoxLayout(self.prompt_row_widget)
        pr_lay.setContentsMargins(0, 0, 0, 0)
        self.prompt_label = QLabel("Test Prompt:")
        pr_lay.addWidget(self.prompt_label)
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText("e.g. ohwx_subject portrait in warm golden hour lighting")
        pr_lay.addWidget(self.prompt_edit, 1)
        cfg_col.addWidget(self.prompt_row_widget)

        self.audio_row_widget = QWidget()
        self.audio_row_widget.setStyleSheet("background: transparent;")
        ar_lay = QHBoxLayout(self.audio_row_widget)
        ar_lay.setContentsMargins(0, 0, 0, 0)
        ar_lay.addWidget(QLabel("Test Audio Clip (.wav):"))
        self.audio_in_edit = QLineEdit()
        self.audio_in_edit.setPlaceholderText("Select a .wav recording to test Whisper transcription...")
        ar_lay.addWidget(self.audio_in_edit, 1)
        pick_wav_btn = QPushButton("Browse .wav…")
        pick_wav_btn.setObjectName("SecondaryButton")
        pick_wav_btn.clicked.connect(self._browse_test_wav)
        ar_lay.addWidget(pick_wav_btn)
        self.audio_row_widget.setVisible(False)
        cfg_col.addWidget(self.audio_row_widget)

        # Strength slider + Compare toggle + Run button
        action_row = QHBoxLayout()
        action_row.setSpacing(10)

        self.strength_lbl = QLabel("Strength: 0.85")
        self.strength_lbl.setFixedWidth(96)
        action_row.addWidget(self.strength_lbl)

        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 150)
        self.strength_slider.setValue(85)
        self.strength_slider.setFixedWidth(120)
        self.strength_slider.valueChanged.connect(
            lambda v: self.strength_lbl.setText(f"Strength: {v / 100.0:.2f}")
        )
        action_row.addWidget(self.strength_slider)

        self.compare_check = QCheckBox("Compare Base")
        self.compare_check.setToolTip("Generate both Base Model and Trained LoRA outputs side-by-side with the same seed.")
        self.compare_check.setChecked(True)
        action_row.addWidget(self.compare_check)

        self.use_4bit_check = QCheckBox("4-Bit NF4")
        self.use_4bit_check.setToolTip("Load Flux.1 or 7B+ LLM base weights in 4-bit NF4 via bitsandbytes so inference fits on 12–16 GB GPUs.")
        action_row.addWidget(self.use_4bit_check)

        self.dry_run_check = QCheckBox("Dry-Run")
        self.dry_run_check.setToolTip("Practice Dry-Run mode (instant workflow test without loading weights).")
        action_row.addWidget(self.dry_run_check)

        action_row.addStretch()

        self.cancel_btn = QPushButton("■ Cancel")
        self.cancel_btn.setObjectName("DangerButton")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel_test)
        action_row.addWidget(self.cancel_btn)

        self.run_btn = QPushButton("▶  Test LoRA")
        self.run_btn.setObjectName("PrimaryButton")
        self.run_btn.clicked.connect(self.run_test)
        action_row.addWidget(self.run_btn)
        cfg_col.addLayout(action_row)

        self.status_lbl = QLabel("Ready — choose a trained LoRA and click 'Test LoRA'.")
        self.status_lbl.setObjectName("HelperText")
        cfg_col.addWidget(self.status_lbl)

        layout.addWidget(cfg_card)

        # Output comparison stack (0 = Images, 1 = Text / ASR, 2 = Voice TTS audio)
        self.out_stack = QStackedWidget()

        # 0: Side-by-side image comparison
        img_panel = QWidget()
        img_row = QHBoxLayout(img_panel)
        img_row.setContentsMargins(0, 0, 0, 0)
        img_row.setSpacing(14)

        self.base_img_card, self.base_img_label = self._make_image_box("Base Model (Without LoRA)")
        self.lora_img_card, self.lora_img_label = self._make_image_box("With Your Trained LoRA")
        img_row.addWidget(self.base_img_card, 1)
        img_row.addWidget(self.lora_img_card, 1)
        self.out_stack.addWidget(img_panel)

        # 1: Side-by-side text / transcription comparison
        txt_panel = QWidget()
        txt_row = QHBoxLayout(txt_panel)
        txt_row.setContentsMargins(0, 0, 0, 0)
        txt_row.setSpacing(14)

        base_t_card = QFrame()
        base_t_card.setObjectName("Card")
        btl = QVBoxLayout(base_t_card)
        btl.addWidget(QLabel("Base Model Output"))
        self.base_text_out = QPlainTextEdit()
        self.base_text_out.setReadOnly(True)
        btl.addWidget(self.base_text_out, 1)

        lora_t_card = QFrame()
        lora_t_card.setObjectName("Card")
        ltl = QVBoxLayout(lora_t_card)
        ltl.addWidget(QLabel("With Your Trained LoRA"))
        self.lora_text_out = QPlainTextEdit()
        self.lora_text_out.setReadOnly(True)
        ltl.addWidget(self.lora_text_out, 1)

        txt_row.addWidget(base_t_card, 1)
        txt_row.addWidget(lora_t_card, 1)
        self.out_stack.addWidget(txt_panel)

        # 2: Voice TTS audio comparison
        tts_card = QFrame()
        tts_card.setObjectName("Card")
        tts_lay = QVBoxLayout(tts_card)
        tts_lay.setContentsMargins(18, 18, 18, 18)
        tts_lay.setSpacing(12)
        tts_lay.addWidget(QLabel("Synthesized Speech Comparison"))
        self.tts_result_lbl = QLabel("Run a test above to generate base and LoRA voice clips (.wav).")
        self.tts_result_lbl.setWordWrap(True)
        tts_lay.addWidget(self.tts_result_lbl)

        btn_row = QHBoxLayout()
        self.play_base_btn = QPushButton("Open Base Voice (.wav)")
        self.play_base_btn.setObjectName("SecondaryButton")
        self.play_base_btn.setEnabled(False)
        self.play_base_btn.clicked.connect(lambda: self._open_file(self._last_base_audio))
        btn_row.addWidget(self.play_base_btn)

        self.play_lora_btn = QPushButton("Open Trained LoRA Voice (.wav)")
        self.play_lora_btn.setObjectName("PrimaryButton")
        self.play_lora_btn.setEnabled(False)
        self.play_lora_btn.clicked.connect(lambda: self._open_file(self._last_lora_audio))
        btn_row.addWidget(self.play_lora_btn)
        btn_row.addStretch()
        tts_lay.addLayout(btn_row)
        tts_lay.addStretch()
        self.out_stack.addWidget(tts_card)

        layout.addWidget(self.out_stack, 1)
        self.refresh_from_config()

    def _make_image_box(self, heading: str) -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        col = QVBoxLayout(card)
        col.setContentsMargins(14, 12, 14, 12)
        col.setSpacing(8)
        hdr = QLabel(heading)
        hdr.setObjectName("SectionTitle")
        col.addWidget(hdr)

        img_lbl = QLabel("Preview will appear here")
        img_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        img_lbl.setMinimumHeight(320)
        img_lbl.setStyleSheet(
            "background-color: #0B1120; border: 1px solid #26344C; border-radius: 8px; color: #64748B;"
        )
        col.addWidget(img_lbl, 1)
        return card, img_lbl

    def set_hf_token(self, token: str) -> None:
        self._hf_token = token.strip()

    def set_gpu_busy_checker(self, checker: Optional[Callable[[], str]]) -> None:
        self._gpu_busy_checker = checker

    def is_running(self) -> bool:
        return self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning

    def set_lora_path(self, path: str) -> None:
        if path:
            self.lora_path_edit.setText(path)

    def _on_lora_path_changed(self, path: str) -> None:
        self._detected_run_meta = resolve_lora_run_metadata(path.strip())
        self.refresh_from_config()

    def _effective_target(self) -> Dict[str, Any]:
        """Return effective modality/model/base/4-bit settings from run config.json if present, else Step 1 config."""
        if self._detected_run_meta:
            return dict(self._detected_run_meta)
        return {
            "modality": self.config.modality,
            "model_family": self.config.model_family,
            "base_model": self.config.base_model,
            "use_4bit_qlora": self.config.use_4bit_qlora,
            "system_prompt": self.config.system_prompt,
            "trigger_word": self.config.trigger_word,
            "speaker_name": self.config.speaker_name,
            "whisper_language": self.config.whisper_language,
            "seed": self.config.seed,
            "config_path": "",
        }

    def refresh_from_config(self) -> None:
        eff = self._effective_target()
        mod = Modality(eff["modality"])
        fam = ModelFamily(eff["model_family"])
        mspec = get_model_spec(fam)
        is_whisper = fam in (ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM)

        self.prompt_row_widget.setVisible(not is_whisper)
        self.audio_row_widget.setVisible(is_whisper)
        self.strength_lbl.setVisible(mod == Modality.IMAGE)
        self.strength_slider.setVisible(mod == Modality.IMAGE)
        self.use_4bit_check.setVisible(mspec.supports_qlora or mod == Modality.TEXT)
        self.use_4bit_check.setChecked(bool(eff["use_4bit_qlora"]))

        if eff.get("config_path"):
            q_note = " • 4-Bit NF4" if eff["use_4bit_qlora"] else ""
            self.detected_meta_lbl.setStyleSheet("font-size: 11px; color: #6EE7B7; background: transparent;")
            self.detected_meta_lbl.setText(
                f"✓ Auto-detected from run config.json: {mspec.short_name} ({eff['base_model']}){q_note}"
            )
        else:
            q_note = " • 4-Bit NF4" if eff["use_4bit_qlora"] else ""
            self.detected_meta_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
            self.detected_meta_lbl.setText(
                f"Using active Step 1 model: {mspec.short_name} ({eff['base_model']}){q_note} "
                "(browse to a run folder with config.json to auto-detect older LoRAs)"
            )

        if mod == Modality.IMAGE:
            self.out_stack.setCurrentIndex(0)
            self.prompt_label.setText("Image Prompt:")
            tw = eff.get("trigger_word") or self.config.trigger_word
            if not self.prompt_edit.text().strip() and tw:
                self.prompt_edit.setText(f"{tw}, warm natural lighting, sharp focus")
        elif mod == Modality.TEXT or is_whisper:
            self.out_stack.setCurrentIndex(1)
            self.prompt_label.setText("Chat Prompt:")
        else:
            self.out_stack.setCurrentIndex(2)
            self.prompt_label.setText("Sentence to Speak:")

    def _browse_lora_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Trained LoRA File", self.config.output_dir or str(Path.home()), "LoRA Weights (*.safetensors);;All Files (*)"
        )
        if path:
            self.lora_path_edit.setText(path)

    def _browse_lora_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Trained LoRA Folder", self.config.output_dir or str(Path.home()))
        if folder:
            self.lora_path_edit.setText(folder)

    def _browse_test_wav(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Test Audio Clip", str(Path.home()), "Audio Files (*.wav *.flac *.mp3);;All Files (*)"
        )
        if path:
            self.audio_in_edit.setText(path)

    def _open_file(self, path: Optional[Path]) -> None:
        if path and path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))

    def build_inference_request(self, out_dir: Path) -> InferenceRequest:
        """Build an InferenceRequest from the LoRA run's config.json (if found) or active Step 1 config."""
        eff = self._effective_target()
        return InferenceRequest(
            modality=str(eff["modality"]),
            model_family=str(eff["model_family"]),
            base_model=str(eff["base_model"]),
            lora_path=self.lora_path_edit.text().strip(),
            prompt=self.prompt_edit.text().strip(),
            system_prompt=str(eff.get("system_prompt") or self.config.system_prompt),
            audio_input_path=self.audio_in_edit.text().strip(),
            lora_strength=self.strength_slider.value() / 100.0,
            compare_base=self.compare_check.isChecked(),
            seed=int(eff.get("seed", self.config.seed)),
            use_4bit=self.use_4bit_check.isChecked(),
            whisper_language=str(eff.get("whisper_language", self.config.whisper_language)),
            greedy=True,
            output_dir=str(out_dir),
            dry_run=self.dry_run_check.isChecked(),
        )

    def run_test(self) -> None:
        if self.is_running():
            return

        if self._gpu_busy_checker is not None:
            busy_reason = self._gpu_busy_checker()
            if busy_reason:
                self.status_lbl.setText(f"Blocked — {busy_reason}")
                QMessageBox.warning(
                    self,
                    "GPU Busy",
                    f"{busy_reason}\n\nWait for the current job to finish or stop it before starting another GPU task.",
                )
                return

        dry = self.dry_run_check.isChecked()
        lora_path = self.lora_path_edit.text().strip()
        if not dry and (not lora_path or not Path(lora_path).exists()):
            QMessageBox.information(
                self,
                "Select a Trained LoRA",
                "Browse to a trained .safetensors file or adapter folder first (or enable Practice / Dry-Run).",
            )
            return

        run_id = uuid.uuid4().hex[:8]
        tmp_dir = Path(tempfile.gettempdir()) / "lora_studio_infer" / run_id
        tmp_dir.mkdir(parents=True, exist_ok=True)

        req = self.build_inference_request(tmp_dir)
        req_file = req.save_json(tmp_dir / "infer_request.json")

        self._stdout_buffer = ""
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.status_lbl.setText("Running isolated inference worker...")

        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        if self._hf_token:
            env.insert("HF_TOKEN", self._hf_token)
            env.insert("HUGGING_FACE_HUB_TOKEN", self._hf_token)
        proc.setProcessEnvironment(env)

        proc.readyReadStandardOutput.connect(lambda p=proc: self._on_output(p))
        proc.errorOccurred.connect(lambda err, p=proc: self._on_error(p, err))
        proc.finished.connect(lambda code, status, p=proc: self._on_finished(p, code, status))
        self._process = proc
        proc.start(sys.executable, ["-u", "-m", "lora_studio.worker", "--infer", str(req_file)])

    def cancel_test(self) -> None:
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.kill()
            self.status_lbl.setText("Cancelled inference worker — GPU VRAM released.")
            self.cancel_btn.setEnabled(False)

    def _on_output(self, proc: QProcess) -> None:
        if proc is not self._process:
            return
        self._stdout_buffer += bytes(proc.readAllStandardOutput()).decode("utf-8", errors="replace")
        while "\n" in self._stdout_buffer:
            line, self._stdout_buffer = self._stdout_buffer.split("\n", 1)
            self._handle_line(line)

    def _handle_line(self, line: str) -> None:
        evt = parse_event_line(line)
        if not evt:
            return
        etype = evt.get("event")
        if etype == "stage":
            self.status_lbl.setText(str(evt.get("stage", "Working...")))
        elif etype == "error":
            self.status_lbl.setText(f"Error: {evt.get('message', '')}")
        elif etype == "infer_result":
            mod = evt.get("modality")
            if mod == "image":
                self.out_stack.setCurrentIndex(0)
                lora_p = evt.get("lora_image", "")
                base_p = evt.get("base_image", "")
                if lora_p and Path(lora_p).exists():
                    self.lora_img_label.setPixmap(
                        QPixmap(lora_p).scaled(420, 420, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                    )
                if base_p and Path(base_p).exists():
                    self.base_img_label.setPixmap(
                        QPixmap(base_p).scaled(420, 420, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                    )
                else:
                    self.base_img_label.setPixmap(QPixmap())
                    self.base_img_label.setText("Base comparison unchecked")
                self.status_lbl.setText("Done ✓ — Compare Base vs Trained LoRA side-by-side above.")
            elif mod in ("text", "voice_asr"):
                self.out_stack.setCurrentIndex(1)
                self.base_text_out.setPlainText(str(evt.get("base_text", "(Base comparison unchecked)")))
                self.lora_text_out.setPlainText(str(evt.get("lora_text", "")))
                self.status_lbl.setText("Done ✓ — Compare Base vs Trained LoRA replies above.")
            elif mod == "voice_tts":
                self.out_stack.setCurrentIndex(2)
                lp = evt.get("lora_audio", "")
                bp = evt.get("base_audio", "")
                self._last_lora_audio = Path(lp) if lp else None
                self._last_base_audio = Path(bp) if bp else None
                self.play_lora_btn.setEnabled(bool(self._last_lora_audio and self._last_lora_audio.exists()))
                self.play_base_btn.setEnabled(bool(self._last_base_audio and self._last_base_audio.exists()))
                self.tts_result_lbl.setText(
                    f"LoRA voice clip: {lp}\n" + (f"Base voice clip: {bp}" if bp else "")
                )
                self.status_lbl.setText("Done ✓ — Click Open to listen to Base vs Trained LoRA voice.")

    def _on_error(self, proc: QProcess, err) -> None:
        if proc is not self._process:
            return
        self._process = None
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.status_lbl.setText(f"Worker launch failed ({err}): {proc.errorString()}")

    def _on_finished(self, proc: QProcess, _code: int, _status) -> None:
        if proc is not self._process:
            return
        if self._stdout_buffer.strip():
            self._handle_line(self._stdout_buffer)
            self._stdout_buffer = ""
        self._process = None
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)

    def shutdown(self) -> None:
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.kill()
