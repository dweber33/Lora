"""Step 5: Evaluate & Export — intuitive modality-aware testing, built-in Voice player, Epoch Grid & 1-click export."""

from __future__ import annotations

import shutil
import sys
import tempfile
import uuid
import wave
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from PySide6.QtCore import QProcess, QProcessEnvironment, QRectF, QSize, Qt, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QImageReader, QPainter, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.config import TrainingConfig, default_output_dir
from lora_studio.core.dataset_builder import pcm_bytes_to_mono_floats
from lora_studio.core.export_tools import CheckpointEntry, analyze_training_advice, discover_run_checkpoints
from lora_studio.core.inference import InferenceRequest, resolve_lora_run_metadata, resolve_peft_adapter_dir
from lora_studio.core.presets import Modality, ModelFamily, get_model_spec
from lora_studio.core.project_tracker import scan_training_runs
from lora_studio.core.trainer import parse_event_line
from lora_studio.ui.dataset_builder_dialog import VoiceAudioController
from lora_studio.ui.theme import PALETTE


VOICE_TEST_PRESETS: List[Tuple[str, str]] = [
    ("Greeting", "Hello! This is a quick test of my custom trained voice. How natural and clear does it sound?"),
    ("Question", "Have you ever wondered how fast a custom voice model can learn your natural rhythm and tone?"),
    ("Numbers && Dates", "On December eleventh, two thousand twenty-six, the total came to forty-two dollars and fifty cents."),
    ("Storytelling", "The morning sun broke over the quiet hills as fresh coffee brewed softly in the kitchen."),
]

DEFAULT_TEXT_PROMPT = "Explain how to get started in two short, clear sentences."


class WaveformPreviewWidget(QFrame):
    """Compact studio waveform visualizer for synthesized or recorded WAV clips."""

    def __init__(self, accent_hex: str = PALETTE["accent"], parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._accent = accent_hex
        self._bars: List[float] = []
        self._empty_text = "Run a test above to generate audio"
        self.setMinimumHeight(76)
        self.setMaximumHeight(92)
        self.setStyleSheet(
            f"background-color: {PALETTE['bg_canvas']}; border: 1px solid {PALETTE['border']}; border-radius: 8px;"
        )

    def clear(self, message: str = "Run a test above to generate audio") -> None:
        self._bars = []
        self._empty_text = message
        self.update()

    def load_wav(self, wav_path: Optional[Path], num_bars: int = 64) -> Tuple[float, int]:
        """Load WAV peak envelope bars and return (duration_sec, sample_rate)."""
        if wav_path is None or not wav_path.is_file():
            self.clear("No audio clip generated")
            return 0.0, 0
        try:
            with wave.open(str(wav_path), "rb") as wf:
                channels = wf.getnchannels() or 1
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate() or 16000
                frames = wf.getnframes()
                raw = wf.readframes(frames)
            fmt_map = {1: "uint8", 2: "int16", 4: "int32"}
            floats = pcm_bytes_to_mono_floats(raw, sample_format=fmt_map.get(sampwidth, "int16"), channels=channels)
            dur = len(floats) / float(max(1, rate))
            if not floats:
                self.clear("Empty audio clip")
                return 0.0, rate
            chunk = max(1, len(floats) // num_bars)
            bars: List[float] = []
            for idx in range(0, len(floats), chunk):
                seg = floats[idx : idx + chunk]
                if seg:
                    bars.append(max(abs(s) for s in seg))
                if len(bars) >= num_bars:
                    break
            peak = max(bars) if bars else 1.0
            norm = max(peak, 0.05)
            self._bars = [min(1.0, b / norm) for b in bars]
            self.update()
            return dur, rate
        except Exception:
            self.clear("Audio ready — click Play to listen")
            return 0.0, 0

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if not self._bars:
            painter.setPen(QColor(PALETTE["text_muted"]))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._empty_text)
            return

        pad_x = 12.0
        pad_y = 10.0
        w = max(10.0, self.width() - 2 * pad_x)
        h = max(10.0, self.height() - 2 * pad_y)
        mid_y = pad_y + h / 2.0
        n = len(self._bars)
        slot = w / float(max(1, n))
        bar_w = max(2.0, slot * 0.62)

        color = QColor(self._accent)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(color)
        for i, amp in enumerate(self._bars):
            bh = max(4.0, amp * h)
            x = pad_x + i * slot + (slot - bar_w) / 2.0
            y = mid_y - bh / 2.0
            painter.drawRoundedRect(QRectF(x, y, bar_w, bh), 2.0, 2.0)


class TestLoRAPage(QWidget):
    """Step 5: Evaluate & Export — modality-aware comparison, built-in Voice player, Epoch Grid & 1-click export."""

    jump_to_page = Signal(int)
    export_lora_requested = Signal(str)

    def __init__(self, config: TrainingConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._hf_token: str = ""
        self._process: Optional[QProcess] = None
        self._stdout_buffer = ""
        self._received_terminal_event = False
        self._last_lora_audio: Optional[Path] = None
        self._last_base_audio: Optional[Path] = None
        self._last_lora_standalone_audio: Optional[Path] = None
        self._playing_side: str = ""  # "base" | "lora" | ""
        self._detected_run_meta: Optional[Dict[str, Any]] = None
        self._gpu_busy_checker: Optional[Callable[[], str]] = None
        self._last_prompt_modality: Optional[Modality] = None
        self._syncing_pickers: bool = False
        self._grid_mode: bool = False
        self._grid_queue: List[Tuple[CheckpointEntry, float]] = []
        self._grid_active_job: Optional[Tuple[CheckpointEntry, float]] = None
        self._grid_total_jobs: int = 0
        self._grid_cells: Dict[Tuple[str, float], QLabel] = {}
        self._discovered_checkpoints: List[CheckpointEntry] = []
        self._last_auto_best_run_key: str = ""

        self._audio_player = VoiceAudioController(self)
        self._audio_player.playback_finished.connect(self._on_audio_playback_finished)
        self._audio_player.audio_error.connect(lambda msg: self.status_lbl.setText(f"Audio playback: {msg}"))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 18, 24, 18)
        layout.setSpacing(10)

        hdr_row = QHBoxLayout()
        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        self.page_title = QLabel("Step 5 — Evaluate & Export Your LoRA")
        self.page_title.setObjectName("PageTitle")
        hdr_col.addWidget(self.page_title)

        self.page_subtitle = QLabel(
            "Compare Base vs LoRA side-by-side to verify quality, then export straight to your tools."
        )
        self.page_subtitle.setObjectName("PageSubtitle")
        self.page_subtitle.setWordWrap(True)
        hdr_col.addWidget(self.page_subtitle)
        hdr_row.addLayout(hdr_col, 1)

        # Workspace Loop & 1-Click Export Buttons
        loop_row = QHBoxLayout()
        loop_row.setSpacing(6)
        adj_data_btn = QPushButton("↺ Adjust Data")
        adj_data_btn.setObjectName("SecondaryButton")
        adj_data_btn.setToolTip("Jump back to Step 2 to refine captions, photos, or voice clips")
        adj_data_btn.clicked.connect(lambda: self.jump_to_page.emit(2))
        loop_row.addWidget(adj_data_btn)

        retrain_btn = QPushButton("↺ Tune && Retrain")
        retrain_btn.setObjectName("SecondaryButton")
        retrain_btn.setToolTip("Jump back to Step 3 to adjust rank, learning rate, or epochs")
        retrain_btn.clicked.connect(lambda: self.jump_to_page.emit(3))
        loop_row.addWidget(retrain_btn)

        self.notebook_btn = QPushButton("Lab Notebook")
        self.notebook_btn.setObjectName("SecondaryButton")
        self.notebook_btn.setToolTip("Open this run's auto-generated Lab Notebook (HTML) with smoothed loss, LR, and concept notes.")
        self.notebook_btn.setVisible(False)
        self.notebook_btn.clicked.connect(self._open_run_notebook)
        loop_row.addWidget(self.notebook_btn)

        self.export_btn = QPushButton("Export LoRA…")
        self.export_btn.setObjectName("SuccessButton")
        self.export_btn.setToolTip("Copy to ComfyUI / Forge / A1111, generate an Ollama Modelfile, or export a Voice script")
        self.export_btn.clicked.connect(self._on_export_clicked)
        loop_row.addWidget(self.export_btn)
        hdr_row.addLayout(loop_row)
        layout.addLayout(hdr_row)

        # Modality-Aware Training Advice Banner
        self.advice_banner = QFrame()
        self.advice_banner.setObjectName("InfoBanner")
        adv_lay = QHBoxLayout(self.advice_banner)
        adv_lay.setContentsMargins(14, 8, 14, 8)
        self.advice_lbl = QLabel()
        self.advice_lbl.setWordWrap(True)
        self.advice_lbl.setStyleSheet(f"font-size: 12px; color: {PALETTE['text_secondary']}; background: transparent;")
        adv_lay.addWidget(self.advice_lbl, 1)
        layout.addWidget(self.advice_banner)

        # Controls card
        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        cfg_col = QVBoxLayout(cfg_card)
        cfg_col.setContentsMargins(16, 12, 16, 12)
        cfg_col.setSpacing(8)

        # Quick-Pick Trained LoRA Dropdown + Checkpoint Selector
        picker_row = QHBoxLayout()
        picker_row.setSpacing(8)
        picker_row.addWidget(QLabel("Trained LoRA:"))

        self.lora_picker_combo = QComboBox()
        self.lora_picker_combo.setMinimumWidth(240)
        self.lora_picker_combo.setToolTip("Pick any LoRA you trained in LoRA Studio, or browse a custom path below.")
        self.lora_picker_combo.currentIndexChanged.connect(self._on_lora_picker_selected)
        picker_row.addWidget(self.lora_picker_combo, 2)

        self.ckpt_lbl = QLabel("Checkpoint:")
        picker_row.addWidget(self.ckpt_lbl)
        self.checkpoint_combo = QComboBox()
        self.checkpoint_combo.setMinimumWidth(140)
        self.checkpoint_combo.setToolTip("Switch between intermediate epoch checkpoints and the Final adapter.")
        self.checkpoint_combo.currentIndexChanged.connect(self._on_checkpoint_selected)
        picker_row.addWidget(self.checkpoint_combo, 1)

        browse_dir_btn = QPushButton("Browse Folder…")
        browse_dir_btn.setObjectName("SecondaryButton")
        browse_dir_btn.clicked.connect(self._browse_lora_dir)
        picker_row.addWidget(browse_dir_btn)

        browse_file_btn = QPushButton("Browse File…")
        browse_file_btn.setObjectName("SecondaryButton")
        browse_file_btn.clicked.connect(self._browse_lora_file)
        picker_row.addWidget(browse_file_btn)
        cfg_col.addLayout(picker_row)

        # Editable path line (supports pasting any folder or .safetensors path; auto-normalizes PEFT paths)
        path_row = QHBoxLayout()
        path_row.setSpacing(8)
        p_lbl = QLabel("Adapter Path:")
        p_lbl.setObjectName("MutedText")
        path_row.addWidget(p_lbl)
        self.lora_path_edit = QLineEdit()
        self.lora_path_edit.setPlaceholderText("Auto-fills after training, or pick a trained LoRA above...")
        self.lora_path_edit.textChanged.connect(self._on_lora_path_changed)
        path_row.addWidget(self.lora_path_edit, 1)
        cfg_col.addLayout(path_row)

        self.detected_meta_lbl = QLabel("")
        self.detected_meta_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['accent_soft']}; background: transparent;")
        self.detected_meta_lbl.setWordWrap(True)
        cfg_col.addWidget(self.detected_meta_lbl)

        # Prompt / Sentence to Speak row
        self.prompt_row_widget = QWidget()
        self.prompt_row_widget.setStyleSheet("background: transparent;")
        pr_col = QVBoxLayout(self.prompt_row_widget)
        pr_col.setContentsMargins(0, 0, 0, 0)
        pr_col.setSpacing(6)

        pr_lay = QHBoxLayout()
        pr_lay.setContentsMargins(0, 0, 0, 0)
        self.prompt_label = QLabel("Test Prompt:")
        pr_lay.addWidget(self.prompt_label)
        self.prompt_edit = QLineEdit()
        self.prompt_edit.setPlaceholderText("Type a test prompt or sentence...")
        pr_lay.addWidget(self.prompt_edit, 1)
        pr_col.addLayout(pr_lay)

        # Voice TTS 1-click sample sentence chips
        self.voice_presets_row = QWidget()
        self.voice_presets_row.setStyleSheet("background: transparent;")
        vp_lay = QHBoxLayout(self.voice_presets_row)
        vp_lay.setContentsMargins(0, 0, 0, 0)
        vp_lay.setSpacing(6)
        vp_lbl = QLabel("Quick sample sentences:")
        vp_lbl.setObjectName("MutedText")
        vp_lay.addWidget(vp_lbl)
        for chip_lbl, sentence in VOICE_TEST_PRESETS:
            chip = QPushButton(chip_lbl)
            chip.setObjectName("CompactSecondary")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setToolTip(sentence)
            chip.clicked.connect(lambda _c=False, s=sentence: self.prompt_edit.setText(s))
            vp_lay.addWidget(chip)
        vp_lay.addStretch()
        self.voice_presets_row.setVisible(False)
        pr_col.addWidget(self.voice_presets_row)
        cfg_col.addWidget(self.prompt_row_widget)

        # VoxCPM2 Reference Voice Clip selector (anchors timbre to user's voice instead of default female prior)
        self.vox_ref_row_widget = QWidget()
        self.vox_ref_row_widget.setStyleSheet("background: transparent;")
        vr_col = QVBoxLayout(self.vox_ref_row_widget)
        vr_col.setContentsMargins(0, 0, 0, 0)
        vr_col.setSpacing(4)

        vr_lay = QHBoxLayout()
        vr_lay.setContentsMargins(0, 0, 0, 0)
        vr_lay.setSpacing(8)
        vr_lbl = QLabel("Reference Voice Clip (.wav):")
        vr_lbl.setStyleSheet("font-size: 12px; font-weight: 600; background: transparent;")
        vr_lay.addWidget(vr_lbl)

        self.vox_ref_mode_combo = QComboBox()
        self.vox_ref_mode_combo.addItem("Auto-pick cleanest 5–8s dataset clip", "auto")
        self.vox_ref_mode_combo.addItem("Choose custom .wav…", "custom")
        self.vox_ref_mode_combo.addItem("None (Standalone LoRA)", "none")
        self.vox_ref_mode_combo.setMinimumWidth(235)
        self.vox_ref_mode_combo.setToolTip(
            "Passes a clean 5–8s clip of your voice via VoxCPM2's reference_wav_path so synthesis anchors to your actual timbre "
            "instead of falling back to VoxCPM2's default narrator voice."
        )
        self.vox_ref_mode_combo.currentIndexChanged.connect(self._on_vox_ref_mode_changed)
        vr_lay.addWidget(self.vox_ref_mode_combo)

        self.vox_ref_edit = QLineEdit()
        self.vox_ref_edit.setPlaceholderText("Auto-selected from dataset (or choose custom .wav)…")
        self.vox_ref_edit.setReadOnly(True)
        vr_lay.addWidget(self.vox_ref_edit, 1)

        self.vox_ref_browse_btn = QPushButton("Browse .wav…")
        self.vox_ref_browse_btn.setObjectName("SecondaryButton")
        self.vox_ref_browse_btn.clicked.connect(self._browse_vox_ref_wav)
        vr_lay.addWidget(self.vox_ref_browse_btn)
        vr_col.addLayout(vr_lay)

        self.vox_ref_note_lbl = QLabel(
            "Tip: Anchoring with a clean 5–8s clip of your voice prevents VoxCPM2 from drifting toward its default narrator timbre."
        )
        self.vox_ref_note_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        self.vox_ref_note_lbl.setWordWrap(True)
        vr_col.addWidget(self.vox_ref_note_lbl)

        self.vox_ref_row_widget.setVisible(False)
        cfg_col.addWidget(self.vox_ref_row_widget)

        # Whisper ASR test audio input row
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

        # Action row: Mode toggle (Image), Strength slider (Image), Compare Base, 4-bit, Dry-Run, Cancel, Run
        action_row = QHBoxLayout()
        action_row.setSpacing(8)

        self.mode_single_btn = QPushButton("Base vs LoRA")
        self.mode_single_btn.setObjectName("FilterChip")
        self.mode_single_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.mode_single_btn.setCheckable(True)
        self.mode_single_btn.setChecked(True)
        self.mode_single_btn.clicked.connect(lambda: self.set_eval_mode(False))
        action_row.addWidget(self.mode_single_btn)

        self.mode_grid_btn = QPushButton("Epoch Grid")
        self.mode_grid_btn.setObjectName("FilterChip")
        self.mode_grid_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.mode_grid_btn.setCheckable(True)
        self.mode_grid_btn.setChecked(False)
        self.mode_grid_btn.setToolTip("Epoch × Strength Grid: compare saved checkpoints side-by-side at Strengths 0.5, 0.8, and 1.0")
        self.mode_grid_btn.clicked.connect(lambda: self.set_eval_mode(True))
        action_row.addWidget(self.mode_grid_btn)

        self.strength_lbl = QLabel("Strength: 0.85")
        self.strength_lbl.setFixedWidth(92)
        action_row.addWidget(self.strength_lbl)

        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setRange(0, 150)
        self.strength_slider.setValue(85)
        self.strength_slider.setFixedWidth(108)
        self.strength_slider.valueChanged.connect(
            lambda v: self.strength_lbl.setText(f"Strength: {v / 100.0:.2f}")
        )
        action_row.addWidget(self.strength_slider)

        self.compare_check = QCheckBox("Compare Base")
        self.compare_check.setToolTip("Generate both Base Model and Trained LoRA outputs side-by-side.")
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

        self.status_lbl = QLabel("Ready — choose a trained LoRA and click the button above to test.")
        self.status_lbl.setObjectName("HelperText")
        self.status_lbl.setWordWrap(True)
        cfg_col.addWidget(self.status_lbl)

        layout.addWidget(cfg_card)

        # Output comparison stack (0 = Images, 1 = Text / ASR, 2 = Voice TTS Side-by-Side Player, 3 = Image Epoch Grid)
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

        # 2: Side-by-side built-in Voice TTS Player (Base Voice vs Your Trained Voice LoRA)
        tts_panel = QWidget()
        tts_outer = QVBoxLayout(tts_panel)
        tts_outer.setContentsMargins(0, 0, 0, 0)
        tts_outer.setSpacing(10)

        voice_cards_row = QHBoxLayout()
        voice_cards_row.setSpacing(14)

        # Base Voice Card
        base_v_card = QFrame()
        base_v_card.setObjectName("Card")
        bvl = QVBoxLayout(base_v_card)
        bvl.setContentsMargins(16, 14, 16, 14)
        bvl.setSpacing(8)
        base_hdr_row = QHBoxLayout()
        base_hdr_row.setSpacing(6)
        self.base_voice_hdr = QLabel("Base Voice (Default)")
        self.base_voice_hdr.setObjectName("SectionTitle")
        self.base_voice_hdr.setWordWrap(True)
        base_hdr_row.addWidget(self.base_voice_hdr, 1)
        self.base_voice_help_badge = self._make_help_badge(
            "Stock model with your LoRA OFF so you can hear an apples-to-apples 'before training' baseline."
        )
        base_hdr_row.addWidget(self.base_voice_help_badge, 0, Qt.AlignmentFlag.AlignTop)
        bvl.addLayout(base_hdr_row)

        self.base_voice_desc = QLabel(
            "Stock model with your LoRA OFF. Use this as your 'before training' baseline to hear how much your LoRA changed the voice."
        )
        self.base_voice_desc.setStyleSheet(
            f"font-size: 11.5px; color: {PALETTE['text_secondary']}; background: transparent;"
        )
        self.base_voice_desc.setWordWrap(True)
        bvl.addWidget(self.base_voice_desc)

        self.base_voice_meta = QLabel("Click 'Speak & Compare' above to synthesize the base reference voice.")
        self.base_voice_meta.setObjectName("MutedText")
        self.base_voice_meta.setWordWrap(True)
        bvl.addWidget(self.base_voice_meta)

        self.base_waveform = WaveformPreviewWidget(PALETTE["accent"])
        bvl.addWidget(self.base_waveform)

        bv_btns = QHBoxLayout()
        bv_btns.setSpacing(8)
        self.play_base_btn = QPushButton("▶  Play Base Voice")
        self.play_base_btn.setObjectName("PrimaryButton")
        self.play_base_btn.setEnabled(False)
        self.play_base_btn.clicked.connect(lambda: self._toggle_voice_playback("base"))
        bv_btns.addWidget(self.play_base_btn)

        self.open_base_wav_btn = QPushButton("Open .wav")
        self.open_base_wav_btn.setObjectName("SecondaryButton")
        self.open_base_wav_btn.setEnabled(False)
        self.open_base_wav_btn.clicked.connect(lambda: self._open_file(self._last_base_audio))
        bv_btns.addWidget(self.open_base_wav_btn)
        bv_btns.addStretch()
        bvl.addLayout(bv_btns)
        bvl.addStretch()
        voice_cards_row.addWidget(base_v_card, 1)

        # Standalone Trained LoRA Card (shown automatically for 3-way VoxCPM2 comparison when ref clip is active)
        self.standalone_v_card = QFrame()
        self.standalone_v_card.setObjectName("Card")
        self.standalone_v_card.setVisible(False)
        svl = QVBoxLayout(self.standalone_v_card)
        svl.setContentsMargins(16, 14, 16, 14)
        svl.setSpacing(8)
        st_hdr_row = QHBoxLayout()
        st_hdr_row.setSpacing(6)
        self.standalone_voice_hdr = QLabel("Trained LoRA Alone — No Ref")
        self.standalone_voice_hdr.setObjectName("SectionTitle")
        self.standalone_voice_hdr.setWordWrap(True)
        st_hdr_row.addWidget(self.standalone_voice_hdr, 1)
        self.standalone_voice_help_badge = self._make_help_badge(
            "How to judge: No reference clip is passed here — 100% of the voice comes from your LoRA weights. "
            "If this sounds clearly like you with relaxed pacing, your training succeeded! Prefer this card when your LoRA is strong."
        )
        st_hdr_row.addWidget(self.standalone_voice_help_badge, 0, Qt.AlignmentFlag.AlignTop)
        svl.addLayout(st_hdr_row)

        self.standalone_voice_desc = QLabel(
            "Your trained LoRA speaking purely from memory (no reference clip). "
            "Best test of how deeply your voice was learned — often the most natural once your LoRA is strong."
        )
        self.standalone_voice_desc.setStyleSheet(
            f"font-size: 11.5px; color: {PALETTE['text_secondary']}; background: transparent;"
        )
        self.standalone_voice_desc.setWordWrap(True)
        svl.addWidget(self.standalone_voice_desc)

        self.standalone_voice_meta = QLabel("Click 'Speak & Compare' above to hear your trained LoRA speaking on its own.")
        self.standalone_voice_meta.setObjectName("MutedText")
        self.standalone_voice_meta.setWordWrap(True)
        svl.addWidget(self.standalone_voice_meta)

        self.standalone_waveform = WaveformPreviewWidget("#A78BFA")
        svl.addWidget(self.standalone_waveform)

        sv_btns = QHBoxLayout()
        sv_btns.setSpacing(8)
        self.play_standalone_btn = QPushButton("▶  Play Standalone")
        self.play_standalone_btn.setObjectName("PrimaryButton")
        self.play_standalone_btn.setEnabled(False)
        self.play_standalone_btn.clicked.connect(lambda: self._toggle_voice_playback("standalone"))
        sv_btns.addWidget(self.play_standalone_btn)

        self.save_standalone_wav_btn = QPushButton("Save Clip As…")
        self.save_standalone_wav_btn.setObjectName("SecondaryButton")
        self.save_standalone_wav_btn.setEnabled(False)
        self.save_standalone_wav_btn.setToolTip("Save your standalone Trained LoRA voice clip (.wav) to disk.")
        self.save_standalone_wav_btn.clicked.connect(self._save_standalone_audio_as)
        sv_btns.addWidget(self.save_standalone_wav_btn)

        self.open_standalone_wav_btn = QPushButton("Open .wav")
        self.open_standalone_wav_btn.setObjectName("SecondaryButton")
        self.open_standalone_wav_btn.setEnabled(False)
        self.open_standalone_wav_btn.clicked.connect(lambda: self._open_file(self._last_lora_standalone_audio))
        sv_btns.addWidget(self.open_standalone_wav_btn)
        sv_btns.addStretch()
        svl.addLayout(sv_btns)
        svl.addStretch()
        voice_cards_row.addWidget(self.standalone_v_card, 1)

        # Trained Voice Card
        lora_v_card = QFrame()
        lora_v_card.setObjectName("Card")
        lvl = QVBoxLayout(lora_v_card)
        lvl.setContentsMargins(16, 14, 16, 14)
        lvl.setSpacing(8)
        lora_hdr_row = QHBoxLayout()
        lora_hdr_row.setSpacing(6)
        self.lora_voice_hdr = QLabel("Your Trained Voice LoRA")
        self.lora_voice_hdr.setObjectName("SectionTitle")
        self.lora_voice_hdr.setWordWrap(True)
        lora_hdr_row.addWidget(self.lora_voice_hdr, 1)
        self.lora_voice_help_badge = self._make_help_badge(
            "Your fine-tuned voice adapter speaking the test sentence above. Compare timbre, cadence, and clarity against Base."
        )
        lora_hdr_row.addWidget(self.lora_voice_help_badge, 0, Qt.AlignmentFlag.AlignTop)
        lvl.addLayout(lora_hdr_row)

        self.lora_voice_desc = QLabel(
            "Your fine-tuned voice adapter speaking the test sentence above. Compare timbre, natural cadence, and pronunciation against the Base Voice."
        )
        self.lora_voice_desc.setStyleSheet(
            f"font-size: 11.5px; color: {PALETTE['text_secondary']}; background: transparent;"
        )
        self.lora_voice_desc.setWordWrap(True)
        lvl.addWidget(self.lora_voice_desc)

        self.tts_result_lbl = QLabel("Click 'Speak & Compare' above to hear your trained voice right inside LoRA Studio.")
        self.tts_result_lbl.setObjectName("MutedText")
        self.tts_result_lbl.setWordWrap(True)
        lvl.addWidget(self.tts_result_lbl)

        self.lora_waveform = WaveformPreviewWidget(PALETTE["success"])
        lvl.addWidget(self.lora_waveform)

        lv_btns = QHBoxLayout()
        lv_btns.setSpacing(8)
        self.play_lora_btn = QPushButton("▶  Play Trained Voice")
        self.play_lora_btn.setObjectName("SuccessButton")
        self.play_lora_btn.setEnabled(False)
        self.play_lora_btn.clicked.connect(lambda: self._toggle_voice_playback("lora"))
        lv_btns.addWidget(self.play_lora_btn)

        self.save_lora_wav_btn = QPushButton("Save Clip As…")
        self.save_lora_wav_btn.setObjectName("SecondaryButton")
        self.save_lora_wav_btn.setEnabled(False)
        self.save_lora_wav_btn.clicked.connect(self._save_lora_audio_as)
        lv_btns.addWidget(self.save_lora_wav_btn)

        self.open_lora_wav_btn = QPushButton("Open .wav")
        self.open_lora_wav_btn.setObjectName("SecondaryButton")
        self.open_lora_wav_btn.setEnabled(False)
        self.open_lora_wav_btn.clicked.connect(lambda: self._open_file(self._last_lora_audio))
        lv_btns.addWidget(self.open_lora_wav_btn)
        lv_btns.addStretch()
        lvl.addLayout(lv_btns)
        lvl.addStretch()
        voice_cards_row.addWidget(lora_v_card, 1)

        tts_outer.addLayout(voice_cards_row, 1)
        self.out_stack.addWidget(tts_panel)

        # 3: Epoch × Strength visual evaluation grid (Image LoRAs)
        grid_card = QFrame()
        grid_card.setObjectName("Card")
        grid_outer = QVBoxLayout(grid_card)
        grid_outer.setContentsMargins(14, 12, 14, 12)
        grid_outer.setSpacing(8)

        self.grid_hdr_lbl = QLabel("Epoch × Strength Evaluation Grid")
        self.grid_hdr_lbl.setObjectName("SectionTitle")
        grid_outer.addWidget(self.grid_hdr_lbl)

        grid_scroll = QScrollArea()
        grid_scroll.setWidgetResizable(True)
        grid_inner = QWidget()
        grid_inner.setStyleSheet("background: transparent;")
        self.eval_grid_layout = QGridLayout(grid_inner)
        self.eval_grid_layout.setContentsMargins(0, 0, 0, 0)
        self.eval_grid_layout.setSpacing(10)
        grid_scroll.setWidget(grid_inner)
        grid_outer.addWidget(grid_scroll, 1)
        self.out_stack.addWidget(grid_card)

        layout.addWidget(self.out_stack, 1)
        self.refresh_from_config()

    def _make_help_badge(self, tooltip_text: str) -> QLabel:
        badge = QLabel("?")
        badge.setFixedSize(20, 20)
        badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        badge.setToolTip(tooltip_text)
        badge.setCursor(Qt.CursorShape.WhatsThisCursor)
        badge.setStyleSheet(
            f"background-color: {PALETTE['bg_canvas']}; color: {PALETTE['accent_soft']}; "
            f"border: 1px solid {PALETTE['border']}; border-radius: 10px; font-size: 11px; font-weight: 700;"
        )
        return badge

    def _update_voice_card_explanations(self, fam: ModelFamily, ref_active: bool, proj_lbl: str = "Your Voice") -> None:
        """Keep the plain-English descriptions and '?' tooltips on the 2-way/3-way Voice audio cards crystal clear."""
        if fam == ModelFamily.VOXCPM2 and ref_active:
            self.base_voice_hdr.setText("Base + Ref — Zero-Shot, No Training")
            self.base_voice_desc.setText(
                "Stock model with your LoRA OFF, doing a quick impression from one 6-second clip. "
                "Use this as your 'before training' baseline."
            )
            self.base_voice_help_badge.setToolTip(
                "How to judge: Listen to the stock VoxCPM2 model's accent, pacing, and energy when given only one 6-second clip. "
                "Your trained LoRA should sound noticeably more natural and consistently like you."
            )

            self.standalone_voice_hdr.setText("Trained LoRA Alone — No Ref")
            self.standalone_voice_desc.setText(
                "Your trained LoRA speaking purely from memory (no reference clip). "
                "Best test of how deeply your voice was learned — often the most natural once your LoRA is strong."
            )
            self.standalone_voice_help_badge.setToolTip(
                "How to judge: No reference clip is passed here — 100% of the voice comes from your trained LoRA weights. "
                "If this sounds genuinely like you with relaxed pacing, your training succeeded! Prefer this take when your LoRA is strong."
            )

            self.lora_voice_hdr.setText("Trained LoRA + Ref — Combined")
            self.lora_voice_desc.setText(
                "Your trained LoRA steered by the 6-second reference clip. "
                "Helpful for early/light LoRAs; if a strong LoRA sounds slightly tight or robotic here, prefer Standalone LoRA."
            )
            self.lora_voice_help_badge.setToolTip(
                "How to judge: Combines your LoRA weights with the 6-second reference clip. "
                "Great for early checkpoints or small datasets; on strong LoRAs, double-conditioning can feel slightly tighter than Standalone LoRA."
            )
        else:
            if fam == ModelFamily.VOXCPM2:
                base_lbl = "VoxCPM2 (48 kHz)"
            elif fam == ModelFamily.ORPHEUS_3B:
                base_lbl = "Orpheus 3B ('tara')"
            else:
                base_lbl = "SpeechT5"
            self.base_voice_hdr.setText(f"Base Voice (Default {base_lbl})")
            self.base_voice_desc.setText(
                "Stock model with your LoRA OFF. Use this as your 'before training' baseline to hear how much your LoRA changed the voice."
            )
            self.base_voice_help_badge.setToolTip(
                "How to judge: This is the unmodified base model speaking the exact same sentence with the same random seed."
            )
            self.lora_voice_hdr.setText(f"Your Trained Voice LoRA ({proj_lbl})")
            self.lora_voice_desc.setText(
                "Your fine-tuned voice adapter speaking the test sentence above. "
                "Compare timbre, natural cadence, and pronunciation against the Base Voice."
            )
            self.lora_voice_help_badge.setToolTip(
                "How to judge: Listen for your natural timbre, phrasing, and crisp pronunciation. "
                "If it sounds over-trained or robotic, switch to an earlier epoch in the Checkpoint dropdown."
            )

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
        img_lbl.setMinimumHeight(280)
        img_lbl.setStyleSheet(
            f"background-color: {PALETTE['bg_canvas']}; border: 1px solid {PALETTE['border']}; "
            f"border-radius: 8px; color: {PALETTE['text_muted']};"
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
        if not path:
            return
        p = Path(path)
        # Normalize PEFT adapter file selections (e.g. adapter_model.safetensors) to their parent adapter folder
        if p.is_file() and (p.parent / "adapter_config.json").is_file():
            p = p.parent
        self.lora_path_edit.setText(str(p))

    def _refresh_trained_lora_picker(self) -> None:
        """Populate the quick-pick dropdown with real trained LoRAs from local output folders."""
        roots = [Path(default_output_dir())]
        if self.config.output_dir:
            roots.append(Path(self.config.output_dir))
        runs = [r for r in scan_training_runs(roots) if r.is_adapter_ready]

        self._syncing_pickers = True
        try:
            current_txt = self.lora_path_edit.text().strip()
            self.lora_picker_combo.clear()
            if not runs:
                self.lora_picker_combo.addItem("No trained LoRAs found yet (browse or use Dry-Run)", "")
                return
            self.lora_picker_combo.addItem("Select a trained LoRA…", "")
            matched_idx = 0
            for r in runs[:25]:
                target = r.output_file if (r.output_file and r.output_file.exists()) else r.run_dir
                if target.is_file() and (target.parent / "adapter_config.json").is_file():
                    target = target.parent
                if r.best_epoch is not None and r.best_val_loss is not None:
                    loss_part = f" • ★ Best Ep {r.best_epoch} (val {r.best_val_loss:.4f})"
                elif r.final_loss is not None:
                    loss_part = f" • Loss {r.final_loss:.3f}"
                else:
                    loss_part = ""
                label = f"{r.project_name} — {r.model_short_name} ({r.run_name}{loss_part})"
                self.lora_picker_combo.addItem(label, str(target))
                if current_txt and (
                    str(target).lower() == current_txt.lower()
                    or str(r.run_dir).lower() == str(resolve_peft_adapter_dir(current_txt)).lower()
                ):
                    matched_idx = self.lora_picker_combo.count() - 1
            self.lora_picker_combo.setCurrentIndex(matched_idx)
        finally:
            self._syncing_pickers = False

    def _refresh_checkpoint_picker(self, lora_txt: str) -> None:
        self._discovered_checkpoints = discover_run_checkpoints(lora_txt) if lora_txt else []
        has_multiple = len(self._discovered_checkpoints) > 1
        self.ckpt_lbl.setVisible(has_multiple)
        self.checkpoint_combo.setVisible(has_multiple)
        if not has_multiple:
            return

        # Identify the enclosing run folder so we auto-select the ★ Best checkpoint once per newly loaded run
        final_entry = next((c for c in self._discovered_checkpoints if c.is_final), self._discovered_checkpoints[-1])
        run_root = final_entry.path if final_entry.path.is_dir() else final_entry.path.parent
        try:
            run_key = str(run_root.resolve()).lower()
        except OSError:
            run_key = str(run_root).lower()

        norm_cur = str(resolve_peft_adapter_dir(lora_txt)).lower()
        raw_cur = lora_txt.lower()
        best_idx: Optional[int] = None
        for idx, ck in enumerate(self._discovered_checkpoints):
            if ck.is_best:
                best_idx = idx
                break

        # Auto-select ★ Best checkpoint when landing on a new run's root (never fights manual epoch switching!)
        at_run_root = raw_cur == run_key or norm_cur == run_key or raw_cur == str(final_entry.path).lower()
        auto_switched_path: Optional[str] = None

        self._syncing_pickers = True
        try:
            self.checkpoint_combo.clear()
            sel_idx = len(self._discovered_checkpoints) - 1
            for idx, ck in enumerate(self._discovered_checkpoints):
                self.checkpoint_combo.addItem(ck.label, str(ck.path))
                if str(ck.path).lower() in (raw_cur, norm_cur):
                    sel_idx = idx

            if best_idx is not None and run_key != self._last_auto_best_run_key and at_run_root:
                self._last_auto_best_run_key = run_key
                sel_idx = best_idx
                best_target = str(self._discovered_checkpoints[best_idx].path)
                if best_target.lower() not in (raw_cur, norm_cur):
                    auto_switched_path = best_target
            elif run_key != self._last_auto_best_run_key:
                self._last_auto_best_run_key = run_key

            self.checkpoint_combo.setCurrentIndex(sel_idx)
        finally:
            self._syncing_pickers = False

        if auto_switched_path:
            self.lora_path_edit.blockSignals(True)
            self.lora_path_edit.setText(auto_switched_path)
            self.lora_path_edit.blockSignals(False)
            self._detected_run_meta = resolve_lora_run_metadata(auto_switched_path)

    def _on_lora_picker_selected(self, idx: int) -> None:
        if self._syncing_pickers or idx <= 0:
            return
        target = str(self.lora_picker_combo.itemData(idx) or "").strip()
        if target and target != self.lora_path_edit.text().strip():
            self.lora_path_edit.setText(target)

    def _on_checkpoint_selected(self, idx: int) -> None:
        if self._syncing_pickers or idx < 0:
            return
        target = str(self.checkpoint_combo.itemData(idx) or "").strip()
        if target and target != self.lora_path_edit.text().strip():
            self.lora_path_edit.setText(target)

    def _on_lora_path_changed(self, path: str) -> None:
        self._detected_run_meta = resolve_lora_run_metadata(path.strip())
        self.refresh_from_config()

    def _effective_target(self) -> Dict[str, Any]:
        """Return effective modality/model/base/4-bit settings from run config.json if present, else Step 1 config."""
        if self._detected_run_meta:
            return dict(self._detected_run_meta)
        return {
            "project_name": self.config.project_name,
            "modality": self.config.modality,
            "model_family": self.config.model_family,
            "base_model": self.config.base_model,
            "use_4bit_qlora": self.config.use_4bit_qlora,
            "system_prompt": self.config.system_prompt,
            "trigger_word": self.config.trigger_word,
            "speaker_name": self.config.speaker_name,
            "dataset_dir": self.config.dataset_dir,
            "voice_excluded_clips": list(self.config.voice_excluded_clips),
            "whisper_language": self.config.whisper_language,
            "seed": self.config.seed,
            "config_path": "",
        }

    def refresh_from_config(self) -> None:
        self._refresh_trained_lora_picker()
        eff = self._effective_target()
        mod = Modality(eff["modality"])
        fam = ModelFamily(eff["model_family"])
        mspec = get_model_spec(fam)
        is_img = mod == Modality.IMAGE
        is_txt = mod == Modality.TEXT
        is_whisper = fam in (ModelFamily.WHISPER_SMALL, ModelFamily.WHISPER_MEDIUM)
        is_tts = mod == Modality.VOICE and not is_whisper

        self.prompt_row_widget.setVisible(not is_whisper)
        self.voice_presets_row.setVisible(is_tts)
        self.vox_ref_row_widget.setVisible(fam == ModelFamily.VOXCPM2)
        if fam == ModelFamily.VOXCPM2:
            self._sync_vox_ref_display(eff)
        self.audio_row_widget.setVisible(is_whisper)
        self.mode_single_btn.setVisible(is_img)
        self.mode_grid_btn.setVisible(is_img)
        if not is_img and self._grid_mode:
            self._grid_mode = False
            self.mode_single_btn.setChecked(True)
            self.mode_grid_btn.setChecked(False)
        supports_strength = (is_img or fam == ModelFamily.VOXCPM2) and not self._grid_mode
        self.strength_lbl.setVisible(supports_strength)
        self.strength_slider.setVisible(supports_strength)
        self.compare_check.setVisible(not self._grid_mode)
        self.use_4bit_check.setVisible(mspec.supports_qlora or is_txt)
        self.use_4bit_check.setChecked(bool(eff["use_4bit_qlora"]))

        lora_txt = self.lora_path_edit.text().strip()
        self._refresh_checkpoint_picker(lora_txt)
        self._refresh_advice_banner(lora_txt, modality=mod.value, model_family=fam.value)

        # Modality-tailored subtitle & metadata line
        if is_tts:
            if fam == ModelFamily.VOXCPM2:
                base_lbl = "VoxCPM2 (48 kHz)"
            elif fam == ModelFamily.ORPHEUS_3B:
                base_lbl = "Orpheus 3B ('tara')"
            else:
                base_lbl = "SpeechT5"
            self.page_subtitle.setText(
                f"Type any sentence (or click a sample below) and listen to your Trained Voice vs Base {base_lbl} right inside LoRA Studio."
            )
            proj_lbl = eff.get("project_name") or self.config.project_name or "Your Voice"
            vox_ref_active = fam == ModelFamily.VOXCPM2 and str(self.vox_ref_mode_combo.currentData() or "auto") != "none"
            self._update_voice_card_explanations(fam, ref_active=vox_ref_active, proj_lbl=proj_lbl)
        elif is_whisper:
            self.page_subtitle.setText(
                "Pick a short .wav recording below to compare Base Whisper vs your fine-tuned Whisper transcription side-by-side."
            )
        elif is_txt:
            self.page_subtitle.setText(
                "Send a prompt to compare your fine-tuned LLM's tone and accuracy against the base model, then export an Ollama Modelfile."
            )
        else:
            self.page_subtitle.setText(
                "Compare Base vs LoRA side-by-side or run an Epoch × Strength grid to pick your best checkpoint, then export straight to your tools."
            )

        if eff.get("config_path"):
            q_note = " • 4-Bit NF4" if eff["use_4bit_qlora"] else ""
            ck_note = f" • {len(self._discovered_checkpoints)} checkpoint(s) available" if self._discovered_checkpoints else ""
            self.detected_meta_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['success_soft']}; background: transparent;")
            self.detected_meta_lbl.setText(
                f"✓ Auto-detected from run config.json: {mspec.short_name} ({eff['base_model']}){q_note}{ck_note}"
            )
        else:
            q_note = " • 4-Bit NF4" if eff["use_4bit_qlora"] else ""
            self.detected_meta_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_muted']}; background: transparent;")
            self.detected_meta_lbl.setText(
                f"Using active Step 1 model: {mspec.short_name} ({eff['base_model']}){q_note} "
                "(pick a trained LoRA above to auto-detect its base model & checkpoints)"
            )

        # Prevent stale image prompts (e.g. "ohwx_..., warm natural lighting") from leaking into Voice or Text mode!
        cur_prompt = self.prompt_edit.text().strip()
        looks_like_image_prompt = cur_prompt.lower().startswith("ohwx_") or "warm natural lighting, sharp focus" in cur_prompt.lower()
        modality_changed = self._last_prompt_modality is not None and self._last_prompt_modality != mod

        if is_img:
            self.out_stack.setCurrentIndex(3 if self._grid_mode else 0)
            self.prompt_label.setText("Image Prompt:")
            self.prompt_edit.setPlaceholderText("e.g. ohwx_subject portrait in warm golden hour lighting")
            self.run_btn.setText("▶  Run Epoch Grid" if self._grid_mode else "▶  Generate && Compare")
            tw = eff.get("trigger_word") or self.config.trigger_word
            if (not cur_prompt or modality_changed) and tw:
                self.prompt_edit.setText(f"{tw}, warm natural lighting, sharp focus")
        elif is_txt:
            self.out_stack.setCurrentIndex(1)
            self.prompt_label.setText("Chat Prompt:")
            self.prompt_edit.setPlaceholderText("Type a question or task to test your LLM LoRA...")
            self.run_btn.setText("▶  Chat && Compare")
            if not cur_prompt or looks_like_image_prompt or modality_changed:
                self.prompt_edit.setText(DEFAULT_TEXT_PROMPT)
        elif is_whisper:
            self.out_stack.setCurrentIndex(1)
            self.run_btn.setText("▶  Transcribe && Compare")
        else:
            self.out_stack.setCurrentIndex(2)
            self.prompt_label.setText("Sentence to Speak:")
            self.prompt_edit.setPlaceholderText("Type a natural sentence for your trained voice to speak...")
            self.run_btn.setText("▶  Speak && Compare")
            if not cur_prompt or looks_like_image_prompt or modality_changed:
                self.prompt_edit.setText(VOICE_TEST_PRESETS[0][1])

        self._last_prompt_modality = mod

    def set_eval_mode(self, grid_mode: bool) -> None:
        self._grid_mode = grid_mode
        self.mode_single_btn.setChecked(not grid_mode)
        self.mode_grid_btn.setChecked(grid_mode)
        self.refresh_from_config()

    def _refresh_advice_banner(self, lora_path: str, *, modality: str = "", model_family: str = "") -> None:
        adv = analyze_training_advice(lora_path or None, modality=modality, model_family=model_family)
        banner_name = {"ok": "SuccessBanner", "warn": "WarningBanner"}.get(adv["status"], "InfoBanner")
        self.advice_banner.setObjectName(banner_name)
        self.advice_banner.style().unpolish(self.advice_banner)
        self.advice_banner.style().polish(self.advice_banner)
        src = adv.get("source_label", "Rule of thumb")
        self.advice_lbl.setText(
            f"<span style='color:{PALETTE['text_muted']}; font-size:10px; font-weight:700;'>[{src.upper()}]</span>  "
            f"<b>{adv['headline']}:</b> {adv['advice']}"
        )
        nb = self._find_run_notebook(lora_path)
        self.notebook_btn.setVisible(nb is not None)

    def _find_run_notebook(self, lora_path: str) -> Optional[Path]:
        if not lora_path:
            return None
        p = Path(lora_path)
        rdir = p if p.is_dir() else p.parent
        for cand in (rdir / "lab_notebook.html", rdir.parent / "lab_notebook.html"):
            if cand.is_file():
                return cand
        return None

    def _open_run_notebook(self) -> None:
        nb = self._find_run_notebook(self.lora_path_edit.text().strip())
        if nb is not None:
            self._open_file(nb)

    def _on_export_clicked(self) -> None:
        path = self.lora_path_edit.text().strip()
        if not path or not Path(path).exists():
            QMessageBox.information(
                self,
                "Select a Trained LoRA First",
                "Pick a trained LoRA from the dropdown above first, then click Export LoRA…",
            )
            return
        self.export_lora_requested.emit(path)

    def _browse_lora_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Trained LoRA File", self.config.output_dir or str(Path.home()), "LoRA Weights (*.safetensors);;All Files (*)"
        )
        if path:
            self.set_lora_path(path)

    def _browse_lora_dir(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Trained LoRA Folder", self.config.output_dir or str(Path.home()))
        if folder:
            self.set_lora_path(folder)

    def _browse_test_wav(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Test Audio Clip", str(Path.home()), "Audio Files (*.wav *.flac *.mp3);;All Files (*)"
        )
        if path:
            self.audio_in_edit.setText(path)

    def _on_vox_ref_mode_changed(self, _idx: int = 0) -> None:
        eff = self._effective_target()
        self._sync_vox_ref_display(eff)
        fam = ModelFamily(eff["model_family"])
        if fam == ModelFamily.VOXCPM2:
            proj_lbl = eff.get("project_name") or self.config.project_name or "Your Voice"
            ref_active = str(self.vox_ref_mode_combo.currentData() or "auto") != "none"
            self._update_voice_card_explanations(fam, ref_active=ref_active, proj_lbl=proj_lbl)

    def _browse_vox_ref_wav(self) -> None:
        eff = self._effective_target()
        start = str(eff.get("dataset_dir") or self.config.dataset_dir or Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Reference Voice Clip (.wav)",
            start,
            "Audio Files (*.wav *.flac *.mp3 *.ogg);;All Files (*)",
        )
        if path:
            idx_custom = self.vox_ref_mode_combo.findData("custom")
            if idx_custom >= 0:
                self.vox_ref_mode_combo.setCurrentIndex(idx_custom)
            self.vox_ref_edit.setText(path)

    def _resolve_vox_reference_wav(self, eff: Dict[str, Any]) -> str:
        """Resolve VoxCPM2 reference_wav_path according to the Reference Voice Clip selector."""
        if str(eff.get("model_family")) != ModelFamily.VOXCPM2.value:
            return ""
        mode = str(self.vox_ref_mode_combo.currentData() or "auto")
        if mode == "none":
            return ""
        if mode == "custom":
            cand = self.vox_ref_edit.text().strip()
            return cand if (cand and Path(cand).is_file()) else ""
        # mode == "auto": pick cleanest 5-8s clip from the run's or active project's dataset_dir
        from lora_studio.core.voice_dataset import pick_best_reference_voice_clip

        ds_dir = str(eff.get("dataset_dir") or self.config.dataset_dir or "").strip()
        extra_dirs = eff.get("extra_voice_dataset_dirs") if "extra_voice_dataset_dirs" in eff else self.config.extra_voice_dataset_dirs
        disabled_dirs = eff.get("disabled_voice_dataset_dirs") if "disabled_voice_dataset_dirs" in eff else self.config.disabled_voice_dataset_dirs
        excl = eff.get("voice_excluded_clips") or self.config.voice_excluded_clips or []
        best = (
            pick_best_reference_voice_clip(
                ds_dir,
                excluded_clips=excl,
                extra_folders=extra_dirs or (),
                disabled_folders=disabled_dirs or (),
            )
            if (ds_dir or extra_dirs)
            else None
        )
        return str(best.audio_path) if best is not None else ""

    def _sync_vox_ref_display(self, eff: Dict[str, Any]) -> None:
        mode = str(self.vox_ref_mode_combo.currentData() or "auto")
        if mode == "custom":
            self.vox_ref_edit.setReadOnly(False)
            self.vox_ref_edit.setEnabled(True)
            self.vox_ref_browse_btn.setEnabled(True)
            self.vox_ref_edit.setPlaceholderText("Pick or paste a clean 5–8s .wav file of your voice…")
        elif mode == "none":
            self.vox_ref_edit.setReadOnly(True)
            self.vox_ref_edit.setEnabled(False)
            self.vox_ref_browse_btn.setEnabled(False)
            self.vox_ref_edit.setText("")
            self.vox_ref_edit.setPlaceholderText("Standalone LoRA (no reference voice clip passed)")
        else:
            self.vox_ref_edit.setReadOnly(True)
            self.vox_ref_edit.setEnabled(True)
            self.vox_ref_browse_btn.setEnabled(True)
            auto_path = self._resolve_vox_reference_wav(eff)
            if auto_path:
                self.vox_ref_edit.setText(auto_path)
            else:
                self.vox_ref_edit.setText("")
                self.vox_ref_edit.setPlaceholderText("No dataset clips found — pick a custom .wav or set Dataset Folder on Step 2")

    def _open_file(self, path: Optional[Path]) -> None:
        if path and path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.resolve())))

    def _toggle_voice_playback(self, side: str) -> None:
        target = {
            "base": self._last_base_audio,
            "standalone": self._last_lora_standalone_audio,
            "lora": self._last_lora_audio,
        }.get(side)
        if self._audio_player.is_playing and self._playing_side == side:
            self._audio_player.stop_playback()
            return
        if target is None or not target.is_file():
            return
        self._playing_side = side
        self.play_base_btn.setText("■  Stop" if side == "base" else "▶  Play Base Voice")
        self.play_standalone_btn.setText("■  Stop" if side == "standalone" else "▶  Play Standalone")
        self.play_lora_btn.setText("■  Stop" if side == "lora" else "▶  Play Trained Voice")
        if not self._audio_player.play_wav(target):
            self._on_audio_playback_finished()
            self._open_file(target)

    def _on_audio_playback_finished(self) -> None:
        self._playing_side = ""
        self.play_base_btn.setText("▶  Play Base Voice")
        self.play_standalone_btn.setText("▶  Play Standalone")
        self.play_lora_btn.setText("▶  Play Trained Voice")

    def _save_standalone_audio_as(self) -> None:
        if self._last_lora_standalone_audio is None or not self._last_lora_standalone_audio.is_file():
            return
        slug = self.config.safe_project_slug() or "trained_voice"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Save Standalone LoRA Voice Clip",
            str(Path.home() / f"{slug}_standalone_sample.wav"),
            "WAV Audio (*.wav)",
        )
        if dest:
            shutil.copy2(self._last_lora_standalone_audio, dest)
            self.status_lbl.setText(f"Saved standalone voice sample to: {dest}")

    def _save_lora_audio_as(self) -> None:
        if self._last_lora_audio is None or not self._last_lora_audio.is_file():
            return
        slug = self.config.safe_project_slug() or "trained_voice"
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "Save Synthesized Voice Clip",
            str(Path.home() / f"{slug}_sample.wav"),
            "WAV Audio (*.wav)",
        )
        if dest:
            shutil.copy2(self._last_lora_audio, dest)
            self.status_lbl.setText(f"Saved voice sample to: {dest}")

    def build_inference_request(self, out_dir: Path) -> InferenceRequest:
        """Build an InferenceRequest from the LoRA run's config.json (if found) or active Step 1 config."""
        eff = self._effective_target()
        raw_lora = self.lora_path_edit.text().strip()
        if raw_lora and eff["modality"] in (Modality.TEXT.value, Modality.VOICE.value):
            raw_lora = str(resolve_peft_adapter_dir(raw_lora))
        ref_wav_path = self._resolve_vox_reference_wav(eff)
        return InferenceRequest(
            modality=str(eff["modality"]),
            model_family=str(eff["model_family"]),
            base_model=str(eff["base_model"]),
            lora_path=raw_lora,
            prompt=self.prompt_edit.text().strip(),
            system_prompt=str(eff.get("system_prompt") or self.config.system_prompt),
            audio_input_path=self.audio_in_edit.text().strip(),
            reference_wav_path=ref_wav_path,
            lora_strength=self.strength_slider.value() / 100.0,
            compare_base=self.compare_check.isChecked(),
            seed=int(eff.get("seed", self.config.seed)),
            use_4bit=self.use_4bit_check.isChecked(),
            whisper_language=str(eff.get("whisper_language", self.config.whisper_language)),
            speaker_name=str(eff.get("speaker_name") or self.config.speaker_name),
            greedy=True,
            output_dir=str(out_dir),
            dry_run=self.dry_run_check.isChecked(),
        )

    def run_test(self) -> None:
        if self.is_running():
            return
        self._audio_player.stop_playback()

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
                "Pick a trained LoRA from the dropdown above or browse to its folder (or enable Dry-Run).",
            )
            return

        if self._grid_mode:
            self._start_epoch_strength_grid(lora_path, dry=dry)
            return

        self._grid_queue = []
        self._grid_active_job = None
        run_id = uuid.uuid4().hex[:8]
        tmp_dir = Path(tempfile.gettempdir()) / "lora_studio_infer" / run_id
        tmp_dir.mkdir(parents=True, exist_ok=True)

        req = self.build_inference_request(tmp_dir)
        self._launch_inference_request(req, tmp_dir)

    def _start_epoch_strength_grid(self, lora_path: str, *, dry: bool) -> None:
        """Build and run a sequential Epoch × Strength evaluation grid."""
        checkpoints = list(self._discovered_checkpoints[:3])
        if not checkpoints:
            checkpoints = [
                CheckpointEntry(
                    label="Final",
                    epoch=self.config.epochs,
                    path=Path(lora_path) if lora_path else Path("dry_run_final"),
                    is_final=True,
                )
            ]
        strengths = [0.5, 0.8, 1.0]

        while self.eval_grid_layout.count():
            child = self.eval_grid_layout.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()
        self._grid_cells.clear()

        corner = QLabel("Checkpoint \\ Strength")
        corner.setStyleSheet(f"font-size: 11px; font-weight: 700; color: {PALETTE['text_muted']};")
        self.eval_grid_layout.addWidget(corner, 0, 0)
        for col_idx, strength in enumerate(strengths, start=1):
            sh = QLabel(f"Strength {strength:.1f}")
            sh.setAlignment(Qt.AlignmentFlag.AlignCenter)
            sh.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {PALETTE['accent_soft']};")
            self.eval_grid_layout.addWidget(sh, 0, col_idx)

        self._grid_queue = []
        for row_idx, ck in enumerate(checkpoints, start=1):
            rlbl = QLabel(ck.label)
            rlbl.setStyleSheet(f"font-size: 12px; font-weight: 700; color: {PALETTE['text_primary']};")
            self.eval_grid_layout.addWidget(rlbl, row_idx, 0)
            for col_idx, strength in enumerate(strengths, start=1):
                cell = QLabel("Queued…")
                cell.setAlignment(Qt.AlignmentFlag.AlignCenter)
                cell.setMinimumSize(140, 140)
                cell.setStyleSheet(
                    f"background-color: {PALETTE['bg_canvas']}; border: 1px solid {PALETTE['border']}; "
                    f"border-radius: 8px; color: {PALETTE['text_muted']}; font-size: 11px;"
                )
                self.eval_grid_layout.addWidget(cell, row_idx, col_idx)
                self._grid_cells[(ck.label, strength)] = cell
                self._grid_queue.append((ck, strength))

        self._grid_total_jobs = len(self._grid_queue)
        self.grid_hdr_lbl.setText(
            f"Epoch × Strength Grid ({len(checkpoints)} checkpoint(s) × {len(strengths)} strengths)"
        )
        self.out_stack.setCurrentIndex(3)
        self._dispatch_next_grid_job()

    def _dispatch_next_grid_job(self) -> None:
        if not self._grid_queue:
            self._grid_active_job = None
            self.run_btn.setEnabled(True)
            self.cancel_btn.setEnabled(False)
            self.status_lbl.setText("Done ✓ — Compare every Epoch × Strength cell above to pick your best checkpoint.")
            return

        ck, strength = self._grid_queue.pop(0)
        self._grid_active_job = (ck, strength)
        done_so_far = self._grid_total_jobs - len(self._grid_queue)
        cell = self._grid_cells.get((ck.label, strength))
        if cell is not None:
            cell.setText(f"Rendering\n{ck.label} @ {strength:.1f}…")

        run_id = uuid.uuid4().hex[:8]
        tmp_dir = Path(tempfile.gettempdir()) / "lora_studio_infer" / f"grid_{run_id}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        req = self.build_inference_request(tmp_dir)
        req.lora_path = str(ck.path)
        req.lora_strength = strength
        req.compare_base = False
        self.status_lbl.setText(f"Grid {done_so_far}/{self._grid_total_jobs}: {ck.label} @ strength {strength:.1f}…")
        self._launch_inference_request(req, tmp_dir)

    def _launch_inference_request(self, req: InferenceRequest, tmp_dir: Path) -> None:
        req_file = req.save_json(tmp_dir / "infer_request.json")
        self._stdout_buffer = ""
        self._received_terminal_event = False
        self.run_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        if self._grid_active_job is None:
            self.status_lbl.setText("Starting isolated inference worker…")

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
        self._received_terminal_event = True
        self._grid_queue.clear()
        self._grid_active_job = None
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
            self._received_terminal_event = True
            self.status_lbl.setText(f"Error: {evt.get('message', '')}")
        elif etype == "infer_result":
            self._received_terminal_event = True
            mod = evt.get("modality")
            if mod == "image" and self._grid_active_job is not None:
                ck, strength = self._grid_active_job
                lora_p = evt.get("lora_image", "")
                cell = self._grid_cells.get((ck.label, strength))
                if cell is not None and lora_p and Path(lora_p).exists():
                    reader = QImageReader(lora_p)
                    reader.setAutoTransform(True)
                    sz = reader.size()
                    if sz.isValid() and sz.width() > 0 and sz.height() > 0:
                        reader.setScaledSize(sz.scaled(QSize(160, 160), Qt.AspectRatioMode.KeepAspectRatio))
                    img = reader.read()
                    if not img.isNull():
                        cell.setPixmap(QPixmap.fromImage(img))
                        cell.setToolTip(f"{ck.label} @ strength {strength:.1f}\n{lora_p}")
                return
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
                self.status_lbl.setText("Done ✓ — Compare Base vs Trained LoRA side-by-side below.")
            elif mod in ("text", "voice_asr"):
                self.out_stack.setCurrentIndex(1)
                self.base_text_out.setPlainText(str(evt.get("base_text", "(Base comparison unchecked)")))
                self.lora_text_out.setPlainText(str(evt.get("lora_text", "")))
                self.status_lbl.setText("Done ✓ — Compare Base vs Trained LoRA replies below.")
            elif mod == "voice_tts":
                self.out_stack.setCurrentIndex(2)
                lp = evt.get("lora_audio", "")
                bp = evt.get("base_audio", "")
                sp = evt.get("lora_standalone_audio", "")
                has_emb = evt.get("has_speaker_embedding")
                ref_used = str(evt.get("reference_audio") or "").strip()
                self._last_lora_audio = Path(lp) if lp else None
                self._last_base_audio = Path(bp) if bp else None
                self._last_lora_standalone_audio = Path(sp) if sp else None

                lora_ok = bool(self._last_lora_audio and self._last_lora_audio.exists())
                base_ok = bool(self._last_base_audio and self._last_base_audio.exists())
                standalone_ok = bool(self._last_lora_standalone_audio and self._last_lora_standalone_audio.exists())

                self.play_lora_btn.setEnabled(lora_ok)
                self.save_lora_wav_btn.setEnabled(lora_ok)
                self.open_lora_wav_btn.setEnabled(lora_ok)
                self.play_base_btn.setEnabled(base_ok)
                self.open_base_wav_btn.setEnabled(base_ok)
                self.standalone_v_card.setVisible(standalone_ok)
                self.play_standalone_btn.setEnabled(standalone_ok)
                self.save_standalone_wav_btn.setEnabled(standalone_ok)
                self.open_standalone_wav_btn.setEnabled(standalone_ok)

                engine = evt.get("engine", "")
                eff_now = self._effective_target()
                proj_lbl_now = eff_now.get("project_name") or self.config.project_name or "Your Voice"
                try:
                    fam_now = ModelFamily(eff_now["model_family"])
                except Exception:
                    fam_now = ModelFamily.VOXCPM2 if engine == "voxcpm2" else ModelFamily.SPEECHT5_TTS
                self._update_voice_card_explanations(
                    fam_now,
                    ref_active=bool(engine == "voxcpm2" and ref_used),
                    proj_lbl=proj_lbl_now,
                )

                if lora_ok:
                    dur_l, sr_l = self.lora_waveform.load_wav(self._last_lora_audio)
                    if engine == "voxcpm2":
                        ref_part = f" • Ref: {Path(ref_used).name}" if ref_used else " • Standalone LoRA"
                        emb_note = f" • ✓ 48 kHz VoxCPM2 Studio Codec{ref_part}"
                    elif engine == "orpheus_3b":
                        emb_note = " • ✓ 24 kHz SNAC Studio Codec"
                    elif has_emb:
                        emb_note = " • ✓ Saved speaker x-vector loaded"
                    else:
                        emb_note = ""
                    self.tts_result_lbl.setText(f"Ready to play • {dur_l:.1f}s • {sr_l / 1000.0:.1f} kHz mono{emb_note}")
                else:
                    self.lora_waveform.clear("No trained voice generated")

                if standalone_ok:
                    dur_s, sr_s = self.standalone_waveform.load_wav(self._last_lora_standalone_audio)
                    self.standalone_voice_meta.setText(
                        f"Ready to play • {dur_s:.1f}s • {sr_s / 1000.0:.1f} kHz mono • Pure LoRA weights (no reference clip)"
                    )
                else:
                    self.standalone_waveform.clear("Standalone clip not generated")

                if base_ok:
                    dur_b, sr_b = self.base_waveform.load_wav(self._last_base_audio)
                    ref_note_b = f" • Same Ref: {Path(ref_used).name}" if (engine == "voxcpm2" and ref_used) else ""
                    self.base_voice_meta.setText(f"Ready to play • {dur_b:.1f}s • {sr_b / 1000.0:.1f} kHz mono{ref_note_b}")
                else:
                    self.base_waveform.clear("Base comparison unchecked")
                    self.base_voice_meta.setText("Enable 'Compare Base' above to compare against the Base Voice.")

                self.status_lbl.setText(
                    "Done ✓ — Compare Base + Ref (zero-shot) vs. Trained Alone vs. Trained + Ref below."
                    if standalone_ok
                    else "Done ✓ — Click Play on either card below to listen side-by-side."
                )

    def _on_error(self, proc: QProcess, err) -> None:
        if proc is not self._process:
            return
        try:
            self._on_output(proc)
        except Exception:
            pass
        if self._stdout_buffer.strip():
            self._handle_line(self._stdout_buffer)
            self._stdout_buffer = ""

        # Ignore benign post-completion / user-cancelled teardown crashes on Windows
        if self._received_terminal_event and err == QProcess.ProcessError.Crashed:
            return

        self._process = None
        self._grid_queue.clear()
        self._grid_active_job = None
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        if err == QProcess.ProcessError.FailedToStart:
            self.status_lbl.setText(f"Worker launch failed ({err}): {proc.errorString()}")
        else:
            self.status_lbl.setText(f"Inference worker stopped unexpectedly ({err}): {proc.errorString()}")

    def _on_finished(self, proc: QProcess, _code: int, _status) -> None:
        if proc is not self._process:
            return
        if self._stdout_buffer.strip():
            self._handle_line(self._stdout_buffer)
            self._stdout_buffer = ""
        self._received_terminal_event = False
        self._process = None
        if self._grid_active_job is not None:
            self._dispatch_next_grid_job()
            return
        self.run_btn.setEnabled(True)
        self.cancel_btn.setEnabled(False)

    def shutdown(self) -> None:
        self._audio_player.stop_all()
        if self._process is not None and self._process.state() != QProcess.ProcessState.NotRunning:
            self._process.kill()
