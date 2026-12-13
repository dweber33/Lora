"""Interactive Guided Dataset Builder wizard with Shot-by-Shot Coach, Per-Photo Studio & Built-In Voice Recorder."""

from __future__ import annotations

import array
import html
import re
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QBuffer, QByteArray, QEvent, QIODevice, QObject, QRectF, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QIcon, QImageReader, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

try:
    from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QAudioSource, QMediaDevices

    HAS_QT_MULTIMEDIA = True
except Exception:  # pragma: no cover - defensive fallback if QtMultimedia plugin absent
    HAS_QT_MULTIMEDIA = False

try:
    from PySide6.QtTextToSpeech import QTextToSpeech

    HAS_QT_TTS = True
except Exception:  # pragma: no cover - defensive fallback if QtTextToSpeech plugin absent
    QTextToSpeech = None  # type: ignore[assignment]
    HAS_QT_TTS = False

from lora_studio.core.dataset_builder import (
    BUILDER_SESSION_FILENAME,
    VOICE_CLIP_TARGET_PRESETS,
    VOICE_SCRIPT_CATEGORY_MAP,
    VOICE_SESSION_FILENAME,
    GoalBlueprint,
    PhotoDraft,
    VoiceClipDraft,
    VoiceDatasetTier,
    VoiceScriptLine,
    VoiceScriptPack,
    analyze_photo_drafts,
    append_custom_script_lines,
    apply_base_caption_to_unedited,
    apply_metrics_to_voice_draft,
    build_text_scaffold,
    build_voice_clip_drafts,
    classify_mic_meter_zone,
    compose_guided_caption,
    compute_audio_levels_dbfs,
    compute_coverage_progress,
    compute_square_crop_box,
    compute_voice_progress,
    create_voice_workspace,
    default_datasets_dir,
    default_include_expressive_tags_for_model,
    detect_voice_folder_pack,
    find_next_unrecorded_index,
    generate_categorized_voice_script,
    generate_tiered_voice_script,
    get_blueprint,
    get_blueprints_for_modality,
    get_voice_script_pack_spec,
    get_voice_tier_spec,
    list_voice_script_pack_specs,
    list_voice_tier_specs,
    load_image_builder_session,
    load_text_builder_session,
    load_voice_session,
    mono_floats_to_pcm16_bytes,
    pcm_bytes_to_mono_floats,
    prepare_image_dataset_from_drafts,
    replace_unrecorded_tagged_voice_drafts,
    resample_mono_floats,
    save_image_builder_session,
    save_recorded_wav,
    save_text_builder_session,
    save_voice_session,
    scan_voice_drafts_from_disk,
    split_custom_script_into_lines,
    suggest_trigger_word,
    suggest_voice_dataset_dir,
    tier_for_clip_target,
    trim_unrecorded_voice_drafts,
    upgrade_voice_workspace_tier,
)
from lora_studio.core.phonetics import (
    LinePhoneticAnalysis,
    PhoneticCoverageSummary,
    analyze_line_phonetics,
    compute_phonetic_coverage,
    parse_custom_terms,
)
from lora_studio.core.presets import (
    Modality,
    ModelFamily,
    QualityPreset,
    get_modality_spec,
    get_model_spec,
    get_preset_spec,
)
from lora_studio.core.text_dataset import TextExample, save_text_dataset
from lora_studio.core.voice_dataset import has_inline_expressive_tags
from lora_studio.ui.mic_guide_dialog import (
    MicGuideDialog,
    MicHardwareProfile,
    format_mic_dropdown_label,
    format_mic_quality_badge,
    inspect_audio_input_device,
)
from lora_studio.ui.theme import PALETTE
from lora_studio.ui.widgets import SelectableCard, install_scroll_wheel_guard


@dataclass
class DatasetBuilderResult:
    dataset_path: str
    modality: Modality
    trigger_word: str = ""
    system_prompt: str = ""
    speaker_name: str = ""
    apply_recommended_preset: bool = False
    recommended_model: Optional[ModelFamily] = None
    recommended_preset: Optional[QualityPreset] = None
    voice_dataset_tier: str = ""
    voice_clip_count: int = 0


class CropPreviewWidget(QFrame):
    """Displays an EXIF-upright photo with a live square crop overlay (Top / Center / Bottom)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(185, 185)
        self.setStyleSheet("background-color: #0B1120; border: 1px solid #26344C; border-radius: 8px;")
        self._pixmap: Optional[QPixmap] = None
        self._orig_w: int = 0
        self._orig_h: int = 0
        self._align: str = "center"
        self._show_crop: bool = True

    def set_photo(self, path: Optional[Path], align: str = "center", show_crop: bool = True) -> None:
        self._align = align
        self._show_crop = show_crop
        if path is None or not path.exists():
            self._pixmap = None
            self._orig_w = 0
            self._orig_h = 0
            self.update()
            return

        reader = QImageReader(str(path))
        reader.setAutoTransform(True)
        sz = reader.size()
        if sz.isValid() and sz.width() > 0 and sz.height() > 0:
            self._orig_w, self._orig_h = sz.width(), sz.height()
            reader.setScaledSize(sz.scaled(QSize(176, 176), Qt.AspectRatioMode.KeepAspectRatio))
        img = reader.read()
        if not img.isNull():
            self._pixmap = QPixmap.fromImage(img)
            if self._orig_w == 0:
                self._orig_w, self._orig_h = img.width(), img.height()
        else:
            self._pixmap = None
        self.update()

    def set_align(self, align: str, show_crop: bool = True) -> None:
        self._align = align
        self._show_crop = show_crop
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self._pixmap is None or self._pixmap.isNull():
            painter.setPen(QColor(PALETTE["text_muted"]))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "Select a photo\nto preview crop")
            return

        pw, ph = self._pixmap.width(), self._pixmap.height()
        x0 = (self.width() - pw) / 2.0
        y0 = (self.height() - ph) / 2.0
        painter.drawPixmap(int(x0), int(y0), self._pixmap)

        if not self._show_crop or self._align == "none" or pw <= 0 or ph <= 0:
            if self._align == "none" and pw > 0 and ph > 0:
                painter.setPen(QPen(QColor("#10B981"), 2.0))
                painter.drawRect(QRectF(x0, y0, pw, ph))
                pill = QRectF(x0 + 4, y0 + 4, min(pw - 8, 120), 18)
                painter.fillRect(pill, QColor(6, 78, 59, 200))
                painter.setPen(QColor("#A7F3D0"))
                f = painter.font()
                f.setPointSize(7)
                f.setBold(True)
                painter.setFont(f)
                painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, "Full Frame (No Crop)")
            return

        left, top, right, bottom = compute_square_crop_box(pw, ph, align=self._align)
        crop_rect = QRectF(x0 + left, y0 + top, right - left, bottom - top)

        # Darken cropped-out regions so the user sees immediately if a forehead/head would be cut off
        mask = QColor(8, 12, 24, 175)
        if top > 0:
            painter.fillRect(QRectF(x0, y0, pw, top), mask)
        if bottom < ph:
            painter.fillRect(QRectF(x0, y0 + bottom, pw, ph - bottom), mask)
        if left > 0:
            painter.fillRect(QRectF(x0, y0 + top, left, bottom - top), mask)
        if right < pw:
            painter.fillRect(QRectF(x0 + right, y0 + top, pw - right, bottom - top), mask)

        # Crisp crop square border + subtle guide crosshair
        painter.setPen(QPen(QColor("#3B82F6"), 2.0))
        painter.drawRect(crop_rect)
        painter.setPen(QPen(QColor(147, 197, 253, 90), 1.0, Qt.PenStyle.DashLine))
        third_w = crop_rect.width() / 3.0
        third_h = crop_rect.height() / 3.0
        painter.drawLine(crop_rect.left() + third_w, crop_rect.top(), crop_rect.left() + third_w, crop_rect.bottom())
        painter.drawLine(crop_rect.left() + 2 * third_w, crop_rect.top(), crop_rect.left() + 2 * third_w, crop_rect.bottom())
        painter.drawLine(crop_rect.left(), crop_rect.top() + third_h, crop_rect.right(), crop_rect.top() + third_h)
        painter.drawLine(crop_rect.left(), crop_rect.top() + 2 * third_h, crop_rect.right(), crop_rect.top() + 2 * third_h)


class AudioLevelMeterWidget(QFrame):
    """Live horizontal dBFS volume & clipping meter (-60 to 0 dBFS) with ideal target band."""

    MIN_DB = -60.0
    MAX_DB = 0.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(34)
        self.setMinimumWidth(220)
        self.setStyleSheet("background-color: #0B1120; border: 1px solid #26344C; border-radius: 6px;")
        self._rms_db: float = -60.0
        self._peak_db: float = -60.0
        self._hold_db: float = -60.0
        self._zone: str = "quiet"
        self._is_recording: bool = False

    def set_level(self, rms_dbfs: float, peak_dbfs: float, zone: str, is_recording: bool = False) -> None:
        self._rms_db = max(self.MIN_DB, min(self.MAX_DB, rms_dbfs))
        self._peak_db = max(self.MIN_DB, min(self.MAX_DB, peak_dbfs))
        if self._peak_db >= self._hold_db:
            self._hold_db = self._peak_db
        else:
            self._hold_db = max(self._peak_db, self._hold_db - 1.4)
        self._zone = zone
        self._is_recording = is_recording
        self.update()

    def reset(self) -> None:
        self._rms_db = self.MIN_DB
        self._peak_db = self.MIN_DB
        self._hold_db = self.MIN_DB
        self._zone = "quiet"
        self._is_recording = False
        self.update()

    def _db_to_x(self, db: float, pad: float, usable_w: float) -> float:
        clamped = max(self.MIN_DB, min(self.MAX_DB, db))
        frac = (clamped - self.MIN_DB) / (self.MAX_DB - self.MIN_DB)
        return pad + frac * usable_w

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        pad_x = 6.0
        pad_y = 4.0
        w = max(10.0, self.width() - 2 * pad_x)
        bar_h = 14.0

        # Subtle dark trough for meter bar
        painter.fillRect(QRectF(pad_x, pad_y, w, bar_h), QColor(15, 23, 42, 220))

        # Ideal recording zone (-18 to -6 dBFS) highlighted softly in emerald
        ideal_x1 = self._db_to_x(-18.0, pad_x, w)
        ideal_x2 = self._db_to_x(-6.0, pad_x, w)
        painter.fillRect(QRectF(ideal_x1, pad_y, ideal_x2 - ideal_x1, bar_h), QColor(16, 185, 129, 46))

        # Red clipping zone (-1 to 0 dBFS)
        clip_x1 = self._db_to_x(-1.0, pad_x, w)
        painter.fillRect(QRectF(clip_x1, pad_y, (pad_x + w) - clip_x1, bar_h), QColor(239, 68, 68, 65))

        # Active level bar
        zone_colors = {
            "clip": QColor("#EF4444"),
            "hot": QColor("#F59E0B"),
            "ideal": QColor("#10B981"),
            "noisy": QColor("#F59E0B"),
            "quiet": QColor("#38BDF8"),
        }
        bar_color = zone_colors.get(self._zone, QColor("#38BDF8"))
        level_x = self._db_to_x(self._peak_db, pad_x, w)
        if level_x > pad_x + 1.0:
            painter.fillRect(QRectF(pad_x, pad_y + 2.0, level_x - pad_x, max(4.0, bar_h - 4.0)), bar_color)

        # Peak-hold marker tick
        if self._hold_db > self.MIN_DB + 1.0:
            hold_x = self._db_to_x(self._hold_db, pad_x, w)
            painter.setPen(QPen(QColor("#F8FAFC"), 2.0))
            painter.drawLine(hold_x, pad_y + 1.0, hold_x, pad_y + bar_h - 1.0)

        # Scale ticks + clean ruler labels below bar (never overlapping the meter!)
        painter.setPen(QPen(QColor(148, 163, 184, 110), 1.0))
        for tick_db in (-40.0, -18.0, -6.0, -1.0):
            tx = self._db_to_x(tick_db, pad_x, w)
            painter.drawLine(tx, pad_y, tx, pad_y + bar_h + 2.0)

        font = painter.font()
        font.setPointSize(7)
        painter.setFont(font)
        ruler_y = pad_y + bar_h + 1.0
        ruler_h = max(10.0, self.height() - ruler_y - 2.0)
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(QRectF(pad_x, ruler_y, 32, ruler_h), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, "-60")
        t40 = self._db_to_x(-40.0, pad_x, w)
        painter.drawText(QRectF(t40 - 16, ruler_y, 32, ruler_h), Qt.AlignmentFlag.AlignCenter, "-40")
        painter.setPen(QColor("#6EE7B7"))
        painter.drawText(QRectF(ideal_x1, ruler_y, ideal_x2 - ideal_x1, ruler_h), Qt.AlignmentFlag.AlignCenter, "-18..-6 ideal")
        painter.setPen(QColor("#FCA5A5"))
        painter.drawText(QRectF(pad_x + w - 26, ruler_y, 26, ruler_h), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "0 dB")


class VoiceAudioController(QObject):
    """Manages QtMultimedia microphone capture, live level monitoring, and non-locking WAV playback."""

    level_updated = Signal(float, float, str, str)  # rms_dbfs, peak_dbfs, zone, hint
    recording_elapsed = Signal(float)
    playback_finished = Signal()
    audio_error = Signal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._source: Any = None
        self._io_dev: Any = None
        self._sink: Any = None
        self._play_buffer: Optional[QBuffer] = None
        self._play_bytes: Optional[QByteArray] = None

        self._active_sample_rate: int = 16000
        self._active_channels: int = 1
        self._active_sample_fmt: str = "int16"
        self._preferred_capture_rate: Optional[int] = None
        self._monitoring: bool = False
        self._recording: bool = False
        self._playing: bool = False
        self._recorded_samples: List[float] = []

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def is_playing(self) -> bool:
        return self._playing

    @property
    def is_monitoring(self) -> bool:
        return self._monitoring

    @staticmethod
    def list_input_devices() -> List[Tuple[str, Any]]:
        if not HAS_QT_MULTIMEDIA:
            return []
        try:
            devices = list(QMediaDevices.audioInputs())
            return [(d.description() or f"Microphone {i + 1}", d) for i, d in enumerate(devices)]
        except Exception:
            return []

    @staticmethod
    def _sample_format_to_str(sf: Any) -> str:
        if not HAS_QT_MULTIMEDIA:
            return "int16"
        if sf == QAudioFormat.SampleFormat.Float:
            return "float32"
        if sf == QAudioFormat.SampleFormat.Int32:
            return "int32"
        if sf == QAudioFormat.SampleFormat.UInt8:
            return "uint8"
        return "int16"

    def set_preferred_capture_rate(self, sample_rate: Optional[int]) -> None:
        """Set manual capture rate override (Hz), or None for Auto (Native)."""
        self._preferred_capture_rate = int(sample_rate) if (sample_rate is not None and int(sample_rate) > 0) else None

    def _choose_input_format(self, device: Any, preferred_rate: Optional[int] = None) -> Any:
        """Select the mic's true native rate (or explicit user rate) without silently upsampling 16 kHz headsets."""

        def _make_mono_int16(rate: int) -> Any:
            f = QAudioFormat()
            f.setSampleRate(rate)
            f.setChannelCount(1)
            f.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            return f

        req_rate = preferred_rate if preferred_rate is not None else self._preferred_capture_rate

        try:
            if device is not None:
                pref = device.preferredFormat()
                pref_rate = int(pref.sampleRate() or 0) if pref is not None else 0
                pref_ch = int(pref.channelCount() or 0) if pref is not None else 0
                pref_sf = pref.sampleFormat() if pref is not None else QAudioFormat.SampleFormat.Unknown
                pref_valid = pref_rate >= 8000 and pref_ch >= 1 and pref_sf != QAudioFormat.SampleFormat.Unknown

                # 1. Explicit user-chosen capture rate from Capture Rate dropdown
                if req_rate is not None and int(req_rate) > 0:
                    manual_sr = int(req_rate)
                    cand_mono = _make_mono_int16(manual_sr)
                    if device.isFormatSupported(cand_mono):
                        return cand_mono
                    if pref_valid and manual_sr == pref_rate and device.isFormatSupported(pref):
                        return pref

                # 2. Auto (Native): ALWAYS honor the mic's true preferredFormat() sample rate when valid
                #    (keeps 48 kHz USB mics at 48 kHz AND never silently software-upsamples 16 kHz Bluetooth mics!)
                if pref_valid:
                    mono_native = _make_mono_int16(pref_rate)
                    if device.isFormatSupported(mono_native):
                        return mono_native
                    if device.isFormatSupported(pref):
                        return pref

                # 3. Fallback when preferredFormat() is unavailable: try studio rates descending before 16 kHz
                for rate in (48000, 44100, 24000, 16000):
                    cand = _make_mono_int16(rate)
                    if device.isFormatSupported(cand):
                        return cand

                if pref is not None and pref_rate > 0:
                    return pref
        except Exception:
            pass
        return _make_mono_int16(16000)

    def start_monitoring(self, device: Any) -> bool:
        if not HAS_QT_MULTIMEDIA or device is None:
            return False
        self.stop_monitoring()
        try:
            fmt = self._choose_input_format(device)
            self._active_sample_rate = max(8000, int(fmt.sampleRate() or 16000))
            self._active_channels = max(1, int(fmt.channelCount() or 1))
            self._active_sample_fmt = self._sample_format_to_str(fmt.sampleFormat())

            self._source = QAudioSource(device, fmt, self)
            self._io_dev = self._source.start()
            if self._io_dev is None:
                self._source = None
                return False
            self._io_dev.readyRead.connect(self._on_audio_ready_read)
            self._monitoring = True
            return True
        except Exception as exc:
            self.stop_monitoring()
            self.audio_error.emit(f"Could not open microphone: {exc}")
            return False

    def stop_monitoring(self) -> None:
        self._monitoring = False
        if self._io_dev is not None:
            try:
                self._io_dev.readyRead.disconnect(self._on_audio_ready_read)
            except Exception:
                pass
            self._io_dev = None
        if self._source is not None:
            try:
                self._source.stop()
            except Exception:
                pass
            self._source.deleteLater()
            self._source = None

    def start_recording(self, device: Any) -> bool:
        self.stop_playback()
        self._recorded_samples = []
        if not self._monitoring:
            if device is not None and HAS_QT_MULTIMEDIA:
                if not self.start_monitoring(device):
                    return False
            else:
                self.audio_error.emit("No microphone selected or audio input unavailable.")
                return False
        self._recording = True
        self.recording_elapsed.emit(0.0)
        return True

    def stop_recording(self, keep_monitoring: bool = True) -> Tuple[List[float], int]:
        self._recording = False
        captured = list(self._recorded_samples)
        rate = self._active_sample_rate
        self._recorded_samples = []
        if not keep_monitoring:
            self.stop_monitoring()
        return captured, rate

    def inject_test_audio_chunk(self, samples: Sequence[float], sample_rate: int = 16000) -> None:
        """Feed synthetic mono float samples through metering & capture buffer (used in automated tests)."""
        self._active_sample_rate = sample_rate
        floats = list(samples)
        if not floats:
            return
        rms_db, peak_db = compute_audio_levels_dbfs(floats)
        zone, hint = classify_mic_meter_zone(rms_db, peak_db, is_recording=self._recording)
        self.level_updated.emit(rms_db, peak_db, zone, hint)
        if self._recording:
            self._recorded_samples.extend(floats)
            elapsed = len(self._recorded_samples) / float(max(1, self._active_sample_rate))
            self.recording_elapsed.emit(elapsed)

    def start_simulated_recording(self, sample_rate: int = 16000) -> None:
        """Enter recording state without physical audio hardware (for headless/CI testing)."""
        self.stop_playback()
        self._active_sample_rate = sample_rate
        self._recorded_samples = []
        self._recording = True
        self.recording_elapsed.emit(0.0)

    def _on_audio_ready_read(self) -> None:
        if self._io_dev is None:
            return
        try:
            raw = bytes(self._io_dev.readAll())
        except Exception:
            return
        if not raw:
            return
        floats = pcm_bytes_to_mono_floats(
            raw,
            sample_format=self._active_sample_fmt,
            channels=self._active_channels,
        )
        if not floats:
            return
        rms_db, peak_db = compute_audio_levels_dbfs(floats)
        zone, hint = classify_mic_meter_zone(rms_db, peak_db, is_recording=self._recording)
        self.level_updated.emit(rms_db, peak_db, zone, hint)
        if self._recording:
            self._recorded_samples.extend(floats)
            elapsed = len(self._recorded_samples) / float(max(1, self._active_sample_rate))
            self.recording_elapsed.emit(elapsed)

    def play_wav(self, wav_path: Path) -> bool:
        """Read WAV into RAM and play through QAudioSink (never locks the file on Windows)."""
        self.stop_playback()
        if not HAS_QT_MULTIMEDIA or not wav_path.exists():
            return False
        try:
            with wave.open(str(wav_path), "rb") as wf:
                channels = wf.getnchannels() or 1
                sampwidth = wf.getsampwidth()
                rate = wf.getframerate() or 16000
                raw = wf.readframes(wf.getnframes())

            fmt_map = {1: "uint8", 2: "int16", 4: "int32"}
            floats = pcm_bytes_to_mono_floats(raw, sample_format=fmt_map.get(sampwidth, "int16"), channels=channels)
            if not floats:
                return False

            out_dev = QMediaDevices.defaultAudioOutput()
            play_fmt = QAudioFormat()
            play_fmt.setSampleRate(rate)
            play_fmt.setChannelCount(1)
            play_fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)

            if not out_dev.isNull() and not out_dev.isFormatSupported(play_fmt):
                pref = out_dev.preferredFormat()
                target_rate = max(8000, int(pref.sampleRate() or 48000))
                floats = resample_mono_floats(floats, rate, target_rate)
                play_fmt = QAudioFormat()
                play_fmt.setSampleRate(target_rate)
                play_fmt.setChannelCount(1)
                play_fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
                if not out_dev.isFormatSupported(play_fmt):
                    play_fmt = pref

            ch_out = max(1, int(play_fmt.channelCount() or 1))
            if play_fmt.sampleFormat() == QAudioFormat.SampleFormat.Float:
                if ch_out == 1:
                    f_arr = array.array("f", floats)
                else:
                    f_arr = array.array("f", (s for s in floats for _ in range(ch_out)))
                if sys.byteorder != "little":
                    f_arr.byteswap()
                pcm_out = f_arr.tobytes()
            else:
                pcm_out = mono_floats_to_pcm16_bytes(floats)
                if ch_out > 1:
                    pcm_out = b"".join(pcm_out[i : i + 2] * ch_out for i in range(0, len(pcm_out), 2))

            self._play_bytes = QByteArray(pcm_out)
            self._play_buffer = QBuffer(self)
            self._play_buffer.setData(self._play_bytes)
            self._play_buffer.open(QIODevice.OpenModeFlag.ReadOnly)

            self._sink = QAudioSink(out_dev, play_fmt, self)
            self._sink.stateChanged.connect(self._on_sink_state_changed)
            self._playing = True
            self._sink.start(self._play_buffer)
            return True
        except Exception as exc:
            self.stop_playback()
            self.audio_error.emit(f"Playback failed: {exc}")
            return False

    def _on_sink_state_changed(self, state: Any) -> None:
        if not HAS_QT_MULTIMEDIA:
            return
        if state == QAudio.State.IdleState and self._playing:
            self.stop_playback()

    def stop_playback(self) -> None:
        was_playing = self._playing
        self._playing = False
        if self._sink is not None:
            try:
                self._sink.stateChanged.disconnect(self._on_sink_state_changed)
            except Exception:
                pass
            try:
                self._sink.stop()
            except Exception:
                pass
            self._sink.deleteLater()
            self._sink = None
        if self._play_buffer is not None:
            try:
                self._play_buffer.close()
            except Exception:
                pass
            self._play_buffer.deleteLater()
            self._play_buffer = None
        self._play_bytes = None
        if was_playing:
            self.playback_finished.emit()

    def stop_all(self) -> None:
        self._recording = False
        self._recorded_samples = []
        self.stop_playback()
        self.stop_monitoring()


class _PhotoImportWorker(QThread):
    """Runs fast JPEG-drafted photo analysis off the UI thread so Stage 3 never freezes on import."""

    finished_drafts = Signal(object)  # List[PhotoDraft]

    def __init__(
        self,
        sources: List[Path],
        trigger_word: str,
        class_word: str,
        prefer_top: bool,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._sources = sources
        self._trigger_word = trigger_word
        self._class_word = class_word
        self._prefer_top = prefer_top

    def run(self) -> None:
        drafts = analyze_photo_drafts(
            self._sources,
            trigger_word=self._trigger_word,
            class_word=self._class_word,
            prefer_top_crop_for_portraits=self._prefer_top,
        )
        self.finished_drafts.emit(drafts)


class DatasetBuilderDialog(QDialog):
    """3-stage Guided Dataset Builder helping novices go from an idea to a training-ready dataset."""

    def __init__(
        self,
        modality: Modality,
        current_model: Optional[ModelFamily] = None,
        current_preset: Optional[QualityPreset] = None,
        project_name: str = "",
        initial_trigger_word: str = "",
        initial_speaker_name: str = "",
        initial_dataset_dir: Optional[Path | str] = None,
        resume_session_path: Optional[Path] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.modality = modality
        self.current_model = current_model
        self.current_preset = current_preset
        self.project_name = project_name.strip()
        self._initial_trigger_word = initial_trigger_word.strip()
        self._initial_speaker_name = initial_speaker_name.strip()
        self._initial_dataset_dir = str(initial_dataset_dir or "").strip()
        self.result_data: Optional[DatasetBuilderResult] = None

        self._blueprints = get_blueprints_for_modality(modality)
        self._selected_bp: GoalBlueprint = self._blueprints[0]
        self._goal_cards: Dict[str, SelectableCard] = {}

        # Per-photo interactive coach state (Image mode)
        self._photo_drafts: List[PhotoDraft] = []
        self._photo_import_worker: Optional[_PhotoImportWorker] = None
        self._current_photo_idx: int = -1
        self._syncing_photo_ui: bool = False
        self._image_session_dirty: bool = False
        self._thumb_cache: Dict[str, QIcon] = {}
        self._shot_cat_buttons: Dict[str, QPushButton] = {}
        self._tag_buttons: List[QPushButton] = []
        self._built_image_dir: Optional[Path] = None

        # Text flashcard builder state
        self._text_cards: List[TextExample] = []
        self._text_card_idx: int = 0
        self._text_session_dirty: bool = False
        self._built_text_file: Optional[Path] = None

        # Voice teleprompter & built-in recording studio state
        self._voice_tier: VoiceDatasetTier = VoiceDatasetTier.MEDIUM
        self._voice_script_pack: VoiceScriptPack = VoiceScriptPack.EVERYDAY_EASY
        self._voice_include_expressive_tags: bool = default_include_expressive_tags_for_model(current_model)
        self._voice_tags_user_overridden: bool = False
        self._voice_target_clips: int = 300
        self._voice_tier_cards: Dict[VoiceDatasetTier, SelectableCard] = {}
        self._voice_pack_cards: Dict[VoiceScriptPack, SelectableCard] = {}
        self._voice_script_lines: List[str] = []
        self._voice_categorized_lines: List[VoiceScriptLine] = []
        self._voice_drafts: List[VoiceClipDraft] = []
        self._voice_line_idx: int = 0
        self._built_voice_dir: Optional[Path] = None
        self._voice_devices: List[Tuple[str, Any]] = []
        self._syncing_voice_ui: bool = False
        self._current_phonetic_analysis: Optional[LinePhoneticAnalysis] = None
        self._last_phonetic_coverage: Optional[PhoneticCoverageSummary] = None
        self._tts_engine: Any = None
        self._tts_available: bool = False
        self._tts_speaking: bool = False
        self._rec_phase: str = "idle"  # "idle" | "lead_in" | "recording" | "tail_hold"
        self._buffer_remaining_ms: int = 0
        self._force_buffer_timers_for_test: bool = False
        self._lead_in_timer = QTimer(self)
        self._lead_in_timer.setInterval(50)
        self._lead_in_timer.timeout.connect(self._on_lead_in_tick)
        self._tail_hold_timer = QTimer(self)
        self._tail_hold_timer.setInterval(50)
        self._tail_hold_timer.timeout.connect(self._on_tail_hold_tick)
        self._audio_ctrl = VoiceAudioController(self)
        self._audio_ctrl.level_updated.connect(self._on_voice_level_updated)
        self._audio_ctrl.recording_elapsed.connect(self._on_voice_recording_elapsed)
        self._audio_ctrl.playback_finished.connect(self._on_voice_playback_finished)
        self._audio_ctrl.audio_error.connect(self._on_voice_audio_error)
        if modality == Modality.VOICE:
            self._init_tts_engine()

        mod_spec = get_modality_spec(modality)
        self.setWindowTitle(f"Guided Dataset Builder — {mod_spec.name}")
        self.resize(1120, 790)
        self.setMinimumSize(960, 680)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        hdr_col = QVBoxLayout()
        hdr_col.setSpacing(2)
        title = QLabel(f"Guided Dataset Builder — {mod_spec.name}")
        title.setObjectName("PageTitle")
        hdr_col.addWidget(title)

        sub_txt = (
            "Pick your voice goal, inspect the built-in 5-category phonetic script, and record lossless native-rate WAV clips right inside LoRA Studio (resampled cleanly during training)."
            if modality == Modality.VOICE
            else "Tell LoRA Studio what you're trying to accomplish, follow the shot-by-shot blueprint, and prepare each training item interactively."
        )
        sub = QLabel(sub_txt)
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        hdr_col.addWidget(sub)
        root.addLayout(hdr_col)

        step_bar = QHBoxLayout()
        step_bar.setSpacing(8)
        self._step_pills: List[QPushButton] = []
        step_labels = (
            ("1. Choose Your Goal", "2. Plan && Script Setup", "3. Built-In Recording Coach")
            if modality == Modality.VOICE
            else ("1. Choose Your Goal", "2. Shot-by-Shot Guide && Rules", "3. Interactive Dataset Coach")
        )
        for idx, label in enumerate(step_labels):
            pill = QPushButton(label)
            pill.setObjectName("NavButton")
            pill.setCursor(Qt.CursorShape.PointingHandCursor)
            pill.clicked.connect(lambda _c=False, i=idx: self.go_to_stage(i))
            self._step_pills.append(pill)
            step_bar.addWidget(pill, 1)
        root.addLayout(step_bar)

        self.stage_stack = QStackedWidget()
        self.stage_stack.addWidget(self._build_stage_goal())
        self.stage_stack.addWidget(self._build_stage_coach())
        self.stage_stack.addWidget(self._build_stage_prepare())
        root.addWidget(self.stage_stack, 1)

        footer = QHBoxLayout()
        self.back_btn = QPushButton("← Back")
        self.back_btn.setObjectName("SecondaryButton")
        self.back_btn.clicked.connect(self._on_back)
        footer.addWidget(self.back_btn)

        footer.addStretch()

        cancel_btn = QPushButton("Close")
        cancel_btn.setObjectName("SecondaryButton")
        cancel_btn.clicked.connect(self.reject)
        footer.addWidget(cancel_btn)

        self.next_btn = QPushButton("Next: View Shot-by-Shot Guide →")
        self.next_btn.setObjectName("PrimaryButton")
        self.next_btn.clicked.connect(self._on_next)
        footer.addWidget(self.next_btn)

        self.finish_btn = QPushButton("Use This Dataset in LoRA Studio ✓")
        self.finish_btn.setObjectName("PrimaryButton")
        self.finish_btn.setVisible(False)
        self.finish_btn.setEnabled(False)
        self.finish_btn.clicked.connect(self._on_finish)
        footer.addWidget(self.finish_btn)
        root.addLayout(footer)

        self._select_goal(self._selected_bp.id)
        self._apply_project_name_defaults()
        install_scroll_wheel_guard(self)
        if isinstance(resume_session_path, (str, Path)) and str(resume_session_path).strip() and self.resume_session(Path(resume_session_path)):
            self.go_to_stage(2)
        else:
            self._sync_initial_voice_session_if_present()
            self.go_to_stage(0)

    def _sync_initial_voice_session_if_present(self) -> None:
        """If the initial voice folder already contains a saved session or recorded WAVs, sync Tab 2 & Tab 3 on open."""
        if self.modality != Modality.VOICE or not hasattr(self, "v_out_edit"):
            return
        # Only auto-sync on open when an explicit dataset folder or project name was given
        # (prevents brand-new unnamed dialogs from accidentally loading a stray generic 'my_voice_dataset' folder).
        if not self._initial_dataset_dir and not self.project_name:
            return
        if self._initial_dataset_dir:
            init_path = Path(self._initial_dataset_dir)
            if init_path.is_dir():
                self._syncing_voice_ui = True
                try:
                    self.v_out_edit.setText(str(init_path))
                finally:
                    self._syncing_voice_ui = False
        cur_txt = self.v_out_edit.text().strip()
        if not cur_txt:
            return
        cur_dir = Path(cur_txt)
        if (cur_dir / VOICE_SESSION_FILENAME).is_file():
            self.resume_voice_session(cur_dir)
            return
        if cur_dir.is_dir() and self._folder_has_recorded_wavs(cur_dir):
            det_pack = detect_voice_folder_pack(cur_dir)
            if det_pack is not None:
                self._voice_script_pack = det_pack
            self._sync_voice_tier_cards()
            self._populate_coach_stage()
            self._preview_voice_script_without_disk_write()

    def _apply_project_name_defaults(self) -> None:
        """Seed Stage 3 folder, trigger word, and speaker defaults from Step 1's LoRA Name."""
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", self.project_name).strip("_")
        if not slug:
            return
        ds_base = default_datasets_dir()
        if self.modality == Modality.IMAGE:
            self.img_subject_edit.blockSignals(True)
            self.img_subject_edit.setText(self.project_name)
            self.img_subject_edit.blockSignals(False)
            tw = (
                self._initial_trigger_word
                if (self._initial_trigger_word and self._initial_trigger_word != "ohwx_subject")
                else suggest_trigger_word(self.project_name, self._selected_bp.default_class_word)
            )
            self.img_trigger_edit.setText(tw)
            self.img_out_edit.setText(str(ds_base / slug))
        elif self.modality == Modality.TEXT:
            self.txt_out_edit.setText(str(ds_base / slug / f"{slug}.jsonl"))
        elif self.modality == Modality.VOICE:
            spk = (
                self._initial_speaker_name
                if (self._initial_speaker_name and self._initial_speaker_name != "custom_voice")
                else slug
            )
            self.v_speaker_edit.setText(spk)
            self.v_out_edit.setText(str(ds_base / slug))
            self._preview_voice_script_without_disk_write()

    # ------------------------------------------------------------------
    # STAGE 1: PICK YOUR GOAL
    # ------------------------------------------------------------------
    def _build_stage_goal(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        scroll.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(12)

        intro = QLabel("What are you trying to teach the AI? Pick the closest goal below:")
        intro.setObjectName("SectionTitle")
        layout.addWidget(intro)

        grid = QGridLayout()
        grid.setSpacing(12)
        mod_accent = get_modality_spec(self.modality).accent_hex
        for idx, bp in enumerate(self._blueprints):
            mspec = get_model_spec(bp.recommended_model)
            pspec = get_preset_spec(bp.recommended_preset)
            card = SelectableCard(
                key=bp.id,
                title=bp.title,
                badge=bp.badge,
                subtitle=bp.summary,
                body=f"Target: {bp.ideal_count_label}",
                footer=f"Suggested recipe: {mspec.short_name} • {pspec.name}",
                accent_hex=mod_accent,
            )
            card.clicked.connect(self._select_goal)
            self._goal_cards[bp.id] = card
            grid.addWidget(card, idx // 2, idx % 2)
        layout.addLayout(grid)
        layout.addStretch()
        return scroll

    # ------------------------------------------------------------------
    # STAGE 2: CONCRETE SHOT-BY-SHOT GUIDE, GOLDEN RULES & GOOD VS WEAK CAPTIONS
    # ------------------------------------------------------------------
    def _build_stage_coach(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        scroll.setWidget(inner)
        layout = QVBoxLayout(inner)
        layout.setContentsMargins(2, 6, 2, 12)
        layout.setSpacing(12)

        self.coach_banner = QFrame()
        self.coach_banner.setObjectName("InfoBanner")
        cb_lay = QVBoxLayout(self.coach_banner)
        cb_lay.setContentsMargins(16, 12, 16, 12)
        cb_lay.setSpacing(4)
        self.coach_title = QLabel()
        self.coach_title.setStyleSheet("font-size: 15px; font-weight: 700; background: transparent;")
        cb_lay.addWidget(self.coach_title)
        self.coach_summary = QLabel()
        self.coach_summary.setWordWrap(True)
        self.coach_summary.setStyleSheet("font-size: 12px; color: #CBD5E1; background: transparent;")
        cb_lay.addWidget(self.coach_summary)
        layout.addWidget(self.coach_banner)

        # Redesigned Voice Tab 2: 3 Clean Choices (Clip Target Table, Script Style, Expressive Cue Tags)
        self.voice_tier_card = QFrame()
        self.voice_tier_card.setObjectName("Card")
        vt_col = QVBoxLayout(self.voice_tier_card)
        vt_col.setContentsMargins(16, 14, 16, 14)
        vt_col.setSpacing(14)

        # Choice 1: How Many Clips Do You Want to Record?
        c1_hdr_row = QHBoxLayout()
        c1_hdr = QLabel("1. How Many Clips Do You Want to Record?")
        c1_hdr.setObjectName("SectionTitle")
        c1_hdr_row.addWidget(c1_hdr)
        c1_hdr_row.addStretch()
        self.voice_multisession_badge = QLabel("")
        self.voice_multisession_badge.setStyleSheet(
            "background-color: rgba(16, 185, 129, 36); color: #6EE7B7; border: 1px solid #059669; "
            "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
        )
        self.voice_multisession_badge.setVisible(False)
        c1_hdr_row.addWidget(self.voice_multisession_badge)
        vt_col.addLayout(c1_hdr_row)

        self.voice_clip_table = QTableWidget(len(VOICE_CLIP_TARGET_PRESETS), 4)
        self.voice_clip_table.setHorizontalHeaderLabels(["Clips", "Est. Time", "Best For", "Expected Quality"])
        self.voice_clip_table.verticalHeader().setVisible(False)
        self.voice_clip_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.voice_clip_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.voice_clip_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.voice_clip_table.setAlternatingRowColors(False)
        self.voice_clip_table.setCursor(Qt.CursorShape.PointingHandCursor)
        self.voice_clip_table.setStyleSheet(
            "QTableWidget { background-color: #0F172A; border: 1px solid #26344C; border-radius: 8px; "
            "gridline-color: #1E293B; color: #E2E8F0; font-size: 12px; }"
            "QTableWidget::item { padding: 6px 10px; }"
            "QTableWidget::item:selected { background-color: rgba(59, 130, 246, 75); color: #FFFFFF; font-weight: 600; }"
            "QHeaderView::section { background-color: #162033; color: #94A3B8; font-weight: 700; "
            "font-size: 11px; padding: 6px 10px; border: none; border-bottom: 1px solid #26344C; }"
        )
        hdr_view = self.voice_clip_table.horizontalHeader()
        hdr_view.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr_view.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr_view.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr_view.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        for row_i, preset in enumerate(VOICE_CLIP_TARGET_PRESETS):
            self.voice_clip_table.setRowHeight(row_i, 34)
            self.voice_clip_table.setItem(row_i, 0, QTableWidgetItem(f"{preset.clips:,} — {preset.label}"))
            self.voice_clip_table.setItem(row_i, 1, QTableWidgetItem(preset.est_time))
            self.voice_clip_table.setItem(row_i, 2, QTableWidgetItem(preset.best_for))
            self.voice_clip_table.setItem(row_i, 3, QTableWidgetItem(preset.expected_quality))
        self.voice_clip_table.setFixedHeight(34 * len(VOICE_CLIP_TARGET_PRESETS) + 34)
        self.voice_clip_table.cellClicked.connect(self._on_voice_clip_table_row_clicked)
        vt_col.addWidget(self.voice_clip_table)

        custom_row = QHBoxLayout()
        custom_row.setSpacing(8)
        custom_lbl = QLabel("Custom clip target (10–1,000):")
        custom_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #CBD5E1; background: transparent;")
        custom_row.addWidget(custom_lbl)
        self.voice_plan_count_spin = QSpinBox()
        self.voice_plan_count_spin.setRange(10, 1000)
        self.voice_plan_count_spin.setSingleStep(10)
        self.voice_plan_count_spin.setValue(self._voice_target_clips)
        self.voice_plan_count_spin.setSuffix(" clips")
        self.voice_plan_count_spin.setFixedWidth(120)
        self.voice_plan_count_spin.valueChanged.connect(self._on_voice_plan_count_changed)
        custom_row.addWidget(self.voice_plan_count_spin)
        self.voice_plan_time_hint = QLabel("Click any row above or enter your own count — multi-session auto-save lets you pause & resume anytime.")
        self.voice_plan_time_hint.setWordWrap(True)
        self.voice_plan_time_hint.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        custom_row.addWidget(self.voice_plan_time_hint, 1)
        vt_col.addLayout(custom_row)

        # Hidden legacy tier card bridge (keeps programmatic select_voice_tier() & tests 100% compatible)
        self._legacy_tier_holder = QWidget()
        self._legacy_tier_holder.setVisible(False)
        for tspec in list_voice_tier_specs():
            tcard = SelectableCard(
                key=tspec.id.value,
                title=tspec.title,
                badge=tspec.badge,
                subtitle=tspec.summary,
                body=f"Unlocks: {tspec.unlocks}",
                footer=f"{tspec.estimated_time_label} • Recommended Orpheus: {tspec.recommended_orpheus_epochs}",
                accent_hex=tspec.accent_hex,
                compact=True,
                parent=self._legacy_tier_holder,
            )
            tcard.clicked.connect(self._on_voice_tier_clicked)
            self._voice_tier_cards[tspec.id] = tcard

        # Choice 2: Choose Your Script Style
        c2_hdr = QLabel("2. Choose Your Script Style")
        c2_hdr.setObjectName("SectionTitle")
        vt_col.addWidget(c2_hdr)

        pack_row = QHBoxLayout()
        pack_row.setSpacing(10)
        for pspec in list_voice_script_pack_specs():
            pcard = SelectableCard(
                key=pspec.id.value,
                title=pspec.title,
                badge=pspec.badge,
                subtitle=pspec.summary,
                body=f"Best for: {pspec.best_for}",
                footer="Side-by-side safe — switch packs freely without altering earlier recordings",
                accent_hex=pspec.accent_hex,
                compact=False,
            )
            pcard.clicked.connect(self._on_voice_pack_clicked)
            self._voice_pack_cards[pspec.id] = pcard
            pack_row.addWidget(pcard, 1)
        vt_col.addLayout(pack_row)

        folder_row = QHBoxLayout()
        folder_row.setSpacing(8)
        self.voice_pack_folder_note = QLabel("")
        self.voice_pack_folder_note.setWordWrap(True)
        self.voice_pack_folder_note.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        folder_row.addWidget(self.voice_pack_folder_note, 1)
        self.voice_pack_change_dir_btn = QPushButton("Change Folder…")
        self.voice_pack_change_dir_btn.setObjectName("SecondaryButton")
        self.voice_pack_change_dir_btn.setFixedHeight(28)
        self.voice_pack_change_dir_btn.clicked.connect(self._browse_voice_out)
        folder_row.addWidget(self.voice_pack_change_dir_btn)
        vt_col.addLayout(folder_row)

        # Choice 3: Expressive Cue Tags (<gasp>, <laugh>, <sigh>, <chuckle>)
        c3_hdr = QLabel("3. Expressive Cue Tags (<gasp>, <laugh>, <sigh>, <chuckle>)")
        c3_hdr.setObjectName("SectionTitle")
        vt_col.addWidget(c3_hdr)

        tag_box = QFrame()
        tag_box.setStyleSheet(
            "QFrame { background-color: #0F172A; border: 1px solid #26344C; border-radius: 8px; }"
        )
        tag_lay = QVBoxLayout(tag_box)
        tag_lay.setContentsMargins(12, 10, 12, 10)
        tag_lay.setSpacing(4)
        self.voice_expressive_tags_check = QCheckBox(
            "Include expressive cue tags like <gasp>, <laugh>, <sigh>, <chuckle>"
        )
        self.voice_expressive_tags_check.setChecked(self._voice_include_expressive_tags)
        self.voice_expressive_tags_check.setStyleSheet("font-size: 12px; font-weight: 600; color: #F1F5F9;")
        self.voice_expressive_tags_check.toggled.connect(self._on_voice_expressive_tags_toggled)
        tag_lay.addWidget(self.voice_expressive_tags_check)

        self.voice_expressive_tags_note = QLabel("")
        self.voice_expressive_tags_note.setWordWrap(True)
        self.voice_expressive_tags_note.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        tag_lay.addWidget(self.voice_expressive_tags_note)
        vt_col.addWidget(tag_box)

        self.voice_tier_card.setVisible(self.modality == Modality.VOICE)
        layout.addWidget(self.voice_tier_card)

        # Concrete Shot-by-Shot Plan (or Checklist for Text/Voice)
        shot_card = QFrame()
        shot_card.setObjectName("Card")
        self.checklist_layout = QVBoxLayout(shot_card)
        self.checklist_layout.setContentsMargins(16, 14, 16, 14)
        self.checklist_layout.setSpacing(8)
        layout.addWidget(shot_card)

        # Golden Rules of Captioning & Variety
        self.golden_card = QFrame()
        self.golden_card.setObjectName("Card")
        g_lay = QVBoxLayout(self.golden_card)
        g_lay.setContentsMargins(16, 14, 16, 14)
        g_lay.setSpacing(6)
        self.golden_hdr = QLabel("★  Golden Rules of Captioning & Variety")
        self.golden_hdr.setStyleSheet("font-size: 14px; font-weight: 700; color: #93C5FD; background: transparent;")
        g_lay.addWidget(self.golden_hdr)
        self.golden_body = QLabel()
        self.golden_body.setWordWrap(True)
        self.golden_body.setStyleSheet("font-size: 12px; color: #E2E8F0; line-height: 1.45; background: transparent;")
        g_lay.addWidget(self.golden_body)
        layout.addWidget(self.golden_card)

        # Concrete Good vs Weak Caption Comparison Box (Image blueprints)
        self.caption_cmp_row = QWidget()
        self.caption_cmp_row.setStyleSheet("background: transparent;")
        cmp_lay = QHBoxLayout(self.caption_cmp_row)
        cmp_lay.setContentsMargins(0, 0, 0, 0)
        cmp_lay.setSpacing(12)

        good_cap_card = QFrame()
        good_cap_card.setObjectName("SuccessBanner")
        gcl = QVBoxLayout(good_cap_card)
        gcl.setContentsMargins(14, 12, 14, 12)
        gcl.setSpacing(6)
        gch = QLabel("✓  Good Caption Example")
        gch.setStyleSheet("font-size: 13px; font-weight: 700; color: #6EE7B7; background: transparent;")
        gcl.addWidget(gch)
        self.good_cap_quote = QLabel()
        self.good_cap_quote.setWordWrap(True)
        self.good_cap_quote.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 12px; color: #F8FAFC; background: rgba(0,0,0,0.22); "
            "border-radius: 6px; padding: 8px;"
        )
        gcl.addWidget(self.good_cap_quote)
        self.good_cap_why = QLabel()
        self.good_cap_why.setWordWrap(True)
        self.good_cap_why.setStyleSheet("font-size: 11px; color: #CBD5E1; background: transparent;")
        gcl.addWidget(self.good_cap_why)
        gcl.addStretch()
        cmp_lay.addWidget(good_cap_card, 1)

        weak_cap_card = QFrame()
        weak_cap_card.setObjectName("ErrorBanner")
        wcl = QVBoxLayout(weak_cap_card)
        wcl.setContentsMargins(14, 12, 14, 12)
        wcl.setSpacing(6)
        wch = QLabel("✕  Weak Caption Example (Avoid)")
        wch.setStyleSheet("font-size: 13px; font-weight: 700; color: #FCA5A5; background: transparent;")
        wcl.addWidget(wch)
        self.weak_cap_quote = QLabel()
        self.weak_cap_quote.setWordWrap(True)
        self.weak_cap_quote.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 12px; color: #F8FAFC; background: rgba(0,0,0,0.22); "
            "border-radius: 6px; padding: 8px;"
        )
        wcl.addWidget(self.weak_cap_quote)
        self.weak_cap_why = QLabel()
        self.weak_cap_why.setWordWrap(True)
        self.weak_cap_why.setStyleSheet("font-size: 11px; color: #CBD5E1; background: transparent;")
        wcl.addWidget(self.weak_cap_why)
        wcl.addStretch()
        cmp_lay.addWidget(weak_cap_card, 1)
        layout.addWidget(self.caption_cmp_row)

        # Side-by-side Do's and Don'ts
        rules_row = QHBoxLayout()
        rules_row.setSpacing(12)

        do_card = QFrame()
        do_card.setObjectName("SuccessBanner")
        do_lay = QVBoxLayout(do_card)
        do_lay.setContentsMargins(14, 12, 14, 12)
        do_lay.setSpacing(6)
        do_hdr = QLabel("✓  Quick Wins")
        do_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #6EE7B7; background: transparent;")
        do_lay.addWidget(do_hdr)
        self.dos_label = QLabel()
        self.dos_label.setWordWrap(True)
        self.dos_label.setStyleSheet("font-size: 12px; color: #E2E8F0; background: transparent;")
        do_lay.addWidget(self.dos_label)
        do_lay.addStretch()
        rules_row.addWidget(do_card, 1)

        dont_card = QFrame()
        dont_card.setObjectName("WarningBanner")
        dont_lay = QVBoxLayout(dont_card)
        dont_lay.setContentsMargins(14, 12, 14, 12)
        dont_lay.setSpacing(6)
        dont_hdr = QLabel("✕  Pitfalls to Avoid")
        dont_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #FDE68A; background: transparent;")
        dont_lay.addWidget(dont_hdr)
        self.donts_label = QLabel()
        self.donts_label.setWordWrap(True)
        self.donts_label.setStyleSheet("font-size: 12px; color: #E2E8F0; background: transparent;")
        dont_lay.addWidget(self.donts_label)
        dont_lay.addStretch()
        rules_row.addWidget(dont_card, 1)
        layout.addLayout(rules_row)

        self.apply_preset_check = QCheckBox()
        layout.addWidget(self.apply_preset_check)
        layout.addStretch()
        return scroll

    # ------------------------------------------------------------------
    # STAGE 3: INTERACTIVE DATASET COACH (MODALITY-TAILORED)
    # ------------------------------------------------------------------
    def _build_stage_prepare(self) -> QWidget:
        if self.modality == Modality.IMAGE:
            return self._build_prepare_image()
        if self.modality == Modality.TEXT:
            return self._build_prepare_text()
        return self._build_prepare_voice()

    def _build_prepare_image(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(10)

        # Row 1: Compact Identity + Source/Destination strip
        top_card = QFrame()
        top_card.setObjectName("Card")
        tg = QGridLayout(top_card)
        tg.setContentsMargins(12, 10, 12, 10)
        tg.setHorizontalSpacing(10)
        tg.setVerticalSpacing(6)

        tg.addWidget(QLabel("Subject / Style:"), 0, 0)
        self.img_subject_edit = QLineEdit()
        self.img_subject_edit.setPlaceholderText("e.g. Baxter, Sarah")
        self.img_subject_edit.textChanged.connect(self._on_img_subject_changed)
        tg.addWidget(self.img_subject_edit, 0, 1)

        gen_tw_btn = QPushButton("Auto Trigger")
        gen_tw_btn.setObjectName("SecondaryButton")
        gen_tw_btn.clicked.connect(self._generate_trigger)
        tg.addWidget(gen_tw_btn, 0, 2)

        tg.addWidget(QLabel("Trigger Word:"), 0, 3)
        self.img_trigger_edit = QLineEdit("ohwx_subject")
        tg.addWidget(self.img_trigger_edit, 0, 4)

        tg.addWidget(QLabel("Class:"), 0, 5)
        self.img_class_edit = QLineEdit("person")
        self.img_class_edit.setFixedWidth(95)
        tg.addWidget(self.img_class_edit, 0, 6)

        tg.addWidget(QLabel("Save To:"), 1, 0)
        self.img_out_edit = QLineEdit(str(default_datasets_dir() / "my_image_dataset"))
        tg.addWidget(self.img_out_edit, 1, 1, 1, 2)

        out_browse = QPushButton("Browse…")
        out_browse.setObjectName("SecondaryButton")
        out_browse.clicked.connect(self._browse_img_out)
        tg.addWidget(out_browse, 1, 3)

        self.img_resume_btn = QPushButton("Resume Session…")
        self.img_resume_btn.setObjectName("SecondaryButton")
        self.img_resume_btn.setToolTip("Resume a saved Image builder_session.json (restores tags, categories & crop choices)")
        self.img_resume_btn.clicked.connect(self._browse_resume_image_session)
        tg.addWidget(self.img_resume_btn, 1, 4)

        self.pick_files_btn = QPushButton("+ Add Photos…")
        self.pick_files_btn.setObjectName("PrimaryButton")
        self.pick_files_btn.clicked.connect(self._pick_photo_files)
        tg.addWidget(self.pick_files_btn, 1, 5)

        self.pick_folder_btn = QPushButton("+ Add Folder…")
        self.pick_folder_btn.setObjectName("SecondaryButton")
        self.pick_folder_btn.clicked.connect(self._pick_photo_folder)
        tg.addWidget(self.pick_folder_btn, 1, 6)
        layout.addWidget(top_card)

        # Row 2: Live Coverage Progress Bar
        self.coverage_card = QFrame()
        self.coverage_card.setObjectName("InfoBanner")
        cov_col = QVBoxLayout(self.coverage_card)
        cov_col.setContentsMargins(12, 8, 12, 8)
        cov_col.setSpacing(4)
        self.coverage_pills_row = QHBoxLayout()
        self.coverage_pills_row.setSpacing(8)
        cov_col.addLayout(self.coverage_pills_row)
        self.coverage_missing_lbl = QLabel("Import raw photos above, then tag each photo's shot category to track live coverage.")
        self.coverage_missing_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1; background: transparent;")
        self.coverage_missing_lbl.setWordWrap(True)
        cov_col.addWidget(self.coverage_missing_lbl)
        layout.addWidget(self.coverage_card)

        # Row 3: Interactive Split Per-Photo Coach (Left: Thumbnail Strip | Right: Crop Preview + Per-Photo Chips)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left panel: Thumbnail strip + prev/next + fallback fill button
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_col = QVBoxLayout(left_card)
        left_col.setContentsMargins(10, 10, 10, 10)
        left_col.setSpacing(6)

        self.photo_strip_hdr = QLabel("Imported Photos (0)")
        self.photo_strip_hdr.setObjectName("SectionTitle")
        left_col.addWidget(self.photo_strip_hdr)

        self.photo_list = QListWidget()
        self.photo_list.setIconSize(QSize(48, 48))
        self.photo_list.currentRowChanged.connect(self._on_photo_selected)
        left_col.addWidget(self.photo_list, 1)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.prev_photo_btn = QPushButton("← Prev")
        self.prev_photo_btn.setObjectName("SecondaryButton")
        self.prev_photo_btn.setEnabled(False)
        self.prev_photo_btn.clicked.connect(lambda: self._step_photo(-1))
        nav_row.addWidget(self.prev_photo_btn)

        self.next_photo_btn = QPushButton("Next →")
        self.next_photo_btn.setObjectName("SecondaryButton")
        self.next_photo_btn.setEnabled(False)
        self.next_photo_btn.clicked.connect(lambda: self._step_photo(1))
        nav_row.addWidget(self.next_photo_btn)
        left_col.addLayout(nav_row)

        self.fill_unedited_btn = QPushButton("Fill Unedited Photos with Base Trigger + Class")
        self.fill_unedited_btn.setObjectName("SecondaryButton")
        self.fill_unedited_btn.setEnabled(False)
        self.fill_unedited_btn.clicked.connect(self._apply_base_to_unedited)
        left_col.addWidget(self.fill_unedited_btn)

        splitter.addWidget(left_card)

        # Right panel: Scrollable per-photo inspector
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_inner = QFrame()
        right_inner.setObjectName("Card")
        right_scroll.setWidget(right_inner)
        r_col = QVBoxLayout(right_inner)
        r_col.setContentsMargins(14, 12, 14, 12)
        r_col.setSpacing(10)

        # Top right: CropPreviewWidget + Metadata/Quality Alerts + Crop Alignment
        preview_row = QHBoxLayout()
        preview_row.setSpacing(14)

        self.crop_preview = CropPreviewWidget()
        preview_row.addWidget(self.crop_preview)

        meta_col = QVBoxLayout()
        meta_col.setSpacing(6)

        hdr_meta_row = QHBoxLayout()
        hdr_meta_row.setSpacing(12)
        self.cur_photo_name = QLabel("No photo loaded")
        self.cur_photo_name.setMinimumWidth(0)
        self.cur_photo_name.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
        hdr_meta_row.addWidget(self.cur_photo_name)

        self.include_photo_check = QCheckBox("Include this photo")
        self.include_photo_check.setToolTip("Include this photo when exporting your prepared dataset.")
        self.include_photo_check.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.include_photo_check.setEnabled(False)
        self.include_photo_check.toggled.connect(self._on_include_toggled)
        hdr_meta_row.addWidget(self.include_photo_check)
        hdr_meta_row.addStretch(1)
        meta_col.addLayout(hdr_meta_row)

        self.cur_photo_stats = QLabel("Click '+ Add Photos…' or '+ Add Folder…' above to begin.")
        self.cur_photo_stats.setObjectName("HelperText")
        self.cur_photo_stats.setWordWrap(True)
        meta_col.addWidget(self.cur_photo_stats)

        self.cur_photo_warnings = QLabel("")
        self.cur_photo_warnings.setWordWrap(True)
        self.cur_photo_warnings.setStyleSheet("font-size: 11px; color: #FDE68A; background: transparent;")
        meta_col.addWidget(self.cur_photo_warnings)

        # Crop Alignment Selector (compact labels so the right panel never overflows at default width)
        crop_row = QHBoxLayout()
        crop_row.setSpacing(5)
        crop_lbl = QLabel("Crop:")
        crop_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8;")
        crop_row.addWidget(crop_lbl)

        self._crop_btn_group = QButtonGroup(self)
        self._crop_buttons: Dict[str, QPushButton] = {}
        for key, lbl, tip in (
            ("top", "Top", "Top-Weighted square crop (keeps heads & faces in frame on portraits)"),
            ("center", "Center", "Centered square crop"),
            ("bottom", "Bottom", "Bottom-Weighted square crop"),
            ("none", "Full Frame", "Skip square cropping (keeps full standing legs & feet intact)"),
        ):
            btn = QPushButton(lbl)
            btn.setToolTip(tip)
            btn.setCheckable(True)
            btn.setEnabled(False)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background-color: #0F172A; color: #CBD5E1; border: 1px solid #334155; "
                "border-radius: 6px; padding: 4px 8px; font-size: 11px; }"
                "QPushButton:checked { background-color: #1D4ED8; color: #FFFFFF; border-color: #60A5FA; font-weight: 600; }"
            )
            btn.clicked.connect(lambda _c=False, k=key: self._on_crop_align_changed(k))
            self._crop_btn_group.addButton(btn)
            self._crop_buttons[key] = btn
            crop_row.addWidget(btn)
        crop_row.addStretch()
        meta_col.addLayout(crop_row)
        meta_col.addStretch()

        preview_row.addLayout(meta_col, 1)
        r_col.addLayout(preview_row)

        # Shot Category Row
        self.shot_cat_row_widget = QWidget()
        self.shot_cat_row_widget.setStyleSheet("background: transparent;")
        self.shot_cat_layout = QHBoxLayout(self.shot_cat_row_widget)
        self.shot_cat_layout.setContentsMargins(0, 0, 0, 0)
        self.shot_cat_layout.setSpacing(6)
        r_col.addWidget(self.shot_cat_row_widget)

        # Per-photo clickable caption chips container
        self.tags_container = QWidget()
        self.tags_container.setStyleSheet("background: transparent;")
        self.tags_layout = QVBoxLayout(self.tags_container)
        self.tags_layout.setContentsMargins(0, 0, 0, 0)
        self.tags_layout.setSpacing(5)
        r_col.addWidget(self.tags_container)

        # Unique per-photo caption editor
        cap_lbl = QLabel("This Photo's Unique Caption (.txt):")
        cap_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #93C5FD;")
        r_col.addWidget(cap_lbl)

        self.photo_caption_edit = QPlainTextEdit()
        self.photo_caption_edit.setMaximumHeight(64)
        self.photo_caption_edit.setEnabled(False)
        self.photo_caption_edit.setPlaceholderText("Click tags above or type custom details (clothes, lighting, background)...")
        self.photo_caption_edit.textChanged.connect(self._on_photo_caption_typed)
        r_col.addWidget(self.photo_caption_edit)

        splitter.addWidget(right_scroll)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        layout.addWidget(splitter, 1)

        # Bottom Export Bar
        export_card = QFrame()
        export_card.setObjectName("Card")
        exp_lay = QVBoxLayout(export_card)
        exp_lay.setContentsMargins(12, 8, 12, 8)
        exp_lay.setSpacing(4)

        opt_row = QHBoxLayout()
        self.apply_crop_check = QCheckBox("Apply square crop alignment when exporting (recommended for portraits)")
        self.apply_crop_check.setChecked(True)
        self.apply_crop_check.toggled.connect(self._refresh_current_crop_preview)
        opt_row.addWidget(self.apply_crop_check)

        self.resize_check = QCheckBox("Auto-resize huge photos (max 1536px)")
        self.resize_check.setChecked(True)
        opt_row.addWidget(self.resize_check)

        opt_row.addStretch()
        self.build_img_btn = QPushButton("Export Prepared Dataset (0 photos)")
        self.build_img_btn.setObjectName("PrimaryButton")
        self.build_img_btn.setEnabled(False)
        self.build_img_btn.clicked.connect(self._run_image_prep)
        opt_row.addWidget(self.build_img_btn)
        exp_lay.addLayout(opt_row)

        self.img_report_label = QLabel("")
        self.img_report_label.setWordWrap(True)
        self.img_report_label.setStyleSheet("font-size: 12px; color: #6EE7B7; background: transparent;")
        exp_lay.addWidget(self.img_report_label)
        layout.addWidget(export_card)

        return panel

    def _build_prepare_text(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(2, 6, 2, 6)
        layout.setSpacing(12)

        setup_card = QFrame()
        setup_card.setObjectName("Card")
        grid = QGridLayout(setup_card)
        grid.setContentsMargins(16, 12, 16, 12)
        grid.setSpacing(10)

        grid.addWidget(QLabel("Topic / Domain:"), 0, 0)
        self.txt_topic_edit = QLineEdit()
        self.txt_topic_edit.setPlaceholderText("e.g. home espresso brewing, woodworking, Python support")
        grid.addWidget(self.txt_topic_edit, 0, 1)

        grid.addWidget(QLabel("Desired Voice / Tone:"), 0, 2)
        self.txt_tone_edit = QLineEdit("clear, friendly, concise")
        grid.addWidget(self.txt_tone_edit, 0, 3)

        grid.addWidget(QLabel("Save JSONL File As:"), 1, 0)
        self.txt_out_edit = QLineEdit(str(default_datasets_dir() / "my_text_dataset.jsonl"))
        grid.addWidget(self.txt_out_edit, 1, 1)

        self.txt_resume_btn = QPushButton("Resume Saved Session…")
        self.txt_resume_btn.setObjectName("SecondaryButton")
        self.txt_resume_btn.clicked.connect(self._browse_resume_text_session)
        grid.addWidget(self.txt_resume_btn, 1, 2)

        gen_btn = QPushButton("Generate Guided Flashcards")
        gen_btn.setObjectName("PrimaryButton")
        gen_btn.clicked.connect(self._generate_text_cards)
        grid.addWidget(gen_btn, 1, 3)
        layout.addWidget(setup_card)

        fc_card = QFrame()
        fc_card.setObjectName("Card")
        fc_lay = QVBoxLayout(fc_card)
        fc_lay.setContentsMargins(16, 14, 16, 14)
        fc_lay.setSpacing(8)

        fc_top = QHBoxLayout()
        self.fc_counter_lbl = QLabel("Click 'Generate Guided Flashcards' above to start writing examples.")
        self.fc_counter_lbl.setObjectName("SectionTitle")
        fc_top.addWidget(self.fc_counter_lbl, 1)

        self.fc_prev_btn = QPushButton("← Prev Card")
        self.fc_prev_btn.setObjectName("SecondaryButton")
        self.fc_prev_btn.setEnabled(False)
        self.fc_prev_btn.clicked.connect(lambda: self._step_text_card(-1))
        fc_top.addWidget(self.fc_prev_btn)

        self.fc_next_btn = QPushButton("Next Card →")
        self.fc_next_btn.setObjectName("SecondaryButton")
        self.fc_next_btn.setEnabled(False)
        self.fc_next_btn.clicked.connect(lambda: self._step_text_card(1))
        fc_top.addWidget(self.fc_next_btn)

        self.fc_add_btn = QPushButton("+ Add Card")
        self.fc_add_btn.setObjectName("SecondaryButton")
        self.fc_add_btn.setEnabled(False)
        self.fc_add_btn.clicked.connect(self._add_blank_text_card)
        fc_top.addWidget(self.fc_add_btn)
        fc_lay.addLayout(fc_top)

        fc_lay.addWidget(QLabel("Question / User Prompt:"))
        self.fc_prompt_edit = QPlainTextEdit()
        self.fc_prompt_edit.setMaximumHeight(72)
        self.fc_prompt_edit.setEnabled(False)
        fc_lay.addWidget(self.fc_prompt_edit)

        fc_lay.addWidget(QLabel("Write Your Ideal Model Answer (in your exact target tone):"))
        self.fc_response_edit = QPlainTextEdit()
        self.fc_response_edit.setMinimumHeight(110)
        self.fc_response_edit.setEnabled(False)
        fc_lay.addWidget(self.fc_response_edit)

        save_row = QHBoxLayout()
        self.txt_status_lbl = QLabel("")
        self.txt_status_lbl.setStyleSheet("font-size: 12px; color: #6EE7B7; background: transparent;")
        save_row.addWidget(self.txt_status_lbl, 1)

        self.save_jsonl_btn = QPushButton("Save Dataset File (.jsonl)")
        self.save_jsonl_btn.setObjectName("PrimaryButton")
        self.save_jsonl_btn.setEnabled(False)
        self.save_jsonl_btn.clicked.connect(self._save_built_text_dataset)
        save_row.addWidget(self.save_jsonl_btn)
        fc_lay.addLayout(save_row)

        layout.addWidget(fc_card, 1)
        return panel

    def _build_prepare_voice(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 4, 0, 0)
        layout.setSpacing(8)

        # Row 1: Compact 1-Row Primary Studio Toolbar (Mic + Quality Badge + Quick Actions)
        cfg_card = QFrame()
        cfg_card.setObjectName("Card")
        cfg_col = QVBoxLayout(cfg_card)
        cfg_col.setContentsMargins(12, 8, 12, 8)
        cfg_col.setSpacing(6)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(8)

        mic_lbl = QLabel("Mic:")
        mic_lbl.setStyleSheet("font-size: 12px; font-weight: 700; color: #CBD5E1; background: transparent;")
        toolbar.addWidget(mic_lbl)

        self.v_mic_combo = QComboBox()
        self.v_mic_combo.setMinimumWidth(240)
        self.v_mic_combo.currentIndexChanged.connect(self._on_mic_selection_changed)
        toolbar.addWidget(self.v_mic_combo, 2)

        self.v_mic_quality_badge = QLabel("No Microphone")
        self.v_mic_quality_badge.setStyleSheet(
            "background-color: rgba(51, 65, 85, 95); color: #CBD5E1; border: 1px solid #475569; "
            "border-radius: 8px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
        )
        toolbar.addWidget(self.v_mic_quality_badge)

        self.v_refresh_mics_btn = QPushButton("↻")
        self.v_refresh_mics_btn.setObjectName("SecondaryButton")
        self.v_refresh_mics_btn.setFixedWidth(36)
        self.v_refresh_mics_btn.setToolTip("Refresh connected microphones")
        self.v_refresh_mics_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_refresh_mics_btn.clicked.connect(lambda _checked=False: self._on_refresh_mics_clicked())
        toolbar.addWidget(self.v_refresh_mics_btn)

        self.v_mic_help_btn = QPushButton("? Mic Help")
        self.v_mic_help_btn.setObjectName("SecondaryButton")
        self.v_mic_help_btn.setToolTip("Open the live Mic & Recording Guide (hardware kHz check, Bluetooth vs. USB, distance, and tags)")
        self.v_mic_help_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_mic_help_btn.clicked.connect(self._open_mic_guide_dialog)
        toolbar.addWidget(self.v_mic_help_btn)

        toolbar.addSpacing(4)

        self.v_setup_toggle_btn = QPushButton("⚙ Studio Setup")
        self.v_setup_toggle_btn.setObjectName("SecondaryButton")
        self.v_setup_toggle_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_setup_toggle_btn.setToolTip(
            "Open Studio & Script Setup (workspace folder, script length, tier upgrade, script import, capture rate, audio processing, and optional practice words)."
        )
        self.v_setup_toggle_btn.clicked.connect(lambda _c=False: self._open_voice_setup_dialog())
        toolbar.addWidget(self.v_setup_toggle_btn)

        self.v_resume_btn = QPushButton("Resume…")
        self.v_resume_btn.setObjectName("SecondaryButton")
        self.v_resume_btn.setToolTip("Load voice_session.json from an existing folder to resume right where you left off")
        self.v_resume_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_resume_btn.clicked.connect(self._browse_resume_voice_session)
        toolbar.addWidget(self.v_resume_btn)

        self.tp_open_btn = QPushButton("Open Folder")
        self.tp_open_btn.setObjectName("SecondaryButton")
        self.tp_open_btn.setEnabled(False)
        self.tp_open_btn.setToolTip("Open the current recording folder in File Explorer")
        self.tp_open_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tp_open_btn.clicked.connect(self._open_voice_folder)
        toolbar.addWidget(self.tp_open_btn)

        cfg_col.addLayout(toolbar)

        # Inline warning note (shown only when mic is capped/upsampled/missing; hidden when clean Studio HD)
        self.v_mic_quality_note = QLabel("")
        self.v_mic_quality_note.setWordWrap(True)
        self.v_mic_quality_note.setStyleSheet("font-size: 11px; color: #FDE68A; background: transparent;")
        self.v_mic_quality_note.setVisible(False)
        cfg_col.addWidget(self.v_mic_quality_note)
        layout.addWidget(cfg_card)

        # Pop-out Studio & Script Setup Dialog (opens over the studio so it NEVER smooshes the teleprompter or clips buttons)
        self.v_setup_dialog = QDialog(self)
        self.v_setup_dialog.setWindowTitle("Studio & Script Setup — Voice Dataset Builder")
        self.v_setup_dialog.setMinimumWidth(680)
        self.v_setup_dialog.resize(740, 460)
        self.v_setup_drawer = self.v_setup_dialog  # backwards-compatible alias
        setup_root = QVBoxLayout(self.v_setup_dialog)
        setup_root.setContentsMargins(18, 16, 18, 16)
        setup_root.setSpacing(12)

        setup_title = QLabel("Studio & Script Setup")
        setup_title.setObjectName("SectionTitle")
        setup_title.setStyleSheet("font-size: 16px; font-weight: 700; color: #F8FAFC; background: transparent;")
        setup_root.addWidget(setup_title)

        setup_sub = QLabel(
            "Adjust your dataset folder, script length, tier upgrade, capture rate, audio cleanup, or optional custom practice words. "
            "Changes apply directly to your active recording session."
        )
        setup_sub.setWordWrap(True)
        setup_sub.setStyleSheet("font-size: 12px; color: #94A3B8; background: transparent;")
        setup_root.addWidget(setup_sub)

        # Card 1: Workspace & Script
        ws_card = QFrame()
        ws_card.setObjectName("Card")
        ws_col = QVBoxLayout(ws_card)
        ws_col.setContentsMargins(14, 12, 14, 12)
        ws_col.setSpacing(10)

        ws_hdr = QLabel("1. Workspace & Script")
        ws_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #E2E8F0; background: transparent;")
        ws_col.addWidget(ws_hdr)

        ws_row1 = QHBoxLayout()
        ws_row1.setSpacing(10)
        ws_row1.addWidget(QLabel("Clip Prefix / Speaker:"))
        self.v_speaker_edit = QLineEdit("clip")
        self.v_speaker_edit.setToolTip("Used for output filenames (e.g. clip_001.wav) and speaker metadata.")
        ws_row1.addWidget(self.v_speaker_edit, 1)

        ws_row1.addWidget(QLabel("Script Clips:"))
        self.v_count_spin = QSpinBox()
        self.v_count_spin.setRange(5, 1200)
        self.v_count_spin.setValue(30)
        self.v_count_spin.setFixedWidth(92)
        ws_row1.addWidget(self.v_count_spin)
        ws_col.addLayout(ws_row1)

        ws_row2 = QHBoxLayout()
        ws_row2.setSpacing(8)
        ws_row2.addWidget(QLabel("Dataset Folder:"))
        self.v_out_edit = QLineEdit(str(default_datasets_dir() / "my_voice_dataset"))
        self.v_out_edit.editingFinished.connect(self._check_and_resume_voice_dir)
        ws_row2.addWidget(self.v_out_edit, 1)

        v_browse_btn = QPushButton("Browse…")
        v_browse_btn.setObjectName("SecondaryButton")
        v_browse_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        v_browse_btn.clicked.connect(self._browse_voice_out)
        ws_row2.addWidget(v_browse_btn)
        ws_col.addLayout(ws_row2)

        ws_btn_row = QHBoxLayout()
        ws_btn_row.setSpacing(8)
        self.v_build_btn = QPushButton("Build / Update Script")
        self.v_build_btn.setObjectName("PrimaryButton")
        self.v_build_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_build_btn.clicked.connect(self._run_voice_workspace_build)
        ws_btn_row.addWidget(self.v_build_btn)

        self.v_upgrade_btn = QPushButton("⬆ Upgrade Tier…")
        self.v_upgrade_btn.setObjectName("SecondaryButton")
        self.v_upgrade_btn.setToolTip(
            "Append Medium (Expressive) or Pro (Ultimate Clone) lines onto your existing recordings without overwriting clip_001.wav..clip_060.wav."
        )
        self.v_upgrade_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_upgrade_btn.clicked.connect(self._on_upgrade_voice_tier_clicked)
        ws_btn_row.addWidget(self.v_upgrade_btn)

        self.v_import_script_btn = QPushButton("📄 Import / Paste Script (.txt)…")
        self.v_import_script_btn.setObjectName("SecondaryButton")
        self.v_import_script_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_import_script_btn.setToolTip(
            "Load a .txt file or paste any article, story, or public-domain book excerpt — automatically splits it into smooth 10–18 word teleprompter lines and appends them after your existing recordings."
        )
        self.v_import_script_btn.clicked.connect(self._on_import_custom_script_clicked)
        ws_btn_row.addWidget(self.v_import_script_btn)
        ws_btn_row.addStretch()
        ws_col.addLayout(ws_btn_row)
        setup_root.addWidget(ws_card)

        # Card 2: Audio Capture & Processing
        aud_card = QFrame()
        aud_card.setObjectName("Card")
        aud_col = QVBoxLayout(aud_card)
        aud_col.setContentsMargins(14, 12, 14, 12)
        aud_col.setSpacing(10)

        aud_hdr = QLabel("2. Audio Capture & Cleanup")
        aud_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #E2E8F0; background: transparent;")
        aud_col.addWidget(aud_hdr)

        rate_row = QHBoxLayout()
        rate_row.setSpacing(10)
        rate_lbl = QLabel("Capture Rate:")
        rate_lbl.setStyleSheet("font-size: 12px; color: #CBD5E1; background: transparent;")
        rate_row.addWidget(rate_lbl)
        self.v_capture_rate_combo = QComboBox()
        self.v_capture_rate_combo.setMinimumWidth(260)
        self.v_capture_rate_combo.setToolTip(
            "Defaults to Auto (Native) so your microphone records at its true hardware sample rate "
            "without silent downsampling or misleading software upsampling."
        )
        self.v_capture_rate_combo.currentIndexChanged.connect(self._on_capture_rate_changed)
        rate_row.addWidget(self.v_capture_rate_combo, 1)
        aud_col.addLayout(rate_row)

        chk_row = QHBoxLayout()
        chk_row.setSpacing(16)
        self.v_monitor_check = QCheckBox("Live mic meter")
        self.v_monitor_check.setChecked(True)
        self.v_monitor_check.toggled.connect(self._on_monitor_toggled)
        chk_row.addWidget(self.v_monitor_check)

        self.v_trim_check = QCheckBox("Auto-trim silence (>0.25s)")
        self.v_trim_check.setChecked(True)
        chk_row.addWidget(self.v_trim_check)

        self.v_norm_check = QCheckBox("Match loudness (-18 dBFS RMS)")
        self.v_norm_check.setToolTip(
            "Normalizes average speech loudness across clips to -18 dBFS RMS with a -1 dBFS ceiling (more consistent for TTS than peak-only normalization)."
        )
        self.v_norm_check.setChecked(True)
        chk_row.addWidget(self.v_norm_check)
        chk_row.addStretch()
        aud_col.addLayout(chk_row)

        buf_row = QHBoxLayout()
        buf_row.setSpacing(10)
        buf_row.addWidget(QLabel("Start Lead-In:"))
        self.v_lead_in_combo = QComboBox()
        self.v_lead_in_combo.addItem("0.6s — Get Ready → SPEAK (Recommended)", 600)
        self.v_lead_in_combo.addItem("0.4s — Quick lead-in", 400)
        self.v_lead_in_combo.addItem("1.0s — Relaxed lead-in", 1000)
        self.v_lead_in_combo.addItem("Off (0.0s — start immediately)", 0)
        self.v_lead_in_combo.setToolTip(
            "Brief visual countdown before recording starts so you never clip the first consonant or capture your Spacebar click."
        )
        buf_row.addWidget(self.v_lead_in_combo, 1)

        buf_row.addWidget(QLabel("End Tail Hold:"))
        self.v_tail_hold_combo = QComboBox()
        self.v_tail_hold_combo.addItem("0.4s — Protect final word (Recommended)", 400)
        self.v_tail_hold_combo.addItem("0.3s — Quick tail", 300)
        self.v_tail_hold_combo.addItem("0.6s — Extra safe tail", 600)
        self.v_tail_hold_combo.addItem("Off (0.0s — stop immediately)", 0)
        self.v_tail_hold_combo.setToolTip(
            "Keeps capturing briefly after you press Stop so trailing consonants and natural breath decay are never chopped off."
        )
        buf_row.addWidget(self.v_tail_hold_combo, 1)
        aud_col.addLayout(buf_row)
        setup_root.addWidget(aud_card)

        # Card 3: Optional Extra Practice Words
        terms_card = QFrame()
        terms_card.setObjectName("Card")
        terms_col = QVBoxLayout(terms_card)
        terms_col.setContentsMargins(14, 12, 14, 12)
        terms_col.setSpacing(8)

        terms_hdr = QLabel("3. Extra Words / Names to Practice (Optional)")
        terms_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #E2E8F0; background: transparent;")
        terms_col.addWidget(terms_hdr)

        self.v_terms_edit = QLineEdit()
        self.v_terms_edit.setPlaceholderText(
            "Leave blank for normal voice cloning — or enter names/brands (e.g. Antigravity, PyTorch = PIE-torch)"
        )
        self.v_terms_edit.setToolTip(
            "Optional: type uncommon names, brands, or jargon you want extra practice sentences generated for "
            "(then click 'Build / Update Script'). Add '= HINT' after a word to show a speaking hint in the Phonetic Helper "
            "without adding '= HINT' to the saved .txt transcript."
        )
        self.v_terms_edit.textChanged.connect(self._on_voice_custom_terms_changed)
        terms_col.addWidget(self.v_terms_edit)

        terms_help = QLabel(
            "What is this? Leave it blank for normal voice cloning. Only fill it in if your voice needs to say specific "
            "uncommon names, brands, or jargon — then click 'Build / Update Script' above to mix extra practice lines into your script."
        )
        terms_help.setWordWrap(True)
        terms_help.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        terms_col.addWidget(terms_help)
        setup_root.addWidget(terms_card)

        setup_root.addStretch()

        setup_footer = QHBoxLayout()
        setup_footer.addStretch()
        self.v_setup_done_btn = QPushButton("Done")
        self.v_setup_done_btn.setObjectName("PrimaryButton")
        self.v_setup_done_btn.setMinimumWidth(110)
        self.v_setup_done_btn.clicked.connect(self.v_setup_dialog.accept)
        setup_footer.addWidget(self.v_setup_done_btn)
        setup_root.addLayout(setup_footer)

        # Row 2: Live Per-Category Progress & Total Duration Banner
        self.voice_progress_card = QFrame()
        self.voice_progress_card.setObjectName("InfoBanner")
        vp_col = QVBoxLayout(self.voice_progress_card)
        vp_col.setContentsMargins(12, 8, 12, 8)
        vp_col.setSpacing(4)
        self.voice_progress_pills_row = QHBoxLayout()
        self.voice_progress_pills_row.setSpacing(6)
        vp_col.addLayout(self.voice_progress_pills_row)
        self.voice_progress_summary_lbl = QLabel(
            "Recorded: 0 clips  •  Total audio: 0:00 (0.0 min)  •  Press Spacebar or click Record to capture your first take."
        )
        self.voice_progress_summary_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1; background: transparent;")
        self.voice_progress_summary_lbl.setWordWrap(True)
        vp_col.addWidget(self.voice_progress_summary_lbl)
        layout.addWidget(self.voice_progress_card)

        # Row 3: Split Recording Studio (Left: Live Clip List | Right: Teleprompter + VU Meter + Transport)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)

        # Left panel: Clip list with green checkmarks, durations & audio warnings
        left_card = QFrame()
        left_card.setObjectName("Card")
        left_col = QVBoxLayout(left_card)
        left_col.setContentsMargins(10, 10, 10, 10)
        left_col.setSpacing(6)

        list_hdr_row = QHBoxLayout()
        self.voice_clip_hdr = QLabel("Script Clips (0/0 recorded)")
        self.voice_clip_hdr.setObjectName("SectionTitle")
        list_hdr_row.addWidget(self.voice_clip_hdr, 1)

        self.v_scan_btn = QPushButton("↻ Scan WAVs")
        self.v_scan_btn.setObjectName("SecondaryButton")
        self.v_scan_btn.setToolTip("Scan the dataset folder for .wav files recorded in external software like Audacity")
        self.v_scan_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_scan_btn.clicked.connect(self._scan_existing_voice_wavs)
        list_hdr_row.addWidget(self.v_scan_btn)
        left_col.addLayout(list_hdr_row)

        self.voice_clip_list = QListWidget()
        self.voice_clip_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.voice_clip_list.currentRowChanged.connect(self._on_voice_clip_selected)
        self.voice_clip_list.installEventFilter(self)
        left_col.addWidget(self.voice_clip_list, 1)

        nav_row = QHBoxLayout()
        nav_row.setSpacing(6)
        self.tp_prev_btn = QPushButton("← Prev")
        self.tp_prev_btn.setObjectName("SecondaryButton")
        self.tp_prev_btn.setEnabled(False)
        self.tp_prev_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tp_prev_btn.clicked.connect(lambda: self._step_voice_line(-1))
        nav_row.addWidget(self.tp_prev_btn)

        self.tp_next_btn = QPushButton("Next →")
        self.tp_next_btn.setObjectName("SecondaryButton")
        self.tp_next_btn.setEnabled(False)
        self.tp_next_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tp_next_btn.clicked.connect(lambda: self._step_voice_line(1))
        nav_row.addWidget(self.tp_next_btn)

        self.tp_next_unrec_btn = QPushButton("Next Unrecorded Line →")
        self.tp_next_unrec_btn.setObjectName("SecondaryButton")
        self.tp_next_unrec_btn.setEnabled(False)
        self.tp_next_unrec_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.tp_next_unrec_btn.clicked.connect(self._jump_to_next_unrecorded)
        nav_row.addWidget(self.tp_next_unrec_btn)
        left_col.addLayout(nav_row)
        splitter.addWidget(left_card)

        # Right panel: Teleprompter + Live Meter + Record/Playback/Re-Record Transport
        tp_card = QFrame()
        tp_card.setObjectName("Card")
        tp_lay = QVBoxLayout(tp_card)
        tp_lay.setContentsMargins(16, 14, 16, 14)
        tp_lay.setSpacing(10)

        tp_top = QHBoxLayout()
        tp_top.setSpacing(8)
        self.tp_counter_lbl = QLabel("Teleprompter — Line 1")
        self.tp_counter_lbl.setObjectName("SectionTitle")
        tp_top.addWidget(self.tp_counter_lbl)

        self.tp_category_badge = QLabel("Phonetically Balanced Core")
        self.tp_category_badge.setStyleSheet(
            "background-color: rgba(139, 92, 246, 45); color: #DDD6FE; border: 1px solid #8B5CF6; "
            "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
        )
        tp_top.addWidget(self.tp_category_badge)

        self.tp_orpheus_tag_badge = QLabel("✨ Orpheus Expressive Tag")
        self.tp_orpheus_tag_badge.setStyleSheet(
            "background-color: rgba(16, 185, 129, 36); color: #A7F3D0; border: 1px solid #10B981; "
            "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
        )
        self.tp_orpheus_tag_badge.setToolTip(
            "Orpheus Expressive Tag — This script line contains a non-verbal vocal tag (<gasp>, <laugh>, <sigh>, etc.).\n"
            "Used automatically by Orpheus 3B, and automatically skipped by VoxCPM2, SpeechT5, and Whisper "
            "unless manually included in Step 2's Dataset Filter Bar."
        )
        self.tp_orpheus_tag_badge.setVisible(False)
        tp_top.addWidget(self.tp_orpheus_tag_badge)
        tp_top.addStretch()

        self.v_phonetic_check = QCheckBox("Show Phonetic Helper")
        self.v_phonetic_check.setChecked(True)
        self.v_phonetic_check.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_phonetic_check.setToolTip(
            "Display an easy-to-read phonetic reading line plus rhythm & style coaching below the prompt (display-only — never changes saved transcripts)."
        )
        self.v_phonetic_check.toggled.connect(self._on_phonetic_helper_toggled)
        tp_top.addWidget(self.v_phonetic_check)

        self.tp_state_badge = QLabel("Ready")
        self.tp_state_badge.setStyleSheet(
            "background-color: rgba(51, 65, 85, 110); color: #CBD5E1; border: 1px solid #475569; "
            "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
        )
        tp_top.addWidget(self.tp_state_badge)
        tp_lay.addLayout(tp_top)

        self.tp_filename_lbl = QLabel("Target clip: clip_001.wav (native mic-rate mono 16-bit PCM WAV • transcript auto-saved)")
        self.tp_filename_lbl.setStyleSheet("font-size: 12px; color: #C4B5FD; font-weight: 600; background: transparent;")
        self.tp_filename_lbl.setWordWrap(True)
        tp_lay.addWidget(self.tp_filename_lbl)

        # Prominent Delivery Cue Banner right above the teleprompter prompt
        self.tp_cue_badge = QLabel("🎙 Delivery Cue: Podcast Anchor — warm & engaged")
        self.tp_cue_badge.setWordWrap(True)
        self.tp_cue_badge.setStyleSheet(
            "background-color: rgba(139, 92, 246, 36); color: #EDE9FE; border: 1px solid #8B5CF6; "
            "border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 700;"
        )
        tp_lay.addWidget(self.tp_cue_badge)

        self.tp_sentence_lbl = QLabel("Your teleprompter lines will appear here in large clear text.")
        self.tp_sentence_lbl.setWordWrap(True)
        self.tp_sentence_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.tp_sentence_lbl.setMinimumHeight(115)
        self.tp_sentence_lbl.setStyleSheet(
            "background-color: #0B1120; border: 1px solid #26344C; border-radius: 10px; "
            "padding: 18px; font-size: 19px; font-weight: 600; color: #F8FAFC;"
        )
        tp_lay.addWidget(self.tp_sentence_lbl, 1)

        # Toggleable Display-Only Phonetic Coach Card: (1) How to say it phonetically, (2) Rhythm & Style
        self.tp_phonetic_card = QFrame()
        self.tp_phonetic_card.setObjectName("PhoneticHelperCard")
        self.tp_phonetic_card.setStyleSheet(
            "QFrame#PhoneticHelperCard { background-color: #0D1526; "
            "border: 1px solid #26344C; border-left: 3px solid #38BDF8; border-radius: 8px; }"
        )
        ph_lay = QVBoxLayout(self.tp_phonetic_card)
        ph_lay.setContentsMargins(14, 10, 14, 10)
        ph_lay.setSpacing(7)

        self.tp_phonetic_chips_lbl = QLabel("Say it: Your phonetic reading guide will appear here.")
        self.tp_phonetic_chips_lbl.setWordWrap(True)
        self.tp_phonetic_chips_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.tp_phonetic_chips_lbl.setStyleSheet("font-size: 14px; color: #E2E8F0; background: transparent;")
        ph_lay.addWidget(self.tp_phonetic_chips_lbl)

        self.tp_pacing_lbl = QLabel("")
        self.tp_pacing_lbl.setWordWrap(True)
        self.tp_pacing_lbl.setTextFormat(Qt.TextFormat.RichText)
        self.tp_pacing_lbl.setStyleSheet("font-size: 12px; color: #CBD5E1; background: transparent;")
        ph_lay.addWidget(self.tp_pacing_lbl)

        self.tp_sounds_lbl = QLabel("")
        self.tp_sounds_lbl.setVisible(False)
        tp_lay.addWidget(self.tp_phonetic_card)

        # Live Input Volume / Clipping Meter section
        meter_box = QVBoxLayout()
        meter_box.setSpacing(4)
        meter_hdr = QHBoxLayout()
        m_title = QLabel("Live Input Level & Clipping Meter:")
        m_title.setStyleSheet("font-size: 11px; font-weight: 700; color: #94A3B8; background: transparent;")
        meter_hdr.addWidget(m_title)
        self.mic_meter_lbl = QLabel("Peak: -60.0 dBFS  •  Quiet room — ready to record")
        self.mic_meter_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        meter_hdr.addWidget(self.mic_meter_lbl, 1, Qt.AlignmentFlag.AlignRight)
        meter_box.addLayout(meter_hdr)

        self.mic_meter = AudioLevelMeterWidget()
        meter_box.addWidget(self.mic_meter)
        tp_lay.addLayout(meter_box)

        # Transport Controls: Record / Stop (Spacebar), Play Back, Re-Record
        transport_row = QHBoxLayout()
        transport_row.setSpacing(8)

        self.v_record_btn = QPushButton("● Record (Space)")
        self.v_record_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.v_record_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_record_btn.setStyleSheet(
            "QPushButton { background-color: #DC2626; color: #FFFFFF; border: 1px solid #EF4444; "
            "border-radius: 8px; padding: 8px 16px; font-size: 13px; font-weight: 700; }"
            "QPushButton:hover { background-color: #B91C1C; }"
            "QPushButton:disabled { background-color: #334155; color: #94A3B8; border-color: #475569; }"
        )
        self.v_record_btn.clicked.connect(self._toggle_recording)
        transport_row.addWidget(self.v_record_btn)

        self.v_play_btn = QPushButton("▶ Play Back")
        self.v_play_btn.setObjectName("SecondaryButton")
        self.v_play_btn.setEnabled(False)
        self.v_play_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_play_btn.clicked.connect(self._toggle_playback)
        transport_row.addWidget(self.v_play_btn)

        self.v_rerecord_btn = QPushButton("↺ Re-Record")
        self.v_rerecord_btn.setObjectName("SecondaryButton")
        self.v_rerecord_btn.setEnabled(False)
        self.v_rerecord_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_rerecord_btn.clicked.connect(self._rerecord_current_line)
        transport_row.addWidget(self.v_rerecord_btn)

        self.v_hear_line_btn = QPushButton("🔊 Hear Line")
        self.v_hear_line_btn.setObjectName("SecondaryButton")
        self.v_hear_line_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.v_hear_line_btn.setEnabled(self._tts_available)
        self.v_hear_line_btn.setToolTip(
            "Hear this sentence read aloud before recording (automatically stops when you start recording)."
            if self._tts_available
            else "No OS Text-to-Speech speech engine is available on this system."
        )
        self.v_hear_line_btn.clicked.connect(self._toggle_hear_line)
        transport_row.addWidget(self.v_hear_line_btn)

        self.v_auto_advance_check = QCheckBox("Auto-advance after save")
        self.v_auto_advance_check.setChecked(False)
        transport_row.addWidget(self.v_auto_advance_check)

        self.v_buffer_helper_check = QCheckBox("Start/End buffer")
        self.v_buffer_helper_check.setChecked(True)
        self.v_buffer_helper_check.setToolTip(
            "Adds a brief 0.6s 'Get Ready → SPEAK' lead-in before recording and a 0.4s tail hold after Stop "
            "so you never rush the start or clip your last word (customize timings in ⚙ Studio Setup)."
        )
        transport_row.addWidget(self.v_buffer_helper_check)
        transport_row.addStretch()
        tp_lay.addLayout(transport_row)

        self.v_clip_diag_lbl = QLabel("Not recorded yet — press Spacebar or click ● Record when ready.")
        self.v_clip_diag_lbl.setWordWrap(True)
        self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
        tp_lay.addWidget(self.v_clip_diag_lbl)

        self.v_status_lbl = QLabel("")
        self.v_status_lbl.setWordWrap(True)
        self.v_status_lbl.setStyleSheet("font-size: 11px; color: #6EE7B7; background: transparent;")
        tp_lay.addWidget(self.v_status_lbl)

        tp_scroll = QScrollArea()
        tp_scroll.setWidgetResizable(True)
        tp_scroll.setFrameShape(QFrame.Shape.NoFrame)
        tp_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        tp_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        tp_scroll.setWidget(tp_card)

        splitter.addWidget(tp_scroll)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 5)
        layout.addWidget(splitter, 1)

        self._refresh_mic_devices()
        return panel

    # ------------------------------------------------------------------
    # GOAL SELECTION & COACH POPULATION
    # ------------------------------------------------------------------
    def _select_goal(self, bp_id: str) -> None:
        self._selected_bp = get_blueprint(bp_id)
        for gid, card in self._goal_cards.items():
            card.set_selected(gid == bp_id)
        self._populate_coach_stage()
        self._populate_prepare_stage_defaults()

    def _populate_coach_stage(self) -> None:
        bp = self._selected_bp
        mspec = get_model_spec(bp.recommended_model)
        pspec = get_preset_spec(bp.recommended_preset)

        if self.modality == Modality.VOICE:
            self.coach_title.setText(f"Plan & Script Setup: {bp.title}")
            self.golden_hdr.setText("★  Golden Rules of Clean Voice Recording")
        elif self.modality == Modality.TEXT:
            self.coach_title.setText(f"Dataset Plan: {bp.title} ({bp.ideal_count_label})")
            self.golden_hdr.setText("★  Golden Rules of High-Quality Text Examples")
        else:
            self.coach_title.setText(f"Shot-by-Shot Plan: {bp.title} ({bp.ideal_count_label})")
            self.golden_hdr.setText("★  Golden Rules of Captioning & Variety")
        self.coach_summary.setText(bp.summary)

        # Do NOT overwrite an already-selected compatible model by default (e.g. user picked Flux.1!)
        has_compatible_model = (
            self.current_model is not None and get_model_spec(self.current_model).modality == self.modality
        )
        if has_compatible_model and self.current_model is not None:
            cur_spec = get_model_spec(self.current_model)
            self.apply_preset_check.setChecked(False)
            self.apply_preset_check.setText(
                f"Switch model from {cur_spec.short_name} to suggested recipe ({mspec.short_name} — {pspec.name})".replace("&", "&&")
            )
        else:
            self.apply_preset_check.setChecked(True)
            self.apply_preset_check.setText(
                f"Also apply suggested recipe ({mspec.short_name} — {pspec.name}) when loading this dataset".replace("&", "&&")
            )

        # Rebuild Stage 2 Shot-by-Shot Guide (concrete shots for Image, built-in 5-category phonetic script plan for Voice, checklist for Text)
        while self.checklist_layout.count():
            child = self.checklist_layout.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()

        if bp.shot_categories and self.modality == Modality.VOICE:
            self._sync_voice_tier_cards()
            pspec = get_voice_script_pack_spec(self._voice_script_pack)
            clip_cnt = self._voice_target_clips
            est_min_lo = max(1, int(round(clip_cnt * 0.10)))
            est_min_hi = max(est_min_lo + 1, int(round(clip_cnt * 0.13)))
            tag_summary = "Included (<gasp>, <laugh>, <sigh>, <chuckle>)" if self._voice_include_expressive_tags else "Off (pure natural speech)"
            hdr = QLabel(f"Your Recording Plan Summary — {pspec.short_title} ({clip_cnt:,} clips)")
            hdr.setObjectName("SectionTitle")
            self.checklist_layout.addWidget(hdr)

            ready_note = QLabel(
                f"✓  Ready in Stage 3: {clip_cnt:,} unique {pspec.short_title} lines (~{est_min_lo}–{est_min_hi} min total)  •  "
                f"Expressive Cue Tags: {tag_summary}.\n"
                "Built-in Teleprompter includes per-line Delivery Cues, full-sentence pronunciation respelling, "
                "Start/End buffer helper, live dBFS volume & clipping meter, native mic-rate WAV capture, "
                "and automatic multi-session save/resume."
            )
            ready_note.setWordWrap(True)
            ready_note.setStyleSheet(
                "font-size: 12px; color: #A7F3D0; background-color: rgba(16, 185, 129, 24); "
                "border: 1px solid #059669; border-radius: 8px; padding: 10px 12px;"
            )
            self.checklist_layout.addWidget(ready_note)
        elif bp.shot_categories:
            hdr = QLabel("Concrete Shot-by-Shot Guide (check off shots as you capture or gather them)")
            hdr.setObjectName("SectionTitle")
            self.checklist_layout.addWidget(hdr)

            for cat in bp.shot_categories:
                cat_hdr = QLabel(f"{cat.label} — Target: {cat.target_count} photo(s)")
                cat_hdr.setStyleSheet("font-size: 13px; font-weight: 700; color: #93C5FD; padding-top: 6px;")
                self.checklist_layout.addWidget(cat_hdr)

                why = QLabel(f"Why it matters: {cat.why_it_matters}")
                why.setWordWrap(True)
                why.setStyleSheet("font-size: 11px; color: #94A3B8; padding-bottom: 2px;")
                self.checklist_layout.addWidget(why)

                for shot in cat.concrete_shots:
                    cb = QCheckBox(shot.replace("&", "&&"))
                    cb.setStyleSheet("font-size: 12px; color: #E2E8F0;")
                    self.checklist_layout.addWidget(cb)
        else:
            hdr = QLabel("Interactive Coverage Checklist (check off items as you gather them)")
            hdr.setObjectName("SectionTitle")
            self.checklist_layout.addWidget(hdr)
            for item in bp.checklist:
                cb = QCheckBox(f"{item.title} — {item.target_hint}".replace("&", "&&"))
                cb.setStyleSheet("font-weight: 600; color: #F1F5F9;")
                self.checklist_layout.addWidget(cb)
                why = QLabel(f"      Why it helps: {item.why_it_matters}")
                why.setWordWrap(True)
                why.setStyleSheet("font-size: 11px; color: #94A3B8; padding-bottom: 4px;")
                self.checklist_layout.addWidget(why)

        # Golden Rules
        if bp.golden_rules:
            self.golden_card.setVisible(True)
            self.golden_body.setText("\n\n".join(f"• {rule}" for rule in bp.golden_rules))
        else:
            self.golden_card.setVisible(False)

        # Good vs Weak Caption comparison box
        if bp.caption_example is not None:
            self.caption_cmp_row.setVisible(True)
            self.good_cap_quote.setText(f'"{bp.caption_example.good_caption}"')
            self.good_cap_why.setText(bp.caption_example.good_why)
            self.weak_cap_quote.setText(f'"{bp.caption_example.weak_caption}"')
            self.weak_cap_why.setText(bp.caption_example.weak_why)
        else:
            self.caption_cmp_row.setVisible(False)

        self.dos_label.setText("\n".join(f"• {d}" for d in bp.dos))
        self.donts_label.setText("\n".join(f"• {d}" for d in bp.donts))

    def _populate_prepare_stage_defaults(self) -> None:
        bp = self._selected_bp
        if self.modality == Modality.IMAGE:
            self.img_class_edit.setText(bp.default_class_word)
            self._rebuild_shot_category_buttons(bp)
            self._rebuild_caption_tag_chips(bp)
            self._refresh_coverage_bar()
        elif self.modality == Modality.VOICE and hasattr(self, "v_count_spin"):
            target_n = self._voice_target_clips if bp.id == "voice_tts" else min(self._voice_target_clips, 60)
            self._syncing_voice_ui = True
            try:
                self.v_count_spin.setValue(target_n)
                if hasattr(self, "voice_plan_count_spin"):
                    self.voice_plan_count_spin.setValue(target_n)
            finally:
                self._syncing_voice_ui = False
            self._sync_voice_tier_cards()
            self._preview_voice_script_without_disk_write()

    def _sync_voice_tier_cards(self) -> None:
        for tid, card in self._voice_tier_cards.items():
            card.set_selected(tid == self._voice_tier)
        for pid, pcard in self._voice_pack_cards.items():
            pcard.set_selected(pid == self._voice_script_pack)

        # Highlight matching row in the Recommendations Table
        if hasattr(self, "voice_clip_table"):
            self._syncing_voice_ui = True
            try:
                matched_row = -1
                for r_idx, preset in enumerate(VOICE_CLIP_TARGET_PRESETS):
                    if preset.clips == self._voice_target_clips:
                        matched_row = r_idx
                        break
                if matched_row >= 0:
                    self.voice_clip_table.selectRow(matched_row)
                else:
                    self.voice_clip_table.clearSelection()
                if hasattr(self, "voice_plan_count_spin") and self.voice_plan_count_spin.value() != self._voice_target_clips:
                    self.voice_plan_count_spin.setValue(max(10, min(1000, self._voice_target_clips)))
            finally:
                self._syncing_voice_ui = False

        # Multi-session badge
        tspec = get_voice_tier_spec(self._voice_tier)
        show_multi = self._voice_target_clips >= 100 or tspec.multi_session_recommended
        self.voice_multisession_badge.setVisible(show_multi)
        if show_multi:
            est_lo = max(1, int(round(self._voice_target_clips * 0.10)))
            est_hi = max(est_lo + 1, int(round(self._voice_target_clips * 0.13)))
            self.voice_multisession_badge.setText(
                f"✓ Multi-Session Auto-Save ON • Pause & resume across days (~{est_lo}–{est_hi} min)"
            )

        # Folder note for side-by-side pack clarity (resuming vs. sibling vs. fresh)
        if hasattr(self, "voice_pack_folder_note") and hasattr(self, "v_out_edit"):
            note_txt, note_color = self._format_voice_pack_folder_status()
            self.voice_pack_folder_note.setText(note_txt)
            self.voice_pack_folder_note.setStyleSheet(
                f"font-size: 11px; font-weight: 600; color: {note_color}; background: transparent;"
            )

        # Expressive cue tag checkbox + model-aware explanation
        if hasattr(self, "voice_expressive_tags_check"):
            self._syncing_voice_ui = True
            try:
                self.voice_expressive_tags_check.setChecked(self._voice_include_expressive_tags)
            finally:
                self._syncing_voice_ui = False
        if hasattr(self, "voice_expressive_tags_note"):
            model_name = (
                get_model_spec(self.current_model).short_name
                if self.current_model is not None
                else "your voice model"
            )
            default_on = default_include_expressive_tags_for_model(self.current_model)
            if default_on:
                self.voice_expressive_tags_note.setText(
                    f"Auto-checked for {model_name}: Orpheus 3B natively trains on inline cue tags like <gasp>, <laugh>, and <sigh>. "
                    "Uncheck if you prefer pure natural speech without performance tags."
                )
            else:
                self.voice_expressive_tags_note.setText(
                    f"Auto-unchecked for {model_name}: this model trains best on clean natural speech without <gasp>/<laugh> tags. "
                    "Enable only if you also plan to train Orpheus 3B on this same dataset (VoxCPM2/SpeechT5/Whisper can auto-skip tagged clips in Step 2)."
                )

    def _on_voice_clip_table_row_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(VOICE_CLIP_TARGET_PRESETS):
            preset = VOICE_CLIP_TARGET_PRESETS[row]
            self.set_voice_clip_target(preset.clips, update_script=True)

    def _on_voice_plan_count_changed(self, value: int) -> None:
        if self._syncing_voice_ui:
            return
        self.set_voice_clip_target(value, update_script=True)

    def set_voice_clip_target(self, clip_count: int, *, update_script: bool = True) -> None:
        """Select a target clip count (10–1,000), sync tier & spinboxes, and refresh Tab 2 / Tab 3 preview."""
        target = max(10, min(1000, int(clip_count)))
        self._voice_target_clips = target
        self._voice_tier = tier_for_clip_target(target)
        self._syncing_voice_ui = True
        try:
            if hasattr(self, "v_count_spin"):
                self.v_count_spin.setValue(target)
            if hasattr(self, "voice_plan_count_spin"):
                self.voice_plan_count_spin.setValue(target)
        finally:
            self._syncing_voice_ui = False
        self._sync_voice_tier_cards()
        self._populate_coach_stage()
        if update_script and hasattr(self, "v_count_spin"):
            self._preview_voice_script_without_disk_write()

    def _format_voice_pack_folder_status(self) -> Tuple[str, str]:
        """Return `(status_text, hex_color)` showing active target folder and resume vs. new sibling status."""
        cur_txt = self.v_out_edit.text().strip() if hasattr(self, "v_out_edit") else ""
        cur_dir = Path(cur_txt) if cur_txt else (default_datasets_dir() / "my_voice_dataset")
        cur_pack = detect_voice_folder_pack(cur_dir)

        # Case 1: Active folder already has a saved session or recorded WAVs for this pack -> Resuming!
        if cur_pack == self._voice_script_pack:
            rec_cnt = 0
            total_cnt = 0
            if self._built_voice_dir == cur_dir and self._voice_drafts:
                rec_cnt = sum(1 for d in self._voice_drafts if d.recorded)
                total_cnt = len(self._voice_drafts)
            else:
                sess = load_voice_session(cur_dir)
                if sess is not None:
                    rec_cnt = sum(1 for d in sess.drafts if d.recorded)
                    total_cnt = len(sess.drafts)
                else:
                    rec_cnt = len(list(cur_dir.glob("*.wav")))
                    total_cnt = rec_cnt
            clip_detail = f"{rec_cnt} recorded clip(s)" if total_cnt == rec_cnt else f"{rec_cnt}/{total_cnt} recorded clip(s)"
            return (f"Target Folder: {cur_dir}  •  ✓ Resuming existing session ({clip_detail})", "#6EE7B7")

        # Case 2: New sibling folder protecting existing recordings in the base folder
        base_name_clean = re.sub(r"_(?:easy|classic)$", "", cur_dir.name, flags=re.IGNORECASE)
        if base_name_clean and base_name_clean != cur_dir.name:
            plain_dir = cur_dir.parent / base_name_clean
            other_pack = detect_voice_folder_pack(plain_dir)
            if other_pack is not None and other_pack != self._voice_script_pack:
                other_spec = get_voice_script_pack_spec(other_pack)
                other_sess = load_voice_session(plain_dir)
                other_cnt = (
                    sum(1 for d in other_sess.drafts if d.recorded)
                    if other_sess is not None
                    else len(list(plain_dir.glob("*.wav")))
                )
                return (
                    f"Target Folder: {cur_dir}  •  New sibling folder (keeps your {other_cnt} {other_spec.short_title} clip(s) untouched)",
                    "#93C5FD",
                )

        # Case 3: Brand-new folder ready to start fresh
        return (f"Target Folder: {cur_dir}  •  New recording folder (starts fresh)", "#94A3B8")

    def select_voice_script_pack(self, pack_id: VoiceScriptPack | str, *, update_script: bool = True) -> None:
        """Switch between 'everyday_easy' and 'classic' script packs, freely switching between sibling & base folders."""
        p_enum = VoiceScriptPack(pack_id) if isinstance(pack_id, str) else pack_id
        self._voice_script_pack = p_enum
        resumed_existing = False

        if hasattr(self, "v_out_edit"):
            cur_txt = self.v_out_edit.text().strip()
            cur_dir = Path(cur_txt) if cur_txt else None
            base_name = self.project_name or (self.v_speaker_edit.text().strip() if hasattr(self, "v_speaker_edit") else "MyVoice")
            suggested = suggest_voice_dataset_dir(base_name, p_enum, current_dir=cur_dir)

            cur_has_wavs = cur_dir is not None and self._folder_has_recorded_wavs(cur_dir)
            cur_has_session = cur_dir is not None and (cur_dir / VOICE_SESSION_FILENAME).is_file()
            cur_pack = detect_voice_folder_pack(cur_dir) if cur_dir is not None else None
            sug_has_session = (suggested / VOICE_SESSION_FILENAME).is_file()
            sug_pack = detect_voice_folder_pack(suggested)

            should_switch = (
                cur_dir is None
                or suggested != cur_dir
            ) and (
                (cur_has_wavs and cur_pack != p_enum)
                or ((sug_has_session or sug_pack is not None) and sug_pack == p_enum)
                or (not cur_has_wavs and not cur_has_session)
            )
            if should_switch:
                self._syncing_voice_ui = True
                try:
                    self.v_out_edit.setText(str(suggested))
                finally:
                    self._syncing_voice_ui = False
                self._built_voice_dir = None

            active_dir = Path(self.v_out_edit.text().strip()) if self.v_out_edit.text().strip() else suggested
            if (active_dir / VOICE_SESSION_FILENAME).is_file() and detect_voice_folder_pack(active_dir) == p_enum:
                resumed_existing = self.resume_voice_session(active_dir)

        if not resumed_existing:
            if not self._voice_tags_user_overridden:
                self._voice_include_expressive_tags = default_include_expressive_tags_for_model(self.current_model)
            self._sync_voice_tier_cards()
            self._populate_coach_stage()
            if update_script and hasattr(self, "v_count_spin"):
                self._preview_voice_script_without_disk_write()

    def _on_voice_pack_clicked(self, key: str) -> None:
        self.select_voice_script_pack(key, update_script=True)

    def _on_voice_expressive_tags_toggled(self, checked: bool) -> None:
        if self._syncing_voice_ui:
            return
        self._voice_tags_user_overridden = True
        self._voice_include_expressive_tags = bool(checked)
        self._populate_coach_stage()
        if hasattr(self, "v_count_spin"):
            self._preview_voice_script_without_disk_write()

    def select_voice_tier(self, tier: VoiceDatasetTier | str, *, update_script: bool = True) -> None:
        t_enum = VoiceDatasetTier(tier) if isinstance(tier, str) else tier
        self._voice_tier = t_enum
        tspec = get_voice_tier_spec(t_enum)
        target_n = (60 if self._selected_bp.id == "voice_tts" else 30) if t_enum == VoiceDatasetTier.BASE else tspec.default_clips
        self._voice_target_clips = target_n
        self._syncing_voice_ui = True
        try:
            if hasattr(self, "v_count_spin"):
                self.v_count_spin.setValue(target_n)
            if hasattr(self, "voice_plan_count_spin"):
                self.voice_plan_count_spin.setValue(max(10, min(1000, target_n)))
        finally:
            self._syncing_voice_ui = False
        self._sync_voice_tier_cards()
        self._populate_coach_stage()
        if update_script and hasattr(self, "v_count_spin"):
            self._preview_voice_script_without_disk_write()

    def _on_voice_tier_clicked(self, key: str) -> None:
        self.select_voice_tier(key, update_script=True)

    def _rebuild_shot_category_buttons(self, bp: GoalBlueprint) -> None:
        while self.shot_cat_layout.count():
            child = self.shot_cat_layout.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()
        self._shot_cat_buttons.clear()

        lbl = QLabel("Shot Category:")
        lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8;")
        self.shot_cat_layout.addWidget(lbl)

        for cat in bp.shot_categories:
            btn = QPushButton(cat.label.replace("&", "&&"))
            btn.setCheckable(True)
            btn.setEnabled(bool(self._photo_drafts))
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                "QPushButton { background-color: #0F172A; color: #CBD5E1; border: 1px solid #334155; "
                "border-radius: 6px; padding: 4px 10px; font-size: 11px; }"
                "QPushButton:checked { background-color: #059669; color: #FFFFFF; border-color: #34D399; font-weight: 600; }"
            )
            btn.clicked.connect(lambda _c=False, k=cat.key: self._on_shot_category_clicked(k))
            self._shot_cat_buttons[cat.key] = btn
            self.shot_cat_layout.addWidget(btn)
        self.shot_cat_layout.addStretch()

    def _rebuild_caption_tag_chips(self, bp: GoalBlueprint) -> None:
        while self.tags_layout.count():
            child = self.tags_layout.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()
            elif child.layout():
                sub = child.layout()
                while sub.count():
                    s_child = sub.takeAt(0)
                    if s_child.widget():
                        sw = s_child.widget()
                        sw.setParent(None)
                        sw.deleteLater()
        self._tag_buttons.clear()

        hdr = QLabel("Per-Photo Caption Chips (click chips that match THIS photo):")
        hdr.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8;")
        self.tags_layout.addWidget(hdr)

        for group_name, tags in bp.caption_tag_groups.items():
            row = QHBoxLayout()
            row.setSpacing(5)
            glbl = QLabel(f"{group_name}:")
            glbl.setFixedWidth(78)
            glbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #94A3B8;")
            row.addWidget(glbl)
            for tag in tags:
                btn = QPushButton(tag)
                btn.setCheckable(True)
                btn.setEnabled(bool(self._photo_drafts))
                btn.setCursor(Qt.CursorShape.PointingHandCursor)
                btn.setStyleSheet(
                    "QPushButton { background-color: #0F172A; color: #CBD5E1; border: 1px solid #334155; "
                    "border-radius: 11px; padding: 3px 9px; font-size: 11px; }"
                    "QPushButton:checked { background-color: #1D4ED8; color: #FFFFFF; border-color: #60A5FA; font-weight: 600; }"
                )
                btn.toggled.connect(self._on_photo_tag_toggled)
                self._tag_buttons.append(btn)
                row.addWidget(btn)
            row.addStretch()
            self.tags_layout.addLayout(row)

    def go_to_stage(self, idx: int) -> None:
        self.stage_stack.setCurrentIndex(idx)
        for i, pill in enumerate(self._step_pills):
            pill.setProperty("active", "true" if i == idx else "false")
            pill.style().unpolish(pill)
            pill.style().polish(pill)

        self.back_btn.setEnabled(idx > 0)
        self.next_btn.setVisible(idx < 2)
        self.finish_btn.setVisible(idx == 2)
        if idx == 0:
            self.next_btn.setText(
                "Next: Plan && Script Setup →" if self.modality == Modality.VOICE else "Next: View Shot-by-Shot Guide →"
            )
        elif idx == 1:
            self.next_btn.setText(
                "Next: Built-In Recording Coach →" if self.modality == Modality.VOICE else "Next: Interactive Dataset Coach →"
            )

        # Manage live microphone monitoring only while actively on Voice Stage 3 (and never steal mic in offscreen tests)
        if self.modality == Modality.VOICE:
            if idx == 2:
                if not self._voice_drafts:
                    self._preview_voice_script_without_disk_write()
                if self.v_monitor_check.isChecked() and self._should_open_real_mic():
                    self._start_mic_monitoring_if_available()
            else:
                self._stop_tts_preview()
                self._audio_ctrl.stop_all()
                self._update_recording_ui_state()

    def _should_open_real_mic(self) -> bool:
        app = QApplication.instance()
        if app is None:
            return False
        return app.platformName().lower() != "offscreen"

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if (
            self.modality == Modality.VOICE
            and hasattr(self, "voice_clip_list")
            and watched is self.voice_clip_list
            and event.type() == QEvent.Type.KeyPress
        ):
            if event.key() == Qt.Key.Key_Space and not event.isAutoRepeat() and self.stage_stack.currentIndex() == 2:
                self._toggle_recording()
                return True
        return super().eventFilter(watched, event)

    def keyPressEvent(self, event) -> None:  # noqa: N802
        if (
            self.modality == Modality.VOICE
            and self.stage_stack.currentIndex() == 2
            and event.key() == Qt.Key.Key_Space
            and not event.isAutoRepeat()
            and not isinstance(self.focusWidget(), (QLineEdit, QPlainTextEdit, QSpinBox))
        ):
            self._toggle_recording()
            event.accept()
            return
        super().keyPressEvent(event)

    def _persist_active_session_on_exit(self) -> None:
        if self.modality == Modality.VOICE:
            self._save_voice_session_if_active()
        elif self.modality == Modality.IMAGE:
            self._save_image_session_if_active()
        elif self.modality == Modality.TEXT:
            self._save_text_session_if_active()

    def closeEvent(self, event) -> None:  # noqa: N802
        self._abort_buffer_timers(flush_tail=False)
        self._stop_tts_preview()
        self._persist_active_session_on_exit()
        self._audio_ctrl.stop_all()
        if self._photo_import_worker is not None and self._photo_import_worker.isRunning():
            self._photo_import_worker.wait(1500)
        super().closeEvent(event)

    def done(self, result: int) -> None:
        self._abort_buffer_timers(flush_tail=False)
        self._stop_tts_preview()
        self._persist_active_session_on_exit()
        self._audio_ctrl.stop_all()
        if self._photo_import_worker is not None and self._photo_import_worker.isRunning():
            self._photo_import_worker.wait(1500)
        super().done(result)

    def _on_back(self) -> None:
        cur = self.stage_stack.currentIndex()
        if cur > 0:
            self.go_to_stage(cur - 1)

    def _on_next(self) -> None:
        cur = self.stage_stack.currentIndex()
        if cur < 2:
            self.go_to_stage(cur + 1)

    # ------------------------------------------------------------------
    # UNIFIED RESUME DISPATCH
    # ------------------------------------------------------------------
    def resume_session(self, session_or_dir: Path) -> bool:
        """Resume a saved Voice, Image, or Text dataset builder session from JSON or folder."""
        if self.modality == Modality.VOICE:
            return self.resume_voice_session(session_or_dir)
        if self.modality == Modality.IMAGE:
            return self.resume_image_session(session_or_dir)
        return self.resume_text_session(session_or_dir)

    # ------------------------------------------------------------------
    # IMAGE PER-PHOTO COACH ACTIONS
    # ------------------------------------------------------------------
    def _on_img_subject_changed(self, text: str) -> None:
        slug = suggest_trigger_word(text, self._selected_bp.default_class_word)
        self.img_out_edit.setText(str(default_datasets_dir() / slug))

    def _generate_trigger(self) -> None:
        tw = suggest_trigger_word(self.img_subject_edit.text(), self._selected_bp.default_class_word)
        self.img_trigger_edit.setText(tw)
        self.img_out_edit.setText(str(default_datasets_dir() / tw))
        if self._photo_drafts:
            apply_base_caption_to_unedited(self._photo_drafts, tw, self.img_class_edit.text())
            if 0 <= self._current_photo_idx < len(self._photo_drafts):
                self._load_photo_into_editor(self._current_photo_idx)

    def _browse_img_out(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose Destination Dataset Folder", str(default_datasets_dir()))
        if folder:
            self.img_out_edit.setText(folder)
            if (Path(folder) / BUILDER_SESSION_FILENAME).is_file():
                self.resume_image_session(Path(folder))

    def _browse_resume_image_session(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Image Dataset Folder with Saved Session", str(default_datasets_dir())
        )
        if not folder:
            return
        if not self.resume_image_session(Path(folder)):
            QMessageBox.information(
                self,
                "No Saved Image Session Found",
                f"No Image {BUILDER_SESSION_FILENAME} was found inside:\n{folder}",
            )

    def resume_image_session(self, session_or_dir: Path) -> bool:
        data = load_image_builder_session(Path(session_or_dir))
        if data is None:
            return False
        self._select_goal(data.blueprint_id)
        self.img_subject_edit.blockSignals(True)
        self.img_subject_edit.setText(data.subject_name)
        self.img_subject_edit.blockSignals(False)
        self.img_trigger_edit.setText(data.trigger_word or "ohwx_subject")
        self.img_class_edit.setText(data.class_word or self._selected_bp.default_class_word)
        self.img_out_edit.setText(str(data.dataset_dir))
        self._apply_loaded_photo_drafts(data.drafts)
        if data.drafts and 0 <= data.current_index < len(data.drafts):
            self.photo_list.setCurrentRow(data.current_index)
        self._image_session_dirty = True
        self.img_report_label.setText(
            f"✓ Resumed Image session from {data.session_path.parent.name} ({len(data.drafts)} photo(s) restored)."
        )
        return True

    def _save_image_session_if_active(self) -> None:
        if not self._photo_drafts or not self._image_session_dirty:
            return
        out_txt = self.img_out_edit.text().strip()
        if not out_txt:
            return
        try:
            save_image_builder_session(
                Path(out_txt),
                blueprint_id=self._selected_bp.id,
                subject_name=self.img_subject_edit.text().strip(),
                trigger_word=self.img_trigger_edit.text().strip(),
                class_word=self.img_class_edit.text().strip(),
                drafts=self._photo_drafts,
                current_index=max(0, self._current_photo_idx),
            )
        except Exception:
            pass

    def _pick_photo_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Select Training Photos", str(Path.home()), "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if files:
            self.load_photo_sources_async([Path(f) for f in files])

    def _pick_photo_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Select Raw Photos Folder", str(Path.home()))
        if folder:
            self.load_photo_sources_async([Path(folder)])

    def load_photo_sources_async(self, sources: List[Path]) -> None:
        """Analyze raw photos on a background QThread so importing 30+ phone photos never freezes the UI."""
        if self._photo_import_worker is not None and self._photo_import_worker.isRunning():
            return
        prefer_top = self._selected_bp.id in ("image_person", "image_pet")
        self.pick_files_btn.setEnabled(False)
        self.pick_folder_btn.setEnabled(False)
        self.cur_photo_name.setText("Analyzing photos in background…")
        self.cur_photo_stats.setText("Checking resolution, EXIF rotation, sharpness (relative to set), and duplicates…")
        worker = _PhotoImportWorker(
            sources,
            trigger_word=self.img_trigger_edit.text().strip(),
            class_word=self.img_class_edit.text().strip(),
            prefer_top=prefer_top,
            parent=self,
        )
        worker.finished_drafts.connect(lambda drafts, w=worker: self._on_async_photo_import_done(w, drafts))
        self._photo_import_worker = worker
        worker.start()

    def _on_async_photo_import_done(self, worker: _PhotoImportWorker, drafts: List[PhotoDraft]) -> None:
        if worker is self._photo_import_worker:
            self._photo_import_worker = None
        worker.deleteLater()
        self.pick_files_btn.setEnabled(True)
        self.pick_folder_btn.setEnabled(True)
        self._apply_loaded_photo_drafts(drafts)

    def load_photo_sources(self, sources: List[Path]) -> None:
        """Synchronously analyze raw photo sources into interactive per-photo drafts (used by tests & direct calls)."""
        prefer_top = self._selected_bp.id in ("image_person", "image_pet")
        drafts = analyze_photo_drafts(
            sources,
            trigger_word=self.img_trigger_edit.text().strip(),
            class_word=self.img_class_edit.text().strip(),
            prefer_top_crop_for_portraits=prefer_top,
        )
        self._apply_loaded_photo_drafts(drafts)

    def _apply_loaded_photo_drafts(self, drafts: List[PhotoDraft]) -> None:
        self._photo_drafts = drafts
        self._current_photo_idx = -1
        self._rebuild_photo_list()

        has_photos = len(self._photo_drafts) > 0
        self.prev_photo_btn.setEnabled(has_photos)
        self.next_photo_btn.setEnabled(has_photos)
        self.fill_unedited_btn.setEnabled(has_photos)
        for btn in self._shot_cat_buttons.values():
            btn.setEnabled(has_photos)
        for btn in self._tag_buttons:
            btn.setEnabled(has_photos)
        for btn in self._crop_buttons.values():
            btn.setEnabled(has_photos)

        if has_photos:
            self.photo_list.setCurrentRow(0)
        else:
            self.crop_preview.set_photo(None)
            self.cur_photo_name.setText("No readable photos found")
            self.cur_photo_stats.setText("Select PNG, JPG, JPEG, WebP, or BMP files.")
            self.cur_photo_warnings.setText("")
            self.include_photo_check.setEnabled(False)
            self.photo_caption_edit.setEnabled(False)

        self._refresh_coverage_bar()
        self._refresh_export_button_label()

    def _load_thumb_icon(self, path: Path) -> QIcon:
        key = str(path)
        if key in self._thumb_cache:
            return self._thumb_cache[key]
        reader = QImageReader(key)
        reader.setAutoTransform(True)
        sz = reader.size()
        if sz.isValid() and sz.width() > 0 and sz.height() > 0:
            reader.setScaledSize(sz.scaled(QSize(48, 48), Qt.AspectRatioMode.KeepAspectRatio))
        img = reader.read()
        icon = QIcon(QPixmap.fromImage(img)) if not img.isNull() else QIcon()
        self._thumb_cache[key] = icon
        return icon

    def _format_photo_row_label(self, draft: PhotoDraft) -> str:
        if not draft.include:
            prefix = "✕"
        elif draft.caption_edited:
            prefix = "✓"
        else:
            prefix = "○"
        cat_label = ""
        if draft.shot_category:
            for c in self._selected_bp.shot_categories:
                if c.key == draft.shot_category:
                    cat_label = f" [{c.label}]"
                    break
        warn_flag = " ⚠" if draft.warnings else ""
        return f"{prefix} {draft.filename}{warn_flag}\n   {draft.width}×{draft.height}{cat_label}"

    def _rebuild_photo_list(self) -> None:
        self.photo_list.clear()
        included = sum(1 for d in self._photo_drafts if d.include)
        self.photo_strip_hdr.setText(f"Photos ({included}/{len(self._photo_drafts)} included)")
        for draft in self._photo_drafts:
            li = QListWidgetItem(self._format_photo_row_label(draft))
            icon = self._load_thumb_icon(draft.source_path)
            if not icon.isNull():
                li.setIcon(icon)
            self.photo_list.addItem(li)

    def _refresh_single_photo_row(self, idx: int) -> None:
        if 0 <= idx < len(self._photo_drafts) and idx < self.photo_list.count():
            li = self.photo_list.item(idx)
            if li is not None:
                li.setText(self._format_photo_row_label(self._photo_drafts[idx]))
        included = sum(1 for d in self._photo_drafts if d.include)
        self.photo_strip_hdr.setText(f"Photos ({included}/{len(self._photo_drafts)} included)")

    def _on_photo_selected(self, row: int) -> None:
        if row < 0 or row >= len(self._photo_drafts):
            return
        self._load_photo_into_editor(row)

    def _load_photo_into_editor(self, row: int) -> None:
        self._syncing_photo_ui = True
        try:
            self._current_photo_idx = row
            draft = self._photo_drafts[row]
            self.cur_photo_name.setText(f"Photo {row + 1}/{len(self._photo_drafts)}: {draft.filename}")
            self.cur_photo_stats.setText(
                f"{draft.width} × {draft.height} px  •  Sharpness: {draft.blur_score:.0f}  •  Brightness: {draft.brightness:.0f}/255"
            )
            if draft.warnings:
                self.cur_photo_warnings.setStyleSheet("font-size: 11px; color: #FDE68A; background: transparent;")
                self.cur_photo_warnings.setText("\n".join(f"⚠ {w}" for w in draft.warnings))
            else:
                self.cur_photo_warnings.setStyleSheet("font-size: 11px; color: #6EE7B7; background: transparent;")
                self.cur_photo_warnings.setText("● Quality checks passed — sharp, well-lit, and clean resolution.")

            self.include_photo_check.setEnabled(True)
            self.include_photo_check.setChecked(draft.include)

            self.crop_preview.set_photo(
                draft.source_path, align=draft.crop_align, show_crop=self.apply_crop_check.isChecked()
            )
            for k, btn in self._crop_buttons.items():
                btn.setChecked(k == draft.crop_align)

            for k, btn in self._shot_cat_buttons.items():
                btn.setChecked(k == draft.shot_category)

            selected_set = set(draft.selected_tags)
            for btn in self._tag_buttons:
                btn.setChecked(btn.text() in selected_set)

            self.photo_caption_edit.setEnabled(True)
            self.photo_caption_edit.setPlainText(draft.caption)
        finally:
            self._syncing_photo_ui = False

    def _step_photo(self, delta: int) -> None:
        if not self._photo_drafts:
            return
        nxt = max(0, min(len(self._photo_drafts) - 1, self._current_photo_idx + delta))
        self.photo_list.setCurrentRow(nxt)

    def _on_include_toggled(self, checked: bool) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        self._photo_drafts[self._current_photo_idx].include = checked
        self._image_session_dirty = True
        self._refresh_single_photo_row(self._current_photo_idx)
        self._refresh_coverage_bar()
        self._refresh_export_button_label()
        self._save_image_session_if_active()

    def _on_crop_align_changed(self, align: str) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        self._photo_drafts[self._current_photo_idx].crop_align = align
        self._image_session_dirty = True
        self.crop_preview.set_align(align, show_crop=self.apply_crop_check.isChecked())
        self._save_image_session_if_active()

    def _refresh_current_crop_preview(self) -> None:
        if 0 <= self._current_photo_idx < len(self._photo_drafts):
            d = self._photo_drafts[self._current_photo_idx]
            self.crop_preview.set_align(d.crop_align, show_crop=self.apply_crop_check.isChecked())

    def _on_shot_category_clicked(self, cat_key: str) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        draft = self._photo_drafts[self._current_photo_idx]
        # Toggle off if clicked again; otherwise assign single category
        new_val = "" if draft.shot_category == cat_key else cat_key
        draft.shot_category = new_val
        self._image_session_dirty = True

        # Full-body standing shots must NOT have their legs cut off by a top-aligned square crop!
        if new_val == "full_body":
            draft.crop_align = "none"
        elif draft.crop_align == "none":
            prefer_top = self._selected_bp.id in ("image_person", "image_pet")
            draft.crop_align = "top" if (prefer_top and draft.is_tall_portrait) else "center"

        self._syncing_photo_ui = True
        for k, btn in self._shot_cat_buttons.items():
            btn.setChecked(k == new_val)
        for k, btn in self._crop_buttons.items():
            btn.setChecked(k == draft.crop_align)
        self._syncing_photo_ui = False

        self.crop_preview.set_align(draft.crop_align, show_crop=self.apply_crop_check.isChecked())
        if draft.warnings:
            self.cur_photo_warnings.setStyleSheet("font-size: 11px; color: #FDE68A; background: transparent;")
            self.cur_photo_warnings.setText("\n".join(f"⚠ {w}" for w in draft.warnings))
        else:
            self.cur_photo_warnings.setStyleSheet("font-size: 11px; color: #6EE7B7; background: transparent;")
            self.cur_photo_warnings.setText("● Quality checks passed — sharp, well-lit, and clean resolution.")

        self._refresh_single_photo_row(self._current_photo_idx)
        self._refresh_coverage_bar()
        self._save_image_session_if_active()

    def _on_photo_tag_toggled(self) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        draft = self._photo_drafts[self._current_photo_idx]
        draft.selected_tags = [b.text() for b in self._tag_buttons if b.isChecked()]
        draft.caption = compose_guided_caption(
            self.img_trigger_edit.text(),
            class_word=self.img_class_edit.text(),
            tags=draft.selected_tags,
        )
        draft.caption_edited = True
        self._image_session_dirty = True
        self._syncing_photo_ui = True
        self.photo_caption_edit.setPlainText(draft.caption)
        self._syncing_photo_ui = False
        self._refresh_single_photo_row(self._current_photo_idx)
        self._save_image_session_if_active()

    def _on_photo_caption_typed(self) -> None:
        if self._syncing_photo_ui or not (0 <= self._current_photo_idx < len(self._photo_drafts)):
            return
        draft = self._photo_drafts[self._current_photo_idx]
        draft.caption = self.photo_caption_edit.toPlainText().strip()
        draft.caption_edited = True
        self._image_session_dirty = True
        self._refresh_single_photo_row(self._current_photo_idx)

    def _apply_base_to_unedited(self) -> None:
        if not self._photo_drafts:
            return
        updated = apply_base_caption_to_unedited(
            self._photo_drafts,
            self.img_trigger_edit.text().strip(),
            self.img_class_edit.text().strip(),
        )
        if 0 <= self._current_photo_idx < len(self._photo_drafts):
            self._load_photo_into_editor(self._current_photo_idx)
        self.img_report_label.setText(
            f"Updated {updated} unedited photo(s) with base trigger + class word (customized captions were preserved)."
        )

    def _refresh_coverage_bar(self) -> None:
        while self.coverage_pills_row.count():
            child = self.coverage_pills_row.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()

        progress = compute_coverage_progress(self._selected_bp, self._photo_drafts)
        missing_parts: List[str] = []
        for item in progress:
            met = item.current >= item.target
            bg = "rgba(16, 185, 129, 45)" if met else "rgba(59, 130, 246, 38)"
            fg = "#6EE7B7" if met else "#93C5FD"
            border = "#10B981" if met else "#3B82F6"
            pill = QLabel(f"{item.label}: {item.current}/{item.target}")
            pill.setStyleSheet(
                f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
                "border-radius: 9px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
            )
            self.coverage_pills_row.addWidget(pill)
            if item.remaining > 0:
                missing_parts.append(f"{item.remaining} more {item.label}")

        self.coverage_pills_row.addStretch()

        if not self._photo_drafts:
            self.coverage_missing_lbl.setText(
                "Import raw photos above, then tag each photo's Shot Category & Caption Chips to build a balanced dataset."
            )
        elif missing_parts:
            untagged = sum(1 for d in self._photo_drafts if d.include and not d.shot_category)
            extra = f" ({untagged} included photo(s) still unassigned)" if untagged else ""
            self.coverage_missing_lbl.setText(f"Still needed for ideal coverage: {', '.join(missing_parts)}.{extra}")
        else:
            self.coverage_missing_lbl.setText("● Ideal shot coverage reached across every category! Ready to export.")

    def _refresh_export_button_label(self) -> None:
        included = sum(1 for d in self._photo_drafts if d.include)
        self.build_img_btn.setText(f"Export Prepared Dataset ({included} photos)")
        self.build_img_btn.setEnabled(included > 0)

    def _run_image_prep(self) -> None:
        if not self._photo_drafts:
            QMessageBox.information(self, "Add Photos First", "Click '+ Add Photos…' or '+ Add Folder…' first.")
            return
        out_dir = Path(self.img_out_edit.text().strip() or str(default_datasets_dir() / "my_dataset"))
        report = prepare_image_dataset_from_drafts(
            self._photo_drafts,
            out_dir,
            trigger_word=self.img_trigger_edit.text().strip(),
            class_word=self.img_class_edit.text().strip(),
            apply_square_crop=self.apply_crop_check.isChecked(),
            max_long_edge=1536 if self.resize_check.isChecked() else 0,
        )
        self._built_image_dir = report.output_dir
        self._image_session_dirty = True
        self._save_image_session_if_active()
        summary = (
            f"Exported {report.copied_count} image(s) + {report.captions_written} unique captions → {report.output_dir}. "
            f"(EXIF rotated: {report.rotated_exif_count}, square-cropped: {report.cropped_count}, "
            f"resized: {report.resized_count}, skipped: {report.skipped_duplicates + report.skipped_tiny + report.skipped_excluded})"
        )
        self.img_report_label.setText(summary)
        self.finish_btn.setEnabled(report.copied_count > 0)

    # ------------------------------------------------------------------
    # TEXT FLASHCARD BUILDER ACTIONS
    # ------------------------------------------------------------------
    def _generate_text_cards(self) -> None:
        self._text_cards = build_text_scaffold(
            self._selected_bp.id,
            persona_or_tone=self.txt_tone_edit.text(),
            topic_domain=self.txt_topic_edit.text(),
        )
        self._text_card_idx = 0
        self._text_session_dirty = True
        self.fc_prompt_edit.setEnabled(True)
        self.fc_response_edit.setEnabled(True)
        self.fc_prev_btn.setEnabled(True)
        self.fc_next_btn.setEnabled(True)
        self.fc_add_btn.setEnabled(True)
        self.save_jsonl_btn.setEnabled(True)
        self._show_text_card(0)
        self._save_text_session_if_active()

    def _browse_resume_text_session(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Folder Containing Saved Text Builder Session", str(default_datasets_dir())
        )
        if not folder:
            return
        if not self.resume_text_session(Path(folder)):
            QMessageBox.information(
                self,
                "No Saved Text Session Found",
                f"No Text {BUILDER_SESSION_FILENAME} was found inside:\n{folder}",
            )

    def resume_text_session(self, session_or_dir: Path) -> bool:
        data = load_text_builder_session(Path(session_or_dir))
        if data is None or not data.cards:
            return False
        self._select_goal(data.blueprint_id)
        self.txt_topic_edit.setText(data.topic_domain)
        self.txt_tone_edit.setText(data.persona_or_tone or "clear, friendly, concise")
        self.txt_out_edit.setText(str(data.output_file))
        self._text_cards = data.cards
        self._text_card_idx = data.current_index
        self._text_session_dirty = True
        self.fc_prompt_edit.setEnabled(True)
        self.fc_response_edit.setEnabled(True)
        self.fc_prev_btn.setEnabled(True)
        self.fc_next_btn.setEnabled(True)
        self.fc_add_btn.setEnabled(True)
        self.save_jsonl_btn.setEnabled(True)
        self._show_text_card(data.current_index)
        answered = sum(1 for c in self._text_cards if c.is_valid)
        self.txt_status_lbl.setText(
            f"✓ Resumed Text session ({answered}/{len(self._text_cards)} flashcards answered) at Card {data.current_index + 1}."
        )
        if data.output_file.exists():
            self._built_text_file = data.output_file
            self.finish_btn.setEnabled(True)
        return True

    def _save_text_session_if_active(self) -> None:
        if not self._text_cards or not self._text_session_dirty:
            return
        self._stash_current_text_card()
        out_txt = self.txt_out_edit.text().strip()
        if not out_txt:
            return
        try:
            save_text_builder_session(
                Path(out_txt),
                blueprint_id=self._selected_bp.id,
                topic_domain=self.txt_topic_edit.text().strip(),
                persona_or_tone=self.txt_tone_edit.text().strip(),
                cards=self._text_cards,
                current_index=self._text_card_idx,
            )
        except Exception:
            pass

    def _stash_current_text_card(self) -> None:
        if 0 <= self._text_card_idx < len(self._text_cards):
            cur = self._text_cards[self._text_card_idx]
            cur.prompt = self.fc_prompt_edit.toPlainText().strip()
            cur.response = self.fc_response_edit.toPlainText().strip()

    def _show_text_card(self, idx: int) -> None:
        if not self._text_cards:
            return
        self._text_card_idx = max(0, min(len(self._text_cards) - 1, idx))
        card = self._text_cards[self._text_card_idx]
        answered = sum(1 for c in self._text_cards if c.is_valid)
        self.fc_counter_lbl.setText(
            f"Flashcard {self._text_card_idx + 1} of {len(self._text_cards)}  •  {answered} answered"
        )
        self.fc_prompt_edit.setPlainText(card.prompt)
        tone = self.txt_tone_edit.text().strip() or "clear, friendly"
        topic = self.txt_topic_edit.text().strip() or "your topic"
        self.fc_response_edit.setPlaceholderText(
            f"Type your ideal {tone} answer about {topic} here (unanswered cards are skipped on save)..."
        )
        self.fc_response_edit.setPlainText(card.response)

    def _step_text_card(self, delta: int) -> None:
        self._stash_current_text_card()
        self._show_text_card(self._text_card_idx + delta)
        self._save_text_session_if_active()

    def _add_blank_text_card(self) -> None:
        self._stash_current_text_card()
        sys_txt = self._text_cards[0].system if self._text_cards else ""
        self._text_cards.append(TextExample(system=sys_txt, prompt="", response=""))
        self._show_text_card(len(self._text_cards) - 1)
        self._save_text_session_if_active()

    def _save_built_text_dataset(self) -> None:
        self._stash_current_text_card()
        valid = [c for c in self._text_cards if c.is_valid]
        if not valid:
            QMessageBox.information(
                self,
                "Write at Least One Answer",
                "Fill in an ideal answer on at least one flashcard before saving (empty cards are skipped).",
            )
            return
        target = Path(self.txt_out_edit.text().strip() or str(default_datasets_dir() / "my_text_dataset.jsonl"))
        saved = save_text_dataset(target, valid)
        self._built_text_file = saved
        self._text_session_dirty = True
        self._save_text_session_if_active()
        skipped = len(self._text_cards) - len(valid)
        skip_note = f" ({skipped} unanswered card(s) skipped)" if skipped else ""
        self.txt_status_lbl.setText(f"Saved {len(valid)} completed training example(s){skip_note} to {saved}")
        self.finish_btn.setEnabled(True)

    # ------------------------------------------------------------------
    # VOICE RECORDING COACH, TELEPROMPTER & WORKSPACE ACTIONS
    # ------------------------------------------------------------------
    def _browse_voice_out(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose Voice Dataset Folder", str(default_datasets_dir()))
        if folder:
            self.v_out_edit.setText(folder)
            if (Path(folder) / VOICE_SESSION_FILENAME).is_file():
                self.resume_voice_session(Path(folder))

    def _check_and_resume_voice_dir(self) -> None:
        folder_txt = self.v_out_edit.text().strip()
        if not folder_txt:
            return
        folder = Path(folder_txt)
        if self._built_voice_dir != folder and (folder / VOICE_SESSION_FILENAME).is_file():
            self.resume_voice_session(folder)

    def _browse_resume_voice_session(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Select Voice Folder to Resume Recording Session", str(default_datasets_dir())
        )
        if not folder:
            return
        if not self.resume_voice_session(Path(folder)):
            QMessageBox.information(
                self,
                "No Saved Voice Session Found",
                f"No {VOICE_SESSION_FILENAME} was found inside:\n{folder}",
            )

    def resume_voice_session(self, session_or_dir: Path) -> bool:
        """Restore exact categorized script, recorded checkmarks, total minutes & saved line from voice_session.json."""
        data = load_voice_session(Path(session_or_dir))
        if data is None:
            return False
        if self._audio_ctrl.is_recording:
            self._stop_and_save_recording()
        self._audio_ctrl.stop_playback()

        self._select_goal(data.blueprint_id)
        try:
            self._voice_tier = VoiceDatasetTier(data.dataset_tier)
        except Exception:
            self._voice_tier = VoiceDatasetTier.BASE
        try:
            self._voice_script_pack = VoiceScriptPack(data.script_pack_id)
        except Exception:
            self._voice_script_pack = VoiceScriptPack.CLASSIC
        self._voice_include_expressive_tags = bool(data.include_expressive_tags)
        self._voice_target_clips = max(10, min(1000, len(data.drafts)))
        self._syncing_voice_ui = True
        try:
            self.v_speaker_edit.setText(data.speaker_name)
            self.v_terms_edit.setText(", ".join(data.custom_terms))
            self.v_count_spin.setValue(max(5, min(1200, len(data.drafts))))
            if hasattr(self, "voice_plan_count_spin"):
                self.voice_plan_count_spin.setValue(self._voice_target_clips)
            self.v_out_edit.setText(str(data.dataset_dir))
        finally:
            self._syncing_voice_ui = False
        self._sync_voice_tier_cards()

        self._built_voice_dir = data.dataset_dir
        self._voice_drafts = data.drafts
        self._voice_categorized_lines = [d.line for d in data.drafts]
        self._voice_script_lines = [d.line.text for d in data.drafts]
        self._voice_line_idx = data.current_index

        self._sync_voice_tier_cards()
        self._populate_coach_stage()

        self._rebuild_voice_clip_list(preserve_row=data.current_index)
        self.tp_prev_btn.setEnabled(bool(self._voice_drafts))
        self.tp_next_btn.setEnabled(bool(self._voice_drafts))
        self.tp_next_unrec_btn.setEnabled(bool(self._voice_drafts))
        self.tp_open_btn.setEnabled(True)
        self.finish_btn.setEnabled(True)
        self._show_voice_line(data.current_index, save_session=False)
        self._refresh_voice_progress_bar()

        prog = compute_voice_progress(self._voice_drafts)
        self.v_status_lbl.setText(
            f"✓ Resumed saved session from {data.dataset_dir.name} "
            f"({prog.recorded_count}/{prog.total_count} clips • {prog.formatted_duration} recorded) — Line {data.current_index + 1}."
        )
        return True

    def _save_voice_session_if_active(self) -> None:
        if not self._built_voice_dir or not self._voice_drafts:
            return
        try:
            terms = [t.strip() for t in self.v_terms_edit.text().split(",") if t.strip()]
            save_voice_session(
                self._built_voice_dir,
                blueprint_id=self._selected_bp.id,
                speaker_name=self.v_speaker_edit.text().strip() or "clip",
                custom_terms=terms,
                drafts=self._voice_drafts,
                current_index=self._voice_line_idx,
                dataset_tier=self._voice_tier,
                script_pack_id=self._voice_script_pack,
                include_expressive_tags=self._voice_include_expressive_tags,
            )
        except Exception:
            pass

    def _open_voice_setup_dialog(self) -> None:
        """Open Studio & Script Setup in a spacious modal pop-out dialog without smooshing the teleprompter."""
        if hasattr(self, "v_setup_dialog"):
            self.v_setup_dialog.setModal(True)
            self.v_setup_dialog.open()
            self.v_setup_dialog.raise_()
            self.v_setup_dialog.activateWindow()

    def _on_refresh_mics_clicked(self) -> None:
        self._refresh_mic_devices()
        if hasattr(self, "v_status_lbl"):
            count = len(self._voice_devices)
            if count:
                cur = self.v_mic_combo.currentText()
                self.v_status_lbl.setText(f"✓ Refreshed microphones ({count} found) — active: {cur}")
            else:
                self.v_status_lbl.setText("⚠ No microphones detected — check your USB/Bluetooth connection and click ↻.")

    def _refresh_mic_devices(self, *, devices_override: Optional[List[Tuple[str, Any]]] = None) -> None:
        if not hasattr(self, "v_mic_combo"):
            return
        prev_desc = ""
        if self._voice_devices and 0 <= self.v_mic_combo.currentIndex() < len(self._voice_devices):
            prev_desc = str(self._voice_devices[self.v_mic_combo.currentIndex()][0] or "")

        self._syncing_voice_ui = True
        try:
            self.v_mic_combo.clear()
            self._voice_devices = (
                list(devices_override)
                if devices_override is not None
                else VoiceAudioController.list_input_devices()
            )
            if not self._voice_devices:
                self.v_mic_combo.addItem("No microphone detected")
                self.v_mic_combo.setEnabled(False)
            else:
                self.v_mic_combo.setEnabled(True)
                restore_idx = 0
                for idx, (desc, dev) in enumerate(self._voice_devices):
                    prof = inspect_audio_input_device(dev)
                    self.v_mic_combo.addItem(format_mic_dropdown_label(prof))
                    if prev_desc and str(desc or "") == prev_desc:
                        restore_idx = idx
                self.v_mic_combo.setCurrentIndex(restore_idx)
        finally:
            self._syncing_voice_ui = False

        self._populate_capture_rates_for_current_mic()
        self._refresh_mic_quality_badge()

        if (
            self.modality == Modality.VOICE
            and hasattr(self, "stage_stack")
            and self.stage_stack.currentIndex() == 2
            and self.v_monitor_check.isChecked()
            and self._should_open_real_mic()
        ):
            self._start_mic_monitoring_if_available()

    def _selected_mic_device(self) -> Any:
        if not self._voice_devices or not hasattr(self, "v_mic_combo"):
            return None
        idx = self.v_mic_combo.currentIndex()
        if 0 <= idx < len(self._voice_devices):
            return self._voice_devices[idx][1]
        return self._voice_devices[0][1]

    def _selected_capture_rate_override(self) -> Optional[int]:
        if not hasattr(self, "v_capture_rate_combo"):
            return None
        val = self.v_capture_rate_combo.currentData()
        return int(val) if val is not None else None

    def current_mic_profile(self) -> MicHardwareProfile:
        """Return live MicHardwareProfile for the currently selected microphone and capture rate."""
        return inspect_audio_input_device(
            self._selected_mic_device(),
            preferred_capture_rate=self._selected_capture_rate_override(),
        )

    def _populate_capture_rates_for_current_mic(self) -> None:
        if not hasattr(self, "v_capture_rate_combo"):
            return
        dev = self._selected_mic_device()
        base_prof = inspect_audio_input_device(dev)
        self._syncing_voice_ui = True
        try:
            self.v_capture_rate_combo.clear()
            if base_prof.native_rate > 0:
                self.v_capture_rate_combo.setEnabled(True)
                self.v_capture_rate_combo.addItem(
                    f"Auto (Native — {base_prof.native_rate / 1000.0:.1f} kHz)",
                    None,
                )
                for sr in base_prof.supported_rates:
                    khz = sr / 1000.0
                    if sr > base_prof.native_rate:
                        lbl = f"{khz:.1f} kHz (upsampled from {base_prof.native_rate / 1000.0:.1f} kHz)"
                    elif sr == base_prof.native_rate:
                        lbl = f"{khz:.1f} kHz (Native)"
                    else:
                        lbl = f"{khz:.1f} kHz"
                    self.v_capture_rate_combo.addItem(lbl, sr)
                self.v_capture_rate_combo.setCurrentIndex(0)
            else:
                self.v_capture_rate_combo.addItem("Auto (Native)", None)
                self.v_capture_rate_combo.setEnabled(False)
        finally:
            self._syncing_voice_ui = False
        self._audio_ctrl.set_preferred_capture_rate(None)

    def _refresh_mic_quality_badge(self) -> None:
        if not hasattr(self, "v_mic_quality_badge"):
            return
        prof = self.current_mic_profile()
        badge_txt, note_txt, tone, tip = format_mic_quality_badge(prof)
        styles = {
            "good": (
                "background-color: rgba(16, 185, 129, 36); color: #6EE7B7; border: 1px solid #10B981; "
                "border-radius: 8px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
            ),
            "warn": (
                "background-color: rgba(245, 158, 11, 34); color: #FDE68A; border: 1px solid #F59E0B; "
                "border-radius: 8px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
            ),
            "muted": (
                "background-color: rgba(51, 65, 85, 95); color: #CBD5E1; border: 1px solid #475569; "
                "border-radius: 8px; padding: 3px 10px; font-size: 11px; font-weight: 700;"
            ),
        }
        self.v_mic_quality_badge.setStyleSheet(styles.get(tone, styles["muted"]))
        self.v_mic_quality_badge.setText(badge_txt)
        self.v_mic_quality_badge.setToolTip(tip)
        self.v_mic_quality_note.setText(note_txt)
        self.v_mic_quality_note.setStyleSheet(
            "font-size: 11px; color: #FDE68A; background: transparent;"
            if tone == "warn"
            else "font-size: 11px; color: #94A3B8; background: transparent;"
        )
        # Keep the toolbar super clean when mic is Studio HD; show inline note whenever there's a warning or no mic
        self.v_mic_quality_note.setVisible(bool(note_txt) and tone != "good")

    def _on_mic_selection_changed(self, _idx: int) -> None:
        if self._syncing_voice_ui or self.modality != Modality.VOICE:
            return
        if self._audio_ctrl.is_recording:
            return
        self._populate_capture_rates_for_current_mic()
        self._refresh_mic_quality_badge()
        if (
            hasattr(self, "stage_stack")
            and self.stage_stack.currentIndex() == 2
            and self.v_monitor_check.isChecked()
            and self._should_open_real_mic()
        ):
            self._start_mic_monitoring_if_available()

    def _on_capture_rate_changed(self, _idx: int) -> None:
        if self._syncing_voice_ui or self.modality != Modality.VOICE:
            return
        if self._audio_ctrl.is_recording:
            return
        self._audio_ctrl.set_preferred_capture_rate(self._selected_capture_rate_override())
        self._refresh_mic_quality_badge()
        if (
            hasattr(self, "stage_stack")
            and self.stage_stack.currentIndex() == 2
            and self.v_monitor_check.isChecked()
            and self._should_open_real_mic()
        ):
            self._start_mic_monitoring_if_available()

    def _open_mic_guide_dialog(self) -> None:
        dlg = MicGuideDialog(self.current_mic_profile(), parent=self)
        dlg.exec()

    def _on_monitor_toggled(self, checked: bool) -> None:
        if self._audio_ctrl.is_recording:
            return
        if checked and self.stage_stack.currentIndex() == 2 and self._should_open_real_mic():
            self._start_mic_monitoring_if_available()
        elif not checked:
            self._audio_ctrl.stop_monitoring()
            self.mic_meter.reset()
            self.mic_meter_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
            self.mic_meter_lbl.setText("Live meter paused — click ● Record or enable Live mic meter.")

    def _start_mic_monitoring_if_available(self) -> None:
        dev = self._selected_mic_device()
        if dev is not None:
            self._audio_ctrl.start_monitoring(dev)

    def _folder_has_recorded_wavs(self, out_dir: Path) -> bool:
        try:
            return out_dir.is_dir() and any(out_dir.glob("*.wav"))
        except OSError:
            return False

    def _preview_voice_script_without_disk_write(self) -> None:
        """Populate Stage 3 with categorized, delivery-cued script lines & progress pills immediately on entry.

        If the target folder already contains recorded `.wav` clips, their original locked transcripts are ALWAYS
        preserved at their existing indices and new tier lines are previewed appended after them.
        """
        terms = [t.strip() for t in self.v_terms_edit.text().split(",") if t.strip()]
        prefix = self.v_speaker_edit.text().strip() or "clip"
        out_dir = Path(self.v_out_edit.text().strip() or str(default_datasets_dir() / "my_voice_dataset"))
        desired_total = self.v_count_spin.value()

        if self._folder_has_recorded_wavs(out_dir):
            loaded = load_voice_session(out_dir)
            base_drafts: List[VoiceClipDraft] = list(loaded.drafts) if loaded is not None else []
            if not base_drafts:
                for idx, wf in enumerate(sorted(out_dir.glob("*.wav")), start=1):
                    txt_p = wf.with_suffix(".txt")
                    tx = txt_p.read_text(encoding="utf-8").strip() if txt_p.is_file() else ""
                    m_idx = re.search(r"(\d+)$", wf.stem)
                    clip_idx = int(m_idx.group(1)) if m_idx else idx
                    d = VoiceClipDraft(
                        line=VoiceScriptLine(
                            index=clip_idx,
                            clip_filename=wf.name,
                            category_key="existing",
                            category_label="Existing Clips",
                            text=tx,
                            delivery_cue="Existing recorded clip",
                        ),
                        wav_path=wf,
                    )
                    base_drafts.append(d)
                scan_voice_drafts_from_disk(base_drafts)

            # Stepping DOWN a tier (e.g. Pro 550 -> Medium 200 or Base 60):
            # Hide ONLY unrecorded lines beyond desired_total — NEVER drop or delete any recorded clip!
            hidden_unrec = 0
            if desired_total < len(base_drafts):
                kept_drafts, hidden_unrec = trim_unrecorded_voice_drafts(base_drafts, desired_total)
                if not self._voice_include_expressive_tags:
                    kept_drafts = replace_unrecorded_tagged_voice_drafts(
                        kept_drafts,
                        tier=self._voice_tier,
                        script_pack_id=self._voice_script_pack,
                        custom_terms=terms,
                        filename_prefix=prefix,
                        write_disk=False,
                    )
                self._voice_drafts = kept_drafts
                self._voice_categorized_lines = [d.line for d in self._voice_drafts]
                self._voice_script_lines = [d.line.text for d in self._voice_drafts]
                jump_idx = find_next_unrecorded_index(self._voice_drafts)
                self._voice_line_idx = jump_idx if jump_idx is not None else max(0, len(self._voice_drafts) - 1)
                if hasattr(self, "v_status_lbl"):
                    tspec = get_voice_tier_spec(self._voice_tier)
                    rec_cnt = sum(1 for d in kept_drafts if d.recorded)
                    if len(kept_drafts) > desired_total:
                        self.v_status_lbl.setText(
                            f"All {rec_cnt} recorded take(s) kept safe (above {tspec.short_title}'s {desired_total}-clip target) — "
                            f"hid {hidden_unrec} unrecorded line(s). Switch back up anytime to continue."
                        )
                    elif hidden_unrec > 0:
                        self.v_status_lbl.setText(
                            f"Switched view to {tspec.title} ({len(kept_drafts)} clips) — "
                            f"hid {hidden_unrec} unrecorded line(s); all {rec_cnt} recording(s) stay untouched."
                        )
            else:
                # Infer filename prefix and next free index from existing recorded clips
                det_prefix = prefix
                if base_drafts:
                    m_pre = re.match(r"^(.+?)_\d+\.wav$", base_drafts[0].line.clip_filename, re.IGNORECASE)
                    if m_pre:
                        det_prefix = m_pre.group(1)
                if not self._voice_include_expressive_tags and base_drafts:
                    base_drafts = replace_unrecorded_tagged_voice_drafts(
                        base_drafts,
                        tier=self._voice_tier,
                        script_pack_id=self._voice_script_pack,
                        custom_terms=terms,
                        filename_prefix=det_prefix,
                        write_disk=False,
                    )
                max_idx = max((d.line.index for d in base_drafts), default=0)
                excl = [d.line.text for d in base_drafts if d.line.text.strip()]
                excl_lower = {t.strip().lower() for t in excl}
                needed = max(0, desired_total - len(base_drafts))
                appended_lines: List[VoiceScriptLine] = []
                if needed > 0:
                    cand_lines = generate_tiered_voice_script(
                        self._voice_tier,
                        num_lines=needed,
                        custom_terms=terms,
                        filename_prefix=det_prefix,
                        start_index=max_idx + 1,
                        exclude_texts=excl,
                        script_pack_id=self._voice_script_pack,
                        include_expressive_tags=self._voice_include_expressive_tags,
                    )
                    for ln in cand_lines:
                        eff_txt = ln.text
                        txt_p = (out_dir / ln.clip_filename).with_suffix(".txt")
                        if txt_p.is_file():
                            try:
                                disk_txt = txt_p.read_text(encoding="utf-8").strip()
                                if (
                                    disk_txt
                                    and disk_txt.lower() not in excl_lower
                                    and (self._voice_include_expressive_tags or not has_inline_expressive_tags(disk_txt))
                                ):
                                    eff_txt = disk_txt
                            except Exception:
                                pass
                        excl_lower.add(eff_txt.strip().lower())
                        appended_lines.append(
                            VoiceScriptLine(
                                index=ln.index,
                                clip_filename=ln.clip_filename,
                                category_key=ln.category_key,
                                category_label=ln.category_label,
                                text=eff_txt,
                                delivery_cue=ln.delivery_cue,
                            )
                        )
                appended_drafts = build_voice_clip_drafts(out_dir, appended_lines)
                self._voice_drafts = base_drafts + appended_drafts
                self._voice_categorized_lines = [d.line for d in self._voice_drafts]
                self._voice_script_lines = [d.line.text for d in self._voice_drafts]
                jump_idx = find_next_unrecorded_index(self._voice_drafts)
                self._voice_line_idx = jump_idx if jump_idx is not None else 0
        else:
            self._voice_categorized_lines = generate_tiered_voice_script(
                self._voice_tier,
                num_lines=desired_total,
                custom_terms=terms,
                filename_prefix=prefix,
                script_pack_id=self._voice_script_pack,
                include_expressive_tags=self._voice_include_expressive_tags,
            )
            self._voice_script_lines = [ln.text for ln in self._voice_categorized_lines]
            self._voice_drafts = build_voice_clip_drafts(out_dir, self._voice_categorized_lines)
            if out_dir.exists():
                scan_voice_drafts_from_disk(self._voice_drafts)
            self._voice_line_idx = 0

        self._rebuild_voice_clip_list(preserve_row=self._voice_line_idx)
        self.tp_prev_btn.setEnabled(bool(self._voice_drafts))
        self.tp_next_btn.setEnabled(bool(self._voice_drafts))
        self.tp_next_unrec_btn.setEnabled(bool(self._voice_drafts))
        if self._voice_drafts:
            self._show_voice_line(self._voice_line_idx, save_session=False)
        self._refresh_voice_progress_bar()

    def _run_voice_workspace_build(self) -> None:
        if self._audio_ctrl.is_recording:
            self._stop_and_save_recording()
        self._audio_ctrl.stop_playback()

        terms = [t.strip() for t in self.v_terms_edit.text().split(",") if t.strip()]
        out_dir = Path(self.v_out_edit.text().strip() or str(default_datasets_dir() / "my_voice_dataset"))
        speaker = self.v_speaker_edit.text().strip() or "clip"

        # CRITICAL SAFETY GUARD: Never overwrite existing recorded clips' .txt transcripts!
        # If the folder already contains recorded .wav files, safely upgrade/append via upgrade_voice_workspace_tier().
        if self._folder_has_recorded_wavs(out_dir):
            self.upgrade_current_voice_tier(self._voice_tier, target_total_lines=self.v_count_spin.value())
            return

        self._voice_categorized_lines = generate_tiered_voice_script(
            self._voice_tier,
            num_lines=self.v_count_spin.value(),
            custom_terms=terms,
            filename_prefix=speaker,
            script_pack_id=self._voice_script_pack,
            include_expressive_tags=self._voice_include_expressive_tags,
        )
        self._voice_script_lines = [ln.text for ln in self._voice_categorized_lines]
        script_file, count = create_voice_workspace(
            out_dir,
            self._voice_script_lines,
            speaker_name=speaker,
            categorized_lines=self._voice_categorized_lines,
            protect_recorded=True,
        )
        self._built_voice_dir = out_dir
        self._voice_drafts = build_voice_clip_drafts(out_dir, self._voice_categorized_lines)
        found_wavs = scan_voice_drafts_from_disk(self._voice_drafts)
        self._voice_line_idx = 0

        self._rebuild_voice_clip_list()
        self.tp_prev_btn.setEnabled(bool(self._voice_drafts))
        self.tp_next_btn.setEnabled(bool(self._voice_drafts))
        self.tp_next_unrec_btn.setEnabled(bool(self._voice_drafts))
        self.tp_open_btn.setEnabled(True)
        self.finish_btn.setEnabled(True)

        if self._voice_drafts:
            self._show_voice_line(0, save_session=False)
        self._refresh_voice_progress_bar()
        self._save_voice_session_if_active()

        tspec = get_voice_tier_spec(self._voice_tier)
        extra = f" Found {found_wavs} existing .wav take(s) in folder." if found_wavs else ""
        self.v_status_lbl.setText(
            f"Workspace ready at {out_dir} ({tspec.title} • {count} pre-matched .txt transcripts, metadata.csv, and {script_file.name}).{extra}"
        )

    def upgrade_current_voice_tier(
        self,
        target_tier: VoiceDatasetTier | str,
        *,
        target_total_lines: Optional[int] = None,
    ) -> int:
        """Append Medium or Pro script lines onto the active voice folder without overwriting existing WAV/TXT clips."""
        if self._audio_ctrl.is_recording:
            self._stop_and_save_recording()
        self._audio_ctrl.stop_playback()

        t_enum = VoiceDatasetTier(target_tier) if isinstance(target_tier, str) else target_tier
        out_dir = Path(self.v_out_edit.text().strip() or str(default_datasets_dir() / "my_voice_dataset"))
        speaker = self.v_speaker_edit.text().strip() or "clip"
        terms = [t.strip() for t in self.v_terms_edit.text().split(",") if t.strip()]

        # Always load ground-truth locked clips from voice_session.json / disk so transient preview drafts never mask unbuilt lines
        existing = None
        prev_disk_count = len(self._voice_drafts)
        if (out_dir / VOICE_SESSION_FILENAME).is_file():
            prev_loaded = load_voice_session(out_dir)
            if prev_loaded is not None:
                prev_disk_count = len(prev_loaded.drafts)
        elif not self._folder_has_recorded_wavs(out_dir):
            existing = self._voice_drafts if (self._built_voice_dir == out_dir and self._voice_drafts) else None
        combined, added = upgrade_voice_workspace_tier(
            out_dir,
            t_enum,
            target_total_lines=target_total_lines,
            existing_drafts=existing,
            speaker_name=speaker,
            custom_terms=terms,
            blueprint_id=self._selected_bp.id,
            script_pack_id=self._voice_script_pack,
            include_expressive_tags=self._voice_include_expressive_tags,
        )
        self._voice_tier = t_enum
        self._sync_voice_tier_cards()
        self._built_voice_dir = out_dir
        self._voice_drafts = combined
        self._voice_categorized_lines = [d.line for d in combined]
        self._voice_script_lines = [d.line.text for d in combined]

        self._syncing_voice_ui = True
        try:
            self.v_count_spin.setValue(max(5, min(1200, len(combined))))
        finally:
            self._syncing_voice_ui = False

        jump_idx = (len(combined) - added) if added > 0 else (find_next_unrecorded_index(combined) or 0)
        self._rebuild_voice_clip_list(preserve_row=jump_idx)
        self.tp_prev_btn.setEnabled(bool(combined))
        self.tp_next_btn.setEnabled(bool(combined))
        self.tp_next_unrec_btn.setEnabled(bool(combined))
        self.tp_open_btn.setEnabled(True)
        self.finish_btn.setEnabled(True)
        self._show_voice_line(jump_idx, save_session=False)
        self._refresh_voice_progress_bar()

        tspec = get_voice_tier_spec(t_enum)
        rec_cnt = sum(1 for d in combined if d.recorded)
        if added > 0:
            self.v_status_lbl.setText(
                f"✓ Upgraded workspace to {tspec.title}: preserved {len(combined) - added} existing clip(s) untouched and appended {added} new line(s)!"
            )
        elif prev_disk_count > len(combined):
            hidden_cnt = prev_disk_count - len(combined)
            target_n = int(target_total_lines) if target_total_lines is not None else tspec.default_clips
            if len(combined) > target_n:
                self.v_status_lbl.setText(
                    f"✓ Switched to {tspec.title}: kept all {rec_cnt} recorded take(s) safe (above {target_n}-clip target) "
                    f"and hid {hidden_cnt} unrecorded line(s) — no recordings deleted."
                )
            else:
                self.v_status_lbl.setText(
                    f"✓ Switched workspace to {tspec.title} ({len(combined)} clips): kept all {rec_cnt} recorded take(s) safe "
                    f"and hid {hidden_cnt} unrecorded line(s) — switch back up anytime to restore them."
                )
        else:
            self.v_status_lbl.setText(
                f"✓ Workspace matches {tspec.title} ({len(combined)} clips • {rec_cnt} recorded)."
            )
        return added

    def _on_upgrade_voice_tier_clicked(self) -> None:
        msg = QMessageBox(self)
        msg.setWindowTitle("Upgrade Voice Dataset Tier (Append Lines)")
        msg.setText(
            "Append new expressive or studio script lines onto your existing dataset folder.\n\n"
            "All existing .wav recordings and .txt transcripts (e.g. clip_001.wav..clip_060.wav) stay 100% untouched — "
            "new clips append cleanly after your highest clip number."
        )
        med_btn = msg.addButton("Upgrade to Medium (200 clips • Expressive)", QMessageBox.ButtonRole.AcceptRole)
        pro_btn = msg.addButton("Upgrade to Pro (550 clips • Ultimate Clone)", QMessageBox.ButtonRole.ActionRole)
        pro_max_btn = msg.addButton("Upgrade to Pro Max (1,000 clips)", QMessageBox.ButtonRole.ActionRole)
        msg.addButton(QMessageBox.StandardButton.Cancel)
        msg.exec()
        clicked = msg.clickedButton()
        if clicked == med_btn:
            self.upgrade_current_voice_tier(VoiceDatasetTier.MEDIUM, target_total_lines=200)
        elif clicked == pro_btn:
            self.upgrade_current_voice_tier(VoiceDatasetTier.PRO, target_total_lines=550)
        elif clicked == pro_max_btn:
            self.upgrade_current_voice_tier(VoiceDatasetTier.PRO, target_total_lines=1000)

    def import_custom_script_text(self, raw_text: str) -> int:
        """Split raw pasted/loaded prose into 10-18 word teleprompter lines and append after existing clips."""
        lines = split_custom_script_into_lines(raw_text, min_words=10, max_words=18)
        if not lines:
            return 0
        if self._audio_ctrl.is_recording:
            self._stop_and_save_recording()
        self._stop_tts_preview()
        self._audio_ctrl.stop_playback()
        self._ensure_voice_workspace_initialized()

        out_dir = Path(self.v_out_edit.text().strip() or str(default_datasets_dir() / "my_voice_dataset"))
        speaker = self.v_speaker_edit.text().strip() or "clip"
        terms = [t.strip() for t in self.v_terms_edit.text().split(",") if t.strip()]
        combined, added = append_custom_script_lines(
            out_dir,
            lines,
            speaker_name=speaker,
            custom_terms=terms,
            blueprint_id=self._selected_bp.id,
            dataset_tier=self._voice_tier,
        )
        self._built_voice_dir = out_dir
        self._voice_drafts = combined
        self._voice_categorized_lines = [d.line for d in combined]
        self._voice_script_lines = [d.line.text for d in combined]

        self._syncing_voice_ui = True
        try:
            self.v_count_spin.setRange(5, max(1200, len(combined)))
            self.v_count_spin.setValue(len(combined))
        finally:
            self._syncing_voice_ui = False

        jump_idx = (len(combined) - added) if added > 0 else (find_next_unrecorded_index(combined) or 0)
        self._rebuild_voice_clip_list(preserve_row=jump_idx)
        self.tp_prev_btn.setEnabled(bool(combined))
        self.tp_next_btn.setEnabled(bool(combined))
        self.tp_next_unrec_btn.setEnabled(bool(combined))
        self.tp_open_btn.setEnabled(True)
        self.finish_btn.setEnabled(True)
        self._show_voice_line(jump_idx, save_session=False)
        self._refresh_voice_progress_bar()

        if added > 0:
            avg_w = sum(len(x.split()) for x in lines) / max(1, len(lines))
            self.v_status_lbl.setText(
                f"✓ Imported {added} custom teleprompter line(s) (avg {avg_w:.1f} words) after your existing clips — all previous recordings stay untouched!"
            )
        else:
            self.v_status_lbl.setText("All imported lines were already present in your script (0 duplicates added).")
        return added

    def _on_import_custom_script_clicked(self) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle("Import / Paste Custom Script (.txt)")
        dlg.resize(680, 460)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        intro = QLabel(
            "Paste any article, story, podcast notes, or public-domain book excerpt (or load a .txt file). "
            "LoRA Studio automatically splits it into smooth 10–18 word teleprompter lines and appends them "
            "after your existing clips — never touching any existing recordings."
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("font-size: 12px; color: #CBD5E1;")
        lay.addWidget(intro)

        top_bar = QHBoxLayout()
        load_btn = QPushButton("📂 Load .txt File…")
        load_btn.setObjectName("SecondaryButton")
        top_bar.addWidget(load_btn)
        preview_lbl = QLabel("Paste text or load a .txt file to preview line count.")
        preview_lbl.setStyleSheet("font-size: 11px; color: #93C5FD; font-weight: 600;")
        top_bar.addWidget(preview_lbl, 1)
        lay.addLayout(top_bar)

        editor = QPlainTextEdit()
        editor.setPlaceholderText(
            "Paste paragraphs here...\n\nExample: Copy a chapter from a favorite story or article, "
            "and LoRA Studio will split it into natural 10–18 word lines ready to read in one relaxed breath."
        )
        lay.addWidget(editor, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setObjectName("SecondaryButton")
        cancel_btn.clicked.connect(dlg.reject)
        btn_row.addWidget(cancel_btn)

        append_btn = QPushButton("Append Lines to Script")
        append_btn.setObjectName("PrimaryButton")
        append_btn.setEnabled(False)
        append_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(append_btn)
        lay.addLayout(btn_row)

        def _update_preview() -> None:
            parsed = split_custom_script_into_lines(editor.toPlainText(), min_words=10, max_words=18)
            if parsed:
                avg_w = sum(len(s.split()) for s in parsed) / len(parsed)
                preview_lbl.setText(f"Ready: {len(parsed)} clean line(s) (avg {avg_w:.1f} words • ~{avg_w / 2.6:.1f}s each)")
                append_btn.setEnabled(True)
            else:
                preview_lbl.setText("Paste at least one sentence (4+ words) to append.")
                append_btn.setEnabled(False)

        def _load_file() -> None:
            path, _ = QFileDialog.getOpenFileName(
                dlg,
                "Choose a Text Script (.txt)",
                str(Path.home()),
                "Text Files (*.txt *.md);;All Files (*.*)",
            )
            if path:
                try:
                    editor.setPlainText(Path(path).read_text(encoding="utf-8", errors="replace"))
                except Exception as exc:
                    QMessageBox.warning(dlg, "Could Not Read File", f"Failed to read {path}:\n{exc}")

        editor.textChanged.connect(_update_preview)
        load_btn.clicked.connect(_load_file)

        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.import_custom_script_text(editor.toPlainText())

    def _ensure_voice_workspace_initialized(self) -> None:
        out_dir = Path(self.v_out_edit.text().strip() or str(default_datasets_dir() / "my_voice_dataset"))
        if self._built_voice_dir != out_dir or not (out_dir / "metadata.csv").exists() or not self._voice_drafts:
            if self._folder_has_recorded_wavs(out_dir):
                self.upgrade_current_voice_tier(self._voice_tier, target_total_lines=self.v_count_spin.value())
                return
            speaker = self.v_speaker_edit.text().strip() or "clip"
            if not self._voice_categorized_lines:
                terms = [t.strip() for t in self.v_terms_edit.text().split(",") if t.strip()]
                self._voice_categorized_lines = generate_tiered_voice_script(
                    self._voice_tier,
                    num_lines=self.v_count_spin.value(),
                    custom_terms=terms,
                    filename_prefix=speaker,
                    script_pack_id=self._voice_script_pack,
                    include_expressive_tags=self._voice_include_expressive_tags,
                )
                self._voice_script_lines = [ln.text for ln in self._voice_categorized_lines]
            script_file, count = create_voice_workspace(
                out_dir,
                self._voice_script_lines,
                speaker_name=speaker,
                categorized_lines=self._voice_categorized_lines,
                protect_recorded=True,
            )
            self._built_voice_dir = out_dir
            if not self._voice_drafts or self._voice_drafts[0].wav_path.parent != out_dir:
                self._voice_drafts = build_voice_clip_drafts(out_dir, self._voice_categorized_lines)
                scan_voice_drafts_from_disk(self._voice_drafts)
                self._rebuild_voice_clip_list()
            self.tp_open_btn.setEnabled(True)
            self.finish_btn.setEnabled(True)
            self._save_voice_session_if_active()
            self.v_status_lbl.setText(
                f"Workspace ready at {out_dir} ({count} transcripts, metadata.csv, {script_file.name})."
            )

    def _scan_existing_voice_wavs(self) -> None:
        self._ensure_voice_workspace_initialized()
        found = scan_voice_drafts_from_disk(self._voice_drafts)
        self._rebuild_voice_clip_list(preserve_row=self._voice_line_idx)
        self._refresh_voice_progress_bar()
        if 0 <= self._voice_line_idx < len(self._voice_drafts):
            self._update_recording_ui_state()
        self._save_voice_session_if_active()
        self.v_status_lbl.setText(f"Scanned folder — detected {found} recorded .wav clip(s).")

    def _format_voice_clip_row(self, draft: VoiceClipDraft) -> str:
        if draft.recorded:
            prefix = "⚠" if draft.warnings else "✓"
            sr_part = f" • {draft.sample_rate / 1000.0:.1f} kHz" if draft.sample_rate else ""
            dur_str = f"  [{draft.duration_sec:.1f}s{sr_part}]"
        else:
            prefix = "○"
            dur_str = ""
        cat_spec = VOICE_SCRIPT_CATEGORY_MAP.get(draft.line.category_key)
        cat_short = cat_spec.short_label if cat_spec else draft.line.category_label
        snippet = draft.line.text if len(draft.line.text) <= 26 else draft.line.text[:24] + "…"
        return f"{prefix} {draft.line.clip_filename}{dur_str}\n   [{cat_short}] {snippet}"

    def _rebuild_voice_clip_list(self, preserve_row: int = -1) -> None:
        self._syncing_voice_ui = True
        try:
            self.voice_clip_list.clear()
            for draft in self._voice_drafts:
                li = QListWidgetItem(self._format_voice_clip_row(draft))
                if draft.recorded:
                    li.setForeground(QColor("#FDE68A" if draft.warnings else "#6EE7B7"))
                self.voice_clip_list.addItem(li)
            if 0 <= preserve_row < self.voice_clip_list.count():
                self.voice_clip_list.setCurrentRow(preserve_row)
            elif self.voice_clip_list.count() > 0:
                self.voice_clip_list.setCurrentRow(0)
        finally:
            self._syncing_voice_ui = False
        self._update_voice_clip_header()

    def _refresh_single_voice_clip_row(self, idx: int) -> None:
        if 0 <= idx < len(self._voice_drafts) and idx < self.voice_clip_list.count():
            li = self.voice_clip_list.item(idx)
            draft = self._voice_drafts[idx]
            if li is not None:
                li.setText(self._format_voice_clip_row(draft))
                if draft.recorded:
                    li.setForeground(QColor("#FDE68A" if draft.warnings else "#6EE7B7"))
                else:
                    li.setForeground(QColor("#E2E8F0"))
        self._update_voice_clip_header()

    def _update_voice_clip_header(self) -> None:
        rec = sum(1 for d in self._voice_drafts if d.recorded)
        self.voice_clip_hdr.setText(f"Script Clips ({rec}/{len(self._voice_drafts)} recorded)")

    def _refresh_voice_progress_bar(self) -> None:
        while self.voice_progress_pills_row.count():
            child = self.voice_progress_pills_row.takeAt(0)
            if child.widget():
                w = child.widget()
                w.setParent(None)
                w.deleteLater()

        summary = compute_voice_progress(self._voice_drafts)
        tspec = get_voice_tier_spec(self._voice_tier)
        tier_cat_short = {c.key: c.short_label for c in tspec.categories}

        pspec = get_voice_script_pack_spec(self._voice_script_pack)
        tier_pill = QLabel(f"{pspec.short_title} • {tspec.short_title}")
        tier_pill.setStyleSheet(
            f"background-color: rgba(59, 130, 246, 40); color: #93C5FD; border: 1px solid {pspec.accent_hex}; "
            "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 700;"
        )
        self.voice_progress_pills_row.addWidget(tier_pill)

        # Compact progress pill (replaces 12+ cramped/truncated category pills with crisp, readable pills)
        all_done = summary.total_count > 0 and summary.recorded_count >= summary.total_count
        prog_bg = "rgba(16, 185, 129, 45)" if all_done else "rgba(59, 130, 246, 36)"
        prog_fg = "#6EE7B7" if all_done else "#DBEAFE"
        prog_border = "#10B981" if all_done else "#3B82F6"
        prog_pill = QLabel(
            f"{'✓' if all_done else '●'} {summary.recorded_count} / {summary.total_count} clips • {summary.total_minutes:.1f} min"
        )
        prog_pill.setStyleSheet(
            f"background-color: {prog_bg}; color: {prog_fg}; border: 1px solid {prog_border}; "
            "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 700;"
        )
        self.voice_progress_pills_row.addWidget(prog_pill)

        # Compact Category Breakdown pill with full per-category counts on hover (never clips!)
        done_cats = sum(1 for item in summary.categories if item.target > 0 and item.current >= item.target)
        total_cats = len(summary.categories)
        cat_tip_lines = [f"Script Category Progress ({done_cats}/{total_cats} complete):"]
        for item in summary.categories:
            met = item.target > 0 and item.current >= item.target
            cat_spec = VOICE_SCRIPT_CATEGORY_MAP.get(item.key)
            cat_lbl = item.label or (cat_spec.short_label if cat_spec else item.key)
            cat_tip_lines.append(f"  {'✓' if met else '○'} {cat_lbl}: {item.current} / {item.target}")
        cat_all_met = total_cats > 0 and done_cats >= total_cats
        cat_bg = "rgba(16, 185, 129, 45)" if cat_all_met else "rgba(139, 92, 246, 38)"
        cat_fg = "#6EE7B7" if cat_all_met else "#DDD6FE"
        cat_border = "#10B981" if cat_all_met else "#8B5CF6"
        self.voice_categories_pill = QLabel(f"Categories: {done_cats}/{total_cats} done ⓘ")
        self.voice_categories_pill.setToolTip("\n".join(cat_tip_lines))
        self.voice_categories_pill.setStyleSheet(
            f"background-color: {cat_bg}; color: {cat_fg}; border: 1px solid {cat_border}; "
            "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 700;"
        )
        self.voice_progress_pills_row.addWidget(self.voice_categories_pill)

        # Compact Phonetic Coverage summary pill right next to category progress pills
        cov = compute_phonetic_coverage(d.line.text for d in self._voice_drafts if d.recorded)
        self._last_phonetic_coverage = cov
        if cov.recorded_clip_count == 0:
            cov_bg, cov_fg, cov_border = "rgba(51, 65, 85, 95)", "#CBD5E1", "#475569"
        elif cov.covered_total >= cov.total_groups and cov.total_groups > 0:
            cov_bg, cov_fg, cov_border = "rgba(16, 185, 129, 48)", "#6EE7B7", "#10B981"
        else:
            cov_bg, cov_fg, cov_border = "rgba(6, 182, 212, 38)", "#67E8F9", "#06B6D4"

        tip_lines = [
            f"English Sound-Group Coverage ({cov.covered_total}/{cov.total_groups} groups across {cov.recorded_clip_count} recorded clip(s)):",
        ]
        for grp in cov.covered_groups:
            cnt = cov.covered_counts.get(grp.key, 0)
            tip_lines.append(f"  ✓ {grp.label}: {cnt} clip(s)")
        if cov.missing_groups:
            tip_lines.append("")
            tip_lines.append("Still unrecorded:")
            for grp in cov.missing_groups:
                tip_lines.append(f"  ○ {grp.label} (e.g. {grp.examples})")
        else:
            tip_lines.append("")
            tip_lines.append("✓ Full sound-group coverage reached!")

        self.voice_phonetic_cov_pill = QLabel(f"🔤 Sounds: {cov.covered_total}/{cov.total_groups}")
        self.voice_phonetic_cov_pill.setToolTip("\n".join(tip_lines))
        self.voice_phonetic_cov_pill.setStyleSheet(
            f"background-color: {cov_bg}; color: {cov_fg}; border: 1px solid {cov_border}; "
            "border-radius: 9px; padding: 3px 9px; font-size: 11px; font-weight: 700;"
        )
        self.voice_progress_pills_row.addWidget(self.voice_phonetic_cov_pill)
        self.voice_progress_pills_row.addStretch()

        multi_note = "  •  ✓ Multi-Session Auto-Save ON (resume anytime)" if tspec.multi_session_recommended else ""
        if summary.recorded_count == 0:
            self.voice_progress_summary_lbl.setText(
                f"Recorded: 0 / {summary.total_count} clips  •  Total recorded: 0:00 (0.0 min){multi_note}  •  "
                "Press Spacebar or click ● Record to start."
            )
        else:
            warn_cnt = sum(1 for d in self._voice_drafts if d.warnings)
            warn_note = f"  •  ⚠ {warn_cnt} clip(s) have audio warnings" if warn_cnt else "  •  ✓ All takes clean"
            self.voice_progress_summary_lbl.setText(
                f"Recorded: {summary.recorded_count} / {summary.total_count} clips  •  "
                f"Total recorded: {summary.formatted_duration} ({summary.total_minutes:.1f} min){warn_note}{multi_note}"
            )

    def _on_voice_clip_selected(self, row: int) -> None:
        if self._syncing_voice_ui or row < 0 or row >= len(self._voice_drafts):
            return
        self._stop_tts_preview()
        if row != self._voice_line_idx:
            self._abort_buffer_timers(flush_tail=True)
            if self._audio_ctrl.is_recording:
                self._stop_and_save_recording()
        self._audio_ctrl.stop_playback()
        self._show_voice_line(row)

    def _show_voice_line(self, idx: int, *, save_session: bool = True) -> None:
        if not self._voice_drafts:
            return
        self._voice_line_idx = max(0, min(len(self._voice_drafts) - 1, idx))
        if self.voice_clip_list.currentRow() != self._voice_line_idx:
            self._syncing_voice_ui = True
            self.voice_clip_list.setCurrentRow(self._voice_line_idx)
            self._syncing_voice_ui = False

        draft = self._voice_drafts[self._voice_line_idx]
        self.tp_counter_lbl.setText(f"Line {self._voice_line_idx + 1} of {len(self._voice_drafts)}")
        self.tp_category_badge.setText(draft.line.category_label)
        if draft.recorded and draft.sample_rate:
            sr_note = f"Recorded at {draft.sample_rate / 1000.0:.1f} kHz mono 16-bit PCM WAV"
        else:
            prof = self.current_mic_profile()
            if prof.native_rate > 0:
                sr_note = f"Will capture at {prof.effective_capture_rate / 1000.0:.1f} kHz mono 16-bit PCM WAV"
            else:
                sr_note = "Mono 16-bit PCM WAV at mic's native rate"
        self.tp_filename_lbl.setText(f"Clip: {draft.line.clip_filename}   •   {sr_note} (auto-saved with .txt & metadata.csv)")
        from lora_studio.core.voice_dataset import has_inline_expressive_tags

        has_nonverbal_tag = has_inline_expressive_tags(draft.line.text)
        if hasattr(self, "tp_orpheus_tag_badge"):
            self.tp_orpheus_tag_badge.setVisible(has_nonverbal_tag)

        cue = (draft.line.delivery_cue or "").strip() or "Podcast Anchor — warm & engaged"
        if draft.line.category_key == "orpheus_tags" or has_nonverbal_tag:
            self.tp_cue_badge.setStyleSheet(
                "background-color: rgba(16, 185, 129, 34); color: #A7F3D0; border: 1px solid #10B981; "
                "border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 700;"
            )
            self.tp_cue_badge.setText(f"✨ Delivery Cue (Orpheus Tag): {cue}")
        elif draft.line.category_key in ("expressive_energy", "questions_curiosity", "playful_nuance", "dramatic_story"):
            self.tp_cue_badge.setStyleSheet(
                "background-color: rgba(245, 158, 11, 30); color: #FDE68A; border: 1px solid #F59E0B; "
                "border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 700;"
            )
            self.tp_cue_badge.setText(f"🎭 Delivery Cue: {cue}")
        else:
            self.tp_cue_badge.setStyleSheet(
                "background-color: rgba(139, 92, 246, 36); color: #EDE9FE; border: 1px solid #8B5CF6; "
                "border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 700;"
            )
            self.tp_cue_badge.setText(f"🎙 Delivery Cue: {cue}")
        self.tp_sentence_lbl.setText(draft.line.text)
        self._refresh_phonetic_helper(draft.line.text, delivery_cue=draft.line.delivery_cue)
        self._update_recording_ui_state()
        if save_session:
            self._save_voice_session_if_active()

    # ------------------------------------------------------------------
    # Phonetic Helper & Built-In "Hear Line" OS TTS Preview
    # ------------------------------------------------------------------
    def _init_tts_engine(self) -> None:
        self._tts_engine = None
        self._tts_available = False
        self._tts_speaking = False
        if not HAS_QT_TTS or QTextToSpeech is None:
            return
        try:
            engines = [str(e) for e in QTextToSpeech.availableEngines()]
            real_engines = [e for e in engines if e.lower() != "mock"]
            if not real_engines:
                return
            chosen = next((e for e in ("winrt", "sapi") if e in real_engines), real_engines[0])
            engine = QTextToSpeech(chosen, self)
            engine.stateChanged.connect(self._on_tts_state_changed)
            self._tts_engine = engine
            self._tts_available = True
        except Exception:
            self._tts_engine = None
            self._tts_available = False

    def _on_tts_state_changed(self, state: Any) -> None:
        if not HAS_QT_TTS or QTextToSpeech is None:
            return
        try:
            self._tts_speaking = state == QTextToSpeech.State.Speaking
        except Exception:
            self._tts_speaking = False
        self._update_recording_ui_state()

    def _stop_tts_preview(self) -> None:
        was_speaking = self._tts_speaking
        if self._tts_engine is not None:
            try:
                self._tts_engine.stop()
            except Exception:
                pass
        self._tts_speaking = False
        if was_speaking:
            self._update_recording_ui_state()

    def _toggle_hear_line(self) -> None:
        if not self._tts_available or self._tts_engine is None:
            return
        if self._audio_ctrl.is_recording:
            return
        if self._tts_speaking:
            self._stop_tts_preview()
            return
        if not (0 <= self._voice_line_idx < len(self._voice_drafts)):
            return
        self._audio_ctrl.stop_playback()
        analysis = self._current_phonetic_analysis or analyze_line_phonetics(self._voice_drafts[self._voice_line_idx].line.text)
        spoken = analysis.tts_clean_text or self._voice_drafts[self._voice_line_idx].line.text
        if not spoken.strip():
            return
        self._tts_speaking = True
        self._update_recording_ui_state()
        if self._should_open_real_mic():
            try:
                self._tts_engine.say(spoken)
            except Exception:
                self._tts_speaking = False
                self._update_recording_ui_state()

    def _on_phonetic_helper_toggled(self, checked: bool) -> None:
        if hasattr(self, "tp_phonetic_card"):
            self.tp_phonetic_card.setVisible(bool(checked))

    def _on_voice_custom_terms_changed(self, _text: str) -> None:
        if self.modality != Modality.VOICE or not self._voice_drafts:
            return
        if 0 <= self._voice_line_idx < len(self._voice_drafts):
            cur = self._voice_drafts[self._voice_line_idx].line
            self._refresh_phonetic_helper(cur.text, delivery_cue=cur.delivery_cue)

    def _refresh_phonetic_helper(self, line_text: str, delivery_cue: str = "") -> None:
        if not hasattr(self, "tp_phonetic_card"):
            return
        _, custom_hints = parse_custom_terms(self.v_terms_edit.text() if hasattr(self, "v_terms_edit") else "")
        analysis = analyze_line_phonetics(
            line_text,
            custom_pronunciations=custom_hints,
            delivery_cue=delivery_cue,
        )
        self._current_phonetic_analysis = analysis

        # Row 1: Clean inline phonetic reading ("Say it:") without cluttered badge boxes
        seg_html: List[str] = []
        for piece, kind in analysis.spoken_segments:
            esc = html.escape(piece)
            if kind == "phonetic":
                seg_html.append(f'<b style="color:#7DD3FC;">{esc}</b>')
            elif kind == "tag":
                seg_html.append(f'<i style="color:#6EE7B7;">{esc}</i>')
            elif kind == "pause":
                seg_html.append('<span style="color:#64748B;">&nbsp;/&nbsp;</span>')
            else:
                seg_html.append(esc)
        spoken_markup = "".join(seg_html) if seg_html else html.escape(line_text)
        self.tp_phonetic_chips_lbl.setText(
            '<span style="color:#94A3B8; font-weight:700;">Say it:</span>&nbsp;&nbsp;'
            f'<span style="color:#E2E8F0;">{spoken_markup}</span>'
        )

        # Row 2: Natural rhythm & style coaching
        tip_esc = html.escape(analysis.rhythm_and_style_tip)
        self.tp_pacing_lbl.setText(
            '<span style="color:#FCD34D; font-weight:700;">Rhythm &amp; Style:</span>&nbsp;&nbsp;'
            f'<span style="color:#CBD5E1;">{tip_esc}</span>'
        )
        self.tp_pacing_lbl.setVisible(bool(analysis.rhythm_and_style_tip))
        self.tp_phonetic_card.setVisible(self.v_phonetic_check.isChecked())

    def _step_voice_line(self, delta: int) -> None:
        if not self._voice_drafts:
            return
        self._stop_tts_preview()
        self._abort_buffer_timers(flush_tail=True)
        if self._audio_ctrl.is_recording:
            self._stop_and_save_recording()
        self._audio_ctrl.stop_playback()
        self._show_voice_line(self._voice_line_idx + delta)

    def _jump_to_next_unrecorded(self) -> None:
        if not self._voice_drafts:
            return
        self._stop_tts_preview()
        self._abort_buffer_timers(flush_tail=True)
        if self._audio_ctrl.is_recording:
            self._stop_and_save_recording()
        self._audio_ctrl.stop_playback()
        nxt = find_next_unrecorded_index(self._voice_drafts, start_after=self._voice_line_idx)
        if nxt is not None:
            self._show_voice_line(nxt)
            return
        self.v_status_lbl.setText("All script lines are recorded! Review any warnings or click 'Use This Dataset'.")

    def _use_buffer_timers(self) -> bool:
        """Use live lead-in / tail-hold timers on desktop, or when explicitly enabled in automated tests."""
        if not hasattr(self, "v_buffer_helper_check") or not self.v_buffer_helper_check.isChecked():
            return False
        return self._should_open_real_mic() or self._force_buffer_timers_for_test

    def _lead_in_ms(self) -> int:
        if not self._use_buffer_timers() or not hasattr(self, "v_lead_in_combo"):
            return 0
        val = self.v_lead_in_combo.currentData()
        return max(0, int(val)) if val is not None else 0

    def _tail_hold_ms(self) -> int:
        if not self._use_buffer_timers() or not hasattr(self, "v_tail_hold_combo"):
            return 0
        val = self.v_tail_hold_combo.currentData()
        return max(0, int(val)) if val is not None else 0

    def _abort_buffer_timers(self, *, flush_tail: bool = False) -> None:
        if self._lead_in_timer.isActive():
            self._lead_in_timer.stop()
        if self._tail_hold_timer.isActive():
            self._tail_hold_timer.stop()
        if self._rec_phase == "lead_in":
            self._rec_phase = "idle"
            self._buffer_remaining_ms = 0
        elif self._rec_phase == "tail_hold":
            self._rec_phase = "idle"
            self._buffer_remaining_ms = 0
            if flush_tail and self._audio_ctrl.is_recording:
                self._stop_and_save_recording()

    def _cancel_recording_lead_in(self) -> None:
        self._lead_in_timer.stop()
        self._rec_phase = "idle"
        self._buffer_remaining_ms = 0
        self._update_recording_ui_state()
        if hasattr(self, "v_clip_diag_lbl"):
            self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
            self.v_clip_diag_lbl.setText("Lead-in canceled — press Spacebar or click ● Record whenever you're ready.")

    def _toggle_recording(self) -> None:
        if not self._voice_drafts:
            self._preview_voice_script_without_disk_write()
        if not self._voice_drafts:
            return
        if self._rec_phase == "lead_in":
            self._cancel_recording_lead_in()
            return
        if self._rec_phase == "tail_hold":
            # Ignore extra Spacebar taps while holding the brief end-tail cushion
            return
        if self._audio_ctrl.is_recording:
            self._request_stop_recording()
        else:
            self._start_recording_current_line()

    def _start_recording_current_line(self) -> None:
        # Stop OS TTS preview first so it can NEVER bleed into the microphone recording
        self._stop_tts_preview()
        self._ensure_voice_workspace_initialized()
        dev = self._selected_mic_device()

        # Pre-warm microphone stream before countdown so capture starts with 0 ms hardware lag
        if self._should_open_real_mic() and not self._audio_ctrl.is_monitoring:
            if not self._audio_ctrl.start_monitoring(dev):
                return

        lead_ms = self._lead_in_ms()
        if lead_ms > 0:
            self._rec_phase = "lead_in"
            self._buffer_remaining_ms = lead_ms
            self._update_recording_ui_state()
            self._lead_in_timer.start()
            return

        self._begin_actual_audio_capture()

    def _on_lead_in_tick(self) -> None:
        if self._rec_phase != "lead_in":
            self._lead_in_timer.stop()
            return
        self._buffer_remaining_ms = max(0, self._buffer_remaining_ms - self._lead_in_timer.interval())
        if self._buffer_remaining_ms <= 0:
            self._lead_in_timer.stop()
            self._begin_actual_audio_capture()
        else:
            self._update_recording_ui_state()

    def _begin_actual_audio_capture(self) -> None:
        dev = self._selected_mic_device()
        if self._should_open_real_mic():
            started = self._audio_ctrl.start_recording(dev)
            if not started:
                self._rec_phase = "idle"
                self._update_recording_ui_state()
                return
        else:
            self._audio_ctrl.start_simulated_recording(sample_rate=16000)
        self._rec_phase = "recording"
        self._buffer_remaining_ms = 0
        self._update_recording_ui_state()

    def _request_stop_recording(self) -> None:
        if not self._audio_ctrl.is_recording:
            return
        tail_ms = self._tail_hold_ms()
        if tail_ms > 0:
            self._rec_phase = "tail_hold"
            self._buffer_remaining_ms = tail_ms
            self._update_recording_ui_state()
            self._tail_hold_timer.start()
            return
        self._stop_and_save_recording()

    def _on_tail_hold_tick(self) -> None:
        if self._rec_phase != "tail_hold":
            self._tail_hold_timer.stop()
            return
        self._buffer_remaining_ms = max(0, self._buffer_remaining_ms - self._tail_hold_timer.interval())
        if self._buffer_remaining_ms <= 0:
            self._tail_hold_timer.stop()
            self._stop_and_save_recording()
        else:
            self._update_recording_ui_state()

    def _stop_and_save_recording(self) -> None:
        self._lead_in_timer.stop()
        self._tail_hold_timer.stop()
        self._rec_phase = "idle"
        self._buffer_remaining_ms = 0
        keep_mon = self.v_monitor_check.isChecked() and self._should_open_real_mic()
        samples, src_rate = self._audio_ctrl.stop_recording(keep_monitoring=keep_mon)
        if not (0 <= self._voice_line_idx < len(self._voice_drafts)):
            self._update_recording_ui_state()
            return

        draft = self._voice_drafts[self._voice_line_idx]
        if not samples:
            self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; color: #FDE68A; background: transparent;")
            self.v_clip_diag_lbl.setText("No audio samples were captured — check microphone selection and permissions.")
            self._update_recording_ui_state()
            return

        # Save at the mic's native sample rate (avoiding lossy Python downsampling — trainer resamples properly!)
        metrics = save_recorded_wav(
            samples,
            src_rate,
            draft.wav_path,
            target_sample_rate=None,
            auto_trim_silence=self.v_trim_check.isChecked(),
            normalize_audio=self.v_norm_check.isChecked(),
            normalize_mode="rms",
            target_rms_dbfs=-18.0,
            peak_ceiling_dbfs=-1.0,
            max_duration_sec=15.0,
        )
        apply_metrics_to_voice_draft(draft, metrics)
        self._refresh_single_voice_clip_row(self._voice_line_idx)
        self._refresh_voice_progress_bar()
        self.finish_btn.setEnabled(True)
        self._update_recording_ui_state()
        self._save_voice_session_if_active()

        if self.v_auto_advance_check.isChecked() and self._voice_line_idx + 1 < len(self._voice_drafts):
            self._show_voice_line(self._voice_line_idx + 1)

    def _rerecord_current_line(self) -> None:
        if not (0 <= self._voice_line_idx < len(self._voice_drafts)):
            return
        self._stop_tts_preview()
        self._abort_buffer_timers(flush_tail=False)
        self._audio_ctrl.stop_playback()
        if self._audio_ctrl.is_recording:
            self._audio_ctrl.stop_recording(keep_monitoring=self.v_monitor_check.isChecked() and self._should_open_real_mic())
        self._start_recording_current_line()

    def _toggle_playback(self) -> None:
        self._stop_tts_preview()
        if self._audio_ctrl.is_playing:
            self._audio_ctrl.stop_playback()
            self._update_recording_ui_state()
            return
        if not (0 <= self._voice_line_idx < len(self._voice_drafts)):
            return
        draft = self._voice_drafts[self._voice_line_idx]
        if not draft.wav_path.exists():
            return
        if self._audio_ctrl.is_recording:
            self._stop_and_save_recording()
        if self._should_open_real_mic():
            self._audio_ctrl.play_wav(draft.wav_path)
        self._update_recording_ui_state()

    def _on_voice_level_updated(self, rms_db: float, peak_db: float, zone: str, hint: str) -> None:
        self.mic_meter.set_level(rms_db, peak_db, zone, is_recording=self._audio_ctrl.is_recording)
        color_map = {
            "clip": "#FCA5A5",
            "hot": "#FDE68A",
            "ideal": "#6EE7B7",
            "noisy": "#FDE68A",
            "quiet": "#94A3B8",
        }
        col = color_map.get(zone, "#94A3B8")
        self.mic_meter_lbl.setStyleSheet(f"font-size: 11px; font-weight: 600; color: {col}; background: transparent;")
        self.mic_meter_lbl.setText(f"Peak: {peak_db:.1f} dBFS (RMS {rms_db:.1f})  •  {hint}")

    def _on_voice_recording_elapsed(self, elapsed_sec: float) -> None:
        if self._rec_phase == "tail_hold":
            return
        mins, secs = divmod(max(0.0, elapsed_sec), 60.0)
        if elapsed_sec < 0.6 and self._use_buffer_timers():
            self.tp_state_badge.setText(f"● SPEAK NOW  {int(mins)}:{secs:04.1f}")
            self.tp_state_badge.setStyleSheet(
                "background-color: rgba(16, 185, 129, 65); color: #A7F3D0; border: 1px solid #10B981; "
                "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
            )
            self.tp_sentence_lbl.setStyleSheet(
                "background-color: #0B1120; border: 2px solid #10B981; border-radius: 10px; "
                "padding: 18px; font-size: 19px; font-weight: 600; color: #F8FAFC;"
            )
        else:
            self.tp_state_badge.setText(f"● REC  {int(mins)}:{secs:04.1f}")
            self.tp_state_badge.setStyleSheet(
                "background-color: rgba(239, 68, 68, 65); color: #FCA5A5; border: 1px solid #EF4444; "
                "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
            )
            self.tp_sentence_lbl.setStyleSheet(
                "background-color: #0B1120; border: 2px solid #EF4444; border-radius: 10px; "
                "padding: 18px; font-size: 19px; font-weight: 600; color: #F8FAFC;"
            )

    def _on_voice_playback_finished(self) -> None:
        self._update_recording_ui_state()

    def _on_voice_audio_error(self, message: str) -> None:
        self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; color: #FCA5A5; background: transparent;")
        self.v_clip_diag_lbl.setText(f"⚠ {message}")
        self._update_recording_ui_state()

    def _update_recording_ui_state(self) -> None:
        if not hasattr(self, "v_record_btn"):
            return
        recording = self._audio_ctrl.is_recording
        playing = self._audio_ctrl.is_playing
        phase = self._rec_phase
        draft = self._voice_drafts[self._voice_line_idx] if 0 <= self._voice_line_idx < len(self._voice_drafts) else None
        has_take = draft is not None and draft.recorded and draft.wav_path.exists()

        if phase == "lead_in":
            rem_sec = self._buffer_remaining_ms / 1000.0
            self.v_record_btn.setEnabled(True)
            self.v_record_btn.setText("✕ Cancel Lead-In (Space)")
            self.v_record_btn.setStyleSheet(
                "QPushButton { background-color: #B45309; color: #FFFFFF; border: 2px solid #F59E0B; "
                "border-radius: 8px; padding: 8px 16px; font-size: 13px; font-weight: 700; }"
                "QPushButton:hover { background-color: #92400E; }"
            )
            self.tp_sentence_lbl.setStyleSheet(
                "background-color: #0B1120; border: 2px solid #F59E0B; border-radius: 10px; "
                "padding: 18px; font-size: 19px; font-weight: 600; color: #FDE68A;"
            )
            self.tp_state_badge.setText(f"⏳ Get ready… {rem_sec:.1f}s")
            self.tp_state_badge.setStyleSheet(
                "background-color: rgba(245, 158, 11, 60); color: #FDE68A; border: 1px solid #F59E0B; "
                "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
            )
            self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #FDE68A; background: transparent;")
            self.v_clip_diag_lbl.setText(f"⏳ Hold steady ({rem_sec:.1f}s) — wait for the green SPEAK cue so your first word isn't clipped.")
            self.v_play_btn.setEnabled(False)
            self.v_rerecord_btn.setEnabled(False)
            if hasattr(self, "v_hear_line_btn"):
                self.v_hear_line_btn.setEnabled(False)
                self.v_hear_line_btn.setText("🔊 Hear Line")
            return

        if phase == "tail_hold":
            rem_sec = self._buffer_remaining_ms / 1000.0
            self.v_record_btn.setEnabled(False)
            self.v_record_btn.setText(f"⏳ Saving tail… {rem_sec:.1f}s")
            self.v_record_btn.setStyleSheet(
                "QPushButton { background-color: #0369A1; color: #E0F2FE; border: 2px solid #38BDF8; "
                "border-radius: 8px; padding: 8px 16px; font-size: 13px; font-weight: 700; }"
            )
            self.tp_sentence_lbl.setStyleSheet(
                "background-color: #0B1120; border: 2px solid #38BDF8; border-radius: 10px; "
                "padding: 18px; font-size: 19px; font-weight: 600; color: #E0F2FE;"
            )
            self.tp_state_badge.setText(f"⏳ Holding tail… {rem_sec:.1f}s")
            self.tp_state_badge.setStyleSheet(
                "background-color: rgba(56, 189, 248, 55); color: #BAE6FD; border: 1px solid #38BDF8; "
                "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
            )
            self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #7DD3FC; background: transparent;")
            self.v_clip_diag_lbl.setText("⏳ Holding quiet end-tail so your final syllable & breath decay save cleanly…")
            self.v_play_btn.setEnabled(False)
            self.v_rerecord_btn.setEnabled(False)
            if hasattr(self, "v_hear_line_btn"):
                self.v_hear_line_btn.setEnabled(False)
            return

        self.v_record_btn.setEnabled(True)
        if recording:
            self.v_record_btn.setText("■ Stop && Save (Space)")
            self.v_record_btn.setStyleSheet(
                "QPushButton { background-color: #991B1B; color: #FFFFFF; border: 2px solid #F87171; "
                "border-radius: 8px; padding: 8px 16px; font-size: 13px; font-weight: 700; }"
                "QPushButton:hover { background-color: #7F1D1D; }"
            )
            if self._use_buffer_timers():
                self.tp_sentence_lbl.setStyleSheet(
                    "background-color: #0B1120; border: 2px solid #10B981; border-radius: 10px; "
                    "padding: 18px; font-size: 19px; font-weight: 600; color: #F8FAFC;"
                )
                self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; font-weight: 600; color: #6EE7B7; background: transparent;")
                self.v_clip_diag_lbl.setText("🎙 SPEAK NOW — pause half a beat after your last word before pressing Space.")
            else:
                self.tp_sentence_lbl.setStyleSheet(
                    "background-color: #0B1120; border: 2px solid #EF4444; border-radius: 10px; "
                    "padding: 18px; font-size: 19px; font-weight: 600; color: #F8FAFC;"
                )
            self.v_play_btn.setEnabled(False)
            self.v_rerecord_btn.setEnabled(False)
            if hasattr(self, "v_hear_line_btn"):
                self.v_hear_line_btn.setEnabled(False)
                self.v_hear_line_btn.setText("🔊 Hear Line")
        else:
            self.v_record_btn.setText("● Record (Space)")
            self.v_record_btn.setStyleSheet(
                "QPushButton { background-color: #DC2626; color: #FFFFFF; border: 1px solid #EF4444; "
                "border-radius: 8px; padding: 8px 16px; font-size: 13px; font-weight: 700; }"
                "QPushButton:hover { background-color: #B91C1C; }"
                "QPushButton:disabled { background-color: #334155; color: #94A3B8; border-color: #475569; }"
            )
            self.tp_sentence_lbl.setStyleSheet(
                "background-color: #0B1120; border: 1px solid #26344C; border-radius: 10px; "
                "padding: 18px; font-size: 19px; font-weight: 600; color: #F8FAFC;"
            )
            self.v_play_btn.setEnabled(has_take)
            self.v_play_btn.setText("■ Stop Playback" if playing else "▶ Play Back")
            self.v_rerecord_btn.setEnabled(has_take)
            if hasattr(self, "v_hear_line_btn"):
                self.v_hear_line_btn.setEnabled(self._tts_available and bool(self._voice_drafts))
                self.v_hear_line_btn.setText("■ Stop Preview" if self._tts_speaking else "🔊 Hear Line")

            if playing:
                self.tp_state_badge.setText("▶ PLAYING")
                self.tp_state_badge.setStyleSheet(
                    "background-color: rgba(59, 130, 246, 55); color: #93C5FD; border: 1px solid #3B82F6; "
                    "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
                )
            elif draft is not None and draft.recorded:
                if draft.warnings:
                    self.tp_state_badge.setText(f"⚠ Recorded ({draft.duration_sec:.1f}s)")
                    self.tp_state_badge.setStyleSheet(
                        "background-color: rgba(245, 158, 11, 50); color: #FDE68A; border: 1px solid #F59E0B; "
                        "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
                    )
                else:
                    self.tp_state_badge.setText(f"✓ Recorded ({draft.duration_sec:.1f}s)")
                    self.tp_state_badge.setStyleSheet(
                        "background-color: rgba(16, 185, 129, 45); color: #6EE7B7; border: 1px solid #10B981; "
                        "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
                    )
            else:
                self.tp_state_badge.setText("Ready")
                self.tp_state_badge.setStyleSheet(
                    "background-color: rgba(51, 65, 85, 110); color: #CBD5E1; border: 1px solid #475569; "
                    "border-radius: 9px; padding: 2px 10px; font-size: 11px; font-weight: 700;"
                )

        if not recording:
            if draft is not None and draft.recorded:
                if draft.warnings:
                    self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; color: #FDE68A; background: transparent;")
                    self.v_clip_diag_lbl.setText("⚠ " + "  |  ".join(draft.warnings))
                else:
                    self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; color: #6EE7B7; background: transparent;")
                    self.v_clip_diag_lbl.setText(
                        f"✓ Saved {draft.line.clip_filename} ({draft.sample_rate / 1000.0:.1f} kHz mono 16-bit WAV • "
                        f"{draft.duration_sec:.2f}s • RMS {draft.rms_dbfs:.1f} dBFS, peak {draft.peak_dbfs:.1f} dBFS)"
                    )
            else:
                self.v_clip_diag_lbl.setStyleSheet("font-size: 11px; color: #94A3B8; background: transparent;")
                self.v_clip_diag_lbl.setText("Not recorded yet — press Spacebar or click ● Record when ready.")

    def _open_voice_folder(self) -> None:
        self._ensure_voice_workspace_initialized()
        if self._built_voice_dir and self._built_voice_dir.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._built_voice_dir.resolve())))

    # ------------------------------------------------------------------
    # FINISH
    # ------------------------------------------------------------------
    def _on_finish(self) -> None:
        bp = self._selected_bp
        if self.modality == Modality.IMAGE and self._built_image_dir:
            self.result_data = DatasetBuilderResult(
                dataset_path=str(self._built_image_dir),
                modality=Modality.IMAGE,
                trigger_word=self.img_trigger_edit.text().strip(),
                apply_recommended_preset=self.apply_preset_check.isChecked(),
                recommended_model=bp.recommended_model,
                recommended_preset=bp.recommended_preset,
            )
            self.accept()
        elif self.modality == Modality.TEXT and self._built_text_file:
            sys_prompt = self._text_cards[0].system if self._text_cards else ""
            self.result_data = DatasetBuilderResult(
                dataset_path=str(self._built_text_file),
                modality=Modality.TEXT,
                system_prompt=sys_prompt,
                apply_recommended_preset=self.apply_preset_check.isChecked(),
                recommended_model=bp.recommended_model,
                recommended_preset=bp.recommended_preset,
            )
            self.accept()
        elif self.modality == Modality.VOICE and self._built_voice_dir:
            self.result_data = DatasetBuilderResult(
                dataset_path=str(self._built_voice_dir),
                modality=Modality.VOICE,
                speaker_name=self.v_speaker_edit.text().strip() or "custom_voice",
                apply_recommended_preset=self.apply_preset_check.isChecked(),
                recommended_model=bp.recommended_model,
                recommended_preset=bp.recommended_preset,
                voice_dataset_tier=self._voice_tier.value,
                voice_clip_count=len(self._voice_drafts),
            )
            self.accept()
