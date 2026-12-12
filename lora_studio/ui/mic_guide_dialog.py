"""Microphone hardware inspection helpers and pop-out 'Mic & Recording Guide' dialog for LoRA Studio."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

try:
    from PySide6.QtMultimedia import QAudioFormat, QMediaDevices

    HAS_QT_MULTIMEDIA = True
except Exception:  # pragma: no cover
    QAudioFormat = None  # type: ignore[assignment]
    QMediaDevices = None  # type: ignore[assignment]
    HAS_QT_MULTIMEDIA = False


STANDARD_CAPTURE_RATES: Tuple[int, ...] = (48000, 44100, 24000, 16000)


@dataclass(frozen=True)
class MicHardwareProfile:
    """True hardware properties of a microphone input device plus its active capture rate."""

    device_name: str
    native_rate: int
    native_channels: int = 1
    native_format_str: str = "int16"
    supported_rates: Tuple[int, ...] = ()
    active_capture_rate: int = 0
    manual_rate_selected: bool = False

    @property
    def effective_capture_rate(self) -> int:
        return self.active_capture_rate if self.active_capture_rate > 0 else (self.native_rate or 16000)

    @property
    def is_studio_hd(self) -> bool:
        return self.native_rate >= 24000

    @property
    def is_upsampled(self) -> bool:
        return self.native_rate > 0 and self.effective_capture_rate > self.native_rate


def _sample_format_label(sf: Any) -> str:
    if not HAS_QT_MULTIMEDIA or QAudioFormat is None:
        return "Int16"
    if sf == QAudioFormat.SampleFormat.Float:
        return "Float32"
    if sf == QAudioFormat.SampleFormat.Int32:
        return "Int32"
    if sf == QAudioFormat.SampleFormat.UInt8:
        return "UInt8"
    if sf == QAudioFormat.SampleFormat.Int16:
        return "Int16"
    return "Unknown"


def _make_probe_format(rate: int, channels: int = 1) -> Any:
    fmt = QAudioFormat()
    fmt.setSampleRate(rate)
    fmt.setChannelCount(channels)
    fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
    return fmt


def inspect_audio_input_device(
    device: Any,
    *,
    preferred_capture_rate: Optional[int] = None,
) -> MicHardwareProfile:
    """Inspect a Qt audio input device's true native rate (`preferredFormat`) and supported capture rates.

    Never silently pretends a 16 kHz Bluetooth headset is 48 kHz: when `preferred_capture_rate` is None
    (`Auto (Native)`), `active_capture_rate` stays locked to the device's true `native_rate` when valid.
    """
    if device is None:
        return MicHardwareProfile(
            device_name="No microphone detected",
            native_rate=0,
            native_channels=1,
            native_format_str="Unknown",
            supported_rates=(),
            active_capture_rate=0,
            manual_rate_selected=False,
        )

    try:
        name = str(device.description() or "Microphone")
    except Exception:
        name = "Microphone"

    native_rate = 0
    native_ch = 1
    native_sf_str = "Int16"
    pref_valid = False
    try:
        pref = device.preferredFormat()
        if pref is not None:
            pr = int(pref.sampleRate() or 0)
            pch = int(pref.channelCount() or 0)
            psf = pref.sampleFormat()
            if pr >= 8000 and pch >= 1 and (not HAS_QT_MULTIMEDIA or psf != QAudioFormat.SampleFormat.Unknown):
                native_rate = pr
                native_ch = pch
                native_sf_str = _sample_format_label(psf)
                pref_valid = True
    except Exception:
        pass

    supported: List[int] = []
    if HAS_QT_MULTIMEDIA and QAudioFormat is not None:
        for sr in STANDARD_CAPTURE_RATES:
            ok = False
            try:
                if device.isFormatSupported(_make_probe_format(sr, 1)):
                    ok = True
                elif native_ch > 1 and device.isFormatSupported(_make_probe_format(sr, native_ch)):
                    ok = True
                elif pref_valid and sr == native_rate:
                    ok = True
            except Exception:
                ok = False
            if ok and sr not in supported:
                supported.append(sr)
    if pref_valid and native_rate not in supported:
        supported.append(native_rate)
    supported.sort(reverse=True)

    # Choose active capture rate: Auto (Native) ALWAYS honors true native_rate without software upsampling
    manual = preferred_capture_rate is not None and int(preferred_capture_rate) > 0
    if manual:
        req_rate = int(preferred_capture_rate)  # type: ignore[arg-type]
        if not supported or req_rate in supported:
            active_rate = req_rate
        elif pref_valid:
            active_rate = native_rate
        else:
            active_rate = supported[0]
    else:
        if pref_valid:
            active_rate = native_rate
        elif supported:
            active_rate = supported[0]
        else:
            active_rate = 16000

    return MicHardwareProfile(
        device_name=name,
        native_rate=native_rate,
        native_channels=native_ch,
        native_format_str=native_sf_str,
        supported_rates=tuple(supported),
        active_capture_rate=active_rate,
        manual_rate_selected=manual,
    )


def format_mic_dropdown_label(profile: MicHardwareProfile) -> str:
    """Format a microphone item showing its true native rate, e.g. 'Headset (Jabra Evolve2 55) — 48.0 kHz'."""
    if profile.native_rate > 0:
        return f"{profile.device_name} — {profile.native_rate / 1000.0:.1f} kHz"
    return profile.device_name


def format_mic_quality_badge(profile: MicHardwareProfile) -> Tuple[str, str, str, str]:
    """Return `(badge_text, inline_note, tone_key, tooltip)` describing true mic capture quality.

    `tone_key` is one of: `"good"`, `"warn"`, `"muted"`.
    """
    if profile.native_rate <= 0:
        return (
            "No Microphone",
            "Connect a USB or wired microphone, then click ↻ Mics.",
            "muted",
            "No active audio input device detected.",
        )

    nat_khz = profile.native_rate / 1000.0
    act_khz = profile.effective_capture_rate / 1000.0

    if profile.is_upsampled:
        badge = f"▲ {act_khz:.1f} kHz (upsampled from {nat_khz:.1f} kHz — no extra highs added)"
        note = (
            f"This mic's native hardware rate is {nat_khz:.1f} kHz. Selecting {act_khz:.1f} kHz only pads samples — "
            "plug in via USB cable or pick a wired mic for true 48 kHz highs."
        )
        tip = (
            f"True Native Rate: {nat_khz:.1f} kHz ({profile.native_channels}ch {profile.native_format_str})\n"
            f"Selected Capture Rate: {act_khz:.1f} kHz (software upsampled — does NOT recover frequencies above {nat_khz / 2.0:.1f} kHz)."
        )
        return (badge, note, "warn", tip)

    if profile.is_studio_hd:
        if profile.effective_capture_rate < 24000:
            badge = f"▲ {act_khz:.1f} kHz Capture (Native {nat_khz:.1f} kHz)"
            note = (
                f"Your mic supports {nat_khz:.1f} kHz native! Switch Capture Rate to Auto (Native) or 48.0 kHz "
                "for full vocal highs on 24 kHz Orpheus 3B."
            )
            return (badge, note, "warn", f"Mic supports {nat_khz:.1f} kHz native; currently capped at {act_khz:.1f} kHz.")
        badge = f"✓ {act_khz:.1f} kHz Native — Studio HD"
        note = "Full vocal clarity captured — ideal for both 24 kHz Orpheus 3B and 16 kHz Whisper / SpeechT5."
        tip = (
            f"True Native Rate: {nat_khz:.1f} kHz ({profile.native_channels}ch {profile.native_format_str})\n"
            f"Captures vocal frequencies cleanly up to {nat_khz / 2.0:.1f} kHz — Studio HD ready."
        )
        return (badge, note, "good", tip)

    # Native rate < 24 kHz (e.g. 16.0 kHz Bluetooth Hands-Free headset)
    badge = f"▲ {nat_khz:.1f} kHz Native — Headset/Bluetooth Cap"
    note = (
        "Bluetooth headsets cap at 16 kHz (softens vocal highs for 24 kHz Orpheus). "
        "Plug in via USB cable or pick a wired mic for true 48 kHz."
    )
    tip = (
        f"True Native Rate: {nat_khz:.1f} kHz ({profile.native_channels}ch {profile.native_format_str})\n"
        f"Audio ceiling is {nat_khz / 2.0:.1f} kHz. Fine for 16 kHz Whisper/SpeechT5; wired USB gives sharper 24 kHz Orpheus voice clones."
    )
    return (badge, note, "warn", tip)


def get_default_mic_profile() -> MicHardwareProfile:
    """Return a live MicHardwareProfile for the system's default input device (used when opened from Learn & Setup)."""
    if not HAS_QT_MULTIMEDIA or QMediaDevices is None:
        return inspect_audio_input_device(None)
    try:
        dev = QMediaDevices.defaultAudioInput()
        if dev is not None and not dev.isNull():
            return inspect_audio_input_device(dev)
        inputs = list(QMediaDevices.audioInputs())
        if inputs:
            return inspect_audio_input_device(inputs[0])
    except Exception:
        pass
    return inspect_audio_input_device(None)


class MicGuideDialog(QDialog):
    """Pop-out 'Mic & Recording Guide' with live hardware diagnostics and plain-English audio education."""

    def __init__(
        self,
        profile: Optional[MicHardwareProfile] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.profile = profile if profile is not None else get_default_mic_profile()
        self.setWindowTitle("🎙 Mic & Recording Guide — LoRA Studio")
        self.resize(740, 680)
        self.setMinimumSize(620, 520)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(12)

        hdr = QLabel("🎙 Mic & Recording Guide")
        hdr.setObjectName("PageTitle")
        root.addWidget(hdr)

        sub = QLabel(
            "See your microphone's real hardware specs and learn the simple audio habits that make the biggest difference in voice cloning."
        )
        sub.setObjectName("PageSubtitle")
        sub.setWordWrap(True)
        root.addWidget(sub)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        scroll.setWidget(inner)
        body = QVBoxLayout(inner)
        body.setContentsMargins(2, 4, 8, 4)
        body.setSpacing(12)

        # 1. Live Hardware Diagnostic Card
        diag_card = QFrame()
        diag_card.setObjectName("Card")
        diag_lay = QVBoxLayout(diag_card)
        diag_lay.setContentsMargins(16, 14, 16, 14)
        diag_lay.setSpacing(10)

        diag_title = QLabel("Live Hardware Diagnostic — Selected Microphone")
        diag_title.setObjectName("SectionTitle")
        diag_lay.addWidget(diag_title)

        badge_txt, inline_note, tone, _tip = format_mic_quality_badge(self.profile)
        tone_styles = {
            "good": ("rgba(16, 185, 129, 36)", "#6EE7B7", "#10B981"),
            "warn": ("rgba(245, 158, 11, 34)", "#FDE68A", "#F59E0B"),
            "muted": ("rgba(51, 65, 85, 95)", "#CBD5E1", "#475569"),
        }
        bg, fg, bd = tone_styles.get(tone, tone_styles["muted"])
        self.diag_badge_lbl = QLabel(badge_txt)
        self.diag_badge_lbl.setWordWrap(True)
        self.diag_badge_lbl.setStyleSheet(
            f"background-color: {bg}; color: {fg}; border: 1px solid {bd}; "
            "border-radius: 8px; padding: 6px 10px; font-size: 12px; font-weight: 700;"
        )
        diag_lay.addWidget(self.diag_badge_lbl)

        grid = QGridLayout()
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(6)

        nat_str = f"{self.profile.native_rate / 1000.0:.1f} kHz ({self.profile.native_rate:,} Hz)" if self.profile.native_rate > 0 else "Unavailable"
        act_str = (
            f"{self.profile.effective_capture_rate / 1000.0:.1f} kHz"
            + (f" (upsampled from {self.profile.native_rate / 1000.0:.1f} kHz)" if self.profile.is_upsampled else " (native)")
            if self.profile.native_rate > 0
            else "Unavailable"
        )
        ch_str = "Mono (1 ch)" if self.profile.native_channels == 1 else f"Stereo / {self.profile.native_channels} ch (downmixed cleanly to mono)"

        specs = [
            ("Device Name:", self.profile.device_name),
            ("True Native Rate (preferredFormat):", nat_str),
            ("Active Capture Rate:", act_str),
            ("Channels & Bit Format:", f"{ch_str}  •  {self.profile.native_format_str}"),
        ]
        for row_i, (k, v) in enumerate(specs):
            kl = QLabel(k)
            kl.setStyleSheet("font-size: 12px; font-weight: 600; color: #94A3B8; background: transparent;")
            vl = QLabel(v)
            vl.setWordWrap(True)
            vl.setStyleSheet("font-size: 12px; color: #F1F5F9; background: transparent;")
            grid.addWidget(kl, row_i, 0, Qt.AlignmentFlag.AlignTop)
            grid.addWidget(vl, row_i, 1, Qt.AlignmentFlag.AlignTop)
        grid.setColumnStretch(1, 1)
        diag_lay.addLayout(grid)

        # Model Compatibility Row
        compat_row = QHBoxLayout()
        compat_row.setSpacing(8)
        whisper_ok = self.profile.native_rate >= 16000
        orpheus_hd = self.profile.is_studio_hd and self.profile.effective_capture_rate >= 24000

        self.whisper_compat_lbl = QLabel(
            "✓ Whisper / SpeechT5 (16 kHz): Ready" if whisper_ok else "○ Whisper / SpeechT5 (16 kHz): Connect a mic"
        )
        self.whisper_compat_lbl.setStyleSheet(
            "background-color: rgba(16, 185, 129, 32); color: #6EE7B7; border: 1px solid #10B981; "
            "border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 700;"
            if whisper_ok
            else "background-color: rgba(51, 65, 85, 90); color: #CBD5E1; border: 1px solid #475569; "
            "border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 700;"
        )
        compat_row.addWidget(self.whisper_compat_lbl)

        if self.profile.native_rate <= 0:
            orph_txt = "○ Orpheus 3B (24 kHz): Connect a mic"
            orph_style = (
                "background-color: rgba(51, 65, 85, 90); color: #CBD5E1; border: 1px solid #475569; "
                "border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
        elif orpheus_hd:
            orph_txt = "✓ Orpheus 3B (24 kHz): Studio HD Ready"
            orph_style = (
                "background-color: rgba(16, 185, 129, 32); color: #6EE7B7; border: 1px solid #10B981; "
                "border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
        else:
            orph_txt = f"▲ Orpheus 3B (24 kHz): Limited by {self.profile.native_rate / 1000.0:.1f} kHz Bluetooth/Headset Cap"
            orph_style = (
                "background-color: rgba(245, 158, 11, 32); color: #FDE68A; border: 1px solid #F59E0B; "
                "border-radius: 7px; padding: 4px 10px; font-size: 11px; font-weight: 700;"
            )
        self.orpheus_compat_lbl = QLabel(orph_txt)
        self.orpheus_compat_lbl.setStyleSheet(orph_style)
        compat_row.addWidget(self.orpheus_compat_lbl)
        compat_row.addStretch()
        diag_lay.addLayout(compat_row)

        note_lbl = QLabel(inline_note)
        note_lbl.setWordWrap(True)
        note_lbl.setStyleSheet("font-size: 11px; color: #CBD5E1; background: transparent;")
        diag_lay.addWidget(note_lbl)
        body.addWidget(diag_card)

        # 2. Plain-English Education Cards
        edu_sections = [
            (
                "1. Why kHz Matters (16 kHz vs. 24 / 48 kHz) & Bluetooth vs. Wired USB",
                "• Every recording can only capture sound frequencies up to half its sample rate (the Nyquist ceiling): "
                "16 kHz stops at 8 kHz (crisp speech, slightly softer 's'/'f' air), while 24 kHz and 48 kHz reach 12–24 kHz "
                "for natural studio sparkle.\n"
                "• Bluetooth headsets switch into 'Hands-Free (HFP)' mode whenever the mic is active, hard-capping hardware audio at 16 kHz.\n"
                "• Plugging the exact same headset in via its USB-C cable — or using any wired USB/XLR mic — immediately unlocks true 48 kHz audio.\n"
                "• Consistency matters most: try to record an entire dataset with one mic and one sample rate so the model never hears sudden brightness jumps between clips.",
            ),
            (
                "2. Voice Consistency & Mic Distance",
                "• Sit or stand the same distance from the mic every session (about 6–8 inches / one hand-span) and angle the mic slightly off-center so 'p' and 'b' puffs don't pop.\n"
                "• Keep the live level meter peaking in the green -18 to -6 dBFS zone — avoid red clipping peaks.\n"
                "• Aim for a warm, natural 'friendly podcast host' tone across your core lines rather than flat robotic reading or sudden shouting/whispering swings.",
            ),
            (
                "3. Silence Padding & Expressive Tags (<chuckle>, <gasp>, <sigh>, <laugh>)",
                "• Wait a brief beat (~0.15–0.25 seconds) after pressing Record before speaking, and pause a beat before stopping — "
                "this keeps starting/ending consonants intact without leaving 2 seconds of dead air (Auto-trim handles excess silence cleanly).\n"
                "• When a line includes an Orpheus expressive tag like <chuckle>, <gasp>, <sigh>, or <laugh>, perform that vocal cue naturally right at that exact spot, "
                "then speak the rest of the sentence normally.",
            ),
            (
                "4. Checking Your Mic's Format in Windows Sound Settings (3 Quick Steps)",
                "1. Open Windows Settings → System → Sound → scroll to Input and click your wired microphone.\n"
                "2. Look under Input Settings → Format (e.g. '1 channel, 16 bit, 48000 Hz (DVD Quality)').\n"
                "3. Pick 48000 Hz (or 44100 Hz) if available, then return to LoRA Studio and click '↻ Mics' to refresh.",
            ),
        ]

        for heading, text in edu_sections:
            card = QFrame()
            card.setObjectName("SubCard")
            cl = QVBoxLayout(card)
            cl.setContentsMargins(14, 12, 14, 12)
            cl.setSpacing(6)
            hl = QLabel(heading)
            hl.setStyleSheet("font-size: 13px; font-weight: 700; color: #93C5FD; background: transparent;")
            hl.setWordWrap(True)
            cl.addWidget(hl)
            bl = QLabel(text)
            bl.setWordWrap(True)
            bl.setStyleSheet("font-size: 12px; color: #E2E8F0; line-height: 1.4; background: transparent;")
            cl.addWidget(bl)
            body.addWidget(card)

        body.addStretch()
        root.addWidget(scroll, 1)

        footer = QHBoxLayout()
        footer.addStretch()
        close_btn = QPushButton("Close Guide")
        close_btn.setObjectName("PrimaryButton")
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)
