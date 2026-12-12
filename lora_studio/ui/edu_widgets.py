"""Interactive, data-driven educational Qt widgets backed by the 3-depth concept library."""

from __future__ import annotations

from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.concept_library import (
    Concept,
    LearningDepth,
    LoRAAnatomyStats,
    VRAMBreakdown,
    compute_lora_anatomy,
    compute_lr_schedule_curve,
    estimate_vram_breakdown,
)
from lora_studio.core.presets import Modality, ModelFamily, QualityPreset
from lora_studio.ui.theme import PALETTE


class DepthSwitchBar(QWidget):
    """Compact 3-level segmented toggle: Simple | Why | Under the hood."""

    depth_changed = Signal(str)

    def __init__(self, initial_depth: str = "simple", compact: bool = False, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._depth = initial_depth if initial_depth in ("simple", "why", "under_the_hood") else "simple"
        self._buttons: Dict[str, QPushButton] = {}

        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)

        items = [
            ("simple", "Simple"),
            ("why", "Why"),
            ("under_the_hood", "Under the hood" if not compact else "Deep"),
        ]
        for key, label in items:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setObjectName("FilterChip")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            if compact:
                btn.setStyleSheet("padding: 2px 7px; font-size: 10px;")
            btn.clicked.connect(lambda _chk=False, k=key: self.set_depth(k, emit_signal=True))
            self._buttons[key] = btn
            row.addWidget(btn)
        self._sync_buttons()

    @property
    def depth(self) -> str:
        return self._depth

    def set_depth(self, depth: str, *, emit_signal: bool = False) -> None:
        cleaned = depth if depth in ("simple", "why", "under_the_hood") else "simple"
        changed = cleaned != self._depth
        self._depth = cleaned
        self._sync_buttons()
        if emit_signal and changed:
            self.depth_changed.emit(cleaned)

    def _sync_buttons(self) -> None:
        for key, btn in self._buttons.items():
            btn.blockSignals(True)
            btn.setChecked(key == self._depth)
            btn.blockSignals(False)


class ConceptCard(QFrame):
    """Single-source-of-truth 3-depth explanation card with local depth switch and citation support."""

    explored = Signal(str)

    def __init__(
        self,
        concept: Concept,
        initial_depth: str = "simple",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.concept = concept
        self.setObjectName("Card")

        col = QVBoxLayout(self)
        col.setContentsMargins(16, 12, 16, 12)
        col.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        cat = QLabel(concept.category)
        cat.setStyleSheet(
            f"background-color: #1D3557; color: {PALETTE['accent_soft']}; border-radius: 6px; "
            "padding: 2px 7px; font-size: 10px; font-weight: 700;"
        )
        hdr.addWidget(cat)

        title = QLabel(concept.title)
        title.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {PALETTE['text_primary']}; background: transparent;")
        hdr.addWidget(title, 1)

        self.depth_switch = DepthSwitchBar(initial_depth, compact=True)
        self.depth_switch.depth_changed.connect(self._on_local_depth_changed)
        hdr.addWidget(self.depth_switch)
        col.addLayout(hdr)

        self.body_lbl = QLabel()
        self.body_lbl.setWordWrap(True)
        self.body_lbl.setStyleSheet(f"font-size: 13px; color: {PALETTE['text_secondary']}; background: transparent;")
        col.addWidget(self.body_lbl)

        self.sources_lbl = QLabel()
        self.sources_lbl.setWordWrap(True)
        self.sources_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_muted']}; background: transparent;")
        col.addWidget(self.sources_lbl)

        self.set_depth(initial_depth)

    def _on_local_depth_changed(self, depth: str) -> None:
        self.set_depth(depth)
        self.explored.emit(self.concept.id)

    def set_depth(self, depth: str) -> None:
        self.depth_switch.set_depth(depth, emit_signal=False)
        self.body_lbl.setText(self.concept.text_for_depth(depth))
        show_src = depth == LearningDepth.UNDER_THE_HOOD.value and bool(self.concept.sources)
        self.sources_lbl.setVisible(show_src)
        if show_src:
            self.sources_lbl.setText("Sources: " + "  •  ".join(self.concept.sources))


class _VRAMBarCanvas(QWidget):
    """Stacked VRAM bar painted against the user's GPU VRAM capacity."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(58)
        self._data: Optional[VRAMBreakdown] = None

    def set_data(self, data: VRAMBreakdown) -> None:
        self._data = data
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if self._data is None:
            return
        d = self._data
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(4, 6, -4, -4)
        bar_h = 22
        bar_y = rect.top()
        bar_w = max(80.0, float(rect.width()))
        scale_gb = max(d.total_gb * 1.15, d.gpu_total_gb * 1.08, 8.0)

        # Background track
        p.setPen(QPen(QColor("#243452"), 1))
        p.setBrush(QColor("#0B1120"))
        p.drawRoundedRect(QRectF(rect.left(), bar_y, bar_w, bar_h), 6, 6)

        segs = [
            ("Base Weights", d.weights_gb, QColor("#3B82F6")),
            ("LoRA", d.lora_gb, QColor("#10B981")),
            ("Optimizer", d.optimizer_gb, QColor("#8B5CF6")),
            ("Activations", d.activations_gb, QColor("#F59E0B")),
        ]
        x = float(rect.left())
        p.setPen(Qt.PenStyle.NoPen)
        for _lbl, val, col in segs:
            if val <= 0:
                continue
            sw = max(3.0, (val / scale_gb) * bar_w)
            sw = min(sw, (rect.left() + bar_w) - x)
            if sw > 0.5:
                p.setBrush(col)
                p.drawRoundedRect(QRectF(x, bar_y + 1, sw, bar_h - 2), 4, 4)
                x += sw

        # GPU VRAM ceiling marker
        if d.gpu_total_gb > 0:
            gx = rect.left() + min(1.0, d.gpu_total_gb / scale_gb) * bar_w
            pen = QPen(QColor("#F87171" if d.status == "too_low" else "#E2E8F0"), 2, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.drawLine(QPointF(gx, bar_y - 3), QPointF(gx, bar_y + bar_h + 3))

        # Legend row below bar
        font = QFont("Segoe UI", 8)
        p.setFont(font)
        ly = bar_y + bar_h + 10
        lx = float(rect.left())
        for lbl, val, col in segs:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(lx, ly + 1, 9, 9), 2, 2)
            p.setPen(QColor("#CBD5E1"))
            txt = f"{lbl}: {val:.1f} GB"
            p.drawText(QRectF(lx + 13, ly - 2, 140, 16), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, txt)
            lx += max(108.0, len(txt) * 6.4 + 20.0)

        if d.gpu_total_gb > 0:
            p.setPen(QColor("#F87171" if d.status == "too_low" else "#94A3B8"))
            p.drawText(
                QRectF(rect.left(), ly - 2, bar_w, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"GPU Limit: {d.gpu_total_gb:.1f} GB",
            )


class VRAMBreakdownWidget(QFrame):
    """Step 1 & OOM-Teaching GPU memory bar showing Weights + LoRA + Optimizer + Activations vs GPU VRAM."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        col = QVBoxLayout(self)
        col.setContentsMargins(12, 10, 12, 10)
        col.setSpacing(4)

        self.takeaway_lbl = QLabel()
        self.takeaway_lbl.setWordWrap(True)
        self.takeaway_lbl.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {PALETTE['text_primary']}; background: transparent;")
        col.addWidget(self.takeaway_lbl)

        self.canvas = _VRAMBarCanvas()
        col.addWidget(self.canvas)

        self.depth_note_lbl = QLabel()
        self.depth_note_lbl.setWordWrap(True)
        self.depth_note_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_muted']}; background: transparent;")
        col.addWidget(self.depth_note_lbl)

        self._depth = "simple"
        self._last_breakdown: Optional[VRAMBreakdown] = None

    def set_depth(self, depth: str) -> None:
        self._depth = depth
        self._update_depth_note()

    def _update_depth_note(self) -> None:
        if self._depth == "simple":
            self.depth_note_lbl.setVisible(False)
            return
        self.depth_note_lbl.setVisible(True)
        if self._depth == "why":
            self.depth_note_lbl.setText(
                "Why this matters: Base weights take most of your VRAM. 4-bit NF4 shrinks the frozen blue bar by ~65%, "
                "while Gradient Checkpointing shrinks the amber activations bar."
            )
        else:
            self.depth_note_lbl.setText(
                "Under the hood: Frozen W₀ ≈ 2 B/param in bf16 vs ~0.62 B/param in 4-bit NF4 (Dettmers et al., 2023). "
                "Trainable LoRA + AdamW moments take 16 B/trainable param; checkpointing cuts activations O(N) → O(√N)."
            )

    def update_estimate(
        self,
        model_family: ModelFamily,
        preset: QualityPreset,
        *,
        use_4bit_qlora: bool,
        gradient_checkpointing: bool,
        rank: int,
        batch_size: int = 1,
        gpu_vram_gb: Optional[float] = None,
    ) -> VRAMBreakdown:
        bd = estimate_vram_breakdown(
            model_family,
            preset,
            use_4bit_qlora=use_4bit_qlora,
            gradient_checkpointing=gradient_checkpointing,
            rank=rank,
            batch_size=batch_size,
            gpu_vram_gb=gpu_vram_gb,
        )
        self._last_breakdown = bd
        self.takeaway_lbl.setText(bd.takeaway)
        self.canvas.set_data(bd)
        self._update_depth_note()
        return bd


class _LoRAAnatomyCanvas(QWidget):
    """Visualizes frozen weight matrix W0 alongside tiny low-rank adapter matrices B (d×r) and A (r×k)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(112)
        self._stats: Optional[LoRAAnatomyStats] = None

    def set_stats(self, stats: LoRAAnatomyStats) -> None:
        self._stats = stats
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if self._stats is None:
            return
        s = self._stats
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(8, 6, -8, -6)
        cy = rect.top() + rect.height() * 0.5
        box_h = 68.0
        box_w = 68.0
        x0 = rect.left() + 8.0
        y0 = cy - box_h / 2.0

        # Frozen W0 matrix
        p.setPen(QPen(QColor("#3B82F6"), 1.5))
        p.setBrush(QColor("#1D3557"))
        p.drawRoundedRect(QRectF(x0, y0, box_w, box_h), 6, 6)
        p.setPen(QColor("#E2E8F0"))
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        p.drawText(QRectF(x0, y0 + 10, box_w, 22), Qt.AlignmentFlag.AlignCenter, "W₀ (Frozen)")
        p.setFont(QFont("Segoe UI", 8))
        p.setPen(QColor("#93C5FD"))
        p.drawText(QRectF(x0, y0 + 34, box_w, 20), Qt.AlignmentFlag.AlignCenter, f"{s.example_layer_out}×{s.example_layer_in}")

        # Plus sign
        px = x0 + box_w + 14.0
        p.setPen(QColor("#94A3B8"))
        p.setFont(QFont("Segoe UI", 14, QFont.Weight.Bold))
        p.drawText(QRectF(px - 8, cy - 14, 20, 28), Qt.AlignmentFlag.AlignCenter, "+")

        # Low-rank matrix B (tall & thin, width scales visually with rank!)
        r_px = max(10.0, min(32.0, 8.0 + (s.rank / 64.0) * 24.0))
        bx = px + 22.0
        p.setPen(QPen(QColor("#10B981"), 1.5))
        p.setBrush(QColor("#0D332B"))
        p.drawRoundedRect(QRectF(bx, y0, r_px, box_h), 4, 4)
        p.setPen(QColor("#6EE7B7"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.drawText(QRectF(bx - 32, y0 - 17, r_px + 64, 15), Qt.AlignmentFlag.AlignCenter, f"B ({s.example_layer_out}×{s.rank})")

        # Multiply dot
        mx = bx + r_px + 12.0
        p.setPen(QColor("#94A3B8"))
        p.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        p.drawText(QRectF(mx - 6, cy - 12, 16, 24), Qt.AlignmentFlag.AlignCenter, "×")

        # Low-rank matrix A (short & wide)
        ax = mx + 16.0
        ay = cy - r_px / 2.0
        p.setPen(QPen(QColor("#8B5CF6"), 1.5))
        p.setBrush(QColor("#2B1E4A"))
        p.drawRoundedRect(QRectF(ax, ay, box_w, r_px), 4, 4)
        p.setPen(QColor("#C4B5FD"))
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.drawText(QRectF(ax - 8, ay - 16, box_w + 16, 14), Qt.AlignmentFlag.AlignCenter, f"A ({s.rank}×{s.example_layer_in})")

        # Live stats block on the right
        sx = ax + box_w + 22.0
        sw = max(120.0, rect.right() - sx)
        p.setPen(QColor("#F8FAFC"))
        p.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
        p.drawText(
            QRectF(sx, y0 + 2, sw, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"Trainable: {s.trainable_params / 1e6:.2f}M ({s.trainable_pct:.2f}%)",
        )
        p.setPen(QColor("#CBD5E1"))
        p.setFont(QFont("Segoe UI", 8))
        p.drawText(
            QRectF(sx, y0 + 24, sw, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"Est. LoRA file size: ~{s.estimated_file_mb:.1f} MB",
        )
        p.setPen(QColor("#94A3B8"))
        p.drawText(
            QRectF(sx, y0 + 44, sw, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            f"Scale α/r = {s.alpha / max(1, s.rank):.2f}×  •  {s.num_adapted_layers} layers",
        )


class LoRAAnatomyWidget(QFrame):
    """Step 3 interactive LoRA anatomy card updating live as Rank & Alpha change."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        col = QVBoxLayout(self)
        col.setContentsMargins(12, 10, 12, 10)
        col.setSpacing(4)

        hdr = QLabel("LoRA Anatomy — Why Adapter Files Are Tiny")
        hdr.setStyleSheet(f"font-size: 11px; font-weight: 700; color: {PALETTE['accent_soft']}; background: transparent;")
        col.addWidget(hdr)

        self.takeaway_lbl = QLabel()
        self.takeaway_lbl.setWordWrap(True)
        self.takeaway_lbl.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {PALETTE['text_primary']}; background: transparent;")
        col.addWidget(self.takeaway_lbl)

        self.canvas = _LoRAAnatomyCanvas()
        col.addWidget(self.canvas)

    def update_anatomy(self, model_family: ModelFamily, rank: int, alpha: int) -> LoRAAnatomyStats:
        stats = compute_lora_anatomy(model_family, rank, alpha)
        self.takeaway_lbl.setText(stats.takeaway)
        self.canvas.set_stats(stats)
        return stats


class _LRScheduleCanvas(QWidget):
    """Plots warmup + decay learning rate curve."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(104)
        self._pts: List[Tuple[int, float]] = []
        self._current_step: Optional[int] = None

    def set_curve(self, pts: Sequence[Tuple[int, float]], current_step: Optional[int] = None) -> None:
        self._pts = list(pts)
        self._current_step = current_step
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        if not self._pts:
            return
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(8, 8, -10, -8)
        ml = 52.0
        plot = QRectF(rect.left() + ml, rect.top() + 4, max(40.0, rect.width() - ml - 4), max(40.0, rect.height() - 22))
        max_step = max(1, max(s for s, _ in self._pts))
        max_lr = max(1e-9, max(lr for _, lr in self._pts))

        p.setPen(QPen(QColor("#1E293B"), 1))
        p.drawLine(QPointF(plot.left(), plot.top()), QPointF(plot.right(), plot.top()))
        p.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))

        p.setFont(QFont("Segoe UI", 8))
        p.setPen(QColor("#94A3B8"))
        p.drawText(QRectF(rect.left(), plot.top() - 6, ml - 6, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, f"{max_lr:.1e}")
        p.drawText(QRectF(rect.left(), plot.bottom() - 6, ml - 6, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, "0")
        p.drawText(QRectF(plot.left(), plot.bottom() + 2, plot.width(), 14), Qt.AlignmentFlag.AlignLeft, "Step 0")
        p.drawText(QRectF(plot.left(), plot.bottom() + 2, plot.width(), 14), Qt.AlignmentFlag.AlignRight, f"Step {max_step}")

        path = QPainterPath()
        for idx, (step, lr) in enumerate(self._pts):
            x = plot.left() + (step / float(max_step)) * plot.width()
            y = plot.bottom() - (lr / max_lr) * plot.height()
            if idx == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)

        p.setPen(QPen(QColor("#10B981"), 2.4))
        p.drawPath(path)

        if self._current_step is not None and 0 <= self._current_step <= max_step:
            mx = plot.left() + (self._current_step / float(max_step)) * plot.width()
            p.setPen(QPen(QColor("#60A5FA"), 1.5, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(mx, plot.top()), QPointF(mx, plot.bottom()))


class LRScheduleWidget(QFrame):
    """Step 3 live Learning Rate Schedule preview card."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        col = QVBoxLayout(self)
        col.setContentsMargins(12, 10, 12, 10)
        col.setSpacing(4)

        hdr = QLabel("Learning Rate Schedule Preview")
        hdr.setStyleSheet(f"font-size: 11px; font-weight: 700; color: {PALETTE['success_soft']}; background: transparent;")
        col.addWidget(hdr)

        self.takeaway_lbl = QLabel()
        self.takeaway_lbl.setWordWrap(True)
        self.takeaway_lbl.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {PALETTE['text_primary']}; background: transparent;")
        col.addWidget(self.takeaway_lbl)

        self.canvas = _LRScheduleCanvas()
        col.addWidget(self.canvas)

    def update_schedule(
        self,
        peak_lr: float,
        scheduler_name: str,
        warmup_steps: int,
        total_steps: int,
        current_step: Optional[int] = None,
    ) -> str:
        pts, takeaway = compute_lr_schedule_curve(peak_lr, scheduler_name, warmup_steps, total_steps)
        self.takeaway_lbl.setText(takeaway)
        self.canvas.set_curve(pts, current_step=current_step)
        return takeaway


class _BarHistCanvas(QWidget):
    """Compact horizontal or vertical bar chart for Step 2 dataset analytics."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(78)
        self._bars: List[Tuple[str, int, QColor]] = []
        self._limit_label: str = ""

    def set_bars(self, bars: Sequence[Tuple[str, int, str]], limit_label: str = "") -> None:
        self._bars = [(lbl, int(val), QColor(col)) for lbl, val, col in bars]
        self._limit_label = limit_label
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        rect = self.rect().adjusted(6, 4, -6, -4)
        if not self._bars:
            p.setPen(QColor("#94A3B8"))
            p.setFont(QFont("Segoe UI", 9))
            p.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Load a dataset to see live distribution charts.")
            return

        max_v = max(1, max(v for _, v, _ in self._bars))
        n = len(self._bars)
        gap = 8.0
        col_w = max(24.0, (rect.width() - gap * (n - 1)) / n)
        plot_h = max(22.0, rect.height() - 28.0)

        p.setFont(QFont("Segoe UI", 8))
        for idx, (lbl, val, color) in enumerate(self._bars):
            x = rect.left() + idx * (col_w + gap)
            bh = max(3.0 if val > 0 else 0.0, (val / float(max_v)) * plot_h)
            y = rect.top() + 12 + (plot_h - bh)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(color)
            if bh > 0:
                p.drawRoundedRect(QRectF(x, y, col_w, bh), 4, 4)
            p.setPen(QColor("#E2E8F0"))
            p.drawText(QRectF(x, y - 14, col_w, 13), Qt.AlignmentFlag.AlignCenter, str(val))
            p.setPen(QColor("#94A3B8"))
            p.drawText(QRectF(x - 2, rect.bottom() - 14, col_w + 4, 14), Qt.AlignmentFlag.AlignCenter, lbl[:14])


class DatasetInsightWidget(QFrame):
    """Step 2 modality-aware visual insight chart (Image tag frequency / Text token histogram + mask / Voice duration histogram)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SubCard")
        col = QVBoxLayout(self)
        col.setContentsMargins(12, 10, 12, 10)
        col.setSpacing(6)

        self.takeaway_lbl = QLabel("Load a dataset to inspect its distribution and training readiness.")
        self.takeaway_lbl.setWordWrap(True)
        self.takeaway_lbl.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {PALETTE['text_primary']}; background: transparent;")
        col.addWidget(self.takeaway_lbl)

        self.canvas = _BarHistCanvas()
        col.addWidget(self.canvas)

        self.extra_lbl = QLabel()
        self.extra_lbl.setWordWrap(True)
        self.extra_lbl.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_muted']}; background: transparent;")
        self.extra_lbl.setVisible(False)
        col.addWidget(self.extra_lbl)

    def update_image_stats(self, items: Sequence, trigger_word: str) -> None:
        if not items:
            self.takeaway_lbl.setText("Add 10–30 photos to see your caption tag frequency and aspect-ratio breakdown.")
            self.canvas.set_bars([])
            self.extra_lbl.setVisible(False)
            return

        tags: Counter[str] = Counter()
        portrait = landscape = square = 0
        for it in items:
            w, h = getattr(it, "width", 0), getattr(it, "height", 0)
            if w and h:
                ratio = w / float(h)
                if ratio > 1.15:
                    landscape += 1
                elif ratio < 0.87:
                    portrait += 1
                else:
                    square += 1
            cap = str(getattr(it, "caption", "") or "")
            for part in cap.split(","):
                tok = part.strip().lower()
                if tok and len(tok) <= 32:
                    tags[tok] += 1

        top = tags.most_common(6)
        bars = [(t, c, PALETTE["accent"] if trigger_word.lower() not in t else PALETTE["success"]) for t, c in top]
        self.canvas.set_bars(bars)
        tw = trigger_word or "your trigger word"
        self.takeaway_lbl.setText(
            f"Image shapes: {portrait} portrait • {square} square • {landscape} landscape. "
            f"Whatever appears in every photo but isn't listed in your tags gets absorbed into '{tw}'."
        )
        self.extra_lbl.setVisible(False)

    def update_text_stats(self, items: Sequence, max_seq_length: int) -> None:
        if not items:
            self.takeaway_lbl.setText("Load a JSONL/CSV file to inspect token lengths against your sequence limit.")
            self.canvas.set_bars([])
            self.extra_lbl.setVisible(False)
            return

        buckets = {"<128": 0, "128-256": 0, "256-512": 0, "512-1024": 0, ">1024": 0}
        over = 0
        sample_ex = None
        for ex in items:
            t = int(getattr(ex, "estimated_tokens", getattr(ex, "approx_tokens", 0)))
            if t > max_seq_length:
                over += 1
            if t < 128:
                buckets["<128"] += 1
            elif t < 256:
                buckets["128-256"] += 1
            elif t < 512:
                buckets["256-512"] += 1
            elif t <= 1024:
                buckets["512-1024"] += 1
            else:
                buckets[">1024"] += 1
            if sample_ex is None and getattr(ex, "is_valid", False):
                sample_ex = ex

        bars = [
            (lbl, cnt, PALETTE["warning"] if (lbl == ">1024" and max_seq_length <= 1024 and cnt > 0) else PALETTE["success"])
            for lbl, cnt in buckets.items()
        ]
        self.canvas.set_bars(bars)
        self.takeaway_lbl.setText(
            f"Token length distribution across {len(items)} example(s) vs limit {max_seq_length} tokens "
            + (f"({over} exceed limit and will be truncated/dropped)." if over else "(all fit cleanly!).")
        )
        if sample_ex is not None:
            p_txt = (sample_ex.prompt or "")[:75].replace("\n", " ")
            r_txt = (sample_ex.response or "")[:95].replace("\n", " ")
            self.extra_lbl.setVisible(True)
            self.extra_lbl.setText(
                f"<b>What gets trained:</b>  "
                f"<span style='color:#64748B;'>[Masked Prompt (not trained): {p_txt}…]</span>  →  "
                f"<span style='color:#6EE7B7;'>[Trained Answer: {r_txt}…]</span>"
            )
        else:
            self.extra_lbl.setVisible(False)

    def update_voice_stats(self, items: Sequence, max_audio_seconds: int) -> None:
        if not items:
            self.takeaway_lbl.setText("Load voice clips to inspect clip durations and total studio recording time.")
            self.canvas.set_bars([])
            self.extra_lbl.setVisible(False)
            return

        buckets = {"<3s": 0, "3-6s": 0, "6-10s": 0, "10-15s": 0, ">15s": 0}
        total_sec = 0.0
        over = 0
        for c in items:
            d = float(getattr(c, "duration_sec", 0.0))
            total_sec += d
            if d > max_audio_seconds:
                over += 1
            if d < 3.0:
                buckets["<3s"] += 1
            elif d < 6.0:
                buckets["3-6s"] += 1
            elif d < 10.0:
                buckets["6-10s"] += 1
            elif d <= 15.0:
                buckets["10-15s"] += 1
            else:
                buckets[">15s"] += 1

        bars = [
            (lbl, cnt, PALETTE["warning"] if (lbl == ">15s" and cnt > 0) else PALETTE.get("purple", "#8B5CF6"))
            for lbl, cnt in buckets.items()
        ]
        self.canvas.set_bars(bars)
        mins = total_sec / 60.0
        self.takeaway_lbl.setText(
            f"Total speech: {mins:.1f} min across {len(items)} clips (sweet spot: 3–12s per sentence). "
            + (f"{over} clip(s) exceed {max_audio_seconds}s and will be safely skipped." if over else "All clips are within your length limit!")
        )
        self.extra_lbl.setVisible(False)
