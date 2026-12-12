"""Reusable, beginner-friendly custom Qt widgets for LoRA Studio."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDropEvent,
    QFont,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from lora_studio.core.concept_library import compute_ema_series
from lora_studio.core.export_tools import summarize_loss_takeaway
from lora_studio.ui.theme import PALETTE


class SelectableCard(QFrame):
    """Clickable option card with badge, concise tagline, optional expandable details, and footer."""

    clicked = Signal(str)

    def __init__(
        self,
        key: str,
        title: str,
        badge: str,
        subtitle: str,
        body: str,
        footer: str = "",
        accent_hex: str = "#3B82F6",
        compact: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.key = key
        self._accent = accent_hex
        self._selected = False
        self._compact = compact
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)
        self.setMinimumWidth(220)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 10 if compact else 12, 14, 10 if compact else 12)
        layout.setSpacing(4 if compact else 6)

        header = QVBoxLayout()
        header.setSpacing(3)

        badge_row = QHBoxLayout()
        badge_row.setSpacing(6)
        qcolor = QColor(accent_hex)
        r, g, b = qcolor.red(), qcolor.green(), qcolor.blue()
        self.badge_label = QLabel(badge)
        self.badge_label.setStyleSheet(
            f"background-color: rgba({r}, {g}, {b}, 38); color: {accent_hex}; "
            f"border: 1px solid rgba({r}, {g}, {b}, 110); border-radius: 9px; "
            "padding: 2px 8px; font-size: 11px; font-weight: 600;"
        )
        badge_row.addWidget(self.badge_label, 0, Qt.AlignmentFlag.AlignLeft)
        badge_row.addStretch()
        header.addLayout(badge_row)

        self.title_label = QLabel(title)
        self.title_label.setStyleSheet("font-size: 14px; font-weight: 700; background: transparent;")
        self.title_label.setWordWrap(True)
        header.addWidget(self.title_label)
        layout.addLayout(header)

        self.subtitle_label = QLabel(subtitle)
        self.subtitle_label.setWordWrap(True)
        self.subtitle_label.setStyleSheet(
            f"font-size: 12px; color: {PALETTE['text_secondary']}; font-weight: 500; background: transparent;"
        )
        layout.addWidget(self.subtitle_label)

        self.body_label = QLabel(body)
        self.body_label.setWordWrap(True)
        self.body_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.body_label.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.MinimumExpanding)
        self.body_label.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_muted']}; background: transparent;")
        self._full_body_min_h = max(0, self.body_label.heightForWidth(250))
        self.setToolTip(f"{title}\n{subtitle}\n\n{body}")
        layout.addWidget(self.body_label, 1)

        if footer:
            self.footer_label = QLabel(footer)
            self.footer_label.setWordWrap(True)
            self.footer_label.setStyleSheet(
                f"font-size: 11px; color: {PALETTE['accent_soft']}; background: transparent; padding-top: 4px;"
            )
            layout.addWidget(self.footer_label)
        else:
            layout.addStretch()
            self.footer_label = None

        self.set_details_visible(not compact)
        self._apply_style()

    def set_details_visible(self, visible: bool) -> None:
        self._compact = not visible
        self.body_label.setVisible(visible)
        self.body_label.setMinimumHeight(self._full_body_min_h if visible else 0)
        self.updateGeometry()

    def set_selected(self, selected: bool) -> None:
        self._selected = selected
        self._apply_style()

    def set_footer(self, text: str) -> None:
        if self.footer_label is not None:
            self.footer_label.setText(text)

    def _apply_style(self) -> None:
        if self._selected:
            self.setStyleSheet(
                f"SelectableCard {{ background-color: #1A2B48; border: 2px solid {self._accent}; border-radius: 12px; }}"
            )
        else:
            self.setStyleSheet(
                f"SelectableCard {{ background-color: {PALETTE['bg_card']}; border: 1px solid {PALETTE['border']}; border-radius: 12px; }}"
                f"SelectableCard:hover {{ background-color: {PALETTE['bg_card_hover']}; border-color: #3E547A; }}"
            )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.key)
        super().mousePressEvent(event)


class BadgePill(QLabel):
    """Shared pill badge using theme tokens instead of ad-hoc inline styling."""

    def __init__(self, text: str, accent_hex: str = PALETTE["accent"], parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.set_accent(accent_hex)

    def set_accent(self, accent_hex: str) -> None:
        qcolor = QColor(accent_hex)
        r, g, b = qcolor.red(), qcolor.green(), qcolor.blue()
        self.setStyleSheet(
            f"background-color: rgba({r}, {g}, {b}, 42); color: {accent_hex}; "
            f"border: 1px solid rgba({r}, {g}, {b}, 140); border-radius: 7px; "
            "padding: 2px 8px; font-size: 11px; font-weight: 700;"
        )


class SectionHeader(QLabel):
    """Shared section heading using the central design system."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.setObjectName("SectionTitle")


class MetricCard(QFrame):
    """Compact live metric tile for dashboards."""

    def __init__(self, label: str, value: str = "—", subtext: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(82)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 9, 12, 10)
        layout.setSpacing(2)

        self.caption_label = QLabel(label)
        self.caption_label.setStyleSheet(
            f"font-size: 11px; font-weight: 600; color: {PALETTE['text_muted']}; "
            "text-transform: uppercase; background: transparent;"
        )
        layout.addWidget(self.caption_label)

        self.value_label = QLabel(value)
        self.value_label.setStyleSheet(
            f"font-size: 19px; font-weight: 700; color: {PALETTE['text_primary']}; background: transparent;"
        )
        layout.addWidget(self.value_label)

        self.sub_label = QLabel(subtext)
        self.sub_label.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_muted']}; background: transparent;")
        self.sub_label.setWordWrap(True)
        layout.addWidget(self.sub_label)

    def set_metric(self, value: str, subtext: str | None = None, accent_hex: str | None = None) -> None:
        self.value_label.setText(value)
        if accent_hex:
            self.value_label.setStyleSheet(
                f"font-size: 20px; font-weight: 700; color: {accent_hex}; background: transparent;"
            )
        if subtext is not None:
            self.sub_label.setText(subtext)


class LossChartWidget(QFrame):
    """Crisp real-time loss chart showing raw steps, EMA smoothed trend, validation diamonds, clip ticks, and a 1-sentence takeaway."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(215)
        self._points: List[Tuple[int, float]] = []
        self._val_points: List[Tuple[int, int, float]] = []  # (step, epoch, val_loss)
        self._clipped_steps: List[int] = []
        self._last_grad_norm: float | None = None

    def clear(self) -> None:
        self._points.clear()
        self._val_points.clear()
        self._clipped_steps.clear()
        self._last_grad_norm = None
        self.update()

    def add_point(self, step: int, loss: float) -> None:
        self._points.append((step, float(loss)))
        self.update()

    def add_val_point(self, step: int, epoch: int, val_loss: float) -> None:
        self._val_points.append((step, epoch, float(val_loss)))
        self.update()

    def add_metric(self, step: int, grad_norm: float, clipped: bool) -> None:
        self._last_grad_norm = float(grad_norm)
        if clipped:
            self._clipped_steps.append(step)
        self.update()

    def takeaway_text(self) -> str:
        raw = [p[1] for p in self._points]
        vals = [v[2] for v in self._val_points]
        return summarize_loss_takeaway(raw, vals)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(16, 12, -16, -12)
        header_h = 22
        plot = QRectF(
            rect.left() + 48,
            rect.top() + header_h + 10,
            max(40, rect.width() - 62),
            max(40, rect.height() - header_h - 36),
        )

        # One-sentence plain-English takeaway at the top (accessible & scannable)
        title_font = QFont("Segoe UI", 9, QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor("#F8FAFC"))
        painter.drawText(
            QRectF(rect.left(), rect.top(), rect.width() * 0.72, header_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            self.takeaway_text(),
        )

        if self._points:
            latest_step, latest_loss = self._points[-1]
            smoothed = compute_ema_series([p[1] for p in self._points], alpha=0.15)
            sm_latest = smoothed[-1]
            clip_txt = f"  •  Clips: {len(self._clipped_steps)}" if self._clipped_steps else ""
            painter.setPen(QColor("#60A5FA"))
            painter.drawText(
                QRectF(rect.left(), rect.top(), rect.width(), header_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"Step {latest_step}  •  Trend {sm_latest:.4f} (raw {latest_loss:.3f}){clip_txt}",
            )

        # Horizontal grid lines
        grid_pen = QPen(QColor("#24324A"), 1, Qt.PenStyle.DashLine)
        label_font = QFont("Segoe UI", 8)
        painter.setFont(label_font)

        if not self._points:
            painter.setPen(QColor("#26344C"))
            painter.drawRoundedRect(plot, 6, 6)
            painter.setPen(QColor(PALETTE["text_muted"]))
            painter.setFont(QFont("Segoe UI", 10))
            painter.drawText(
                plot,
                Qt.AlignmentFlag.AlignCenter,
                "Raw step loss, bold smoothed trend, and held-out validation points will appear here.",
            )
            return

        steps = [p[0] for p in self._points]
        losses = [p[1] for p in self._points]
        smoothed = compute_ema_series(losses, alpha=0.15)
        val_vals = [v[2] for v in self._val_points]
        all_y = losses + smoothed + val_vals
        min_loss = min(all_y)
        max_loss = max(all_y)
        if abs(max_loss - min_loss) < 1e-6:
            min_loss = max(0.0, min_loss - 0.05)
            max_loss = max_loss + 0.05
        else:
            pad = (max_loss - min_loss) * 0.12
            min_loss = max(0.0, min_loss - pad)
            max_loss = max_loss + pad

        min_step = min(steps)
        max_step = max(steps)
        step_span = max(1, max_step - min_step)

        def _map_pt(s: int, v: float) -> QPointF:
            x = plot.left() + ((s - min_step) / step_span) * plot.width() if len(self._points) > 1 else plot.center().x()
            y = plot.bottom() - ((v - min_loss) / (max_loss - min_loss)) * plot.height()
            return QPointF(x, y)

        for i in range(5):
            frac = i / 4.0
            y = plot.top() + frac * plot.height()
            painter.setPen(grid_pen)
            painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            val = max_loss - frac * (max_loss - min_loss)
            painter.setPen(QColor("#94A3B8"))
            painter.drawText(
                QRectF(rect.left(), y - 8, 44, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{val:.3f}",
            )

        raw_coords = [_map_pt(s, l) for s, l in self._points]
        sm_coords = [_map_pt(s, sl) for (s, _), sl in zip(self._points, smoothed)]

        # Subtle red baseline ticks for gradient clipping events
        if self._clipped_steps:
            painter.setPen(QPen(QColor("#F87171"), 1.6))
            for cs in self._clipped_steps:
                cx = _map_pt(cs, min_loss).x()
                painter.drawLine(QPointF(cx, plot.bottom() - 5), QPointF(cx, plot.bottom()))

        if len(sm_coords) >= 2:
            # Filled gradient under smoothed curve
            area_path = QPainterPath()
            area_path.moveTo(sm_coords[0].x(), plot.bottom())
            for pt in sm_coords:
                area_path.lineTo(pt)
            area_path.lineTo(sm_coords[-1].x(), plot.bottom())
            area_path.closeSubpath()

            grad = QLinearGradient(0, plot.top(), 0, plot.bottom())
            grad.setColorAt(0.0, QColor(59, 130, 246, 85))
            grad.setColorAt(1.0, QColor(59, 130, 246, 8))
            painter.fillPath(area_path, grad)

            # Raw noisy steps (translucent)
            raw_path = QPainterPath()
            raw_path.moveTo(raw_coords[0])
            for pt in raw_coords[1:]:
                raw_path.lineTo(pt)
            painter.setPen(QPen(QColor(96, 165, 250, 90), 1.3))
            painter.drawPath(raw_path)

            # Bold EMA smoothed trend
            sm_path = QPainterPath()
            sm_path.moveTo(sm_coords[0])
            for pt in sm_coords[1:]:
                sm_path.lineTo(pt)
            painter.setPen(QPen(QColor("#3B82F6"), 2.6))
            painter.drawPath(sm_path)

        # Held-out validation loss diamond markers (amber)
        if self._val_points:
            painter.setBrush(QColor("#F59E0B"))
            painter.setPen(QPen(QColor("#0F172A"), 1.2))
            for vs, _vep, vloss in self._val_points:
                vp = _map_pt(vs, vloss)
                diamond = QPainterPath()
                diamond.moveTo(vp.x(), vp.y() - 5.5)
                diamond.lineTo(vp.x() + 5.5, vp.y())
                diamond.lineTo(vp.x(), vp.y() + 5.5)
                diamond.lineTo(vp.x() - 5.5, vp.y())
                diamond.closeSubpath()
                painter.drawPath(diamond)

        # Highlight latest smoothed point
        last = sm_coords[-1]
        painter.setBrush(QColor("#60A5FA"))
        painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
        painter.drawEllipse(last, 4.0, 4.0)

        # Legend & X axis labels
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 4, 90, 16),
            Qt.AlignmentFlag.AlignLeft,
            f"Step {min_step}",
        )
        painter.drawText(
            QRectF(plot.left() + 90, plot.bottom() + 4, max(60, plot.width() - 180), 16),
            Qt.AlignmentFlag.AlignCenter,
            "— Raw (faint)  •  — Smoothed (blue)  •  ◆ Validation (amber)",
        )
        painter.drawText(
            QRectF(plot.right() - 90, plot.bottom() + 4, 90, 16),
            Qt.AlignmentFlag.AlignRight,
            f"Step {max_step}",
        )


class FolderDropZone(QFrame):
    """Drag-and-drop area accepting a folder (or image file -> uses its parent folder)."""

    folder_dropped = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(74)
        self._set_idle_style()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 16, 12)
        layout.setSpacing(2)

        self.title_label = QLabel("Drag & drop your training images folder here")
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setStyleSheet("font-size: 13px; font-weight: 600; color: #E2E8F0; background: transparent;")
        layout.addWidget(self.title_label)

        self.sub_label = QLabel("Supports PNG, JPG, JPEG, WebP • Matching .txt files are loaded as captions")
        self.sub_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.sub_label.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_secondary']}; background: transparent;")
        layout.addWidget(self.sub_label)

    def _set_idle_style(self) -> None:
        self.setStyleSheet(
            "FolderDropZone { background-color: #111C30; border: 2px dashed #334A6E; border-radius: 10px; }"
        )

    def _set_active_style(self) -> None:
        self.setStyleSheet(
            "FolderDropZone { background-color: #172B4D; border: 2px dashed #3B82F6; border-radius: 10px; }"
        )

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self._set_active_style()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._set_idle_style()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        self._set_idle_style()
        urls = event.mimeData().urls()
        if not urls:
            return
        local_path = Path(urls[0].toLocalFile())
        if local_path.is_file():
            local_path = local_path.parent
        if local_path.is_dir():
            self.folder_dropped.emit(str(local_path))


_WHEEL_PROTECTED_TYPES = (QAbstractSpinBox, QComboBox, QSlider)


class WheelScrollGuard(QObject):
    """Event filter that prevents accidental mouse-wheel changes on spinboxes, dropdowns, and sliders.

    Instead of mutating hovered settings while scrolling a page, wheel events over protected controls
    are forwarded cleanly to the nearest ancestor `QScrollArea` so page scrolling stays effortless.
    Users can still edit controls normally via typing, clicking up/down arrows, keyboard arrows,
    clicking dropdown menus, or dragging sliders.
    """

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._forwarding = False

    @staticmethod
    def _protected_target(watched: QObject) -> QWidget | None:
        if isinstance(watched, _WHEEL_PROTECTED_TYPES):
            return watched
        # QSpinBox / QDoubleSpinBox embed an internal QLineEdit; guard hovering over the text box too.
        if isinstance(watched, QLineEdit) and isinstance(watched.parent(), QAbstractSpinBox):
            return watched.parent()
        return None

    @staticmethod
    def _nearest_scroll_area(widget: QWidget) -> QScrollArea | None:
        cur = widget.parentWidget()
        while cur is not None:
            if isinstance(cur, QScrollArea):
                return cur
            cur = cur.parentWidget()
        return None

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if self._forwarding or event.type() != QEvent.Type.Wheel:
            return False

        target = self._protected_target(watched)
        if target is None:
            return False

        scroll_area = self._nearest_scroll_area(target)
        if scroll_area is not None:
            vbar = scroll_area.verticalScrollBar()
            if vbar is not None:
                self._forwarding = True
                try:
                    QCoreApplication.sendEvent(vbar, event)
                finally:
                    self._forwarding = False
                return True

        event.ignore()
        return True


def install_scroll_wheel_guard(root: QObject | None = None) -> WheelScrollGuard:
    """Install `WheelScrollGuard` on the active QApplication and any child spinboxes/combos/sliders under `root`."""
    app = QApplication.instance()
    guard: WheelScrollGuard | None = getattr(app, "_lora_wheel_scroll_guard", None) if app is not None else None
    if guard is None:
        guard = WheelScrollGuard(app if app is not None else root)
        if app is not None:
            app.installEventFilter(guard)
            setattr(app, "_lora_wheel_scroll_guard", guard)

    if isinstance(root, QWidget):
        for w in root.findChildren(QWidget):
            if isinstance(w, _WHEEL_PROTECTED_TYPES):
                w.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
                w.installEventFilter(guard)
                if isinstance(w, QAbstractSpinBox):
                    le = w.lineEdit()
                    if le is not None:
                        le.installEventFilter(guard)
    return guard
