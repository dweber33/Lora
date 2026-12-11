"""Reusable, beginner-friendly custom Qt widgets for LoRA Studio."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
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
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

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
    """Crisp, dependency-free real-time training loss chart painted natively with QPainter."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("Card")
        self.setMinimumHeight(210)
        self._points: List[Tuple[int, float]] = []

    def clear(self) -> None:
        self._points.clear()
        self.update()

    def add_point(self, step: int, loss: float) -> None:
        self._points.append((step, loss))
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect().adjusted(16, 14, -16, -14)
        header_h = 24
        plot = QRectF(
            rect.left() + 48,
            rect.top() + header_h + 6,
            max(40, rect.width() - 62),
            max(40, rect.height() - header_h - 32),
        )

        # Title + guide text
        title_font = QFont("Segoe UI", 10, QFont.Weight.DemiBold)
        painter.setFont(title_font)
        painter.setPen(QColor("#E2E8F0"))
        painter.drawText(
            QRectF(rect.left(), rect.top(), rect.width() * 0.65, header_h),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Training Loss (lower = model matching your images better)",
        )

        if self._points:
            latest_step, latest_loss = self._points[-1]
            painter.setPen(QColor("#60A5FA"))
            painter.drawText(
                QRectF(rect.left(), rect.top(), rect.width(), header_h),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"Step {latest_step}  •  Loss {latest_loss:.4f}",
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
                "Loss curve will appear here as soon as training begins.",
            )
            return

        steps = [p[0] for p in self._points]
        losses = [p[1] for p in self._points]
        min_loss = min(losses)
        max_loss = max(losses)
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

        # Map points
        coords: List[QPointF] = []
        for s, l in self._points:
            x = plot.left() + ((s - min_step) / step_span) * plot.width() if len(self._points) > 1 else plot.center().x()
            y = plot.bottom() - ((l - min_loss) / (max_loss - min_loss)) * plot.height()
            coords.append(QPointF(x, y))

        # Filled gradient area under curve
        if len(coords) >= 2:
            area_path = QPainterPath()
            area_path.moveTo(coords[0].x(), plot.bottom())
            for pt in coords:
                area_path.lineTo(pt)
            area_path.lineTo(coords[-1].x(), plot.bottom())
            area_path.closeSubpath()

            grad = QLinearGradient(0, plot.top(), 0, plot.bottom())
            grad.setColorAt(0.0, QColor(59, 130, 246, 95))
            grad.setColorAt(1.0, QColor(59, 130, 246, 8))
            painter.fillPath(area_path, grad)

            line_path = QPainterPath()
            line_path.moveTo(coords[0])
            for pt in coords[1:]:
                line_path.lineTo(pt)
            painter.setPen(QPen(QColor("#3B82F6"), 2.4))
            painter.drawPath(line_path)

        # Highlight latest point
        last = coords[-1]
        painter.setBrush(QColor("#60A5FA"))
        painter.setPen(QPen(QColor("#FFFFFF"), 1.5))
        painter.drawEllipse(last, 4.0, 4.0)

        # X axis start/end step labels
        painter.setPen(QColor("#94A3B8"))
        painter.drawText(
            QRectF(plot.left(), plot.bottom() + 4, 80, 16),
            Qt.AlignmentFlag.AlignLeft,
            f"Step {min_step}",
        )
        painter.drawText(
            QRectF(plot.right() - 80, plot.bottom() + 4, 80, 16),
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
