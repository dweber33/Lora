"""Application entry point for LoRA Studio native GUI."""

from __future__ import annotations

import sys

from PySide6.QtGui import QColor, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import QApplication

from lora_studio import __app_name__
from lora_studio.ui.main_window import MainWindow
from lora_studio.ui.theme import STYLESHEET
from lora_studio.ui.widgets import install_scroll_wheel_guard


def _build_app_icon() -> QIcon:
    """Create a crisp native vector-style badge icon without external binary assets."""
    pix = QPixmap(64, 64)
    pix.fill(QColor(0, 0, 0, 0))
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setBrush(QColor("#2563EB"))
    p.setPen(QColor("#60A5FA"))
    p.drawRoundedRect(4, 4, 56, 56, 14, 14)
    p.setPen(QColor("#FFFFFF"))
    font = p.font()
    font.setBold(True)
    font.setPointSize(20)
    p.setFont(font)
    p.drawText(pix.rect(), 0x0084, "LS")  # AlignCenter
    p.end()
    return QIcon(pix)


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setStyle("Fusion")
    app.setStyleSheet(STYLESHEET)
    app.setWindowIcon(_build_app_icon())
    install_scroll_wheel_guard(app)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
