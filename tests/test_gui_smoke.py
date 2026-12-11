"""Offscreen PySide6 GUI smoke tests for all 5 pages and preset synchronization."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtWidgets import QApplication

from lora_studio.core.presets import ModelFamily, QualityPreset
from lora_studio.ui.main_window import MainWindow
from lora_studio.ui.theme import STYLESHEET


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(STYLESHEET)
    return app


def test_main_window_navigation_and_preset_sync(tmp_path: Path):
    app = _get_app()
    win = MainWindow()
    win.show()
    app.processEvents()

    # Visit all 5 pages
    for idx in range(5):
        win.select_page(idx)
        assert win.stack.currentIndex() == idx

    # Switch model & preset on Step 1
    win.select_page(0)
    win.setup_page._on_model_clicked(ModelFamily.FLUX.value)
    win.setup_page._on_preset_clicked(QualityPreset.HIGH_QUALITY.value)
    assert win.config.model_family == ModelFamily.FLUX.value
    assert win.config.preset == QualityPreset.HIGH_QUALITY.value
    assert win.config.lora_rank == 32

    # Load a sample dataset on Step 2
    ds_dir = tmp_path / "imgs"
    ds_dir.mkdir()
    for i in range(4):
        Image.new("RGB", (1024, 1024), color=(50 * i, 120, 200)).save(ds_dir / f"portrait_{i}.png")

    win.select_page(1)
    win.dataset_page._set_folder(str(ds_dir))
    assert win.dataset_page.summary.image_count == 4

    # Toggle Advanced Settings on Step 3
    win.select_page(2)
    assert not win.settings_page.adv_card.isVisible()
    win.settings_page.toggle_adv_btn.setChecked(True)
    assert win.settings_page.adv_card.isVisible()

    # Preflight check on Step 4 with dry_run enabled
    win.select_page(3)
    win.train_page.dry_run_check.setChecked(True)
    assert win.config.dry_run is True
    assert win.train_page.start_btn.isEnabled()

    win.close()
