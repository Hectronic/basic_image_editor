"""
Basic Image Editor
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

import pytest
from src.ui.main_window import ImageEditorApp
from src.ui.editor_tab import EditorTab
from PyQt6.QtWidgets import QTabWidget

def test_editor_tab_init(qtbot):
    tab = EditorTab()
    qtbot.addWidget(tab)
    assert tab.model is not None
    assert tab.canvas is not None

def test_editor_tab_interactions(qtbot, sample_image_path):
    tab = EditorTab()
    qtbot.addWidget(tab)
    
    assert tab.load_image(sample_image_path)
    # Check canvas received image
    assert tab.canvas.qt_image is not None

def test_main_window_init(qtbot):
    window = ImageEditorApp()
    qtbot.addWidget(window)
    
    # Check tabs exist
    tabs = window.centralWidget()
    assert isinstance(tabs, QTabWidget)
    assert tabs.count() > 0 # Start page


def test_configurable_composition_guides_and_interactive_aspect_crop(qtbot, tmp_path):
    import numpy as np
    from PIL import Image
    from PyQt6.QtCore import QPoint, QRect

    # Create a 600x400 image with a strong visual subject near the right side
    arr = np.full((400, 600, 3), 40, dtype=np.uint8)
    arr[120:280, 400:540] = (240, 200, 80)
    img_path = tmp_path / "framing_scene.png"
    Image.fromarray(arr, mode="RGB").save(img_path)

    win = ImageEditorApp()
    qtbot.addWidget(win)
    win.resize(1200, 800)
    win.show()

    try:
        tab = win.create_editor_tab(str(img_path))
        assert tab is not None
        assert not win.crop_toolbar.isVisible()

        # 1. Straightening slider automatically enables live center/composition guides
        assert tab.canvas.straighten_guide_active is False
        win.sl_straighten.sliderPressed.emit()
        assert tab.canvas.straighten_guide_active is True
        win.sl_straighten.sliderReleased.emit()
        assert tab.canvas.straighten_guide_active is False

        # Pinning guides keeps them active & synced across guide modes
        win.btn_pin_guides.setChecked(True)
        assert tab.canvas.straighten_guide_active is True
        for mode in ("thirds", "grid", "golden", "diagonals", "none"):
            win.set_composition_guide_mode(mode)
            assert tab.canvas.guide_mode == mode
            assert win.crop_guide_combo.currentData() == mode
            assert win.straighten_guide_combo.currentData() == mode
            # Verify paint path renders cleanly for every guide mode
            assert not tab.canvas.grab().isNull()

        win.set_show_center_guides(False)
        assert tab.canvas.show_center_lines is False
        assert not win.chk_crop_center.isChecked()
        assert not win.chk_straighten_center.isChecked()
        win.set_show_center_guides(True)
        assert tab.canvas.show_center_lines is True
        win.btn_pin_guides.setChecked(False)

        # 2. Interactive aspect-locked crop (4:3, 1:1, 16:9, orientation flip)
        win.set_composition_guide_mode("thirds")
        win.toggle_crop(True)
        assert win.crop_toolbar.isVisible()
        assert tab.canvas.mode == "CROP"
        tab.canvas.grab()  # Ensure img_draw_rect is populated

        # 4:3 crop on 600x400 -> width=533.3, height=400 (ratio 4:3)
        win.select_crop_aspect_ratio(4.0 / 3.0, "4:3")
        nr = tab.canvas.crop_norm_rect
        assert nr is not None
        eff_ratio_43 = (nr.width() * 600.0) / (nr.height() * 400.0)
        assert abs(eff_ratio_43 - (4.0 / 3.0)) < 0.02

        # 1:1 crop -> square
        win.select_crop_aspect_ratio(1.0, "1:1")
        nr_sq = tab.canvas.crop_norm_rect
        eff_ratio_11 = (nr_sq.width() * 600.0) / (nr_sq.height() * 400.0)
        assert abs(eff_ratio_11 - 1.0) < 0.02

        # Auto-center on salient right-side subject shifts box right of center
        win.auto_center_crop_selection()
        assert tab.canvas.crop_norm_rect.center().x() > 0.55

        # 16:9 crop -> landscape panoramic, then flip -> 9:16 vertical, then flip back -> 16:9
        win.select_crop_aspect_ratio(16.0 / 9.0, "16:9")
        nr_169 = tab.canvas.crop_norm_rect
        eff_ratio_169 = (nr_169.width() * 600.0) / (nr_169.height() * 400.0)
        assert abs(eff_ratio_169 - (16.0 / 9.0)) < 0.02

        win.flip_crop_aspect_orientation()
        assert tab.canvas.crop_aspect_label == "9:16"
        nr_916 = tab.canvas.crop_norm_rect
        eff_ratio_916 = (nr_916.width() * 600.0) / (nr_916.height() * 400.0)
        assert abs(eff_ratio_916 - (9.0 / 16.0)) < 0.02

        win.flip_crop_aspect_orientation()
        assert tab.canvas.crop_aspect_label == "16:9"
        tab.canvas.grab()

        # 3. Apply interactive 16:9 crop -> commits exact 16:9 image & hides crop toolbar
        win.apply_crop_current_tab()
        assert not win.crop_toolbar.isVisible()
        cw, ch = tab.model.original_image.size
        assert abs((cw / float(ch)) - (16.0 / 9.0)) < 0.03
    finally:
        win.folder_dock.shutdown()
        win.close()
