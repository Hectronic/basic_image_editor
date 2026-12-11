"""
Tests for the Lightweight High-Capacity Folder & RAW Filmstrip Browser:
- Fast `os.scandir` folder scanning, natural sorting, recursive toggle, and 1,500-file stress test
- Fast RAW thumbnail extraction via `rawpy.extract_thumb()` + fallback when no thumb exists
- Strictly bounded LRU thumbnail cache
- Lightweight ImageModel edit recipe export/restore (sliders, preset, geometry, shapes)
- Full PyQt6 GUI integration: open folder, single-tab navigation, automatic recipe memory,
  filters (Todas / Solo RAW / Editadas), search, Copy/Paste develop settings, and Open in New Tab
"""

from __future__ import annotations

import io
import os
import time
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image

from src.model.image_model import ImageModel
from src.model.shapes import Shape
from src.processing.folder_catalog import (
    BoundedThumbnailCache,
    extract_fast_thumbnail,
    is_supported_photo,
    scan_photo_folder,
)
from src.ui.editor_tab import EditorTab
from src.ui.filmstrip_dock import FolderCatalogModel
from src.ui.main_window import ImageEditorApp


def _make_sample_jpg(path, color=(120, 160, 200), size=(320, 200)):
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = color
    arr[40:140, 80:240] = (230, 180, 70)
    Image.fromarray(arr, mode="RGB").save(path, quality=92)


def test_scan_photo_folder_natural_sort_recursive_and_stress_1500_files(tmp_path):
    # Natural sort + mixed RAW/JPG + hidden file skipped + subfolder
    for name in ("DSC010.ARW", "DSC02.ARW", "DSC01.jpg", ".hidden.jpg", "notes.txt"):
        (tmp_path / name).write_bytes(b"fake" * 8)

    sub = tmp_path / "sub_sesion"
    sub.mkdir()
    (sub / "DSC099.NEF").write_bytes(b"raw" * 10)
    (sub / "DSC100.PNG").write_bytes(b"png" * 10)

    assert is_supported_photo("DSC010.ARW")
    assert is_supported_photo("photo.cr3")
    assert not is_supported_photo("notes.txt")

    top_entries = scan_photo_folder(str(tmp_path), recursive=False)
    assert [e.filename for e in top_entries] == ["DSC01.jpg", "DSC02.ARW", "DSC010.ARW"]
    assert [e.is_raw for e in top_entries] == [False, True, True]
    assert [e.ext for e in top_entries] == ["JPG", "ARW", "ARW"]

    rec_entries = scan_photo_folder(str(tmp_path), recursive=True)
    assert len(rec_entries) == 5
    assert any(e.filename == "DSC099.NEF" and e.is_raw for e in rec_entries)

    # High-capacity stress test: 1,500 files scanned cleanly and rapidly
    big_dir = tmp_path / "huge_raw_session"
    big_dir.mkdir()
    for i in range(1500):
        ext = ".ARW" if i % 2 == 0 else ".JPG"
        (big_dir / f"DSC{i:05d}{ext}").write_bytes(b"0")

    t0 = time.perf_counter()
    big_entries = scan_photo_folder(str(big_dir), recursive=False)
    elapsed = time.perf_counter() - t0
    assert len(big_entries) == 1500
    assert big_entries[0].filename == "DSC00000.ARW"
    assert big_entries[-1].filename == "DSC01499.JPG"
    assert elapsed < 2.0, f"Scanning 1500 files took too long: {elapsed:.2f}s"


def test_bounded_lru_cache_enforces_strict_memory_cap():
    cache: BoundedThumbnailCache[str] = BoundedThumbnailCache(max_items=24)
    for i in range(100):
        cache.put(f"photo_{i}.arw", f"pix_{i}")
    assert len(cache) == 24
    # Oldest evicted, newest retained
    assert cache.get("photo_0.arw") is None
    assert cache.get("photo_99.arw") == "pix_99"
    # Accessing photo_76 refreshes its recency so it survives next insertion
    assert cache.get("photo_76.arw") == "pix_76"
    cache.put("photo_100.arw", "pix_100")
    assert len(cache) == 24
    assert cache.get("photo_76.arw") == "pix_76"
    assert cache.get("photo_77.arw") is None


def test_extract_fast_thumbnail_standard_and_raw_embedded_plus_fallback(tmp_path):
    # 1. Standard image fast thumbnail
    jpg_path = tmp_path / "sample.jpg"
    _make_sample_jpg(jpg_path, size=(800, 600))
    thumb = extract_fast_thumbnail(str(jpg_path), max_size=(160, 120))
    assert thumb is not None
    assert thumb.mode == "RGB"
    assert max(thumb.size) <= 160

    # 2. RAW embedded JPEG thumbnail fast path (must NOT invoke full postprocess)
    fake_raw_path = tmp_path / "DSC05769.ARW"
    fake_raw_path.write_bytes(b"RAWHEADER")

    buf = io.BytesIO()
    Image.new("RGB", (640, 480), color=(40, 120, 210)).save(buf, format="JPEG")
    embedded_bytes = buf.getvalue()

    mock_raw_ctx = MagicMock()
    mock_raw = MagicMock()
    mock_raw.extract_thumb.return_value = SimpleNamespace(
        format=SimpleNamespace(),
        data=embedded_bytes,
    )
    mock_raw_ctx.__enter__.return_value = mock_raw

    fake_rawpy = SimpleNamespace(
        ThumbFormat=SimpleNamespace(
            JPEG=mock_raw.extract_thumb.return_value.format,
            BITMAP=object(),
        ),
        DemosaicAlgorithm=SimpleNamespace(LINEAR=0),
        imread=MagicMock(return_value=mock_raw_ctx),
    )

    with patch("src.processing.folder_catalog.rawpy", fake_rawpy):
        raw_thumb = extract_fast_thumbnail(str(fake_raw_path), max_size=(180, 126))
        assert raw_thumb is not None
        assert raw_thumb.mode == "RGB"
        assert max(raw_thumb.size) <= 180
        mock_raw.postprocess.assert_not_called()

    # 3. RAW fallback path when extract_thumb raises (no embedded preview)
    mock_raw_fb = MagicMock()
    mock_raw_fb.extract_thumb.side_effect = RuntimeError("No embedded thumb")
    mock_raw_fb.postprocess.return_value = np.full((300, 450, 3), 140, dtype=np.uint8)
    mock_raw_fb_ctx = MagicMock()
    mock_raw_fb_ctx.__enter__.return_value = mock_raw_fb

    fake_rawpy_fb = SimpleNamespace(
        ThumbFormat=SimpleNamespace(JPEG=1, BITMAP=2),
        DemosaicAlgorithm=SimpleNamespace(LINEAR=0),
        imread=MagicMock(return_value=mock_raw_fb_ctx),
    )

    with patch("src.processing.folder_catalog.rawpy", fake_rawpy_fb):
        fb_thumb = extract_fast_thumbnail(str(fake_raw_path), max_size=(180, 126))
        assert fb_thumb is not None
        assert fb_thumb.size == (180, 120)
        mock_raw_fb.postprocess.assert_called_once()


def test_image_model_lightweight_recipe_export_and_restore(tmp_path):
    p = tmp_path / "photo.jpg"
    _make_sample_jpg(p, size=(400, 300))

    m1 = ImageModel()
    assert m1.load_image(str(p))
    assert not m1.has_edits()

    m1.set_preset("electric_chroma_hd", intensity=0.80, push_history=True)
    m1.set_reveal_params(ev=0.45, shadows=0.35, clarity=0.25, straighten_angle=1.5)
    m1.rotate(-90)
    m1.crop_normalized((0.1, 0.1, 0.9, 0.9))
    m1.set_reveal_params(straighten_angle=0.8)
    s = Shape()
    s.type = "rect"
    m1.add_shape(s)
    assert m1.has_edits()

    full_recipe = m1.export_edit_recipe(include_geometry=True)
    dev_only_recipe = m1.export_edit_recipe(include_geometry=False)
    assert "geo_ops" in full_recipe and [op["op"] for op in full_recipe["geo_ops"]] == ["straighten", "rotate", "crop"]
    assert "geo_ops" not in dev_only_recipe

    # Restore full recipe onto a freshly loaded model
    m2 = ImageModel()
    assert m2.load_image(str(p))
    assert m2.apply_edit_recipe(full_recipe, include_geometry=True, description="Sesión restaurada")
    assert abs(m2.ev - 0.45) < 1e-4
    assert abs(m2.shadows - 0.35) < 1e-4
    assert abs(m2.clarity - 0.25) < 1e-4
    assert abs(m2.straighten_angle - 0.8) < 1e-3
    assert m2.active_preset == "electric_chroma_hd"
    assert abs(m2.preset_intensity - 0.80) < 1e-4
    assert m2.original_image.size == m1.original_image.size
    assert len(m2.shapes) == 1
    assert [op["op"] for op in m2._geo_ops] == ["straighten", "rotate", "crop"]


def test_folder_catalog_model_virtualized_filtering_and_lru(qtbot, tmp_path):
    for idx in range(12):
        _make_sample_jpg(tmp_path / f"DSC057{idx:02d}.jpg", color=(20 * idx % 255, 110, 170))
    # Add 2 fake RAW filenames to test RAW filter
    (tmp_path / "DSC05900.ARW").write_bytes(b"not-a-real-raw")
    (tmp_path / "DSC05901.NEF").write_bytes(b"not-a-real-raw")

    model = FolderCatalogModel(max_cached_thumbs=16, max_workers=1)
    try:
        count = model.load_folder(str(tmp_path))
        assert count == 14
        assert model.total_count == 14
        assert model.raw_count == 2

        model.set_filter_mode("raw")
        assert model.rowCount() == 2

        model.set_filter_mode("all")
        model.set_search_query("5705")
        assert model.rowCount() == 1
        assert model.entry_at(0).filename == "DSC05705.jpg"

        model.set_search_query("")
        p0 = str((tmp_path / "DSC05700.jpg").resolve())
        model.mark_edited(p0, True)
        model.set_filter_mode("edited")
        assert model.rowCount() == 1
        assert model.entry_at(0).path == p0
    finally:
        model.shutdown()


def test_gui_folder_browser_workflow_navigation_recipes_copy_paste_and_new_tab(qtbot, tmp_path):
    p1 = tmp_path / "DSC05701.jpg"
    p2 = tmp_path / "DSC05702.jpg"
    p3 = tmp_path / "DSC05703.jpg"
    _make_sample_jpg(p1, color=(190, 90, 70), size=(360, 240))
    _make_sample_jpg(p2, color=(60, 140, 200), size=(360, 240))
    _make_sample_jpg(p3, color=(80, 180, 100), size=(360, 240))

    win = ImageEditorApp()
    qtbot.addWidget(win)
    win.show()

    try:
        assert not win.folder_dock.isVisible()

        # 1. Open folder: filmstrip appears and opens first photo in single reusable session tab
        loaded = win.open_folder(str(tmp_path))
        assert loaded == 3
        assert win.folder_dock.isVisible()
        assert win._folder_session_tab is not None
        assert os.path.abspath(win._folder_session_tab.model.filepath) == str(p1.resolve())
        initial_tab_count = win.tabs.count()

        # 2. Edit photo #1 (preset -> fine-tune EV & clarity -> crop)
        tab = win._folder_session_tab
        tab.apply_preset("kodachrome_64", intensity=0.85, push_history=True)
        tab.set_reveal_params(ev=0.50, clarity=0.30)
        tab.crop_normalized((0.1, 0.1, 0.9, 0.9))
        win.update_history_ui(tab)
        assert str(p1.resolve()) in win._folder_edit_recipes
        cropped_size = tab.model.original_image.size

        # 3. Copy develop settings from photo #1 (should NOT include crop geometry)
        win.copy_active_develop_recipe()
        assert win._copied_develop_recipe is not None
        assert win.folder_dock.btn_paste_recipe.isEnabled()

        # 4. Navigate to photo #2 via filmstrip Next -> reuses the SAME tab (no tab leak!)
        win.folder_dock.select_next()
        assert win.tabs.count() == initial_tab_count
        assert os.path.abspath(win._folder_session_tab.model.filepath) == str(p2.resolve())
        assert win._folder_session_tab.model.active_preset == "none"
        assert not win._folder_session_tab.model.has_edits()

        # 5. Paste copied develop settings onto photo #2 -> applies preset & EV, preserves photo #2's uncropped size
        orig_p2_size = win._folder_session_tab.model.original_image.size
        win.paste_develop_recipe(str(p2))
        assert win._folder_session_tab.model.active_preset == "kodachrome_64"
        assert abs(win._folder_session_tab.model.ev - 0.50) < 1e-4
        assert win._folder_session_tab.model.original_image.size == orig_p2_size

        # 6. Navigate back to photo #1 -> automatically restores exact preset, EV, and crop!
        win.folder_dock.select_previous()
        assert win.tabs.count() == initial_tab_count
        assert os.path.abspath(win._folder_session_tab.model.filepath) == str(p1.resolve())
        assert win._folder_session_tab.model.active_preset == "kodachrome_64"
        assert abs(win._folder_session_tab.model.ev - 0.50) < 1e-4
        assert win._folder_session_tab.model.original_image.size == cropped_size

        # 7. Filter filmstrip to "Editadas" -> shows p1 and p2 (not p3)
        win.folder_dock.filter_combo.setCurrentIndex(2)  # "Editadas"
        assert win.folder_dock.catalog_model.rowCount() == 2

        # 8. Open photo #3 in dedicated new tab (double-click / ⧉ Pestaña)
        win.folder_dock.filter_combo.setCurrentIndex(0)  # "Todas"
        assert win.open_folder_photo_in_new_tab(str(p3))
        assert win.tabs.count() == initial_tab_count + 1
        active_tab = win.tabs.currentWidget()
        assert isinstance(active_tab, EditorTab)
        assert active_tab is not win._folder_session_tab
        assert os.path.abspath(active_tab.model.filepath) == str(p3.resolve())

        # Re-opening same photo in new tab focuses existing tab instead of duplicating
        assert win.open_folder_photo_in_new_tab(str(p3))
        assert win.tabs.count() == initial_tab_count + 1

        # Wait briefly so async thumbnail worker delivers at least 1 cached thumbnail cleanly
        qtbot.waitUntil(lambda: win.folder_dock.catalog_model.cached_thumbnail_count >= 1, timeout=3000)
    finally:
        win.folder_dock.shutdown()
        win.close()


def test_non_destructive_photo_versions_and_async_export_progress(qtbot, tmp_path):
    from src.processing.photo_versions import PhotoVersionStore
    from src.ui.filmstrip_dock import ROLE_VERSION_COUNT

    p1 = tmp_path / "DSC05801.jpg"
    _make_sample_jpg(p1, color=(150, 110, 80), size=(400, 300))

    # 1. Unit check PhotoVersionStore persistence (JSON sidecar, no JPG exported)
    store = PhotoVersionStore()
    v_test = store.save_version(
        str(p1),
        "Prueba 1",
        {"active_preset": "electric_chroma_hd", "preset_intensity": 0.9, "ev": 0.35, "geo_ops": []},
    )
    assert v_test["name"] == "Prueba 1"
    assert (tmp_path / ".bie_versions.json").exists()
    assert len(store.list_versions(str(p1))) == 1
    assert store.delete_version(str(p1), v_test["id"])
    assert len(store.list_versions(str(p1))) == 0

    # 2. GUI check: save 2 non-destructive versions (different preset & crop) and switch cleanly
    win = ImageEditorApp()
    qtbot.addWidget(win)
    win.show()

    try:
        assert win.open_folder(str(tmp_path)) == 1
        tab = win._folder_session_tab
        assert tab is not None

        # Version 1: Kodachrome 64 + 1:1 crop
        tab.apply_preset("kodachrome_64", intensity=0.85, push_history=True)
        tab.smart_crop_square_1x1()
        crop_size = tab.model.original_image.size
        assert crop_size[0] == crop_size[1]
        v1 = win.save_current_photo_version("Cuadrada Kodachrome")
        assert v1 is not None

        # Reset base & create Version 2: B&N Platino without crop (full 400x300)
        tab.apply_edit_recipe(
            {"active_preset": "blancoynegro_platino_hd", "preset_intensity": 1.0, "geo_ops": []},
            include_geometry=True,
            reset_base=True,
        )
        assert tab.model.original_image.size == (400, 300)
        v2 = win.save_current_photo_version("B&N Completa")
        assert v2 is not None

        assert win.versions_list.count() == 2
        row0 = win.folder_dock.catalog_model.index(0, 0)
        assert row0.data(ROLE_VERSION_COUNT) == 2

        # Switch back to V1 -> restores exact 1:1 crop and Kodachrome preset
        assert win.load_photo_version(v1)
        assert tab.model.active_preset == "kodachrome_64"
        assert tab.model.original_image.size == crop_size

        # Switch to V2 -> restores uncropped 400x300 and B&N Platino
        assert win.load_photo_version(v2)
        assert tab.model.active_preset == "blancoynegro_platino_hd"
        assert tab.model.original_image.size == (400, 300)

        # Delete V1
        win.versions_list.setCurrentRow(0)
        assert win.delete_selected_photo_version()
        assert win.versions_list.count() == 1

        # 3. Asynchronous JPG export with animated progress dialog & live timer
        out_jpg = tmp_path / "exported_v2.jpg"
        assert win.export_image_to_path(tab, str(out_jpg), show_completion_popup=False)
        assert out_jpg.exists() and out_jpg.stat().st_size > 1000
    finally:
        win.folder_dock.shutdown()
        win.close()
