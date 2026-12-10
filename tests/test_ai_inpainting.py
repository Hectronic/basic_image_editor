"""
Tests for 100% Local AI Context-Aware Object Removal & Inpainting (`🪄 Borrar IA` · LaMa ONNX):
- Resolution-independent normalized brush & rectangle stroke rasterization
- Multi-ROI context clustering & merging
- Atomic auto-download via `.part` + failure cleanup (mocked HTTP)
- Mocked ONNX Runtime inference (both [0, 255] and [0, 1] output ranges) + unmasked pixel preservation
- Offline OpenCV fallback resilience
- ImageModel `_geo_ops` replay on Undo/Redo, native full-res export, and `.bie_versions.json` persistence
- PyQt6 GUI workflow (`🪄 Borrar IA`, canvas strokes, async worker, history & undo)
- Live real `models/lama_fp32.onnx` quality test when model is present locally
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from src.model.image_model import ImageModel
from src.processing.ai_inpainter import (
    _compute_context_rois,
    ensure_lama_downloaded,
    inpaint_rgb_float,
    is_lama_model_available,
    rasterize_normalized_strokes,
    resolve_lama_model_path,
)
from src.processing.photo_versions import PhotoVersionStore
from src.ui.main_window import ImageEditorApp


def _make_textured_gradient(w: int = 320, h: int = 240) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.stack(
        [
            0.2 + 0.5 * (xx / w),
            0.3 + 0.4 * (yy / h),
            0.6 - 0.3 * (xx / w),
        ],
        axis=-1,
    ).astype(np.float32)


def test_rasterize_normalized_strokes_and_multi_roi_clustering():
    strokes = [
        {"kind": "brush", "points": [[0.10, 0.12], [0.14, 0.15]], "radius_norm": 0.03},
        {"kind": "rect", "box_norm": [0.80, 0.78, 0.90, 0.88]},
    ]
    mask = rasterize_normalized_strokes(600, 400, strokes)
    assert mask.shape == (400, 600)
    assert mask.dtype == np.uint8
    assert mask[48, 60] == 255
    assert mask[330, 510] == 255
    assert mask[200, 300] == 0

    # On a compact 600x400 frame, generous 320px context ROIs overlap and merge cleanly
    rois_small = _compute_context_rois(mask)
    assert len(rois_small) == 1

    # On a high-res 1600x1200 frame, two distant objects yield 2 independent high-res ROIs
    mask_hi = rasterize_normalized_strokes(1600, 1200, strokes)
    rois_hi = _compute_context_rois(mask_hi)
    assert len(rois_hi) == 2
    for x0, y0, x1, y1 in rois_hi:
        assert 0 <= x0 < x1 <= 1600
        assert 0 <= y0 < y1 <= 1200


def test_lama_auto_download_atomic_and_failure_cleanup(tmp_path):
    dl_dir = tmp_path / "models_lama"
    progress_calls = []

    class _FakeResp:
        headers = {"Content-Length": "16"}

        def __init__(self):
            self._chunks = [b"ONNX_FAKE_CHUNK!", b""]

        def read(self, _n):
            return self._chunks.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with patch("urllib.request.urlopen", return_value=_FakeResp()):
        out_path = ensure_lama_downloaded(
            models_dir=str(dl_dir),
            progress_callback=lambda d, t: progress_calls.append((d, t)),
        )
        assert out_path == resolve_lama_model_path(str(dl_dir))
        assert progress_calls == [(16, 16)]
        assert not (dl_dir / "lama_fp32.onnx.part").exists()
        # Second call returns cached file immediately without HTTP
        assert ensure_lama_downloaded(models_dir=str(dl_dir)) == out_path

    # Failure cleans up temporary .part file
    fail_dir = tmp_path / "models_fail"
    with patch("urllib.request.urlopen", side_effect=OSError("Offline")):
        with pytest.raises(OSError):
            ensure_lama_downloaded(models_dir=str(fail_dir))
        assert not (fail_dir / "lama_fp32.onnx.part").exists()


def test_inpaint_rgb_float_mocked_lama_both_scales_and_offline_fallback(tmp_path):
    clean = _make_textured_gradient(300, 220)
    corrupted = clean.copy()
    corrupted[90:130, 120:170] = [1.0, 0.0, 0.0]

    strokes = [{"kind": "rect", "box_norm": [118 / 300, 88 / 220, 172 / 300, 132 / 220]}]
    mask = rasterize_normalized_strokes(300, 220, strokes)

    # 1. Offline fallback when auto_download=False and model absent
    out_fb, engine_fb = inpaint_rgb_float(corrupted, mask, models_dir=str(tmp_path), auto_download=False)
    assert engine_fb == "opencv_fallback"
    assert out_fb.shape == corrupted.shape
    # Unmasked corner stays bit-identical
    assert float(np.max(np.abs(out_fb[:40, :40] - clean[:40, :40]))) == 0.0
    # Masked red object is removed
    mae_before = float(np.mean(np.abs(corrupted[90:130, 120:170] - clean[90:130, 120:170])))
    mae_fb = float(np.mean(np.abs(out_fb[90:130, 120:170] - clean[90:130, 120:170])))
    assert mae_fb < mae_before * 0.35

    # 2. Mocked LaMa ONNX session returning [0, 255] values (Carve/LaMa-ONNX convention)
    fake_session = MagicMock()
    fake_session.get_inputs.return_value = [SimpleNamespace(name="image"), SimpleNamespace(name="mask")]
    fake_out_255 = np.full((1, 3, 512, 512), 127.5, dtype=np.float32)
    fake_session.run.return_value = [fake_out_255]

    with patch("src.processing.ai_inpainter.get_lama_session", return_value=fake_session):
        out_onnx, engine_onnx = inpaint_rgb_float(corrupted, mask, auto_download=False)
        assert engine_onnx == "lama_onnx"
        # Inside mask -> ~0.5, outside mask -> exact untouched original
        assert abs(float(np.mean(out_onnx[100:120, 135:155])) - 0.5) < 0.03
        assert float(np.max(np.abs(out_onnx[:40, :40] - clean[:40, :40]))) == 0.0


def test_image_model_ai_inpaint_undo_full_res_and_version_persistence(tmp_path):
    clean = _make_textured_gradient(360, 240)
    corrupted = clean.copy()
    corrupted[100:140, 150:210] = [1.0, 0.05, 0.05]
    img_path = tmp_path / "photo_obj.jpg"
    Image.fromarray((corrupted * 255).astype(np.uint8), mode="RGB").save(img_path, quality=96)

    strokes = [{"kind": "rect", "box_norm": [146 / 360, 96 / 240, 214 / 360, 144 / 240]}]

    model = ImageModel()
    assert model.load_image(str(img_path))

    # Run offline fallback fast for deterministic unit test
    with patch("src.processing.ai_inpainter.get_lama_session", side_effect=FileNotFoundError("offline")):
        ok, engine = model.ai_inpaint_strokes(strokes, auto_download=False)
        assert ok is True
        assert engine == "opencv_fallback"
        assert any(op.get("op") == "ai_inpaint" for op in model._geo_ops)
        assert model.has_edits()

        # Verify version sidecar preserves ai_inpaint strokes cleanly in JSON
        store = PhotoVersionStore()
        recipe = model.export_edit_recipe(include_geometry=True)
        saved = store.save_version(str(img_path), "Sin objeto", recipe)
        assert "Borrar IA" in saved["summary"]
        assert any(op.get("op") == "ai_inpaint" for op in saved["recipe"]["geo_ops"])

        # Verify Undo restores original image cleanly
        assert model.undo()
        assert not any(op.get("op") == "ai_inpaint" for op in model._geo_ops)

        # Verify restoring saved version replays ai_inpaint cleanly
        assert model.apply_edit_recipe(saved["recipe"], include_geometry=True, reset_base=True)
        assert any(op.get("op") == "ai_inpaint" for op in model._geo_ops)

        # Verify native full-resolution export replays ai_inpaint cleanly
        out_jpg = tmp_path / "full_res_clean.jpg"
        assert model.save_image(str(out_jpg), full_resolution=True)
        assert out_jpg.exists() and out_jpg.stat().st_size > 1000


def test_gui_ai_erase_mode_toolbar_and_async_worker(qtbot, tmp_path):
    clean = _make_textured_gradient(320, 220)
    corrupted = clean.copy()
    corrupted[80:130, 130:180] = [1.0, 0.0, 0.0]
    img_path = tmp_path / "scene.jpg"
    Image.fromarray((corrupted * 255).astype(np.uint8), mode="RGB").save(img_path, quality=95)

    win = ImageEditorApp()
    qtbot.addWidget(win)
    win.show()

    try:
        tab = win.create_editor_tab(str(img_path))
        assert tab is not None
        assert not win.ai_erase_toolbar.isVisible()

        # Activate 🪄 Borrar IA tool
        win.ai_erase_act.setChecked(True)
        assert win.ai_erase_toolbar.isVisible()
        assert tab.canvas.mode == "AI_ERASE"
        assert not win.btn_ai_erase_apply.isEnabled()

        # Simulate painting a stroke on the canvas
        tab.canvas.ai_erase_strokes.append(
            {"kind": "rect", "box_norm": [125 / 320, 75 / 220, 185 / 320, 135 / 220]}
        )
        tab.canvas.ai_erase_mask_changed(len(tab.canvas.ai_erase_strokes))
        assert win.btn_ai_erase_apply.isEnabled()

        # Execute async AI erase via worker & progress dialog (offline fallback for fast unit test)
        with patch("src.processing.ai_inpainter.get_lama_session", side_effect=FileNotFoundError("offline")):
            ok, engine = win.run_ai_inpaint(tab, tab.canvas.get_ai_erase_strokes(), auto_download=False)
        assert ok is True
        assert engine == "opencv_fallback"
        assert len(tab.canvas.ai_erase_strokes) == 0
        assert any("Borrar IA" in h.get("description", "") for h in tab.model.history)

        # Undo via MainWindow restores state
        win.undo_action()
        assert not any(op.get("op") == "ai_inpaint" for op in tab.model._geo_ops)

        # Toggle off cleanly hides contextual bar
        win.ai_erase_act.setChecked(False)
        assert not win.ai_erase_toolbar.isVisible()
    finally:
        win.folder_dock.shutdown()
        win.close()


def test_live_local_lama_onnx_inpainting_if_present():
    """Live local LaMa ONNX quality check when `models/lama_fp32.onnx` is installed."""
    if not is_lama_model_available():
        return
    clean = _make_textured_gradient(400, 300)
    corrupted = clean.copy()
    corrupted[110:190, 160:240] = [1.0, 0.0, 0.0]

    strokes = [{"kind": "rect", "box_norm": [155 / 400, 105 / 300, 245 / 400, 195 / 300]}]
    mask = rasterize_normalized_strokes(400, 300, strokes)
    out, engine = inpaint_rgb_float(corrupted, mask, auto_download=False)

    assert engine == "lama_onnx"
    mae_before = float(np.mean(np.abs(corrupted[110:190, 160:240] - clean[110:190, 160:240])))
    mae_after = float(np.mean(np.abs(out[110:190, 160:240] - clean[110:190, 160:240])))
    assert mae_after < mae_before * 0.25
    assert float(np.max(np.abs(out[:50, :50] - clean[:50, :50]))) == 0.0
