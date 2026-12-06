"""
Basic Image Editor - Unit & Integration Tests for Headless CLI & Batch Session Developer
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me
"""

import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest
from PIL import Image

from src.cli import main as cli_main
from src.processing.batch_developer import (
    build_contact_sheet,
    crop_square_1to1_float,
    detect_horizon_angle,
    detect_preset_from_filename,
    develop_session,
    generate_session_recipe,
    redevelop_crops_from_raw,
    resolve_photo_files,
    rotate_and_crop_float,
)


def _make_textured_image(w: int = 360, h: int = 240, seed: int = 7) -> np.ndarray:
    """Creates a feature-rich synthetic RGB float32 image suitable for SIFT & horizon tests."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), dtype=np.float32)
    y = np.linspace(0.15, 0.85, h, dtype=np.float32)[:, None]
    x = np.linspace(0.15, 0.85, w, dtype=np.float32)[None, :]
    img[..., 0] = 0.5 * x + 0.25 * y
    img[..., 1] = 0.35 + 0.4 * y
    img[..., 2] = 0.75 - 0.45 * x

    # Draw crisp geometric features (rectangles, circles, checkerboard blocks) for SIFT keypoints
    u8 = np.clip(img * 255.0, 0, 255).astype(np.uint8)
    for _ in range(45):
        cx = int(rng.integers(20, w - 20))
        cy = int(rng.integers(20, h - 20))
        rad = int(rng.integers(6, 22))
        col = tuple(int(c) for c in rng.integers(20, 240, size=3))
        if rng.random() > 0.5:
            cv2.rectangle(u8, (cx - rad, cy - rad), (cx + rad, cy + rad), col, -1)
            cv2.rectangle(u8, (cx - rad, cy - rad), (cx + rad, cy + rad), (250, 250, 250), 1)
        else:
            cv2.circle(u8, (cx, cy), rad, col, -1)
            cv2.circle(u8, (cx, cy), max(2, rad // 2), (15, 15, 15), 1)
    return u8.astype(np.float32) / 255.0


def test_resolve_photo_files_shorthand_ids_and_raw_priority(tmp_path):
    # Create mixed RAW + JPG with same stem plus other numbered photos
    (tmp_path / "DSC05745.ARW").write_bytes(b"raw")
    (tmp_path / "DSC05745.jpg").write_bytes(b"jpg")
    (tmp_path / "DSC05746.ARW").write_bytes(b"raw")
    (tmp_path / "DSC05769.png").write_bytes(b"png")
    (tmp_path / "notes.txt").write_text("ignore")

    all_resolved = resolve_photo_files([str(tmp_path)])
    basenames = [os.path.basename(p) for p in all_resolved]
    assert basenames == ["DSC05745.ARW", "DSC05746.ARW", "DSC05769.png"]

    # Shorthand numeric IDs preserve requested order and match leading zeros
    selected = resolve_photo_files([str(tmp_path)], ids=["5769, 5745"])
    assert [os.path.basename(p) for p in selected] == ["DSC05769.png", "DSC05745.ARW"]


def test_rotate_crop_square_and_horizon_detection():
    # Build image with clearly tilted horizontal bars (~3.0° clockwise -> needs +3.0° CCW correction)
    base = np.full((300, 450, 3), 0.15, dtype=np.float32)
    for y in (60, 120, 180, 240):
        base[y : y + 4, 30:420, :] = 0.90
    tilted = rotate_and_crop_float(base, angle_deg=-3.0, crop_box_norm=(0.05, 0.05, 0.95, 0.95))
    est_angle = detect_horizon_angle(tilted, max_angle=6.0)
    assert 1.5 <= est_angle <= 4.5

    # Explicit 1:1 square spec & smart 1:1 square
    sq_explicit = crop_square_1to1_float(base, angle_deg=0.0, sq_spec=(0.5, 0.5, 0.80))
    assert sq_explicit.shape[0] == sq_explicit.shape[1]
    assert sq_explicit.shape[0] == 240

    sq_smart = crop_square_1to1_float(base, angle_deg=1.0, sq_spec=None)
    assert sq_smart.shape[0] == sq_smart.shape[1] > 100


def test_session_layout_recipe_plan_and_cli_reveal(tmp_path, capsys):
    src_dir = tmp_path / "session_src"
    src_dir.mkdir()

    # Save two synthetic source images
    for stem, seed in (("DSC05745", 1), ("DSC05769", 2)):
        arr = _make_textured_image(320, 220, seed=seed)
        Image.fromarray((arr * 255).astype(np.uint8)).save(str(src_dir / f"{stem}.png"))

    # 1. CLI `presets` subcommand
    assert cli_main(["presets"]) == 0
    out_txt = capsys.readouterr().out
    assert "electric_chroma_hd" in out_txt
    assert "moderna_definida_hd" in out_txt

    # 2. CLI `plan` subcommand creates editable JSON recipe
    recipe_file = tmp_path / "plan.json"
    rc_plan = cli_main(["plan", str(src_dir), "--ids", "5745", "5769", "-o", str(recipe_file), "--max-presets", "2"])
    assert rc_plan == 0
    assert recipe_file.exists()
    recipe_data = json.loads(recipe_file.read_text(encoding="utf-8"))
    assert set(recipe_data["photos"].keys()) == {"DSC05745", "DSC05769"}
    assert len(recipe_data["photos"]["DSC05745"]["presets"]) == 2

    # Customize recipe with multi-crop framing for DSC05745
    recipe_data["photos"]["DSC05745"]["title"] = "Mercado_Pescado"
    recipe_data["photos"]["DSC05745"]["crops"] = [
        {"name": "01_completa", "angle": 1.0, "crop": [0.02, 0.02, 0.98, 0.98], "presets": ["moderna_definida_hd"]},
        {"name": "02_detalle", "angle": 0.0, "crop": [0.20, 0.15, 0.85, 0.85], "presets": ["kodachrome_64"]},
    ]
    recipe_file.write_text(json.dumps(recipe_data, indent=2), encoding="utf-8")

    # 3. CLI `reveal --recipe ... --session-layout`
    out_dir = tmp_path / "seleccion_mejores"
    rc_rev = cli_main(
        [
            "reveal",
            "--recipe",
            str(recipe_file),
            "-o",
            str(out_dir),
            "--session-layout",
            "--workers",
            "1",
        ]
    )
    assert rc_rev == 0
    assert (out_dir / "00_tal_cual_todas" / "DSC05745_Mercado_Pescado_00_tal_cual.jpg").exists()
    assert (out_dir / "00_hojas_de_contacto" / "DSC05745_Mercado_Pescado_contacto.jpg").exists()
    insta_files = list((out_dir / "00_formato_1x1_instagram").glob("*.jpg"))
    assert len(insta_files) == 2
    for ip in insta_files:
        with Image.open(str(ip)) as im:
            assert im.width == im.height

    per_photo_jpgs = sorted((out_dir / "DSC05745_Mercado_Pescado").glob("*.jpg"))
    assert len(per_photo_jpgs) == 2
    assert any("01_completa_moderna_definida_hd.jpg" in p.name for p in per_photo_jpgs)
    assert any("02_detalle_kodachrome_64.jpg" in p.name for p in per_photo_jpgs)

    # 4. Dry-run mode writes nothing
    dry_out = tmp_path / "dry_out"
    rc_dry = cli_main(["reveal", str(src_dir), "--ids", "5745", "-o", str(dry_out), "--dry-run", "--workers", "1"])
    assert rc_dry == 0
    assert list(dry_out.glob("*.jpg")) == []


def test_redevelop_crops_sift_subpixel_recovery(tmp_path):
    """Verifies SIFT sub-pixel affine crop recovery and full-res re-development (`redevelop-crops`)."""
    raw_dir = tmp_path / "raws"
    crop_dir = tmp_path / "DSC05500_especial"
    raw_dir.mkdir()
    crop_dir.mkdir()

    # Create a large textured master source (1200x800) and a rotated/cropped legacy JPEG
    master = _make_textured_image(1200, 800, seed=99)
    Image.fromarray((master * 255).astype(np.uint8)).save(str(raw_dir / "DSC05500.png"))

    cropped = rotate_and_crop_float(master, angle_deg=1.5, crop_box_norm=(0.12, 0.10, 0.88, 0.90))
    # Simulate an older degraded JPEG crop on disk
    degraded = cv2.GaussianBlur(cropped, (0, 0), 1.2)
    target_jpg = crop_dir / "DSC05500_01_encuadre_v1_moderna_definida_hd.jpg"
    Image.fromarray(np.clip(degraded * 255.0, 0, 255).astype(np.uint8)).save(str(target_jpg), quality=75)
    orig_size = Image.open(str(target_jpg)).size

    assert detect_preset_from_filename(target_jpg.name) == "moderna_definida_hd"
    assert detect_preset_from_filename("DSC05500_02_kodachrome_64_cine.jpg") == "kodachrome_64"
    assert detect_preset_from_filename("unknown_name.jpg", fallback="editorial_viva_hd") == "editorial_viva_hd"

    # Dry-run succeeds with high NCC and exact recovered dimensions
    rc_dry = cli_main(
        ["redevelop-crops", str(crop_dir), "--raw-dir", str(raw_dir), "--workers", "1", "--dry-run"]
    )
    assert rc_dry == 0

    # Real run overwrites with sharper full-res re-developed image preserving exact dimensions
    before_lap = cv2.Laplacian(cv2.imread(str(target_jpg), cv2.IMREAD_GRAYSCALE), cv2.CV_64F).var()
    rc_real = cli_main(
        ["redevelop-crops", str(crop_dir), "--raw-dir", str(raw_dir), "--workers", "1"]
    )
    assert rc_real == 0
    with Image.open(str(target_jpg)) as redev:
        assert redev.size == orig_size
    after_lap = cv2.Laplacian(cv2.imread(str(target_jpg), cv2.IMREAD_GRAYSCALE), cv2.CV_64F).var()
    assert after_lap > before_lap * 1.4


def test_main_py_headless_cli_dispatch_without_qt():
    """Ensures `python3 main.py presets` executes headlessly without needing a display/GUI."""
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    env = dict(os.environ)
    env.pop("DISPLAY", None)
    env["PYTHONPATH"] = repo_root
    proc = subprocess.run(
        [sys.executable, os.path.join(repo_root, "main.py"), "presets"],
        capture_output=True,
        text=True,
        env=env,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "electric_chroma_hd" in proc.stdout


def test_gui_studio_motor_parity_all_10_presets_straighten_and_batch_dialog(qtbot, tmp_path):
    """
    Verifies full GUI <-> CLI studio v3.0 parity:
    - All 10 studio presets (including clasica_documental_reportaje, natgeo_wildlife_hd,
      bbc_earth_golden_canopy) are visible in PresetGalleryDock and execute the unified catalog motor
    - Studio aliases (editorial_viva_intima_hd, kodachrome_64_cine, cinestill_800t_halacion, etc.) resolve cleanly
    - Clarity, Dehaze, Vibrance, and fine Straightening (±15° + auto-straighten) work in GUI and full-res export
    - BatchRevealDialog runs develop_session cleanly from GUI
    """
    from src.processing.preset_engine import PRESET_DEFINITIONS, get_studio_preset_params, resolve_preset_id
    from src.ui.batch_dialog import BatchRevealDialog
    from src.ui.main_window import ImageEditorApp

    expected_studio_10 = [
        "electric_chroma_hd",
        "moderna_definida_hd",
        "editorial_viva_hd",
        "kodachrome_64",
        "blancoynegro_platino_hd",
        "cinestill_800t",
        "selectivo_platino_hd",
        "clasica_documental_reportaje",
        "natgeo_wildlife_hd",
        "bbc_earth_golden_canopy",
    ]
    for pid in expected_studio_10:
        assert pid in PRESET_DEFINITIONS
        assert get_studio_preset_params(pid) is not None

    assert resolve_preset_id("editorial_viva_intima_hd") == "editorial_viva_hd"
    assert resolve_preset_id("kodachrome_64_cine") == "kodachrome_64"
    assert resolve_preset_id("cinestill_800t_halacion") == "cinestill_800t"
    assert resolve_preset_id("natgeo_hd") == "natgeo_wildlife_hd"
    assert resolve_preset_id("bbc_golden_canopy") == "bbc_earth_golden_canopy"
    assert resolve_preset_id("clasica_documental") == "clasica_documental_reportaje"

    # Load test image in GUI
    img_dir = tmp_path / "gui_src"
    img_dir.mkdir()
    arr = _make_textured_image(300, 200, seed=11)
    img_path = img_dir / "DSC05900.png"
    Image.fromarray((arr * 255).astype(np.uint8)).save(str(img_path))

    window = ImageEditorApp()
    qtbot.addWidget(window)
    window.create_editor_tab(str(img_path))
    tab = window.tabs.currentWidget()

    # Every one of the 10 curated studio presets + 'none' is in PresetGalleryDock
    dock_ids = [
        window.preset_dock.list_widget.item(i).data(0x0100)  # Qt.ItemDataRole.UserRole
        for i in range(window.preset_dock.list_widget.count())
    ]
    for pid in ["none", *expected_studio_10]:
        assert pid in dock_ids

    # Apply studio alias preset & new GUI studio sliders (clarity, dehaze, vibrance, straighten)
    tab.apply_preset("clasica_documental_reportaje", intensity=1.0, push_history=True)
    assert tab.model.active_preset == "clasica_documental_reportaje"

    window.sl_clarity.setValue(35)
    window.sl_dehaze.setValue(20)
    window.sl_vibrance.setValue(25)
    window.sl_straighten.setValue(250)  # +2.50°
    assert pytest.approx(tab.model.clarity, 0.01) == 0.35
    assert pytest.approx(tab.model.dehaze, 0.01) == 0.20
    assert pytest.approx(tab.model.vibrance, 0.01) == 0.25
    assert pytest.approx(tab.model.straighten_angle, 0.01) == 2.50

    out_jpg = tmp_path / "gui_studio_out.jpg"
    assert tab.save_image(str(out_jpg))
    assert out_jpg.exists() and out_jpg.stat().st_size > 2000

    # Auto-straighten toolbar action pushes to history cleanly
    prev_h = len(tab.model.history)
    window.trigger_auto_straighten()
    assert len(tab.model.history) == prev_h + 1

    # BatchRevealDialog runs synchronously on the temp session folder
    batch_out = tmp_path / "gui_batch_out"
    dlg = BatchRevealDialog(initial_dir=str(img_dir), parent=window)
    qtbot.addWidget(dlg)
    dlg.out_input.setText(str(batch_out))
    dlg.ids_input.setText("5900")
    dlg.chk_session_layout.setChecked(True)
    dlg.start_batch(run_sync=True)
    assert len(dlg.last_results) == 1
    assert dlg.last_results[0]["status"] == "OK"
    assert (batch_out / "00_tal_cual_todas" / "DSC05900_00_tal_cual.jpg").exists()
    assert (batch_out / "00_hojas_de_contacto" / "DSC05900_contacto.jpg").exists()

