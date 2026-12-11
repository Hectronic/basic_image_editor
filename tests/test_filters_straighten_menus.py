"""
Basic Image Editor - Tests for Expanded 32-Filter Catalog, Precision Auto-Straighten,
Interactive Horizontal/Vertical Line Straightening, and Unified 6-Domain Menus/Toolbars.
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me
"""

import os
import cv2
import numpy as np
import pytest
from PIL import Image
from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
from PyQt6.QtGui import QKeyEvent, QMouseEvent

from src.cli import main as cli_main
from src.model.image_model import ImageModel
from src.processing.batch_developer import detect_preset_from_filename, rotate_and_crop_float
from src.processing.llm_chat_agent import (
    build_system_prompt,
    normalize_agent_response,
    parse_natural_language_fallback,
)
from src.processing.preset_engine import (
    PRESET_CATEGORY_ORDER,
    PRESET_DEFINITIONS,
    apply_preset,
    get_master_presets,
    get_preset_categories,
    get_preset_slider_values,
    get_preset_variants,
    get_presets_by_category,
    resolve_preset_id,
)
from src.processing.preset_recommender import (
    PresetPrefsStore,
    rank_presets_for_image,
    recommend_presets_for_query,
)
from src.processing.straighten import (
    compute_angle_from_reference_line,
    detect_horizon_angle,
    detect_straighten_angle_detailed,
)
from src.ui.batch_dialog import BatchRevealDialog
from src.ui.main_window import ImageEditorApp
from src.ui.preset_browser_dialog import PresetBrowserDialog


def test_expanded_144_presets_subvariants_categories_aliases_and_slider_sync(capsys):
    """Verifies all 36 master families x 4 subvariants = 144 curated presets (+ none), aliases, NLU, slider sync, and CLI."""
    masters = get_master_presets(include_base=False, include_custom=False)
    curated_all = [pid for pid, meta in PRESET_DEFINITIONS.items() if pid != "none" and not meta.get("is_custom")]
    variants_only = [pid for pid, meta in PRESET_DEFINITIONS.items() if meta.get("is_variant")]
    assert len(masters) == 36
    assert len(variants_only) == 108
    assert len(curated_all) == 144

    # Every master family has 4 entries (master + 3 subvariants)
    for m in masters:
        fam = get_preset_variants(m["id"])
        assert len(fam) == 4
        assert fam[0]["id"] == m["id"]
        assert all(v["is_variant"] for v in fam[1:])

    cats = get_preset_categories(include_base=False)
    for required_cat in (
        "Destacados",
        "Documental & Reportaje",
        "Analógico & Película",
        "Cine & Nocturno",
        "Retrato & Moda",
        "Blanco y Negro",
        "Artístico & Creativo",
    ):
        assert required_cat in cats
        assert required_cat in PRESET_CATEGORY_ORDER

    grouped_masters = get_presets_by_category(include_base=False, include_variants=False)
    grouped_all = get_presets_by_category(include_base=False, include_variants=True)
    assert sum(len(v) for k, v in grouped_masters.items() if k != "Personalizado") == 36
    assert sum(len(v) for k, v in grouped_all.items() if k != "Personalizado") == 144

    # Aliases & filename detection parity (including subvariants!)
    for alias, expected in (
        ("portra", "kodak_portra_400"),
        ("velvia", "fuji_velvia_50"),
        ("classic_chrome", "fuji_classic_chrome"),
        ("pro_400h", "fuji_pro_400h"),
        ("alpes", "paisaje_alpes_hd"),
        ("teal_orange", "teal_orange_blockbuster"),
        ("hora_dorada", "hora_dorada_cine"),
        ("tri_x", "tri_x_400_callejero"),
        ("hp5", "ilford_hp5_suave"),
        ("sepia", "bn_sepia_archivo"),
        ("monochrom", "leica_monochrom_crisp"),
        ("lomo", "cross_process_lomo"),
        ("mediterraneo", "verano_mediterraneo"),
    ):
        assert resolve_preset_id(alias) == expected
        assert detect_preset_from_filename(f"DSC01234_{expected}.jpg") == expected
    assert detect_preset_from_filename("DSC01234_kodak_portra_400__mate.jpg") == "kodak_portra_400__mate"

    # Local NLU resolves newly added studio filters & subvariants cleanly
    base_state = {"active_preset": "none", "preset_intensity": 1.0, "ev": 0.0}
    assert parse_natural_language_fallback("pon Kodak Portra 400 al 80%", base_state)["preset"] == "kodak_portra_400"
    assert parse_natural_language_fallback("pon Kodak Portra 400 mate", base_state)["preset"] == "kodak_portra_400__mate"
    assert parse_natural_language_fallback("aplica filtro Velvia", base_state)["preset"] == "fuji_velvia_50"
    assert parse_natural_language_fallback("pon Tri-X callejero", base_state)["preset"] == "tri_x_400_callejero"
    assert parse_natural_language_fallback("efecto sepia clásico", base_state)["preset"] == "bn_sepia_archivo"
    assert parse_natural_language_fallback("pon hora dorada", base_state)["preset"] == "hora_dorada_cine"

    # Every master + subvariant renders pure float32 [0,1] and maps cleanly to slider values
    y = np.linspace(0.08, 0.92, 48, dtype=np.float32)[:, None]
    x = np.linspace(0.08, 0.92, 64, dtype=np.float32)[None, :]
    sample = np.stack([np.broadcast_to(x, (48, 64)), np.broadcast_to(y, (48, 64)), 1.0 - 0.5 * (x + y)], axis=-1).astype(np.float32)

    for pid in curated_all:
        out = apply_preset(sample, pid, intensity=1.0, iso=200)
        assert out.shape == sample.shape
        assert out.dtype == np.float32
        assert 0.0 <= float(out.min()) <= float(out.max()) <= 1.0
        assert not np.allclose(out, sample, atol=1e-2)
        sl = get_preset_slider_values(pid, intensity=1.0)
        assert "ev" in sl and "contrast" in sl and "saturation" in sl

    # Subvariants actually differ visually from their parent master
    p_std = apply_preset(sample, "kodak_portra_400", 1.0)
    p_mate = apply_preset(sample, "kodak_portra_400__mate", 1.0)
    assert float(np.abs(p_std - p_mate).mean()) > 0.004

    # B&W masters & subvariants report 0.0 saturation in slider sync
    for bw_pid in (
        "blancoynegro_platino_hd",
        "tri_x_400_callejero__contraste",
        "ilford_hp5_suave__selenio",
        "bn_clave_alta_estudio",
        "bn_sepia_archivo",
        "leica_monochrom_crisp",
    ):
        assert get_preset_slider_values(bw_pid, intensity=1.0)["saturation"] == 0.0

    # CLI `presets` and `presets --variants` print categorized catalog
    assert cli_main(["presets"]) == 0
    cli_out = capsys.readouterr().out
    assert "Analógico & Película" in cli_out
    assert "kodak_portra_400" in cli_out
    assert "kodak_portra_400__mate" in cli_out

    assert cli_main(["presets", "--variants"]) == 0
    cli_var_out = capsys.readouterr().out
    assert "cinestill_800t__halacion" in cli_var_out
    assert "leica_monochrom_crisp__selenio" in cli_var_out


def test_ai_preset_intelligence_best_guided_alter_and_suggest():
    """Verifies RAG prompting, apply-best, user-guided selection, preset alteration, and zero-edit suggestions."""
    night_state = {
        "active_preset": "none",
        "preset_intensity": 1.0,
        "ev": 0.0,
        "shadows": 0.0,
        "highlights": 0.0,
        "wb_temp": 0.0,
        "denoise": 0.0,
        "sharpen": 0.0,
        "clarity": 0.0,
        "dehaze": 0.0,
        "vibrance": 0.0,
        "straighten_angle": 0.0,
        "brightness": 1.0,
        "contrast": 1.0,
        "saturation": 1.0,
        "iso": 3200,
        "scene_type": "Escena Nocturna / Neones Urbanos",
        "recommended_preset": "electric_chroma_hd",
        "analysis": {
            "mean_luma": 0.18,
            "shadow_ratio": 0.55,
            "highlight_ratio": 0.04,
            "warmth": -0.02,
            "mean_saturation": 0.28,
            "dynamic_range": 0.65,
            "iso": 3200,
            "scene_type": "Escena Nocturna / Neones Urbanos",
            "recommended_preset": "electric_chroma_hd",
            "alternative_preset": "cinestill_800t",
        },
    }

    # 1. RAG system prompt stays compact (< 25 lines of presets) while injecting relevant query subvariants
    prompt = build_system_prompt(night_state, user_message="algo analógico cálido y mate para retrato")
    assert "kodak_portra_400__mate" in prompt
    assert "suggested_presets" in prompt
    assert "top_photo_presets" in prompt

    # 2. Apply best preset automatically for this photo + return runner-up suggestions
    res_best = parse_natural_language_fallback("Aplica el mejor preset para esta foto", night_state)
    assert res_best["preset"] == "electric_chroma_hd"
    assert len(res_best["suggested_presets"]) >= 2
    assert res_best["preset"] not in res_best["suggested_presets"]

    # 3. User-guided mood/style/subvariant selection across 144+ presets
    res_guided = parse_natural_language_fallback(
        "Pon algo analógico cálido y mate para retrato", night_state
    )
    assert res_guided["preset"] in ("kodak_portra_400__mate", "fuji_pro_400h__mate", "kodachrome_64__mate")
    assert len(res_guided["suggested_presets"]) >= 2

    res_cine = parse_natural_language_fallback(
        "Pon CineStill con halación", night_state
    )
    assert res_cine["preset"] == "cinestill_800t__halacion"

    # 4. Alter active preset: switch to subvariant OR tweak sliders & save as custom
    active_portra = dict(night_state, active_preset="kodak_portra_400")
    res_subvar = parse_natural_language_fallback("Cambia a una subvariante más suave de este preset", active_portra)
    assert res_subvar["preset"] == "kodak_portra_400__suave"

    res_alter = parse_natural_language_fallback(
        "Altera Kodak Portra 400: más contraste, menos saturación y guárdalo como Mi Portra",
        night_state,
    )
    assert res_alter["preset"] == "kodak_portra_400"
    assert res_alter["adjustments"]["contrast"] > 1.0
    assert res_alter["adjustments"]["saturation"] < 1.0
    assert res_alter["save_preset_as"] == "Mi Portra"

    # 5. Pure suggestion request -> ZERO destructive edits + ranked existing suggestions
    res_sugg = parse_natural_language_fallback("Sugiéreme presets en blanco y negro para esta foto", night_state)
    assert res_sugg["preset"] is None
    assert res_sugg["adjustments"] == {}
    assert len(res_sugg["suggested_presets"]) >= 3
    assert all(PRESET_DEFINITIONS[p]["category"] == "Blanco y Negro" for p in res_sugg["suggested_presets"])

    # 6. normalize_agent_response validates suggested_presets from LLM output cleanly
    norm = normalize_agent_response(
        {
            "reply": "Te sugiero estos filtros.",
            "action": "update",
            "preset": None,
            "suggested_presets": ["cinestill_800t__halacion", "invalid_fake_preset", "neon_tokyo_cyber"],
        },
        "Sugiéreme filtros nocturnos",
        night_state,
    )
    assert "cinestill_800t__halacion" in norm["suggested_presets"]
    assert "neon_tokyo_cyber" in norm["suggested_presets"]
    assert "invalid_fake_preset" not in norm["suggested_presets"]


def test_upgraded_auto_straighten_horizons_verticals_keystoning_and_noise():
    """Verifies upgraded LSD+Hough+coherence+keystoning auto-straighten across diverse scenes."""
    # 1. Steep tilted horizontal lines (-6.5° CW -> expect +6.5° CCW)
    base_h = np.full((400, 600, 3), 0.16, dtype=np.float32)
    for y in (85, 175, 265, 330):
        base_h[y : y + 5, 40:560, :] = 0.88
    tilted_h = rotate_and_crop_float(base_h, angle_deg=-6.5, crop_box_norm=(0.10, 0.10, 0.90, 0.90))
    res_h = detect_straighten_angle_detailed(tilted_h)
    assert abs(res_h["angle"] - 6.5) < 0.35
    assert res_h["axis"] == "horizontal"
    assert res_h["confidence"] >= 0.70
    assert len(res_h["reference_lines"]) >= 1

    # 2. Single soft blurred ocean/sky horizon (+3.2° CCW tilt -> expect -3.2° CW)
    sea = np.zeros((400, 600, 3), dtype=np.float32)
    sea[:200, :, :] = [0.65, 0.78, 0.92]
    sea[200:, :, :] = [0.15, 0.25, 0.38]
    sea = cv2.GaussianBlur(sea, (7, 7), 1.5)
    tilted_sea = rotate_and_crop_float(sea, angle_deg=3.2, crop_box_norm=(0.08, 0.08, 0.92, 0.92))
    res_sea = detect_straighten_angle_detailed(tilted_sea)
    assert abs(res_sea["angle"] - (-3.2)) < 0.45
    assert res_sea["axis"] == "horizontal"

    # 3. Vertical architectural columns (-5.5° CW -> expect +5.5° CCW)
    base_v = np.full((400, 600, 3), 0.18, dtype=np.float32)
    for x in (110, 220, 340, 470):
        base_v[30:370, x : x + 8, :] = 0.88
    tilted_v = rotate_and_crop_float(base_v, angle_deg=-5.5, crop_box_norm=(0.10, 0.10, 0.90, 0.90))
    res_v = detect_straighten_angle_detailed(tilted_v)
    assert abs(res_v["angle"] - 5.5) < 0.35
    assert res_v["axis"] == "vertical"
    # Verify leveling by detected angle restores 0.0°
    leveled_v = rotate_and_crop_float(tilted_v, angle_deg=res_v["angle"])
    assert abs(detect_horizon_angle(leveled_v)) < 0.35

    # 4. Architectural keystoning (+6° left walls, -2° right walls -> true roll = +2.0°)
    ks = np.full((500, 700, 3), 0.18, dtype=np.float32)
    for cx, dev in ((80, 6.0), (140, 6.0), (200, 6.0), (500, -2.0), (560, -2.0), (620, -2.0)):
        dx = -200.0 * np.tan(np.radians(dev))
        cv2.line(ks, (int(round(cx - dx)), 50), (int(round(cx + dx)), 450), (0.85, 0.85, 0.85), 6, cv2.LINE_AA)
    res_ks = detect_straighten_angle_detailed(ks, axis_mode="vertical")
    assert abs(res_ks["angle"] - 2.0) < 0.40
    assert res_ks["axis"] == "vertical"

    # 5. Combined H+V grid (-3.8° -> expect +3.8° with axis == 'both')
    grid = np.full((450, 600, 3), 0.16, dtype=np.float32)
    for y in (100, 225, 350):
        grid[y : y + 5, 60:540] = 0.85
    for x in (120, 300, 480):
        grid[60:390, x : x + 5] = 0.85
    tilted_grid = rotate_and_crop_float(grid, angle_deg=-3.8, crop_box_norm=(0.08, 0.08, 0.92, 0.92))
    res_grid = detect_straighten_angle_detailed(tilted_grid)
    assert abs(res_grid["angle"] - 3.8) < 0.35
    assert res_grid["axis"] == "both"

    # 6. Pure random noise -> rejected cleanly with 0.0° and axis='none'
    rng = np.random.default_rng(123)
    noise = rng.uniform(0.2, 0.8, (300, 450, 3)).astype(np.float32)
    res_noise = detect_straighten_angle_detailed(noise)
    assert res_noise["angle"] == 0.0
    assert res_noise["axis"] == "none"


def test_reference_line_straighten_math_model_and_undo(tmp_path):
    """Verifies exact horizontal/vertical/auto reference-line angle calculation & ImageModel integration."""
    # Horizontal: downward left->right slope (+4.0° CCW fix), direction-invariant
    a_h1, ax1 = compute_angle_from_reference_line((100, 200), (300, 214), axis="horizontal")
    a_h2, ax2 = compute_angle_from_reference_line((300, 214), (100, 200), axis="horizontal")
    assert ax1 == ax2 == "horizontal"
    assert abs(a_h1 - 4.0) < 0.08
    assert abs(a_h2 - 4.0) < 0.08

    # Vertical: pillar leaning CW (top right of bottom -> +4.0° CCW fix), direction-invariant
    a_v1, axv1 = compute_angle_from_reference_line((200, 100), (186, 300), axis="vertical")
    a_v2, axv2 = compute_angle_from_reference_line((186, 300), (200, 100), axis="vertical")
    assert axv1 == axv2 == "vertical"
    assert abs(a_v1 - 4.0) < 0.08
    assert abs(a_v2 - 4.0) < 0.08

    # Auto axis chooses horizontal vs vertical automatically
    _, ax_auto_h = compute_angle_from_reference_line((50, 100), (250, 108), axis="auto")
    _, ax_auto_v = compute_angle_from_reference_line((150, 40), (144, 240), axis="auto")
    assert ax_auto_h == "horizontal"
    assert ax_auto_v == "vertical"

    # Tiny line (<4 px) is safely ignored
    assert compute_angle_from_reference_line((10, 10), (11, 11), axis="horizontal")[0] == 0.0

    # ImageModel cumulative line straightening + Undo/Redo + reset
    img_path = tmp_path / "line_st.png"
    Image.new("RGB", (320, 220), (80, 110, 140)).save(str(img_path))
    model = ImageModel()
    assert model.load_image(str(img_path))

    ang1, ax_res = model.straighten_by_reference_line((50, 100), (250, 114), axis="horizontal")
    assert ax_res == "horizontal"
    assert abs(ang1 - 4.0) < 0.10
    assert abs(model.straighten_angle - ang1) < 1e-4

    # Second cumulative refinement via vertical axis (-1.5° CW)
    ang2, ax_res2 = model.straighten_by_reference_line((150, 20), (155.24, 220), axis="vertical")
    assert ax_res2 == "vertical"
    assert abs(ang2 - (ang1 - 1.5)) < 0.15

    # Undo returns to ang1, redo returns to ang2, reset returns to 0.0
    assert model.undo()
    assert abs(model.straighten_angle - ang1) < 1e-4
    assert model.redo()
    assert abs(model.straighten_angle - ang2) < 1e-4
    assert model.reset_straighten() == 0.0
    assert model.straighten_angle == 0.0


def test_gui_straighten_tools_categorized_filters_and_unified_menus(qtbot, tmp_path):
    """End-to-end GUI test for unified 6-domain menus, categorized filters, and H/V straighten tools."""
    # Create a tilted scene with clear horizon bars
    base = np.full((360, 540, 3), 0.18, dtype=np.float32)
    for y in (90, 180, 270):
        base[y : y + 5, 40:500, :] = 0.88
    tilted = rotate_and_crop_float(base, angle_deg=-3.5, crop_box_norm=(0.08, 0.08, 0.92, 0.92))
    img_path = tmp_path / "tilted_gui.png"
    Image.fromarray((tilted * 255).astype(np.uint8)).save(str(img_path))

    win = ImageEditorApp()
    qtbot.addWidget(win)
    win.resize(1280, 820)
    win.show()

    try:
        # 1. Verify unified 6-domain MenuBar
        menu_titles = [a.text().replace("&", "") for a in win.menuBar().actions()]
        assert menu_titles == ["Archivo", "Edición", "Geometría", "Filtros", "IA", "Vista"]

        # Verify Filtros menu mirrors all 7 studio categories (unescaping Qt '&&' literal ampersand)
        filter_sub_titles = [
            a.menu().title().replace("&&", "&")
            for a in win._filters_menu.actions()
            if a.menu() is not None
        ]
        assert len(filter_sub_titles) >= 7
        assert any("Analógico & Película" in t for t in filter_sub_titles)
        assert any("Blanco y Negro" in t for t in filter_sub_titles)

        tab = win.create_editor_tab(str(img_path))
        assert tab is not None
        assert not win.straighten_toolbar.isVisible()

        # 2. Verify PresetGalleryDock curated shortlist, recents, favorites, inline subvariants & search
        assert win.preset_dock.category_combo.currentData() == "CURATED"
        # Curated shortlist is compact (< 25 items, not all 145!)
        assert 10 <= win.preset_dock.list_widget.count() <= 24

        win.preset_dock.set_category_filter("Blanco y Negro")
        bw_ids = [
            win.preset_dock.list_widget.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(win.preset_dock.list_widget.count())
        ]
        assert "tri_x_400_callejero" in bw_ids
        assert "bn_sepia_archivo" in bw_ids
        assert "leica_monochrom_crisp" in bw_ids
        assert "kodak_portra_400" not in bw_ids

        # Search finds both master and subvariants across all 144+ presets
        win.preset_dock.set_category_filter("CURATED")
        win.preset_dock.search_input.setText("Portra")
        found_search = [
            win.preset_dock.list_widget.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(win.preset_dock.list_widget.count())
        ]
        assert "kodak_portra_400" in found_search
        assert "kodak_portra_400__mate" in found_search
        win.preset_dock.search_input.clear()

        # Applying filter from top-level Filtros menu syncs model, sliders, dock, recents & inline subvariants!
        win._apply_preset_from_menu("kodak_portra_400")
        assert tab.model.active_preset == "kodak_portra_400"
        assert win.preset_dock.current_preset_id == "kodak_portra_400"
        assert win.sl_ev.value() == int(round(get_preset_slider_values("kodak_portra_400")["ev"] * 100))
        assert "kodak_portra_400" in win.preset_prefs.get_recents()
        assert win.preset_dock.recents_frame.isVisible()
        assert win.preset_dock.variants_frame.isVisible()
        assert len(win.preset_dock._variant_buttons) == 4

        # Clicking an inline subvariant pill switches to Portra Mate immediately
        win.preset_dock._variant_buttons[-1].click()
        assert tab.model.active_preset == "kodak_portra_400__mate"
        assert "kodak_portra_400__mate" in win.preset_prefs.get_recents()

        # Star favorite & verify Favorites view
        win.preset_dock.toggle_current_favorite()
        assert win.preset_prefs.is_favorite("kodak_portra_400__mate")
        win.preset_dock.set_category_filter("FAVORITES")
        fav_ids = [
            win.preset_dock.list_widget.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(win.preset_dock.list_widget.count())
        ]
        assert "kodak_portra_400__mate" in fav_ids
        win.preset_dock.set_category_filter("CURATED")

        # 2b. Verify Visual Preset Browser Dialog (all 144+ presets, tags, live preview & family strip)
        browser = PresetBrowserDialog(
            base_rgb_float=tab.model.get_base_float_rgb(),
            iso=tab.model.iso,
            analysis=tab.model.analyze_current_image(),
            active_preset=tab.model.active_preset,
            active_intensity=tab.model.preset_intensity,
            prefs_store=win.preset_prefs,
            parent=win,
        )
        qtbot.addWidget(browser)
        browser.show()
        assert browser.grid_list.count() >= 140
        # Filter by tag 'mate'
        browser._tag_buttons["mate"].click()
        assert 5 <= browser.grid_list.count() < 100
        browser._tag_buttons["mate"].click()  # uncheck
        # Preview a preset via browser
        previewed = []
        browser.preset_previewed.connect(lambda pid, inten: previewed.append((pid, inten)))
        browser._select_and_preview("cinestill_800t__halacion")
        assert previewed and previewed[-1][0] == "cinestill_800t__halacion"
        assert len(browser._variant_buttons) == 4
        browser.close()

        # 2c. Verify AI Chat suggestion chips appear and apply in 1 click without modifying photo first
        from unittest.mock import patch

        prev_preset = tab.model.active_preset
        with patch("src.ui.assistant_dock.query_qwen_agent") as mock_ai:
            mock_ai.return_value = {
                "reply": "Te sugiero probar estas 3 opciones en blanco y negro.",
                "action": "update",
                "preset": None,
                "preset_intensity": None,
                "adjustments": {},
                "geometry": {"auto_straighten": False, "crop_aspect": None, "crop_box": None, "rotate_90": 0, "flip": None},
                "save_preset_as": None,
                "suggested_presets": ["tri_x_400_callejero", "ilford_hp5_suave__selenio", "leica_monochrom_crisp"],
            }
            win.assistant_dock.send_chat_message("Sugiéreme blanco y negro", run_sync=True)
            assert tab.model.active_preset == prev_preset  # zero destructive edits!
            assert win.assistant_dock.ai_suggestions_frame.isVisible()
            assert len(win.assistant_dock._suggestion_buttons) == 3
            # 1-click on AI suggestion chip applies the suggested preset!
            win.assistant_dock._suggestion_buttons[0].click()
            assert tab.model.active_preset == "tri_x_400_callejero"

        # 3. Verify BatchRevealDialog category filtering matches same categories
        bdlg = BatchRevealDialog(initial_dir=str(tmp_path), parent=win)
        qtbot.addWidget(bdlg)
        idx_bw = bdlg.preset_cat_combo.findData("Blanco y Negro")
        assert idx_bw > 0
        bdlg.preset_cat_combo.setCurrentIndex(idx_bw)
        visible_batch_ids = [
            bdlg.preset_list.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(bdlg.preset_list.count())
            if not bdlg.preset_list.item(i).isHidden()
        ]
        assert "auto" in visible_batch_ids
        assert "tri_x_400_callejero" in visible_batch_ids
        assert "kodak_portra_400" not in visible_batch_ids

        # 4. Verify collapsible right-panel sections toggle cleanly
        assert win.sec_tone_container.isVisible()
        win.btn_sec_tone.setChecked(False)
        assert not win.sec_tone_container.isVisible()
        win.btn_sec_tone.setChecked(True)
        assert win.sec_tone_container.isVisible()

        # 5. Verify upgraded Auto-Straighten flashes detected lines & levels image
        win.trigger_auto_straighten("auto")
        assert abs(tab.model.straighten_angle - 3.5) < 0.5
        assert len(tab.canvas._detected_straighten_lines) >= 1
        assert not tab.canvas.grab().isNull()

        # Reset straighten back to 0.0°
        win.reset_straighten_angle()
        assert tab.model.straighten_angle == 0.0
        assert "0.0°" in win.lbl_st_angle.text()

        # 6. Verify Straighten Toolbar + interactive Horizontal & Vertical reference-line canvas drag
        win.activate_straighten_axis_tool("STRAIGHTEN_H")
        assert win.straighten_toolbar.isVisible()
        assert tab.canvas.mode == "STRAIGHTEN_H"
        assert tab.canvas.is_straighten_mode is True
        tab.canvas.grab()  # populates img_draw_rect

        # Simulate dragging a horizontal reference line sloping downward (+4° CCW correction)
        p1_w = tab.canvas.map_from_image(QPointF(80.0, 140.0))
        p2_w = tab.canvas.map_from_image(QPointF(380.0, 161.0))
        press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            p1_w,
            p1_w,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        move = QMouseEvent(
            QEvent.Type.MouseMove,
            p2_w,
            p2_w,
            Qt.MouseButton.NoButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        release = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            p2_w,
            p2_w,
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        tab.canvas.mousePressEvent(press)
        tab.canvas.mouseMoveEvent(move)
        # Render live horizontal alignment line + angle badge while dragging
        assert not tab.canvas.grab().isNull()
        tab.canvas.mouseReleaseEvent(release)
        assert 3.0 <= tab.model.straighten_angle <= 5.0

        # Switch to Vertical axis tool and verify fine nudge + vertical drag
        win.activate_straighten_axis_tool("STRAIGHTEN_V")
        assert tab.canvas.mode == "STRAIGHTEN_V"
        ang_before_nudge = tab.model.straighten_angle
        win.nudge_straighten(-0.5)
        assert abs(tab.model.straighten_angle - round(ang_before_nudge - 0.5, 2)) < 0.02

        # Guide selection stays synchronized across Menu, Crop Bar, Straighten Bar, and Right Sidebar
        win.set_composition_guide_mode("grid")
        assert win.crop_guide_combo.currentData() == "grid"
        assert win.straighten_guide_combo.currentData() == "grid"
        assert win.straighten_bar_guide_combo.currentData() == "grid"
        assert win._guide_menu_actions["grid"].isChecked()

        win.set_show_center_guides(False)
        assert not win.chk_straighten_bar_center.isChecked()
        assert not win._menu_center_guides_act.isChecked()
        win.set_show_center_guides(True)
        assert win.chk_straighten_bar_center.isChecked()
        assert win._menu_center_guides_act.isChecked()

        # Mutual exclusion: activating CROP closes straighten toolbar cleanly
        win.toggle_crop(True)
        assert win.crop_toolbar.isVisible()
        assert not win.straighten_toolbar.isVisible()
        win.toggle_crop(False)

        # Pressing Esc exits straighten mode cleanly
        win.activate_straighten_axis_tool("STRAIGHTEN_AUTO")
        assert win.straighten_toolbar.isVisible()
        esc_ev = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        tab.canvas.keyPressEvent(esc_ev)
        assert not win.straighten_toolbar.isVisible()
        assert tab.canvas.mode == "SELECT_SHAPE"
    finally:
        win.folder_dock.shutdown()
        win.close()


def test_crop_after_straighten_has_zero_shift_on_preview_export_versions_and_undo(tmp_path):
    """
    Regression test: cropping after straightening (or with 0° straighten) must match the
    exact framed pixels on screen with zero upward/leftward shift across preview, full-res
    export, saved non-destructive versions (.bie_versions.json), and Undo/Redo.
    """
    from PyQt6.QtCore import QRectF
    from PyQt6.QtWidgets import QApplication
    from src.ui.main_window import ImageEditorApp

    app = QApplication.instance() or QApplication([])

    # 2400x1600 gradient image: R encodes exact vertical position (0..255), G encodes horizontal position (0..255)
    H, W = 1600, 2400
    yy = np.linspace(0, 255, H, dtype=np.float32)[:, None]
    xx = np.linspace(0, 255, W, dtype=np.float32)[None, :]
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    arr[..., 0] = np.round(yy).astype(np.uint8)
    arr[..., 1] = np.round(xx).astype(np.uint8)
    arr[..., 2] = 64
    src_path = tmp_path / "gradient_scene.png"
    Image.fromarray(arr).save(src_path)

    win = ImageEditorApp()
    try:
        win.resize(1280, 800)
        win.show()
        tab = win.create_editor_tab(str(src_path))
        assert tab is not None
        app.processEvents()

        # Straighten by +5.0° first (shrinks displayed height significantly via inscribed crop)
        tab.set_reveal_params(straighten_angle=5.0)
        tab.commit_slider_change("Enderezar +5.0°")
        app.processEvents()

        # Measure exact expected center (x, y) inside the lower-half crop box on the displayed image
        box = (0.18, 0.48, 0.82, 0.94)
        disp_before = np.asarray(tab.model.display_image.convert("RGB"), dtype=np.float32)
        dh, dw = disp_before.shape[:2]
        expected_slice = disp_before[
            int(round(box[1] * dh)) : int(round(box[3] * dh)),
            int(round(box[0] * dw)) : int(round(box[2] * dw)),
        ]
        exp_y = float(expected_slice[..., 0].mean()) / 255.0
        exp_x = float(expected_slice[..., 1].mean()) / 255.0

        # Enter CROP mode, position the exact box, and confirm crop
        win.toggle_crop(True)
        tab.canvas.grab()
        tab.canvas.set_crop_norm_rect(QRectF(box[0], box[1], box[2] - box[0], box[3] - box[1]))
        tab.canvas.grab()
        win.apply_crop_current_tab()
        app.processEvents()

        # Straighten was baked into _geo_ops before crop -> slider resets cleanly to 0.0° (no double rotation)
        assert abs(tab.model.straighten_angle) < 1e-3
        assert win.sl_straighten.value() == 0
        ops = [op["op"] for op in tab.model._geo_ops]
        assert ops == ["straighten", "crop"]

        # 1. Preview after crop matches expected framed pixels with < 0.002 drift (< 3px on 1600px)
        disp_after = np.asarray(tab.model.display_image.convert("RGB"), dtype=np.float32)
        got_disp_y = float(disp_after[..., 0].mean()) / 255.0
        got_disp_x = float(disp_after[..., 1].mean()) / 255.0
        assert abs(got_disp_y - exp_y) < 0.002
        assert abs(got_disp_x - exp_x) < 0.002

        # 2. Full-resolution native export matches expected framed pixels with < 0.002 drift
        out_png = tmp_path / "exported_fullres.png"
        assert tab.save_image(str(out_png))
        saved_arr = np.asarray(Image.open(out_png).convert("RGB"), dtype=np.float32)
        assert saved_arr.shape[1] > disp_after.shape[1]  # True full-resolution export
        got_save_y = float(saved_arr[..., 0].mean()) / 255.0
        got_save_x = float(saved_arr[..., 1].mean()) / 255.0
        assert abs(got_save_y - exp_y) < 0.002
        assert abs(got_save_x - exp_x) < 0.002

        # 3. Non-destructive saved version (.bie_versions.json) preserves straighten + crop order identically
        ver = win.save_current_photo_version("Enderezada y Recortada")
        assert ver is not None
        assert "+5.0°" in ver["summary"]
        assert "Recorte" in ver["summary"]

        # 4. Undo restores pre-crop unbaked image & +5.0° straighten angle cleanly
        win.undo_action()
        app.processEvents()
        assert abs(tab.model.straighten_angle - 5.0) < 1e-3
        assert win.sl_straighten.value() == 500
        assert tab.model._geo_ops == []

        # 5. Reloading the saved version reproduces the exact same straightened+cropped framing
        assert win.load_photo_version(ver)
        app.processEvents()
        reloaded = np.asarray(tab.model.display_image.convert("RGB"), dtype=np.float32)
        assert abs(float(reloaded[..., 0].mean()) / 255.0 - exp_y) < 0.002
        assert abs(float(reloaded[..., 1].mean()) / 255.0 - exp_x) < 0.002
    finally:
        win.folder_dock.shutdown()
        win.close()


def test_multiformat_export_15_formats_true_16bit_batch_and_auto_version_on_export(tmp_path):
    """
    Verifies:
    1. All supported studio export formats (JPEG HD, PNG 8/16-bit, WebP lossy/lossless,
       AVIF, TIFF 8/16-bit, JP2, PDF, BMP, TGA, QOI, GIF, ICO) write valid non-empty files,
       and `tiff16` / `png16` produce genuine `uint16` output directly from float32.
    2. `ExportOptionsDialog` synchronizes extensions, quality controls, and version names.
    3. Every GUI export via `export_image_to_path` automatically persists a reloadable
       non-destructive version entry in `.bie_versions.json` with `exported_to` & format metadata.
    4. Headless batch (`develop_session`) supports `--format` (e.g. `webp`, `avif`).
    """
    from PyQt6.QtWidgets import QApplication
    from src.processing.batch_developer import develop_session
    from src.processing.export_formats import EXPORT_FORMATS, ensure_extension_for_format
    from src.ui.export_dialog import ExportOptionsDialog
    from src.ui.main_window import ImageEditorApp

    app = QApplication.instance() or QApplication([])

    # Build a smooth test photo
    arr = np.zeros((240, 360, 3), dtype=np.uint8)
    arr[..., 0] = np.linspace(20, 230, 360, dtype=np.uint8)[None, :]
    arr[..., 1] = np.linspace(30, 220, 240, dtype=np.uint8)[:, None]
    arr[..., 2] = 110
    src_path = tmp_path / "studio_sample.png"
    Image.fromarray(arr).save(src_path)

    # 1. Test EVERY registered studio format through ImageModel.save_image()
    model = ImageModel()
    assert model.load_image(str(src_path))
    model.set_preset("kodak_portra_400__mate", intensity=0.85, push_history=True)

    tested_keys = set()
    for fmt in EXPORT_FORMATS:
        fk = fmt["key"]
        out_p = tmp_path / f"export_{fk}{fmt['ext']}"
        assert model.save_image(str(out_p), format_key=fk, jpeg_quality=fmt["default_quality"]), f"Failed format {fk}"
        assert out_p.exists() and out_p.stat().st_size > 120, f"Empty output for {fk}"
        tested_keys.add(fk)

        # Verify true 16-bit depth directly from float32 for tiff16 & png16
        if fk in ("tiff16", "png16"):
            read_16 = cv2.imread(str(out_p), cv2.IMREAD_UNCHANGED)
            assert read_16 is not None
            assert read_16.dtype == np.uint16
            assert read_16.shape[:2] == (240, 360)

    for required in ("jpeg", "png", "png16", "webp", "webp_lossless", "avif", "tiff", "tiff16", "jp2", "pdf", "bmp", "tga", "qoi", "gif", "ico"):
        assert required in tested_keys

    # 2. Verify ExportOptionsDialog behavior (format switch updates extension, quality state & version name)
    dlg = ExportOptionsDialog(
        suggested_path=str(tmp_path / "studio_sample_editada.jpg"),
        initial_format="jpeg",
        auto_save_version=True,
        has_source_file=True,
        preset_label="Kodak Portra 400 · Mate & Grano",
        next_version_num=1,
    )
    assert dlg.auto_save_version is True
    assert dlg.selected_format_key == "jpeg"
    assert dlg.selected_path.endswith(".jpg")
    assert dlg.quality_slider.isEnabled()

    avif_idx = dlg.format_combo.findData("avif")
    assert avif_idx >= 0
    dlg.format_combo.setCurrentIndex(avif_idx)
    assert dlg.selected_path.endswith(".avif")
    assert "AVIF" in dlg.version_name

    tiff16_idx = dlg.format_combo.findData("tiff16")
    assert tiff16_idx >= 0
    dlg.format_combo.setCurrentIndex(tiff16_idx)
    assert dlg.selected_path.endswith(".tif")
    assert not dlg.quality_slider.isEnabled()
    assert dlg.quality_val_lbl.text() == "Sin pérdida"
    assert ensure_extension_for_format(str(tmp_path / "sin_ext"), "webp").endswith(".webp")
    dlg.close()

    # 3. Verify GUI auto-saves a reloadable non-destructive version on EVERY export
    win = ImageEditorApp()
    try:
        win.show()
        assert win.open_folder(str(tmp_path)) >= 1
        tab = win._folder_session_tab
        assert tab is not None
        assert win.open_folder_photo(str(src_path))
        app.processEvents()

        # Quick-export submenu is wired into Guardar menu
        assert "export_fmt_avif" in win.actions
        assert "export_fmt_tiff16" in win.actions
        assert "export_fmt_webp" in win.actions
        assert "export_fmt_pdf" in win.actions

        # Export #1: AVIF with Electric Chroma HD + crop
        tab.apply_preset("electric_chroma_hd", intensity=0.9, push_history=True)
        tab.crop_normalized((0.1, 0.1, 0.9, 0.9))
        out_avif = tmp_path / "exports" / "shot_v1.avif"
        assert win.export_image_to_path(
            tab,
            str(out_avif),
            show_completion_popup=False,
            format_key="avif",
            quality=88,
        )
        assert out_avif.exists() and out_avif.stat().st_size > 200
        versions_1 = win.version_store.list_versions(str(src_path))
        assert len(versions_1) == 1
        assert versions_1[0]["exported_to"] == "shot_v1.avif"
        assert versions_1[0]["export_format"] == "AVIF"
        assert win.versions_list.count() == 1
        assert win.versions_list.item(0).text().startswith("💾")

        # Export #2: WebP Lossless with B&N Platino (different edit!) -> automatically saves a 2nd version
        tab.apply_edit_recipe(
            {"active_preset": "blancoynegro_platino_hd", "preset_intensity": 1.0, "geo_ops": []},
            include_geometry=True,
            reset_base=True,
        )
        out_webp = tmp_path / "exports" / "shot_v2.webp"
        assert win.export_image_to_path(
            tab,
            str(out_webp),
            show_completion_popup=False,
            format_key="webp_lossless",
        )
        assert out_webp.exists() and out_webp.stat().st_size > 200
        versions_2 = win.version_store.list_versions(str(src_path))
        assert len(versions_2) == 2
        assert versions_2[1]["exported_to"] == "shot_v2.webp"
        assert versions_2[1]["export_format"] == "WebP Lossless"
        assert win.versions_list.count() == 2

        # Clicking Version #1 restores the exact AVIF export's preset + crop cleanly
        assert win.load_photo_version(versions_2[0])
        assert tab.model.active_preset == "electric_chroma_hd"
        assert tab.model.original_image.size != (360, 240)
    finally:
        win.folder_dock.shutdown()
        win.close()

    # 4. Verify CLI/Batch engine outputs chosen format (e.g. webp)
    batch_out = tmp_path / "batch_webp"
    res = develop_session(
        inputs=[str(src_path)],
        out_dir=str(batch_out),
        presets=["kodak_portra_400"],
        session_layout=False,
        include_tal_cual=False,
        include_insta_1x1=False,
        include_contact_sheet=False,
        output_format="webp",
        workers=1,
    )
    assert len(res) == 1 and res[0]["status"] == "OK"
    saved_batch = res[0]["saved"]
    assert len(saved_batch) == 1 and saved_batch[0].endswith(".webp")
    assert os.path.exists(saved_batch[0]) and os.path.getsize(saved_batch[0]) > 200


def test_floating_character_mascot_drag_chat_toggle_and_session_interaction(tmp_path):
    """
    Verifies the floating Lumen character companion:
    1. Starts visible in the bottom-right corner with the floating chat card collapsed.
    2. Clicking the floating character toggles the floating chat card open/closed and
       anchors it cleanly beside/above the character without clipping.
    3. Dragging the character moves it anywhere inside the window (following resize),
       and double-clicking resets it back to the bottom-right corner.
    4. Sending session commands through the floating chat (straighten, preset, reveal)
       modifies the active photo and flashes happy mascot mood.
    """
    from unittest.mock import patch
    from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
    from PyQt6.QtGui import QMouseEvent
    from PyQt6.QtWidgets import QApplication
    from src.ui.main_window import ImageEditorApp

    app = QApplication.instance() or QApplication([])
    sample = tmp_path / "floating_session.png"
    arr = np.full((300, 420, 3), 120, dtype=np.uint8)
    Image.fromarray(arr).save(sample)

    win = ImageEditorApp()
    try:
        win.resize(1280, 800)
        win.show()
        tab = win.create_editor_tab(str(sample))
        assert tab is not None
        app.processEvents()

        m = win.assistant_mascot
        d = win.assistant_dock

        # 1. Floating character starts in bottom-right corner; chat overlay starts collapsed
        assert m.isVisible() is True
        assert d.isVisible() is False
        assert m.x() > win.width() - 160
        assert m.y() > win.height() - 180
        assert not m.grab().isNull()

        # 2. Clicking the character (press + release <= 5px) opens the floating chat card
        center_local = QPointF(m.width() * 0.5, m.height() * 0.5)
        m.mousePressEvent(
            QMouseEvent(QEvent.Type.MouseButtonPress, center_local, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        )
        m.mouseReleaseEvent(
            QMouseEvent(QEvent.Type.MouseButtonRelease, center_local, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        )
        app.processEvents()
        assert d.isVisible() is True
        assert m.chat_open is True
        assert d.x() >= 0 and d.y() >= 0
        assert d.x() + d.width() <= win.width()
        assert d.y() + d.height() <= win.height()

        # 3. Dragging the character moves it smoothly to the left side and anchors the chat card right
        start_g = QPointF(m.mapToGlobal(QPoint(m.width() // 2, m.height() // 2)))
        drag_delta_f = QPointF(-650.0, -320.0)
        m.mousePressEvent(
            QMouseEvent(QEvent.Type.MouseButtonPress, center_local, start_g, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        )
        m.mouseMoveEvent(
            QMouseEvent(QEvent.Type.MouseMove, center_local + drag_delta_f, start_g + drag_delta_f, Qt.MouseButton.NoButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        )
        m.mouseReleaseEvent(
            QMouseEvent(QEvent.Type.MouseButtonRelease, center_local + drag_delta_f, start_g + drag_delta_f, Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
        )
        app.processEvents()
        assert m.user_positioned is True
        assert m.x() < win.width() * 0.5

        # 4. Preselected options appear as Next-Message Suggestion pills and adapt contextually after edits
        initial_chips = [b.text() for b in d._quick_chip_buttons]
        assert any("Auto-revelar" in t for t in initial_chips)
        assert any("Enderezar" in t for t in initial_chips)
        assert any("Encuadre 1:1" in t for t in initial_chips)

        mocked_cmd = {
            "reply": "He enderezado el horizonte y aplicado Kodachrome 64.",
            "action": "update",
            "preset": "kodachrome_64",
            "preset_intensity": 0.9,
            "adjustments": {"ev": 0.25},
            "geometry": {"auto_straighten": False, "crop_aspect": None, "crop_box": None, "rotate_90": 0, "flip": None},
            "save_preset_as": None,
            "suggested_presets": ["kodak_portra_400"],
        }
        with patch("src.ui.assistant_dock.query_qwen_agent", return_value=mocked_cmd):
            d.send_chat_message("Revela con Kodachrome 64 y sube un poco la exposición", run_sync=True)
        app.processEvents()
        assert tab.model.active_preset == "kodachrome_64"
        assert abs(tab.model.ev - 0.25) < 1e-3
        assert m.mood == "happy"

        followup_chips = [b.text() for b in d._quick_chip_buttons]
        assert any("Más suave" in t for t in followup_chips)
        assert any("Ajustar luz" in t for t in followup_chips)

        # 5. Double-clicking resets the character back to the bottom-right corner
        m.mouseDoubleClickEvent(
            QMouseEvent(QEvent.Type.MouseButtonDblClick, center_local, Qt.MouseButton.LeftButton, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        )
        app.processEvents()
        assert m.user_positioned is False
        assert m.x() > win.width() - 160
        assert m.y() > win.height() - 180
    finally:
        win.folder_dock.shutdown()
        win.close()
