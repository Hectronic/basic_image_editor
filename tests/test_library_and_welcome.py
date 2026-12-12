import numpy as np
from PIL import Image

from src.processing.library_store import PhotoLibraryStore
from src.ui.main_window import ImageEditorApp
from src.ui.start_page import StartPageWidget


def _make_photo(path, color=(120, 140, 160)):
    arr = np.full((120, 160, 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path)


def test_library_store_recents_routes_edits_favorites_and_albums(tmp_path):
    lib_path = tmp_path / "lib.json"
    p1 = tmp_path / "f1" / "foto1.png"
    p2 = tmp_path / "f2" / "foto2.png"
    p1.parent.mkdir()
    p2.parent.mkdir()
    _make_photo(p1)
    _make_photo(p2)

    store = PhotoLibraryStore(str(lib_path))
    store.record_recent_file(str(p1))
    store.record_recent_file(str(p2))
    assert store.get_recent_files()[0] == str(p2.resolve())

    store.record_recent_folder(str(p1.parent), photo_count=12)
    folders = store.get_recent_folders()
    assert len(folders) == 1
    assert folders[0]["path"] == str(p1.parent.resolve())
    assert folders[0]["photo_count"] == 12

    # Save & restore per-path edits
    assert store.save_photo_edit(str(p1), {"active_preset": "none", "ev": 0.0}) is False  # trivial ignored
    assert store.save_photo_edit(
        str(p1),
        {"active_preset": "kodachrome_64", "preset_intensity": 0.85, "ev": 0.4, "clarity": 0.3},
    ) is True
    assert store.has_photo_edit(str(p1)) is True

    # Favorites
    assert store.toggle_favorite(str(p1)) is True
    assert store.is_favorite(str(p1)) is True

    # Albums
    alb = store.create_album("Viaje India", initial_photos=[str(p1)])
    store.add_photo_to_album(alb["id"], str(p2))
    store.rename_album(alb["id"], "Kali Puja")

    # Reload from disk
    reloaded = PhotoLibraryStore(str(lib_path))
    assert reloaded.is_favorite(str(p1)) is True
    assert reloaded.get_photo_recipe(str(p1))["active_preset"] == "kodachrome_64"
    albums = reloaded.list_albums()
    assert len(albums) == 1
    assert albums[0]["name"] == "Kali Puja"
    assert len(albums[0]["photos"]) == 2

    reloaded.remove_photo_from_album(alb["id"], str(p2))
    assert len(reloaded.get_album(alb["id"])["photos"]) == 1
    assert reloaded.delete_album(alb["id"]) is True
    assert reloaded.list_albums() == []


def test_gui_welcome_remembers_photos_routes_edits_favorites_and_albums(qtbot, tmp_path):
    session_dir = tmp_path / "sesion_kali"
    session_dir.mkdir()
    photo_a = session_dir / "DSC0001.png"
    photo_b = session_dir / "DSC0002.png"
    _make_photo(photo_a, (180, 40, 40))
    _make_photo(photo_b, (40, 90, 180))

    win = ImageEditorApp()
    qtbot.addWidget(win)

    # 1. Open photo A, apply preset & EV, favorite it, add to album
    tab_a = win.create_editor_tab(str(photo_a))
    tab_a.model.set_preset("fuji_velvia_50", intensity=0.85, push_history=True)
    tab_a.model.set_reveal_params(ev=0.45, clarity=0.35)
    tab_a.model.push_state("Ajuste rojo")
    win.update_history_ui(tab_a)

    win.toggle_current_favorite()
    assert win.actions["toggle_favorite"].isChecked() is True

    alb = win.library_store.create_album("Favoritas Kali", initial_photos=[str(photo_a)])
    assert alb["name"] == "Favoritas Kali"

    # Close tab A -> edits remain remembered by path
    idx_a = win.tabs.indexOf(tab_a)
    win.close_tab(idx_a)

    # 2. Open folder -> recorded in recent_folders
    count = win.open_folder(str(session_dir), open_first=False)
    assert count == 2
    assert any(f["path"] == str(session_dir.resolve()) for f in win.library_store.get_recent_folders())

    # 3. Re-open photo A -> edits are automatically restored!
    tab_a2 = win.create_editor_tab(str(photo_a))
    assert tab_a2.model.active_preset == "fuji_velvia_50"
    assert abs(tab_a2.model.ev - 0.45) < 1e-3
    assert abs(tab_a2.model.clarity - 0.35) < 1e-3

    # 4. Welcome StartPageWidget displays recent photos, recent routes, favorites, and albums
    start_page = win.tabs.widget(0)
    assert isinstance(start_page, StartPageWidget)
    start_page.refresh_library()
    assert start_page.recent_list.count() >= 1
    assert start_page.recent_folders_list.count() >= 1
    assert start_page.favorites_list.count() == 1
    assert start_page.albums_list.count() == 1
    assert start_page.album_photos_list.count() == 1
