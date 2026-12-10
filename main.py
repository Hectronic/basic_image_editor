#!/usr/bin/env python3
"""
Basic Image Editor
Copyright (C) 2026 Héctor Álvarez López hectoralvarez.me

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""

import sys

_CLI_TRIGGERS = ("presets", "reveal", "plan", "redevelop-crops", "-h", "--help")


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    # Headless CLI mode (no PyQt6 import required)
    if args and args[0] in _CLI_TRIGGERS:
        from src.cli import main as cli_main

        sys.exit(cli_main(args))

    # Desktop PyQt6 GUI mode
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import Qt

    from src.ui.main_window import ImageEditorApp
    from src.utils.logger import setup_logging

    setup_logging()
    if hasattr(Qt.HighDpiScaleFactorRoundingPolicy, "PassThrough"):
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    app = QApplication([sys.argv[0], *args])

    window = ImageEditorApp()
    window.show()

    import os

    for arg in args:
        if arg.startswith("-"):
            continue
        if os.path.isdir(arg):
            window.open_folder(arg)
        elif os.path.isfile(arg):
            window.create_editor_tab(arg)

    sys.exit(app.exec())


if __name__ == "__main__":
    main()
