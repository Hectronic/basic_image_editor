#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Use existing project venv (or create it if missing)
if [ ! -f "$SCRIPT_DIR/venv/bin/python3" ]; then
    echo "Creating virtual environment in $SCRIPT_DIR/venv..."
    rm -rf "$SCRIPT_DIR/venv"
    python3 -m venv "$SCRIPT_DIR/venv"
    "$SCRIPT_DIR/venv/bin/pip" install -r "$SCRIPT_DIR/requirements.txt"
fi

PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}" exec "$SCRIPT_DIR/venv/bin/python3" "$SCRIPT_DIR/main.py" "$@"
