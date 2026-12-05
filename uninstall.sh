#!/bin/sh
# Uninstall llama-tui on macOS and Linux.
#
#   ./uninstall.sh           # remove app + venv, keep settings
#   ./uninstall.sh --purge   # also delete the settings folder
set -eu

DATA_DIR="${LLAMA_TUI_HOME:-$HOME/.local/share/llama-tui}"
BIN_DIR="${LLAMA_TUI_BIN:-$HOME/.local/bin}"
CONFIG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/llama-tui"

# symlink created by install.sh
if [ -L "$BIN_DIR/llama-tui" ]; then
    rm -f "$BIN_DIR/llama-tui"
    echo "removed $BIN_DIR/llama-tui"
fi

# venv + source copy created by install.sh
if [ -d "$DATA_DIR" ]; then
    rm -rf "$DATA_DIR"
    echo "removed $DATA_DIR"
fi

# pipx / plain pip copies (best effort, silent)
if command -v pipx >/dev/null 2>&1; then
    pipx uninstall llama-tui >/dev/null 2>&1 || true
fi
if python3 -m pip show llama-tui >/dev/null 2>&1; then
    echo "note: a pip copy exists in some python env — remove with:"
    echo "      python3 -m pip uninstall llama-tui"
fi

# settings
if [ "${1:-}" = "--purge" ]; then
    if [ -d "$CONFIG_DIR" ]; then
        rm -rf "$CONFIG_DIR"
        echo "removed settings: $CONFIG_DIR"
    fi
elif [ -d "$CONFIG_DIR" ]; then
    echo "settings kept at $CONFIG_DIR (rerun with --purge to delete)"
fi

echo "uninstalled"