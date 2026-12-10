#!/bin/sh
# llama-tui installer for macOS and Linux.
#
#   ./install.sh                              # from a checkout
#   curl -fsSL <raw install.sh url> | sh     # clones and installs
#
# Installs into ~/.local/share/llama-tui (override: LLAMA_TUI_HOME) and links
# `llama-tui` into ~/.local/bin (override: LLAMA_TUI_BIN).
set -eu

REPO_URL="https://github.com/julimuli1997/llama-tui.git"
DATA_DIR="${LLAMA_TUI_HOME:-$HOME/.local/share/llama-tui}"
BIN_DIR="${LLAMA_TUI_BIN:-$HOME/.local/bin}"

say() { printf '%s\n' "$*"; }

# --- python 3.9+ -----------------------------------------------------------
PYTHON=""
for cand in python3 python3.13 python3.12 python3.11 python3.10 python3.9; do
    if command -v "$cand" >/dev/null 2>&1; then
        PYTHON="$cand"
        break
    fi
done
if [ -z "$PYTHON" ]; then
    say "error: python3 not found — install Python 3.9+ first"
    exit 1
fi
if ! "$PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)'; then
    say "error: $PYTHON is older than 3.9"
    exit 1
fi

# --- sources: this checkout, else clone/update a copy -----------------------
HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -f "$HERE/pyproject.toml" ]; then
    SRC="$HERE"
elif [ -d "$DATA_DIR/.git" ]; then
    say "updating $DATA_DIR"
    git -C "$DATA_DIR" pull --ff-only
    SRC="$DATA_DIR"
else
    say "cloning $REPO_URL into $DATA_DIR"
    mkdir -p "$(dirname "$DATA_DIR")"
    git clone --depth 1 "$REPO_URL" "$DATA_DIR"
    SRC="$DATA_DIR"
fi

# --- venv + package ----------------------------------------------------------
if [ ! -x "$DATA_DIR/.venv/bin/python" ]; then
    "$PYTHON" -m venv "$DATA_DIR/.venv"
fi
# Drop stale setuptools artifacts so pip cannot reuse out-of-date copies
# from build/lib (possible after a pull touches source + build together).
rm -rf "$SRC/build"
"$DATA_DIR/.venv/bin/python" -m pip install --quiet --upgrade "$SRC"

# --- launcher on PATH ---------------------------------------------------------
mkdir -p "$BIN_DIR"
ln -sf "$DATA_DIR/.venv/bin/llama-tui" "$BIN_DIR/llama-tui"
say "installed: $BIN_DIR/llama-tui"

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) say "note: $BIN_DIR is not on PATH — add to your shell profile:"
       say "    export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac
say "run: llama-tui [backend_url]"