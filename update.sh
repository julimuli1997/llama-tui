#!/bin/sh
# Update / reinstall llama-tui on macOS and Linux.
#
#   ./update.sh          # from a checkout: pull (ff-only) + reinstall
#   curl -fsSL <raw update.sh url> | sh   # updates the installed copy
#
# Settings (~/.config/llama-tui) are never touched. A working tree with
# local changes is reinstalled as-is instead of being pulled over; an
# installed copy with local changes is refused.
set -eu

DATA_DIR="${LLAMA_TUI_HOME:-$HOME/.local/share/llama-tui}"

say() { printf '%s\n' "$*"; }

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)

pull_ff() {
    # $1 = repo dir
    if ! git -C "$1" pull --ff-only; then
        say "error: update failed in $1 (diverged or unreachable?)"
        say "resolve manually, then rerun ./update.sh"
        exit 1
    fi
}

dirty() { [ -n "$(git -C "$1" status --porcelain 2>/dev/null)" ]; }

# --- resolve the source tree -------------------------------------------------
if [ -f "$HERE/pyproject.toml" ] && grep -q 'name = "llama-tui"' "$HERE/pyproject.toml" 2>/dev/null; then
    SRC="$HERE"
    if [ -d "$HERE/.git" ] && command -v git >/dev/null 2>&1; then
        if dirty "$HERE"; then
            say "note: $HERE has local changes — reinstalling the working tree, not pulling"
        else
            say "checking for updates in $HERE"
            pull_ff "$HERE"
        fi
    fi
elif [ -d "$DATA_DIR/.git" ]; then
    SRC="$DATA_DIR"
    if dirty "$DATA_DIR"; then
        say "error: $DATA_DIR has local changes — refusing to pull over them"
        say "inspect with: git -C $DATA_DIR status"
        exit 1
    fi
    say "checking for updates in $DATA_DIR"
    pull_ff "$DATA_DIR"
else
    say "error: no llama-tui checkout or installed copy found"
    say "install first with:"
    say "    curl -fsSL https://raw.githubusercontent.com/julimuli1997/llama-tui/main/install.sh | sh"
    exit 1
fi

if [ -d "$SRC/.git" ] && command -v git >/dev/null 2>&1; then
    say "updating to $(git -C "$SRC" rev-parse --short HEAD 2>/dev/null || echo unknown)"
fi

# --- reinstall via install.sh (venv, package, launcher) -----------------------
if [ -f "$SRC/install.sh" ]; then
    exec "$SRC/install.sh"
elif [ -f "$HERE/install.sh" ]; then
    exec "$HERE/install.sh"
else
    say "error: install.sh not found next to the source tree — rerun the installer:"
    say "    curl -fsSL https://raw.githubusercontent.com/julimuli1997/llama-tui/main/install.sh | sh"
    exit 1
fi
