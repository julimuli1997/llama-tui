# llama-tui

Terminal UI for managing a remote llama.cpp router (`llama serve` in router
mode), styled after the opencode TUI. This is for downloads, config, and
keeping the backend healthy. The **agent** tab can also drive the OpenCode
harness as a local sidecar (see below) — chatting itself still runs in
OpenCode, not here.

Backend: `https://your-host.tailnet.ts.net` (llama serve, router mode,
models.ini presets). Management over SSH (`user@your-host.tailnet.ts.net`).

## Install

Python 3.9+ on every platform. Windows also needs the OpenSSH client — bundled
with Windows 10+, enable it under Settings → System → Optional features. All
remote management (`wget`, `pkill`, `setsid`) runs on the Linux server, so your
local OS only runs the TUI itself.

**Windows** — download `llama-tui.exe` from the repo's Releases page and
double-click it, or build it yourself:

```powershell
.\build_exe.ps1    # needs Python 3.9+; output: dist\llama-tui.exe
```

**macOS / Linux** — from a checkout:

```sh
./install.sh
```

Installs into `~/.local/share/llama-tui` and links `llama-tui` into
`~/.local/bin` (override with `LLAMA_TUI_HOME` / `LLAMA_TUI_BIN`).

With pipx (needs git credentials for this private repo):

```sh
pipx install git+https://github.com/julimuli1997/llama-tui.git
```

Or plain pip from a clone — macOS, Linux and Windows alike:

```sh
git clone https://github.com/julimuli1997/llama-tui.git
cd llama-tui
python3 -m venv .venv
.venv/bin/python -m pip install .
```

On Windows use `py -m venv .venv` and
`.venv\Scripts\python -m pip install .`, then run `.venv\Scripts\llama-tui`
or activate the venv first.

## Update / reinstall

```sh
./update.sh
```

Re-running `./install.sh` also reinstalls, but from a checkout it never
fetches new code — it reinstalls the working tree as-is. `update.sh` pulls
first (fast-forward only, and only when the tree is clean; with local
changes it reinstalls them instead of pulling over them), then reinstalls.
Run standalone, it updates the installed copy in
`~/.local/share/llama-tui`. Settings in `~/.config/llama-tui` are preserved
either way.

## Uninstall

macOS / Linux:

```sh
./uninstall.sh           # app + venv, settings kept
./uninstall.sh --purge   # also delete ~/.config/llama-tui
```

Windows:

```powershell
.\uninstall.ps1          # pip/pipx copies, settings kept
.\uninstall.ps1 -Purge   # also delete the settings folder
```

The single-file `llama-tui.exe` install is just one file — delete it and
nothing else is left.

## Run

Installed:

```sh
llama-tui                       # backend from settings.json
llama-tui https://other-host    # another backend URL
```

Without installing, straight from a clone (macOS/Linux):

```sh
~/llama-tui/llama-tui
```

Optional alias in `~/.zshrc`:

```sh
alias llama-tui='~/llama-tui/llama-tui'
```

## What it does

**status tab** — live model table from the router (`/models` + `/models/sse`):
state (unloaded/loading/loaded), context size, source. Highlight a model to
see its preset and launch args, then **Load** / **Unload** it, jump to **Test**
or **Config**. **Disk** scans the server for `.gguf` files that are not in
`models.ini` (useful after a download, or to clean up a bad one): add a preset
or delete the file. A machine panel shows disk, GPUs, and whether the router is
running. Logs are filterable, with follow/auto-refresh toggles. Ctrl+R / F5
refreshes everything.

**download tab** — pre-filled with the most-downloaded GGUF repos on
HuggingFace. Search others, choose sort order and result count, filter quants
(Q4/Q5/Q6/Q8/mmproj), pick a repo to list its `.gguf` files with sizes, pick
one, press Download. Search results are filtered to llama.cpp-compatible chat
GGUF repos; diffusion, video and audio repos are hidden (the status line shows
how many were skipped). `mmproj` files stay in the install tab.
Multi-part models (`00001-of-00002`) download all shards automatically.
Existing files prompt to resume / overwrite / keep, and a second writer for the
same destination is refused. Runs `wget -c` on the remote box into the models
dir, shows progress, speed, ETA, and is cancelable. After a finished download
the app offers to create a models.ini preset (and prefills the config tab).

**install tab** — same compatible-repo filter; attach extras to a preset:
- pick a model → a features panel lists what it has (model file, mmproj,
  chat template, draft model) with on-server sizes, what's missing, and
  related files already on disk
- search HuggingFace (prefilled with a guess from the model name), pick a
  repo, pick a file (quants, mmproj, templates, drafts)
- **Install** downloads it, then asks how to wire it into models.ini:
  mmproj → `mmproj`, `.jinja` → `chat-template-file`, other `.gguf` → replace
  model (quant swap) or draft model. Then Save + Restart to apply.

**config tab** — edits `~/models/models.ini` on the remote box:
- section dropdown (`[*]` global + per-model, with model filename)
- filter settings, pick a flag from the known llama.cpp list, then pick from
  known values (on/off, KV cache types, ctx presets, split modes, sampling,
  reasoning, speculative decoding…) instead of typing everything
- add/remove keys, duplicate/delete sections, add sections from a server
  `.gguf` browser or a typed path
- recipe presets can be **previewed and toggled per setting** before applying
- **Save** writes via SSH after making a timestamped `.bak-tui-*` backup on
  the remote box; **Save + Restart** does both in one step
- **Sync OpenCode** adds every configured preset to your local
  `~/.config/opencode/opencode.jsonc` provider (see below)
- **Reload** re-reads the file

**OpenCode sync** — with auto-sync on (the default), every successful
**Save** adds any missing `models.ini` presets to the `models` map of the
OpenCode provider in `opencode.jsonc`. Existing model entries are left alone,
so custom names, limits and variants survive. The first sync creates the
provider if it does not exist, using the OpenAI-compatible package and the
configured backend URL (`…/v1`). Sync is additive only: removing a preset from
`models.ini` does not remove it from OpenCode. Use the **Sync OpenCode**
button (or `ctrl+p` → “Sync models to OpenCode”) to run it manually. Settings
lets you override the config path and provider ID, or turn auto-sync off.
Comments in the JSONC file are preserved, and a
`opencode.jsonc.bak-llama-tui-*` backup is written before each change.

**Restart button** (sidebar) — kills and relaunches `llama serve`.
Required for models.ini changes to take effect (no hot-reload in llama.cpp
yet). **Warning: this drops every active inference session, including
opencode agents currently using the backend.** Asks for confirmation first.

**test tab** — one-shot streaming prompt against a chosen model to
sanity-check settings (shows elapsed time and tok/s). Select max tokens and
temperature, stop mid-stream, or clear the result. Not a chat.

**agent tab** — the OpenCode harness, embedded as a sidecar. **Connect**
attaches to, in order: the URL in settings (`opencode_server_url`), the
shared OpenCode background service (`opencode service status`), or a freshly
spawned `opencode serve` on a loopback port with a generated password
(terminated when llama-tui exits). Pick a session or press **New** to start
one in the workspace dir (agent + model apply to new sessions), type a
prompt, and watch streamed text and tool calls. Permission requests from
the harness pop up in a modal: `o` allow once, `r`/esc reject, or the
**Allow always** button. **Interrupt** stops the current run. The harness executes tools
(file edits, shell) **on this machine** in the workspace dir; inference goes
through your OpenCode providers — usually the llama.cpp backend synced
above, so model tool-calling quality still decides how well this works.
Settings: `opencode_server_url` (empty = auto) and `opencode_dir` (empty =
current dir). Only the `opencode` CLI must exist locally (`~/.opencode/bin`
is also probed); a configured non-loopback server URL needs
`OPENCODE_SERVER_PASSWORD` in the environment (sent only over https or
loopback). On Windows the spawned-serve path needs a real `opencode.exe`
in `PATH` — `.cmd` shims cannot be spawned, so use the shared service or
a configured URL there.

## Themes

All 33 OpenCode TUI palettes are embedded (dark + light variants) in
`llama_themes.py`: opencode, catppuccin, dracula, gruvbox, tokyonight, nord,
rosepine, everforest, monokai, github, solarized, one-dark, kanagawa, matrix,
ayu, cobalt2, flexoki, material, vesper and more.

Pick a theme with **Settings → appearance**, the sidebar **Theme** button,
`ctrl+p` → “Change theme”, or by editing `~/.config/llama-tui/settings.json`
(`theme`, `theme_mode`).

## Responsive layout

The UI adapts down to small terminals:

- sidebar auto-hides below 104 columns
- toolbars stack and tables split vertically as the window narrows
- detail panel folds away and controls switch to one-line compact mode at
  very small sizes
- every tab scrolls; resizing mid-session is safe

## Command palette / keys

Press `ctrl+p` for every action (save, reload, theme, restart, refresh, help)
without hunting for a button. Press `?` for the key list.

| Key | Action |
|---|---|
| Ctrl+P | command palette |
| Ctrl+R / F5 | refresh everything |
| Ctrl+B | show/hide sidebar |
| Ctrl+, | settings (backend, token, SSH, paths, theme) |
| ? | help |
| 1–6 | status / download / install / config / test / agent |
| Ctrl+Q | quit |

## Files

| Path | Purpose |
|---|---|
| `~/llama-tui/llama_tui/` | the app package (app, screens, config editor, downloads, sync, agent sidecar) |
| `~/llama-tui/llama_themes.py` | OpenCode palettes |
| `~/llama-tui/llama-tui` | launcher (no install) |
| `pyproject.toml` | packaging + `llama-tui` console command |
| `install.sh` | macOS/Linux installer |
| `update.sh` | pull (ff-only) + reinstall, settings preserved |
| `uninstall.sh` | macOS/Linux uninstaller |
| `build_exe.ps1` | Windows `llama-tui.exe` build |
| `uninstall.ps1` | Windows uninstaller |
| `~/.config/llama-tui/settings.json` | backend URL/token, ssh user/host/port, paths, opencode sync + agent server/dir, theme, test defaults |
| `~/.config/opencode/opencode.jsonc` | local provider models synced by **Save** / **Sync OpenCode** |
| `~/llama-tui/smoke_test.py` | headless parser, theme, resize, picker tests |
| `~/llama-tui/live_test.py` | read-only test against the real backend + ssh |

Remote side effects:
- `~/models/models.ini` (only on explicit Save, with backup)
- `~/models/*.gguf` and `~/models/templates/*.jinja` (only on explicit Download/Install, or explicit Delete from Disk)
- `/tmp/llamatui-wget-*.log`, `/tmp/llamatui-wget-*.pid`, `/tmp/llamatui-cm-*` (ssh control socket)

Local side effects:
- `~/.config/opencode/opencode.jsonc` (only on Save with auto-sync on, or
  **Sync OpenCode**; backup written first)
- agent tab: a spawned `opencode serve` process (loopback only, killed on
  exit) and harness sessions/tool actions in the chosen workspace dir

## Tests

```sh
~/llama-tui/.venv/bin/python ~/llama-tui/smoke_test.py  # parser, opencode sync, themes, resize, boot
~/llama-tui/.venv/bin/python ~/llama-tui/live_test.py   # read-only, needs backend + ssh
```
