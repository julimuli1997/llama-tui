"""llama-tui: manage a remote llama.cpp router from the terminal."""

from __future__ import annotations

import asyncio
import os
import shlex
import time
from pathlib import Path
from typing import Any, Iterable

from textual import work
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.theme import Theme
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Input,
    Label,
    ProgressBar,
    Rule,
    Select,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)

from rich.markup import escape

from llama_themes import THEMES
from .agent import AgentMixin
from .backend import BackendMixin
from .config import (
    ENGINE_CONFIG_FIELDS,
    SERVER_FIELDS,
    active_profile,
    apply_profile,
    engine_config_for,
    merged_config,
    normalize_engine_configs,
    save_config,
    save_engine_config,
    sync_active_profile,
    unique_server_id,
)
from .config_editor import ConfigEditorMixin
from .constants import (
    HF_LIMITS,
    HF_QUANT_FILTERS,
    HF_QUICK,
    HF_SORTS,
    INST_TYPE_FILTERS,
    RECIPES,
    RECIPE_LABELS,
)
from .downloads import DownloadMixin
from .engines import AUTO_ENGINE, ENGINE_IDS, ENGINE_LABELS, ENGINES, stop_command
from .helpers import auth_headers, normalize_url, select_value, short
from .ini import IniDoc
from .opencode import OPENCODE_DEFAULT_PROVIDER
from .screens import ConfirmScreen, HelpScreen, PromptScreen
from .settings_test import SettingsTestMixin


def _ssh_control_path() -> str:
    """Per-host control socket under ~/.ssh; ssh expands %C itself.

    Kept out of /tmp: a predictable socket name there could be pre-created by
    another user and hijacked.
    """
    return "~/.ssh/llamatui-cm-%C"


class _Core:
    """Shared state, layout, actions, and SSH plumbing."""
    TITLE = "llama-tui"
    SUB_TITLE = "remote llama.cpp router manager"
    ENABLE_COMMAND_PALETTE = True

    CSS = """
    Screen {
        background: $background;
        color: $foreground;
        overflow: hidden;
    }

    /* ---- top bar ------------------------------------------------------ */
    #topbar {
        height: 2;
        background: $background;
        border-bottom: solid $oc-border-subtle;
        padding: 0 2;
        align: left middle;
    }
    #brand {
        width: auto;
        color: $foreground;
        text-style: bold;
        border-left: solid $primary;
        padding: 0 1;
        margin-right: 2;
    }
    .chip {
        width: auto;
        height: 1;
        background: $panel;
        color: $oc-muted;
        padding: 0 1;
        margin-right: 1;
    }
    #clock {
        dock: right;
        width: auto;
        background: transparent;
        color: $oc-muted;
    }

    /* ---- shell -------------------------------------------------------- */
    #body { height: 1fr; }
    #sidebar {
        width: 40;
        min-width: 26;
        background: $surface;
        border-right: solid $oc-border-subtle;
        padding: 0 2;
        scrollbar-size-vertical: 0;
    }
    #sidebar.sidebar-hidden { display: none; }
    #sidebar .section {
        height: 1;
        color: $oc-muted;
        margin-top: 0;
    }
    #sidebar Input {
        background: $background;
        margin-bottom: 1;
    }
    #backendurl, #sshhost { margin-bottom: 0; }
    #sidebar Select {
        background: $background;
        margin-bottom: 1;
    }
    #sidebar .toolbar { margin-top: 1; }
    #sidebar Button { background: transparent; padding: 0 0; }
    #sidebar Button.-primary { background: $primary; }
    #sidebar Button.-error { background: transparent; }
    #sidebar .toolbar { margin-bottom: 1; }
    #machineinfo, #sb-models, #modelsdir { color: $oc-muted; }
    #mainpane { width: 1fr; min-width: 20; background: $background; }

    /* ---- tabs --------------------------------------------------------- */
    TabbedContent { height: 1fr; background: $background; }
    Tabs {
        height: 3;
        background: $background;
        border-bottom: solid $oc-border-subtle;
        padding: 0 1;
    }
    Tab {
        height: 3;
        padding: 0 2;
        margin-right: 1;
        background: transparent;
        color: $oc-muted;
        content-align: center middle;
    }
    Tab:hover { background: $surface; color: $foreground; }
    Tab.-active {
        background: $panel;
        color: $foreground;
        text-style: bold;
    }
    TabPane {
        height: 1fr;
        padding: 1 2;
        overflow: auto;
        background: $background;
        scrollbar-size-vertical: 0;
    }
    #detailpanel, #configscroll, #testscroll, #featuresscroll { scrollbar-size-vertical: 0; }

    /* ---- generic controls -------------------------------------------- */
    .toolbar { height: 3; margin-bottom: 1; }
    .toolbar > Input { width: 1fr; min-width: 0; }
    .toolbar > Select { width: 24; min-width: 10; margin-left: 1; }
    .toolbar > Select.grow { width: 1fr; min-width: 16; }
    .toolbar > Checkbox { width: auto; margin-left: 1; }
    .toolbar > ProgressBar { width: 1fr; min-width: 8; margin: 0 1; }
    .toolbar > Button { margin-left: 1; }
    .toolbar > Button:first-child, .toolbar > Select:first-child { margin-left: 0; }
    .toolbar.btnrow > Button { width: 1fr; }
    #dlbtn, #dlcancel, #instinstall, #instcancel { width: 14; }
    #instcheck, #instguess { width: 18; }
    #test-btns > Button { width: 18; }
    #inisave, #inireload, #delsection { min-width: 12; }
    .widebtn { width: 23; }
    #btns > Button, #prompt-btns > Button, #recipe-btns > Button,
    #settings-btns > Button { min-width: 16; }
    .row { height: 3; margin-bottom: 1; }
    .row > Input { width: 1fr; min-width: 0; }
    .row > Select { width: 1fr; min-width: 0; }
    .row > Button { width: auto; min-width: 8; margin-left: 1; }

    Input {
        height: 3;
        border: solid $oc-border-subtle;
        background: $surface;
        color: $foreground;
        padding: 0 1;
    }
    Input:focus { border: solid $primary; background: $panel; }
    Select {
        height: 3;
        border: solid $oc-border-subtle;
        background: $surface;
        color: $foreground;
    }
    Select > SelectCurrent {
        height: 1;
        border: none;
        background: transparent;
        color: $foreground;
        padding: 0 1;
    }
    Select:focus { border: solid $primary; background: $panel; }
    Select:focus > SelectCurrent { background: transparent; }
    Checkbox { background: transparent; color: $oc-muted; }
    Checkbox:focus { color: $foreground; }
    Button {
        height: 3;
        min-height: 3;
        min-width: 6;
        border: solid $oc-border-subtle;
        background: transparent;
        color: $foreground;
        padding: 0 1;
        text-align: center;
        content-align: center middle;
    }
    Button:hover { background: transparent; border: solid $oc-border-active; }
    Button.-primary {
        background: $primary;
        border: solid $primary;
        color: $background;
        text-style: bold;
    }
    Button.-primary:hover { background: $primary 85%; }
    Button.-success {
        background: transparent;
        border: solid $success 45%;
        color: $success;
    }
    Button.-error {
        background: transparent;
        border: solid $error 45%;
        color: $error;
    }
    Button.-warning {
        background: transparent;
        border: solid $warning 45%;
        color: $warning;
    }
    Button:disabled { opacity: 0.45; }
    ProgressBar { height: 1; margin: 1 0; }
    ProgressBar > .bar--bar { color: $oc-border; }
    ProgressBar > .bar--complete { color: $primary; }
    TextArea {
        background: $surface;
        border: solid $oc-border-subtle;
        color: $foreground;
    }
    TextArea:focus { border: solid $primary; }
    Rule { color: $oc-border-subtle; margin: 1 0; }
    Label.section { color: $oc-muted; text-style: bold; margin-top: 1; height: 1; }

    /* ---- tables ------------------------------------------------------- */
    .tables { height: 1fr; min-height: 6; margin-bottom: 1; }
    .tablebox { width: 1fr; height: 100%; margin-right: 1; }
    DataTable {
        width: 1fr;
        height: 1fr;
        background: $background;
        border: none;
        scrollbar-size-vertical: 0;
        scrollbar-size-horizontal: 0;
    }
    DataTable > .datatable--header {
        background: $background;
        color: $oc-muted;
        text-style: bold;
    }
    DataTable > .datatable--cursor { background: $panel; color: $foreground; }
    DataTable > .datatable--hover { background: $surface; }
    DataTable:focus > .datatable--cursor { background: $primary 30%; color: $foreground; text-style: bold; }
    DataTable > .datatable--odd-row { background: $background; }
    DataTable > .datatable--even-row { background: $background; }

    /* ---- status ------------------------------------------------------- */
    #status-summary { height: auto; min-height: 1; color: $foreground; margin-bottom: 1; }
    .split { height: 1fr; min-height: 8; }
    #detailpanel {
        width: 36;
        height: 100%;
        background: $surface;
        border: none;
        padding: 1 2;
        margin-left: 1;
    }
    #model-details { height: auto; color: $oc-muted; }
    #logpanel { height: 13; min-height: 7; margin-top: 1; }
    #logpanel .toolbar { height: 3; margin-bottom: 1; }
    #logarea { height: 1fr; background: $surface; border: none; padding: 0 1; }

    /* ---- download / install ------------------------------------------ */
    #dlstatus, #inststatus { height: auto; min-height: 1; color: $oc-muted; }
    #featuresscroll {
        height: auto;
        max-height: 12;
        border: none;
        background: $surface;
        padding: 1 2;
        margin: 1 0;
    }
    #features { height: auto; }

    /* ---- config ------------------------------------------------------- */
    #configscroll { height: 1fr; }
    #rawconfigwrap { display: none; height: 1fr; }
    #configwrap.json-engine #rawconfigwrap { display: block; }
    #configwrap.json-engine #configscroll,
    #configwrap.json-engine .ini-only { display: none; }
    #configwrap.server-managed #rawconfigwrap { display: block; }
    #configwrap.server-managed #rawconfig,
    #configwrap.server-managed #configscroll,
    #configwrap.server-managed .ini-only { display: none; }
    #rawhint { height: auto; color: $oc-muted; margin: 0 0 1 0; }
    #keys { height: auto; }
    .kvrow { height: 3; margin-bottom: 1; }
    .kvrow > Label {
        width: 24;
        min-width: 12;
        height: 3;
        content-align: left middle;
        color: $oc-muted;
    }
    .kvrow > Input { width: 1fr; min-width: 0; }
    .kvrow > Button { width: 6; min-width: 6; height: 3; margin-left: 1; }
    .kvrow > Button.del { background: transparent; }
    #recipedesc { height: auto; min-height: 1; color: $oc-muted; margin: 0 0 1 0; }
    #config-section-label { color: $oc-muted; }
    .spacer { height: 1; }

    /* ---- test --------------------------------------------------------- */
    #testscroll { height: 1fr; }
    #testprompt { height: 5; background: $surface; border: none; }
    #testmeta { height: auto; min-height: 1; color: $oc-muted; margin: 1 0; }
    #testresult {
        height: auto;
        background: $surface;
        border: none;
        padding: 1 2;
        min-height: 4;
    }
    #test-btns { height: 3; }

    /* ---- agent ---------------------------------------------------------- */
    #agent-sessionbar, #agent-config { height: 4; margin-bottom: 1; }
    .agent-field { width: 1fr; min-width: 0; height: 4; margin-right: 1; }
    .agent-field:last-child { margin-right: 0; }
    .agent-field-label { height: 1; color: $oc-muted; text-style: bold; }
    .agent-field > Input, .agent-field > Select { width: 1fr; min-width: 0; }
    #agent-agent-field { width: 24; min-width: 18; }
    #agent-session-actions { width: auto; height: 4; }
    #agent-session-actions > Button { min-width: 8; margin: 1 0 0 1; }
    #agent-session-actions > Button:first-child { margin-left: 0; }
    #agent-transcript-head, #agent-prompt-head { height: 1; }
    .agent-section-title {
        width: auto; height: 1; margin-right: 2;
        color: $foreground; text-style: bold;
    }
    #agentmeta { width: 1fr; height: 1; min-height: 1; color: $oc-muted; }
    #agenthint { width: 1fr; height: 1; color: $oc-muted; content-align: right middle; }
    #agentlog {
        height: 1fr; min-height: 4;
        background: $surface; border-left: solid $oc-border-subtle;
        padding: 0 1; margin-bottom: 1;
    }
    #agentlog:focus { border-left: solid $primary; }
    #agent-btns { height: 3; }
    #agentprompt {
        width: 1fr; min-width: 0; height: 3;
        background: $surface; border: solid $oc-border-subtle;
    }
    #agentprompt:focus { border: solid $primary; }
    #agent-btns > Button { width: 14; min-width: 14; height: 3; margin-left: 1; }

    /* ---- footer / status --------------------------------------------- */
    #statusbar {
        height: 1;
        background: $background;
        color: $oc-muted;
        padding: 0 2;
    }
    Footer { height: 1; background: $surface; color: $oc-muted; }
    FooterKey { background: transparent; }
    FooterLabel { background: transparent; }
    FooterKey > .footer-key--key {
        background: transparent;
        color: $primary;
        text-style: bold;
    }
    FooterKey > .footer-key--description { color: $oc-muted; }

    /* ---- responsive --------------------------------------------------- */
    Screen.wide .tablebox > .toolbar > Button { width: 1fr; padding: 0 0; }
    Screen.narrow TabPane { padding: 0 1; }
    Screen.narrow #detailpanel { width: 22; }
    Screen.narrow Button { min-width: 5; }
    Screen.narrow #tab-status .toolbar > Button { padding: 0 0; }
    Screen.narrow .toolbar > Select { width: 18; }
    Screen.narrow .toolbar > Select.grow { width: 1fr; }
    Screen.narrow .tables { layout: vertical; }
    Screen.narrow .tables > .tablebox { height: 1fr; margin-right: 0; margin-bottom: 1; }
    Screen.narrow #logpanel { height: 10; }
    Screen.narrow .kvrow > Label { width: 14; }
    Screen.narrow #topbar .chip { display: none; }

    Screen.tiny #clock { display: none; }
    Screen.tiny Footer { display: none; }
    Screen.tiny Tab { padding: 0 1; margin-right: 0; }
    Screen.tiny TabPane { padding: 0; }
    Screen.tiny .toolbar { layout: vertical; height: auto; }
    Screen.tiny .toolbar > Input,
    Screen.tiny .toolbar > Select,
    Screen.tiny .toolbar > Checkbox,
    Screen.tiny .toolbar > Button { width: 1fr; margin-left: 0; margin-top: 1; }
    Screen.tiny #dlbtn, Screen.tiny #dlcancel, Screen.tiny #instinstall,
    Screen.tiny #instcancel, Screen.tiny #instcheck, Screen.tiny #instguess,
    Screen.tiny #test-btns > Button, Screen.tiny .widebtn { width: 1fr; }
    Screen.tiny .split { layout: vertical; }
    Screen.tiny #detailpanel { display: none; }
    Screen.tiny #logpanel { height: 8; }
    Screen.tiny #logpanel .toolbar { layout: horizontal; height: 3; }
    Screen.tiny #logpanel .toolbar > Input { width: 1fr; }
    Screen.tiny #logpanel .toolbar > Button { display: none; }
    Screen.tiny #logpanel .toolbar > Checkbox { display: none; }
    Screen.micro #logpanel { display: none; }
    Screen.micro #useconfig, Screen.micro #scanlocal { display: none; }
    Screen.micro #status-summary { display: none; }
    Screen.micro .split { min-height: 3; }
    Screen.tiny #testprompt { height: 3; }
    Screen.tiny .kvrow > Button.pick { display: none; }
    Screen.tiny .kvrow > Label { width: 11; }

    /* very small terminals: 1-line borderless controls so more fits */
    Screen.tiny Input { height: 1; border: none; background: $surface; }
    Screen.tiny Select { height: 1; border: none; background: $surface; }
    Screen.tiny Select > SelectCurrent { height: 1; border: none; }
    Screen.tiny Button { height: 1; border: none; min-height: 1; padding: 0 1; }
    Screen.tiny TextArea { border: none; }
    Screen.tiny .toolbar > Button { margin-top: 0; }

    /* Agent fields keep their labels and reading order at tiny widths. */
    Screen.tiny #agent-transcript-head, Screen.tiny #agentmeta { height: auto; }
    Screen.tiny #agent-sessionbar { layout: vertical; height: 2; }
    Screen.tiny #agent-session-field {
        layout: horizontal; width: 1fr; height: 1; margin-right: 0;
    }
    Screen.tiny #agent-session-actions { width: 1fr; height: 1; }
    Screen.tiny #agent-session-actions > Button {
        width: 1fr; min-width: 5; height: 1; margin: 0 0 0 1;
    }
    Screen.tiny #agent-session-actions > Button:first-child { margin-left: 0; }
    Screen.tiny #agent-session-actions > #agentnew { width: 16; min-width: 16; }
    Screen.tiny #agent-config { layout: vertical; height: 3; }
    Screen.tiny #agent-config > .agent-field {
        layout: horizontal; width: 1fr; min-width: 0; height: 1; margin-right: 0;
    }
    Screen.tiny #tab-agent .agent-field-label { width: 10; height: 1; }
    Screen.tiny #tab-agent .agent-field > Input,
    Screen.tiny #tab-agent .agent-field > Select {
        width: 1fr; min-width: 0; height: 1;
    }
    Screen.tiny #agenthint { display: none; }
    Screen.tiny #agent-btns { height: 2; }
    Screen.tiny #agentprompt { height: 2; border: none; }
    Screen.tiny #agent-btns > Button { width: 10; min-width: 10; height: 2; }
    Screen.tiny #tab-agent Input:focus,
    Screen.tiny #tab-agent Select:focus,
    Screen.tiny #tab-agent Button:focus,
    Screen.tiny #agentprompt:focus { border: none; background: $panel; color: $foreground; }

    Screen.tiny #tab-status .toolbar { layout: horizontal; height: 1; margin-bottom: 0; }
    Screen.tiny #tab-status .toolbar > Button { width: auto; margin-left: 1; margin-top: 0; }
    /* status action row is always horizontal */
    #tab-status .toolbar { layout: horizontal; }
    Screen.tiny .kvrow { height: 1; margin-bottom: 0; }
    Screen.tiny .kvrow > Label,
    Screen.tiny .kvrow > Input,
    Screen.tiny .kvrow > Button { height: 1; }
    Screen.tiny #status-summary { height: 1; }

    Screen.short #logpanel { height: 8; }
    Screen.short #detailpanel { height: 8; }
    Screen.short #testprompt { height: 3; }
    """

    BINDINGS = [
        Binding("ctrl+r", "refresh_all", "refresh", show=True),
        Binding("f5", "refresh_all", "refresh", show=False),
        Binding("ctrl+b", "toggle_sidebar", "sidebar", show=True),
        Binding("ctrl+comma", "settings", "settings", show=True),
        Binding("question_mark", "show_help", "help", show=True),
        Binding("ctrl+q", "quit", "quit", show=True),
        Binding("1", "tab_status", "status", show=False),
        Binding("2", "tab_download", "download", show=False),
        Binding("3", "tab_install", "install", show=False),
        Binding("4", "tab_config", "config", show=False),
        Binding("5", "tab_test", "test", show=False),
        Binding("6", "tab_agent", "agent", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.cfg = merged_config()
        self.backend_url = normalize_url(self.cfg["backend_url"])
        self.ssh_user = self.cfg["ssh_user"]
        self.ssh_host = self.cfg["ssh_host"]
        self.ssh_port = int(self.cfg.get("ssh_port", 22))
        self.ini_path = self.cfg["ini_path"]
        # An empty ini_path must never resolve to ".": the models dir stays
        # empty until the profile (or engine slot) sets a real path.
        self.models_dir = self.cfg["models_dir"] or (
            str(Path(self.ini_path).parent) if str(self.ini_path) else "")
        self.log_path = self.cfg["log_path"]
        self.router_cmd = self.cfg["router_cmd"]
        self.opencode_config = self.cfg.get("opencode_config", "")
        self.opencode_provider = self.cfg.get("opencode_provider", OPENCODE_DEFAULT_PROVIDER)
        self.opencode_auto_sync = bool(self.cfg.get("opencode_auto_sync", True))
        self.opencode_server_url = self.cfg.get("opencode_server_url", "")
        self.opencode_dir = self.cfg.get("opencode_dir", "")
        self._agent_client = None
        self._agent_proc = None
        self._agent_url = ""
        self._agent_session_id = ""
        self._agent_transcript = ""
        self._agent_stream_buf = ""
        self._agent_sessions: list[dict] = []
        self._agent_session_ids: list[str] = []
        self._agent_agents: list[dict] = []
        self._agent_models: list[dict] = []
        self._agent_perm_queue = None
        self.configured_engine = str(self.cfg.get("engine") or AUTO_ENGINE)
        if self.configured_engine not in ENGINE_IDS:
            self.configured_engine = AUTO_ENGINE
        self.engine_id = (self.configured_engine
                          if self.configured_engine in ENGINE_IDS else "llama")
        self.ini = IniDoc()
        self.ini_text = ""
        self.backend_up = False
        self.ssh_ok = False
        self._models: list[dict] = []
        self._selected_model_id = ""
        self._log_raw = ""
        self._hf_repos: list[dict] = []
        self._hf_files: list[dict] = []
        self._hf_repo = ""
        self._inst_repos: list[dict] = []
        self._inst_files: list[dict] = []
        self._inst_repo = ""
        self._features_text = ""
        self._active_downloads: dict[str, dict] = {}
        self._download_cancelled: set[str] = set()
        self._test_cancel: asyncio.Event | None = None
        self._test_done = True
        self._test_text = ""
        self._test_usage: dict = {}
        self._closing = False
        self._sse_running = False
        self._rendering = False
        self._rendered_section = ""
        self._dirty = False
        self._sidebar_hidden_by_user = False
        self._log_timer = None
        self._last_models_refresh = 0.0
        self.active_server = self.cfg.get("active_server", "")
        self._session = 0
        self._loading_server_select = False
        self._last_status = "ready"
        self._register_themes()
        self._apply_theme()
        self._apply_engine_config(self.engine_id)

    # ---------------- theme ----------------

    def _register_themes(self) -> None:
        def color(value: str, fallback: str) -> str:
            return value if isinstance(value, str) and value.startswith("#") else fallback
        for name, modes in THEMES.items():
            for mode, colors in modes.items():
                theme_name = f"oc-{name}" + ("" if mode == "dark" else "-light")
                dark = mode == "dark"
                bg = color(colors["background"], "#0a0a0a" if dark else "#ffffff")
                surface = color(colors["surface"], "#141414" if dark else "#fafafa")
                panel = color(colors["panel"], "#1e1e1e" if dark else "#f5f5f5")
                self.register_theme(Theme(
                    theme_name,
                    primary=color(colors["primary"], "#fab283"),
                    secondary=color(colors["secondary"], "#5c9cf5"),
                    accent=color(colors["accent"], "#9d7cd8"),
                    warning=color(colors["warning"], "#f5a742"),
                    error=color(colors["error"], "#e06c75"),
                    success=color(colors["success"], "#7fd88f"),
                    foreground=color(colors["foreground"], "#eeeeee" if dark else "#1a1a1a"),
                    background=bg,
                    surface=surface,
                    panel=panel,
                    dark=dark,
                    variables={
                        "oc-muted": colors["muted"],
                        "oc-border": colors["border"],
                        "oc-border-active": colors["border_active"],
                        "oc-border-subtle": colors["border_subtle"],
                        "oc-info": colors["info"],
                        "oc-added": colors["diff_added"],
                        "oc-removed": colors["diff_removed"],
                    },
                ))

    def _apply_theme(self) -> None:
        base = self.cfg.get("theme", "opencode")
        if base not in THEMES:
            base = "opencode"
        mode = self.cfg.get("theme_mode", "dark")
        name = f"oc-{base}" + ("" if mode == "dark" else "-light")
        if name not in self.available_themes:
            name = f"oc-{base}"
        self.theme = name

    # ---------------- config persistence ----------------

    def _sync_from_cfg(self) -> None:
        self.backend_url = normalize_url(self.cfg["backend_url"])
        self.ssh_user = self.cfg["ssh_user"]
        self.ssh_host = self.cfg["ssh_host"]
        self.ssh_port = int(self.cfg.get("ssh_port", 22))
        self.ini_path = self.cfg["ini_path"]
        self.models_dir = self.cfg["models_dir"] or (
            str(Path(self.ini_path).parent) if str(self.ini_path) else "")
        self.log_path = self.cfg["log_path"]
        self.router_cmd = self.cfg["router_cmd"]
        self.opencode_config = self.cfg.get("opencode_config", "")
        self.opencode_provider = self.cfg.get("opencode_provider", OPENCODE_DEFAULT_PROVIDER)
        self.opencode_auto_sync = bool(self.cfg.get("opencode_auto_sync", True))
        self.opencode_server_url = self.cfg.get("opencode_server_url", "")
        self.opencode_dir = self.cfg.get("opencode_dir", "")
        self.active_server = self.cfg.get("active_server", "")
        self.configured_engine = str(self.cfg.get("engine") or AUTO_ENGINE)
        if self.configured_engine not in ENGINE_IDS:
            self.configured_engine = AUTO_ENGINE
        if self.configured_engine in ENGINE_IDS:
            self.engine_id = self.configured_engine
        else:
            # AUTO: never reuse the previous profile's detected engine, or the
            # config loaded below would come from the wrong slot.
            self.engine_id = "llama"
        self._apply_engine_config(self.engine_id)

    def _apply_engine_config(self, engine_id: str | None = None) -> bool:
        """Load the four per-engine path/command fields.

        Returns True when ini_path changed, so the caller can reload the editor.
        """
        engine_id = engine_id or self.engine_id
        values = engine_config_for(self.cfg, engine_id)
        old_ini = str(getattr(self, "ini_path", "") or "")
        new_ini = str(values.get("ini_path", "") or "")
        self.ini_path = new_ini
        models_dir = str(values.get("models_dir", "") or "")
        if not models_dir and new_ini:
            models_dir = str(Path(new_ini).parent)
        if not models_dir:
            models_dir = str((active_profile(self.cfg) or {}).get("models_dir") or "")
        self.models_dir = models_dir
        self.log_path = str(values.get("log_path", "") or "")
        self.router_cmd = str(values.get("router_cmd", "") or "")
        return old_ini != new_ini

    def is_ini_engine(self) -> bool:
        return ENGINES.get(self.engine_id, ENGINES["llama"]).uses_ini

    def engine_label(self) -> str:
        return ENGINE_LABELS.get(self.engine_id, self.engine_id)

    def _persist(self) -> None:
        live = {field: str(getattr(self, field, "") or "")
                for field in ENGINE_CONFIG_FIELDS}
        self.cfg.update(
            backend_url=self.backend_url,
            ssh_host=self.ssh_host,
            ssh_user=self.ssh_user,
            ssh_port=self.ssh_port,
            ini_path=self.ini_path,
            models_dir=self.models_dir,
            log_path=self.log_path,
            router_cmd=self.router_cmd,
            opencode_config=self.opencode_config,
            opencode_provider=self.opencode_provider,
            opencode_auto_sync=self.opencode_auto_sync,
            opencode_server_url=self.opencode_server_url,
            opencode_dir=self.opencode_dir,
            engine=self.configured_engine,
            active_server=self.active_server,
        )
        # Capture the live values into this engine's slot only; other engines
        # keep whatever the profile already stored for them.
        save_engine_config(self.cfg, self.engine_id, live)
        sync_active_profile(self.cfg)
        if not save_config(self.cfg):
            self.notify("settings could not be saved", severity="warning")

    # ---------------- server profiles ----------------

    def _refresh_server_select(self) -> None:
        try:
            select = self.query_one("#serverselect", Select)
        except Exception:
            return
        profiles = [p for p in self.cfg.get("servers") or [] if isinstance(p, dict)]
        options = [(str(p.get("name") or p.get("id", "")), str(p.get("id", "")))
                   for p in profiles]
        self._loading_server_select = True
        try:
            select.set_options(options)
            active = str(self.active_server or "")
            if not active and options:
                active = options[0][1]
            if active in {value for _label, value in options}:
                select.value = active
            else:
                select.clear()
        except Exception:
            pass
        finally:
            self._loading_server_select = False

    def _sync_sidebar_inputs(self) -> None:
        try:
            self.query_one("#backendurl", Input).value = self.backend_url
            self.query_one("#sshuser", Input).value = self.ssh_user
            self.query_one("#sshhost", Input).value = self.ssh_host
        except Exception:
            pass

    def _reset_backend_state(self, reason: str = "") -> None:
        """Forget every trace of the previous server; engines keep running."""
        self._session += 1
        self._models = []
        self._selected_model_id = ""
        self._log_raw = ""
        self._dirty = False
        self.ini = IniDoc()
        self.ini_text = ""
        try:
            table = self.query_one("#models-table", DataTable)
            table.clear(columns=False)
            table.add_row("(none)", "-", "-", "-")
        except Exception:
            pass
        for wid in ("#testmodel", "#sectionselect", "#instmodel"):
            try:
                select = self.query_one(wid, Select)
                select.set_options([("(none)", "")])
                select.clear()
            except Exception:
                pass
        self._render_logs()
        self._update_chips()
        self._update_model_actions()
        self._apply_engine_ui()
        if reason:
            self._set_status(reason)

    def switch_server(self, server_id: str) -> None:
        server_id = str(server_id or "")
        if not server_id or server_id == self.active_server:
            return
        sync_active_profile(self.cfg)
        if not apply_profile(self.cfg, server_id):
            return
        self._sync_from_cfg()
        profile = active_profile(self.cfg) or {}
        name = profile.get("name") or server_id
        self._reset_backend_state(f"switching to {name} …")
        self._persist()
        self._refresh_server_select()
        self._sync_sidebar_inputs()
        self.connect()

    @work(exclusive=True, group="server")
    async def new_server_profile(self) -> None:
        name = await self.push_screen_wait(PromptScreen(
            "New server", "profile name", value="New server",
            placeholder="e.g. Strata"))
        name = str(name or "").strip()
        if not name:
            return
        sync_active_profile(self.cfg)
        base = active_profile(self.cfg) or {}
        server_id = unique_server_id(self.cfg, name)
        profile = {"id": server_id, "name": name}
        for field in SERVER_FIELDS:
            profile[field] = base.get(field, self.cfg.get(field, ""))
        profile["engine_configs"] = normalize_engine_configs(
            base.get("engine_configs"),
            {field: profile.get(field) for field in ENGINE_CONFIG_FIELDS},
            profile.get("models_dir"))
        self.cfg.setdefault("servers", []).append(profile)
        if not apply_profile(self.cfg, server_id):
            return
        self._sync_from_cfg()
        self._reset_backend_state(f"new profile {name} — connecting …")
        self._persist()
        self._refresh_server_select()
        self._sync_sidebar_inputs()
        self.connect()

    @work(exclusive=True, group="server")
    async def delete_server_profile(self) -> None:
        profiles = [p for p in self.cfg.get("servers") or [] if isinstance(p, dict)]
        if len(profiles) <= 1:
            self.notify("at least one server profile is required", severity="error")
            return
        sync_active_profile(self.cfg)
        profile = active_profile(self.cfg) or {}
        name = profile.get("name") or profile.get("id", "")
        ok = await self.push_screen_wait(ConfirmScreen(
            "Delete server profile?",
            f"Remove [b]{escape(str(name))}[/b] from the picker?\n\n"
            "The server itself keeps running. Files and settings on it are untouched. "
            "You can create the profile again with New.",
            danger=True, yes="Delete profile"))
        if not ok:
            return
        target = str(profile.get("id", ""))
        remaining = [p for p in profiles if str(p.get("id", "")) != target]
        self.cfg["servers"] = remaining
        first = str(remaining[0].get("id", ""))
        if not apply_profile(self.cfg, first):
            return
        self._sync_from_cfg()
        self._reset_backend_state(f"switched to {remaining[0].get('name', first)} …")
        self._persist()
        self._refresh_server_select()
        self._sync_sidebar_inputs()
        self.connect()

    def _auth_headers(self) -> dict[str, str]:
        token = (self.cfg.get("backend_token") or "").strip()
        return auth_headers(self.backend_url, token)

    # ---------------- layout ----------------

    def get_system_commands(self, screen) -> Iterable[SystemCommand]:
        yield from super().get_system_commands(screen)
        yield SystemCommand("Refresh everything", "Status, logs, ssh, config, downloads",
                            self.action_refresh_all)
        yield SystemCommand("Change theme", "Pick an OpenCode colour theme",
                            self.action_theme)
        yield SystemCommand("Settings", "Backend, SSH and remote paths",
                            self.action_settings)
        yield SystemCommand("Reload models.ini", "Read the preset file again",
                            self.load_ini)
        yield SystemCommand("Scan model files on disk",
                            "Find .gguf files not registered in models.ini",
                            self.scan_local_models)
        yield SystemCommand("Sync models to OpenCode",
                            "Add missing models.ini presets to opencode.jsonc",
                            self.sync_opencode_models)
        yield SystemCommand("Connect OpenCode agent",
                            "Attach to the harness service and load sessions",
                            self.agent_connect)
        yield SystemCommand("New agent session",
                            "Start a harness session in the workspace dir",
                            self.agent_new_session)
        yield SystemCommand("Interrupt agent run",
                            "Stop the current harness execution",
                            self.agent_interrupt)
        yield SystemCommand("Reload HuggingFace list", "Re-run the download search",
                            self.hf_search)
        yield SystemCommand("Show logs", "Jump to the router log",
                            self.action_show_logs)
        yield SystemCommand("Restart router", "WARNING: drops active inference sessions",
                            self.ask_restart)
        yield SystemCommand("Toggle sidebar", "Show or hide the sidebar",
                            self.action_toggle_sidebar)
        yield SystemCommand("Help", "Keys and workflow", self.action_show_help)

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static("llama-tui", id="brand")
            yield Static("● backend", id="connchip", classes="chip")
            yield Static("● ssh", id="sshchip", classes="chip")
            yield Static("● agent", id="agentchip", classes="chip")
            yield Static("", id="clock", classes="chip")
        with Horizontal(id="body"):
            with VerticalScroll(id="sidebar"):
                yield Label("server", classes="section")
                yield Select([], id="serverselect", prompt="server")
                with Horizontal(classes="toolbar btnrow"):
                    yield Button("New", id="servernew")
                    yield Button("Delete", id="serverdelete", variant="error")
                yield Label("backend", classes="section")
                yield Input(value=self.backend_url, id="backendurl", placeholder="https://host")
                with Horizontal(classes="toolbar btnrow"):
                    yield Button("Connect", id="connect", variant="primary")
                    yield Button("Settings", id="opensettings")
                yield Label("ssh", classes="section")
                yield Input(value=self.ssh_user, id="sshuser", placeholder="user")
                yield Input(value=self.ssh_host, id="sshhost", placeholder="host")
                with Horizontal(classes="toolbar btnrow"):
                    yield Button("Test SSH", id="testssh")
                    yield Button("Logs", id="logs")
                yield Label("machine", classes="section")
                yield Static("(press Test SSH)", id="machineinfo")
                yield Static("", id="sb-models")
                yield Static("", id="modelsdir")
                with Horizontal(classes="toolbar btnrow"):
                    yield Button("Refresh", id="refresh")
                    yield Button("Theme", id="theme")
                    yield Button("Restart", id="restart", variant="error")
            with TabbedContent(id="mainpane"):
                with TabPane("status", id="tab-status"):
                    yield Static("", id="status-summary")
                    with Horizontal(classes="split"):
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="models-table", cursor_type="row")
                            with Horizontal(classes="toolbar"):
                                yield Button("Load", id="loadmodel", variant="success")
                                yield Button("Unload", id="unloadmodel", variant="warning")
                                yield Button("Test", id="usetest")
                                yield Button("Config", id="useconfig")
                                yield Button("Disk", id="scanlocal")
                        with VerticalScroll(id="detailpanel"):
                            yield Static("[dim]highlight a model to see details[/dim]",
                                         id="model-details")
                    with Vertical(id="logpanel"):
                        with Horizontal(classes="toolbar"):
                            yield Input(placeholder="filter log lines…", id="logfilter")
                            yield Button("Refresh", id="refreshlogs")
                            yield Checkbox("follow", value=bool(self.cfg.get("log_follow", True)),
                                           id="logfollow")
                            yield Checkbox("auto", value=bool(self.cfg.get("log_auto", False)),
                                           id="logauto")
                        yield TextArea("", id="logarea", read_only=True,
                                       show_line_numbers=False)
                with TabPane("download", id="tab-download"):
                    with Horizontal(classes="toolbar"):
                        yield Input(placeholder="search HuggingFace (llama.cpp chat models only)",
                                    value=self.cfg.get("hf_query", "gguf"), id="hfsearch")
                        yield Button("Search", id="hfsearchbtn", variant="primary")
                    with Horizontal(classes="toolbar"):
                        yield Select([(label, value) for label, value in HF_QUICK],
                                     prompt="quick query", id="hfquick", allow_blank=True)
                        yield Select([(label, value) for value, label in HF_SORTS],
                                     value=self.cfg.get("hf_sort", "downloads"),
                                     allow_blank=False, id="hfsort")
                        yield Select([(str(n), n) for n in HF_LIMITS],
                                     value=int(self.cfg.get("hf_limit", 25)),
                                     allow_blank=False, id="hflimit")
                        yield Select([(label, value) for label, value in HF_QUANT_FILTERS],
                                     value="all", allow_blank=False, id="quantfilter")
                    with Horizontal(classes="tables"):
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="repos-table", cursor_type="row")
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="files-table", cursor_type="row")
                    with Horizontal(classes="toolbar"):
                        yield ProgressBar(total=100, id="dlbar", show_eta=True)
                        yield Button("Download", id="dlbtn", variant="success")
                        yield Button("Cancel", id="dlcancel", variant="error")
                    yield Static("", id="dlstatus")
                with TabPane("install", id="tab-install"):
                    yield Static("[dim]attach extras to a preset: vision projector (mmproj), "
                                 "chat template, draft model, or a different quant.[/dim]")
                    with Horizontal(classes="toolbar"):
                        yield Select([], id="instmodel", prompt="which model", classes="grow")
                        yield Button("Check", id="instcheck")
                        yield Button("Guess search", id="instguess")
                    with VerticalScroll(id="featuresscroll"):
                        yield Static("[dim](pick a model to see its features)[/dim]",
                                     id="features")
                    with Horizontal(classes="toolbar"):
                        yield Input(placeholder="search HuggingFace repo", id="instsearch")
                        yield Button("Search", id="instsearchbtn", variant="primary")
                    with Horizontal(classes="toolbar"):
                        yield Select([(label, value) for label, value in INST_TYPE_FILTERS],
                                     value="all", allow_blank=False, id="insttype")
                    with Horizontal(classes="tables"):
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="instrepos", cursor_type="row")
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="instfiles", cursor_type="row")
                    with Horizontal(classes="toolbar"):
                        yield ProgressBar(total=100, id="instbar", show_eta=True)
                        yield Button("Install", id="instinstall", variant="success")
                        yield Button("Cancel", id="instcancel", variant="error")
                    yield Static("", id="inststatus")
                with TabPane("config", id="tab-config"):
                    with Vertical(id="configwrap"):
                        with Horizontal(classes="toolbar"):
                            yield Select([], id="sectionselect", prompt="model",
                                         classes="grow ini-only")
                            yield Button("Reload", id="inireload")
                            yield Button("Save", id="inisave", variant="primary")
                            yield Button("Save + Restart", id="inisaverestart", variant="warning")
                            yield Button("Sync OpenCode", id="ocsync", variant="success")
                            yield Button("Delete", id="delsection", variant="error",
                                         classes="ini-only")
                        with Horizontal(classes="toolbar ini-only"):
                            yield Input(placeholder="filter settings…", id="keyfilter")
                            yield Select([(RECIPE_LABELS[rid], rid) for rid in RECIPES],
                                         prompt="recipe", id="recipe", allow_blank=True)
                            yield Button("Preview", id="applyrecipe", variant="success")
                        yield Static("", id="recipedesc", classes="ini-only")
                        with VerticalScroll(id="configscroll"):
                            yield Static("[dim]models.ini = server settings. [*] = defaults for "
                                         "every model, \\[name] = one model. Settings are llama.cpp "
                                         "flags such as temp or ctx-size.[/dim]")
                            yield Label("settings for this model", classes="section")
                            yield Vertical(id="keys")
                            with Horizontal(classes="toolbar"):
                                yield Input(placeholder="setting, e.g. temp", id="newkey")
                                yield Input(placeholder="value, e.g. 0.7", id="newvalue")
                                yield Button("Add", id="addkey", variant="primary", classes="widebtn")
                                yield Button("Pick key…", id="pickkey", classes="widebtn")
                            Rule()
                            yield Label("new model", classes="section")
                            with Horizontal(classes="toolbar"):
                                yield Input(placeholder="model name (opencode asks for this)",
                                            id="newsection")
                                yield Button("Add", id="addsection", classes="widebtn")
                            with Horizontal(classes="toolbar"):
                                yield Input(placeholder="gguf file path on server",
                                            id="newmodel")
                                yield Button("Browse…", id="browsemodel", classes="widebtn")
                                yield Button("Add model", id="addsectionmodel", classes="widebtn")
                            with Horizontal(classes="toolbar"):
                                yield Input(placeholder="new name to duplicate this section",
                                            id="dupsectionname")
                                yield Button("Duplicate section", id="dupsection", classes="widebtn")
                        with Vertical(id="rawconfigwrap"):
                            yield Static("", id="rawhint")
                            yield TextArea("", id="rawconfig", show_line_numbers=True)
                with TabPane("test", id="tab-test"):
                    with Horizontal(classes="toolbar"):
                        yield Select([], id="testmodel", prompt="model", classes="grow")
                        yield Select([(str(n), n) for n in (32, 64, 128, 256, 512, 1024, 2048)],
                                     value=int(self.cfg.get("test_max_tokens", 256)),
                                     allow_blank=False, id="testmaxtokens")
                        yield Select([(str(v), v) for v in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)],
                                     value=float(self.cfg.get("test_temperature", 0.2)),
                                     allow_blank=False, id="testtemp")
                        yield Checkbox("stream", value=bool(self.cfg.get("test_stream", True)),
                                       id="teststream")
                    with VerticalScroll(id="testscroll"):
                        yield TextArea("Reply with exactly one word: ok", id="testprompt")
                        with Horizontal(id="test-btns", classes="toolbar"):
                            yield Button("Send prompt", id="testbtn", variant="success")
                            yield Button("Stop", id="testcancel", variant="error")
                            yield Button("Clear", id="testclear")
                        yield Static("", id="testmeta")
                        yield Static("", id="testresult", markup=False)
                with TabPane("agent", id="tab-agent"):
                    with Horizontal(id="agent-sessionbar"):
                        with Vertical(id="agent-session-field", classes="agent-field"):
                            yield Label("Session", classes="agent-field-label")
                            yield Select([], id="agentsession", prompt="session",
                                         classes="grow")
                        with Horizontal(id="agent-session-actions"):
                            yield Button("New session", id="agentnew")
                            yield Button("Connect", id="agentconnect", variant="primary")
                            yield Button("Interrupt", id="agentstop")
                    with Horizontal(id="agent-config"):
                        with Vertical(id="agent-workspace-field", classes="agent-field"):
                            yield Label("Workspace", classes="agent-field-label")
                            yield Input(value=self.opencode_dir or str(Path.cwd()),
                                        placeholder="workspace dir", id="agentdir")
                        with Vertical(id="agent-agent-field", classes="agent-field"):
                            yield Label("Agent", classes="agent-field-label")
                            yield Select([], id="agentagent", prompt="agent")
                        with Vertical(id="agent-model-field", classes="agent-field"):
                            yield Label("Model", classes="agent-field-label")
                            yield Select([("(server default)", "")], id="agentmodel",
                                         prompt="model", classes="grow", allow_blank=False)
                    with Horizontal(id="agent-transcript-head"):
                        yield Label("Transcript", classes="agent-section-title")
                        yield Static("not connected — press Connect", id="agentmeta",
                                     markup=False)
                    yield TextArea("", id="agentlog", read_only=True,
                                   show_line_numbers=False)
                    with Horizontal(id="agent-prompt-head"):
                        yield Label("Prompt", classes="agent-section-title")
                        yield Static("local harness · inference via your opencode providers",
                                     id="agenthint")
                    with Horizontal(id="agent-btns"):
                        yield TextArea("", id="agentprompt")
                        yield Button("Send", id="agentsend", variant="primary")
        yield Static("ready", id="statusbar")
        yield Footer()

    def on_mount(self) -> None:
        self._apply_theme()
        models = self.query_one("#models-table", DataTable)
        models.add_columns("model", "state", "ctx", "source")
        self.query_one("#files-table", DataTable).add_columns("file", "size")
        self.query_one("#repos-table", DataTable).add_columns("repo", "downloads", "task")
        self.query_one("#instrepos", DataTable).add_columns("repo", "downloads", "task")
        self.query_one("#instfiles", DataTable).add_columns("file", "size")
        self._update_chips()
        self._set_status("ready — connecting…")
        self.set_interval(1.0, self._tick)
        self._apply_responsive()
        self._apply_engine_ui()
        self._refresh_server_select()
        self.connect()
        self.hf_search()
        if bool(self.cfg.get("log_auto", False)):
            self._set_log_auto(True)

    def on_unmount(self) -> None:
        self._closing = True
        shutdown = getattr(self, "_agent_shutdown", None)
        if shutdown is not None:
            shutdown()

    def on_resize(self, event) -> None:
        self._apply_responsive(event.size.width, event.size.height)

    def _apply_responsive(self, width: int | None = None,
                          height: int | None = None) -> None:
        try:
            width = self.size.width if width is None else width
            height = self.size.height if height is None else height
        except Exception:
            return
        screen = self.screen
        screen.set_class(width >= 140, "wide")
        screen.set_class(width < 110, "narrow")
        screen.set_class(width < 76, "tiny")
        screen.set_class(width < 45, "micro")
        screen.set_class(height < 30, "short")
        try:
            sidebar = self.query_one("#sidebar")
            if width < 104:
                sidebar.add_class("sidebar-hidden")
            elif not self._sidebar_hidden_by_user:
                sidebar.remove_class("sidebar-hidden")
        except Exception:
            pass

    def _tick(self) -> None:
        try:
            self.query_one("#clock", Static).update(time.strftime("%H:%M:%S"))
        except Exception:
            pass

    def _update_chips(self) -> None:
        try:
            conn = self.query_one("#connchip", Static)
            if self.backend_up:
                conn.update("[green]●[/green] backend up")
            else:
                conn.update("[red]●[/red] backend down")
            ssh = self.query_one("#sshchip", Static)
            if self.ssh_ok:
                ssh.update("[green]●[/green] ssh ok")
            else:
                ssh.update("[red]●[/red] ssh")
            agent = self.query_one("#agentchip", Static)
            if getattr(self, "_agent_client", None) is not None:
                agent.update("[green]●[/green] agent")
            else:
                agent.update("[red]●[/red] agent")
        except Exception:
            pass

    def _set_status(self, text: str) -> None:
        self._status_text = text
        self._last_status = text
        try:
            self.query_one("#statusbar", Static).update(text)
        except Exception:
            pass

    # ---------------- actions ----------------

    def action_toggle_sidebar(self) -> None:
        try:
            sidebar = self.query_one("#sidebar")
            hidden = sidebar.has_class("sidebar-hidden")
            sidebar.set_class(not hidden, "sidebar-hidden")
            self._sidebar_hidden_by_user = not hidden
        except Exception:
            pass

    def action_refresh_all(self) -> None:
        self.connect()

    def action_show_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_settings(self) -> None:
        self.open_settings()

    def action_theme(self) -> None:
        self.pick_theme()

    def action_show_logs(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-status"
        try:
            self.query_one("#logarea", TextArea).focus()
        except Exception:
            pass

    def action_tab_status(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-status"

    def action_tab_download(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-download"

    def action_tab_install(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-install"

    def action_tab_config(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-config"

    def action_tab_test(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-test"

    def action_tab_agent(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-agent"

    # ---------------- ssh plumbing ----------------

    async def _ssh(self, cmd: str, timeout: float = 60,
                   session: int | None = None,
                   target: tuple[str, str, int] | None = None) -> tuple[int, str, str]:
        if session is not None and session != self._session:
            return 130, "", "stale session"
        user, host, port = (target if target is not None
                            else (self.ssh_user, self.ssh_host, self.ssh_port))
        args = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=8",
        ]
        if os.name != "nt":
            # connection multiplexing via a unix domain socket; the bundled
            # Win32-OpenSSH client does not support ControlMaster/ControlPath
            args += [
                "-o", "ControlMaster=auto",
                "-o", f"ControlPath={_ssh_control_path()}",
                "-o", "ControlPersist=300",
            ]
        user = str(user or "").strip()
        host = str(host or "").strip()
        # An empty ssh_user must not produce "@host": that can never
        # authenticate. Bare host means "use the local ssh config".
        destination = f"{user}@{host}" if user else host
        args += [
            "-p", str(port),
            destination, cmd,
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        except FileNotFoundError:
            hint = (" — install the Windows OpenSSH client "
                    "(Settings → System → Optional features)"
                    if os.name == "nt" else "")
            return 127, "", f"ssh executable not found{hint}"
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return 124, "", f"ssh timeout after {timeout}s"
        return proc.returncode or 0, out_b.decode(errors="replace"), err_b.decode(errors="replace")

    async def _ssh_value(self, cmd: str, timeout: float = 30) -> tuple[int, str]:
        rc, out, err = await self._ssh(cmd, timeout)
        return rc, (out.strip() if rc == 0 else err.strip())

    def _remote_exists(self, path: str) -> Any:
        return self._ssh(f"test -e {shlex.quote(path)} && echo EXISTS || echo MISSING")

    # ---------------- global events ----------------

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("del-"):
            self._collect_keys()
            try:
                self.ini.remove(int(bid[4:]))
            except (ValueError, IndexError):
                return
            self._mark_dirty()
            self.render_keys()
            self._set_status("setting removed — press Save to write")
            return
        if bid.startswith("pick-"):
            self.pick_existing_value(int(bid[5:]))
            return

        routes = {
            "connect": self._connect_from_sidebar,
            "opensettings": self.open_settings,
            "servernew": self.new_server_profile,
            "serverdelete": self.delete_server_profile,
            "restart": self.ask_restart,
            "testssh": self._test_ssh_from_sidebar,
            "logs": self.fetch_logs,
            "refresh": self.action_refresh_all,
            "theme": self.pick_theme,
            "refreshlogs": self.fetch_logs,
            "loadmodel": self.load_selected_model,
            "unloadmodel": self.unload_selected_model,
            "usetest": self.use_selected_for_test,
            "useconfig": self.use_selected_for_config,
            "scanlocal": self.scan_local_models,
            "hfsearchbtn": self.hf_search,
            "dlbtn": self.start_download,
            "dlcancel": self.cancel_download,
            "instsearchbtn": self.inst_search,
            "instcheck": self.inst_features,
            "instguess": self.inst_guess,
            "instinstall": self.inst_install,
            "instcancel": self.cancel_install,
            "applyrecipe": self.preview_recipe,
            "inireload": self.load_ini,
            "inisave": self.save_ini,
            "inisaverestart": self.save_and_restart,
            "ocsync": self.sync_opencode_models,
            "delsection": self.delete_section,
            "addkey": self.add_key,
            "pickkey": self.pick_new_key,
            "addsection": lambda: self.add_section(None),
            "addsectionmodel": lambda: self.add_section(
                self.query_one("#newmodel", Input).value.strip() or None),
            "browsemodel": self.browse_model,
            "dupsection": self.duplicate_section,
            "testbtn": self.send_test,
            "testclear": self.clear_test,
            "testcancel": self.cancel_test,
            "agentconnect": self.agent_connect,
            "agentnew": self.agent_new_session,
            "agentstop": self.agent_interrupt,
            "agentsend": self.agent_send,
        }
        handler = routes.get(bid)
        if handler:
            handler()

    def _connect_from_sidebar(self) -> None:
        self.backend_url = normalize_url(
            self.query_one("#backendurl", Input).value)
        self._persist()
        self.connect()

    def _test_ssh_from_sidebar(self) -> None:
        self.ssh_user = self.query_one("#sshuser", Input).value.strip() or self.ssh_user
        self.ssh_host = self.query_one("#sshhost", Input).value.strip() or self.ssh_host
        self._persist()
        self.test_ssh()

    def on_input_changed(self, event: Input.Changed) -> None:
        iid = event.input.id or ""
        if iid.startswith("kv-") and not self._rendering:
            try:
                idx = int(iid[3:])
            except ValueError:
                idx = -1
            current = next((v for i, _k, v in self.ini.kv_items(self._rendered_section)
                            if i == idx), None)
            if current is not None and current != event.value:
                self._mark_dirty()
        elif iid == "keyfilter":
            self._collect_keys()
            self.render_keys()
        elif iid == "logfilter":
            self._render_logs()
        elif iid == "filefilter":
            self._render_hf_files()
        elif iid == "instfilefilter":
            self._render_inst_files()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        iid = event.input.id or ""
        if iid == "hfsearch":
            self.hf_search()
        elif iid == "instsearch":
            self.inst_search()
        elif iid == "newkey":
            self.add_key()
        elif iid == "newvalue":
            self.add_key()
        elif iid == "newsection":
            self.add_section(None)
        elif iid == "newmodel":
            self.add_section(event.value.strip() or None)
        elif iid == "dupsectionname":
            self.duplicate_section()
        elif iid == "logfilter":
            self._render_logs()
        elif iid == "agentdir":
            self.opencode_dir = event.value.strip()
            self._persist()
            self._set_status(f"agent workspace: {self._agent_dir()}")

    def on_select_changed(self, event: Select.Changed) -> None:
        iid = event.select.id or ""
        if iid == "serverselect":
            if not self._loading_server_select:
                value = select_value(event.select)
                if value:
                    self.switch_server(value)
        elif iid == "sectionselect" and select_value(event.select):
            self._collect_keys()
            self.render_keys()
        elif iid == "instmodel" and select_value(event.select):
            self.inst_features()
        elif iid == "recipe" and select_value(event.select) in RECIPES:
            self._recipe_desc(RECIPES[select_value(event.select)])
        elif iid == "hfquick" and select_value(event.select):
            query = select_value(event.select)
            self.query_one("#hfsearch", Input).value = query
            self.hf_search()
        elif iid == "hfsort":
            self.cfg["hf_sort"] = select_value(event.select) or "downloads"
            self._persist()
        elif iid == "hflimit":
            self.cfg["hf_limit"] = int(select_value(event.select) or 25)
            self._persist()
        elif iid == "quantfilter":
            self._render_hf_files()
        elif iid == "insttype":
            self._render_inst_files()
        elif iid == "testmaxtokens":
            self.cfg["test_max_tokens"] = int(select_value(event.select) or 256)
            self._persist()
        elif iid == "testtemp":
            self.cfg["test_temperature"] = float(select_value(event.select) or 0.2)
            self._persist()
        elif iid == "testmodel":
            pass
        elif iid == "agentsession" and select_value(event.select) \
                and not getattr(self, "_agent_loading_select", False):
            self.agent_load_session(select_value(event.select))

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        iid = event.checkbox.id or ""
        if iid == "logfollow":
            self.cfg["log_follow"] = bool(event.value)
            self._render_logs()
            self._persist()
        elif iid == "logauto":
            self.cfg["log_auto"] = bool(event.value)
            self._set_log_auto(bool(event.value))
            self._persist()
        elif iid == "teststream":
            self.cfg["test_stream"] = bool(event.value)
            self._persist()

    def _set_log_auto(self, enabled: bool) -> None:
        if self._log_timer is not None:
            try:
                self._log_timer.stop()
            except Exception:
                pass
            self._log_timer = None
        if enabled:
            self._log_timer = self.set_interval(8.0, self.fetch_logs)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "models-table":
            row = event.cursor_row
            if 0 <= row < len(self._models):
                self._selected_model_id = str(self._models[row].get("id", ""))
                self._show_model_details(self._models[row])

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        tid = event.data_table.id
        if tid == "models-table":
            row = event.cursor_row
            if 0 <= row < len(self._models):
                self._selected_model_id = str(self._models[row].get("id", ""))
                self._show_model_details(self._models[row])
        elif tid == "repos-table":
            row = event.cursor_row
            if 0 <= row < len(self._hf_repos):
                self._hf_repo = str(self._hf_repos[row].get("id", ""))
                self.hf_files()
        elif tid == "files-table":
            row = event.cursor_row
            if 0 <= row < len(self._visible_hf_files()):
                self._set_status(f"selected {self._visible_hf_files()[row]['path']} — press Download")
        elif tid == "instrepos":
            row = event.cursor_row
            if 0 <= row < len(self._inst_repos):
                self._inst_repo = str(self._inst_repos[row].get("id", ""))
                self.inst_files()
        elif tid == "instfiles":
            files = self._visible_inst_files()
            row = event.cursor_row
            if 0 <= row < len(files):
                self.query_one("#inststatus", Static).update(
                    f"selected {files[row]['path']} — press Install")

    # ---------------- remote restart ----------------

    @work(exclusive=True, group="restart")
    async def ask_restart(self) -> None:
        await self._restart_router(confirm=True)

    async def _restart_router(self, confirm: bool) -> None:
        router_cmd = str(getattr(self, "router_cmd", "") or "")
        # Neutral defaults ship an empty router_cmd. Refuse before touching the
        # backend: an empty remote command would "succeed" while starting nothing.
        if not router_cmd.strip():
            message = "no router command configured — set it in settings"
            self._set_status(message)
            self.notify(message, severity="error")
            return
        # Snapshot engine state: concurrent test_ssh / _fetch_models workers can
        # flip engine_id while the confirm dialog is open.
        engine_id = self.engine_id
        ollama_hint = bool(getattr(self, "_ollama_version_hint", False))
        # Snapshot the SSH destination too: a profile switch must not redirect
        # the stop/start commands to another server.
        session = self._session
        ssh_target = (self.ssh_user, self.ssh_host, self.ssh_port)
        if ((engine_id == "ollama" or ollama_hint)
                and "ollama" not in router_cmd.lower()):
            if engine_id != "ollama" and ollama_hint:
                self._set_status(
                    "Ollama version detected but model API is unavailable; "
                    "restart refused")
                self.notify(
                    "Ollama version was detected but the model API (/api/tags) "
                    "is unavailable, so restart is refused",
                    severity="error")
            else:
                self._set_status("router_cmd is not an ollama serve command")
                self.notify("set router_cmd to an ollama serve command first",
                            severity="error")
            return
        engine = ENGINES.get(engine_id, ENGINES["llama"])
        if confirm:
            ok = await self.push_screen_wait(ConfirmScreen(
                f"Restart {engine.label} server?",
                f"This kills {engine.label} and every loaded model, then relaunches it.\n\n"
                "WARNING: any active inference session drops — including opencode "
                "agents currently talking to this backend. Reconnect them after.\n\n"
                f"{engine.config_label} changes only take effect after this restart.",
                danger=True, yes="Restart router"))
            if not ok:
                return
            # Any engine change during the dialog invalidates the snapshot: the
            # stop below would target the old engine and leave the new process
            # running/colliding. Refuse and let the user retry with fresh state.
            if (self.engine_id != engine_id
                    or bool(getattr(self, "_ollama_version_hint", False)) != ollama_hint):
                self._set_status(
                    "backend changed while confirming; restart refused — retry")
                self.notify(
                    "the backend changed while the confirm dialog was open, "
                    "so restart is refused — retry the restart to use the new backend",
                    severity="error")
                return
            # A profile switch during the dialog moved the stop/start to another
            # server. Refuse: stopping the wrong box is destructive.
            if session != self._session:
                self._set_status(
                    "session changed while confirming; restart refused — retry")
                self.notify(
                    "the server profile changed while the confirm dialog was open, "
                    "so restart is refused — retry the restart on the new server",
                    severity="error")
                return
        self._set_status(f"stopping {engine.label} …")
        # Stop and start MUST be separate ssh commands. The bracketed pattern
        # keeps pkill from matching this shell's own command line.
        rc, _out, err = await self._ssh(
            stop_command(engine_id), timeout=20, session=session, target=ssh_target)
        if rc == 130:
            self._set_status("stale session — restart aborted")
            self.notify("the server profile changed; restart aborted", severity="error")
            return
        self._set_status("starting router …")
        rc, out, err = await self._ssh(
            self.router_cmd, timeout=40, session=session, target=ssh_target)
        self.backend_up = False
        self._update_chips()
        if rc != 0:
            self._set_status(f"router start failed: {short(err, 160)}")
            self.notify(f"router start failed: {short(err or out, 200)}",
                        severity="error")
            return
        self._set_status("router restarted — waiting for it to answer …")
        self.notify("router restart sent")



class LlamaTUI(_Core, BackendMixin, DownloadMixin, ConfigEditorMixin,
               SettingsTestMixin, AgentMixin, App):
    """The llama.cpp router manager."""

    # Textual only merges BINDINGS from DOMNode bases; _Core is a plain
    # mixin, so mirror its bindings here or every custom key goes dead.
    BINDINGS = _Core.BINDINGS


def main() -> None:
    """Console-script entry point (`llama-tui [backend_url]`)."""
    import sys

    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("usage: llama-tui [backend_url]")
        print("  backend_url  e.g. https://my-box:8080 — saved to settings")
        return

    app = LlamaTUI()
    if len(sys.argv) > 1:
        app.backend_url = normalize_url(sys.argv[1])
        app.cfg["backend_url"] = app.backend_url
        sync_active_profile(app.cfg)
        save_config(app.cfg)
    app.run()


if __name__ == "__main__":
    main()
