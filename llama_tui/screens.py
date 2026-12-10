"""Modal screens: pickers, confirmations, prompts, help, settings."""

from __future__ import annotations

import json
from typing import Any, Iterable

from rich.markup import escape
from rich.text import Text
from textual.app import ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (
    Button,
    Checkbox,
    Input,
    Label,
    OptionList,
    Select,
    SelectionList,
    Static,
    TextArea,
)
from textual.widgets.option_list import Option
from textual.widgets.selection_list import Selection

from llama_themes import THEME_NAMES
from .config import ENGINE_CONFIG_FIELDS, normalize_engine_configs
from .engines import ENGINE_IDS, ENGINE_LABELS
from .helpers import normalize_url, select_value
from .opencode import OPENCODE_DEFAULT_PROVIDER, default_opencode_config

class PickerScreen(ModalScreen[str | None]):
    """Searchable list picker used everywhere instead of free-form typing."""

    DEFAULT_CSS = """
    PickerScreen { align: center middle; background: $background 70%; }
    #picker {
        width: 78; max-width: 94%; height: 80%; max-height: 32;
        border: solid $oc-border-subtle; background: $panel; padding: 1 2;
    }
    #picker-title { height: 1; text-style: bold; color: $foreground; margin-bottom: 1; }
    #picker-sub { height: auto; max-height: 4; color: $oc-muted; margin-bottom: 1; }
    #picker-filter { margin-bottom: 1; }
    #picker-list { height: 1fr; background: $panel; border: none; }
    #picker-list > .option-list--option { padding: 0 1; }
    #picker-list > .option-list--option-highlighted { background: $primary 25%; color: $foreground; }
    #picker-hint { height: 1; color: $oc-muted; margin-top: 1; }
    """

    BINDINGS = [Binding("escape", "cancel", "cancel", show=False)]

    def __init__(self, title: str, options: Iterable[tuple[str, str, str]],
                 subtitle: str = "", placeholder: str = "type to filter…") -> None:
        super().__init__()
        self._title = title
        self._options = list(options)
        self._subtitle = subtitle
        self._placeholder = placeholder
        self._visible: list[tuple[str, str, str]] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Label(self._title, id="picker-title")
            if self._subtitle:
                yield Static(self._subtitle, id="picker-sub")
            yield Input(placeholder=self._placeholder, id="picker-filter")
            yield OptionList(id="picker-list")
            yield Static("type to filter · enter picks first · tab lists · esc cancels",
                         id="picker-hint")

    def on_mount(self) -> None:
        self._render_options("")
        self.query_one("#picker-filter", Input).focus()

    def _render_options(self, query: str) -> None:
        query = query.strip().lower()
        self._visible = [item for item in self._options
                         if not query or query in (item[0] + " " + item[1] + " " + item[2]).lower()]
        options = self.query_one("#picker-list", OptionList)
        options.clear_options()
        for index, (_value, label, desc) in enumerate(self._visible):
            prompt = Text.assemble((label, "bold"), ("  " + desc, "dim") if desc else "")
            options.add_option(Option(prompt, id=str(index)))
        if not self._visible:
            options.add_option(Option(Text("(no matches)", style="dim"), id=None, disabled=True))

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "picker-filter":
            self._render_options(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "picker-filter" and self._visible:
            self.dismiss(self._visible[0][0])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id is None:
            return
        index = int(event.option.id)
        if 0 <= index < len(self._visible):
            self.dismiss(self._visible[index][0])

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmScreen(ModalScreen[bool]):
    DEFAULT_CSS = """
    ConfirmScreen { align: center middle; background: $background 60%; }
    #box {
        width: 68; max-width: 92%; height: auto; max-height: 80%;
        border: solid $oc-border-subtle; background: $panel; padding: 1 2;
    }
    #box-title { height: auto; text-style: bold; color: $error; }
    #box-body { height: auto; margin-top: 1; color: $foreground; }
    #btns { height: 3; align: center middle; margin-top: 1; }
    #btns Button { margin: 0 1; min-width: 16; }
    """

    BINDINGS = [
        Binding("escape", "no", "cancel", show=False),
        Binding("n", "no", "cancel", show=False),
    ]

    def __init__(self, title: str, body: str, danger: bool = True,
                 yes: str = "Yes, do it", no: str = "Cancel") -> None:
        super().__init__()
        self._title = title
        self._body = body
        self._danger = danger
        self._yes = yes
        self._no = no

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Label(f"[b]{escape(self._title)}[/b]", id="box-title")
            yield Static(self._body, id="box-body")
            with Horizontal(id="btns"):
                yield Button(self._yes, id="yes",
                             variant="error" if self._danger else "primary")
                yield Button(self._no, id="no")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_no(self) -> None:
        self.dismiss(False)


class PermissionScreen(ModalScreen[str | None]):
    """One harness permission request: allow once / always / reject."""

    DEFAULT_CSS = """
    PermissionScreen { align: center middle; background: $background 60%; }
    #perm-box {
        width: 72; max-width: 94%; height: auto; max-height: 80%;
        border: solid $oc-border-active; background: $panel; padding: 1 2;
    }
    #perm-title { height: 1; text-style: bold; color: $warning; }
    #perm-body { height: auto; max-height: 12; margin-top: 1; color: $foreground; }
    #perm-btns { height: 3; align: center middle; margin-top: 1; }
    #perm-btns Button { margin: 0 1; min-width: 16; }
    """

    BINDINGS = [
        Binding("escape", "reject", "reject", show=False),
        Binding("o", "decide_once", "allow once", show=False),
        # No single-key "always": a persistent grant needs a deliberate
        # button press, not one stray keystroke.
        Binding("r", "reject", "reject", show=False),
    ]

    def __init__(self, request: dict[str, Any]) -> None:
        super().__init__()
        self._request = request if isinstance(request, dict) else {}

    def _body(self) -> str:
        req = self._request
        lines = [f"action: {req.get('action') or '(unknown)'}"]
        resources = req.get("resources") or []
        if resources:
            lines.append("resources:")
            lines.extend(f"  {r}" for r in resources)
        save = req.get("save") or []
        if save:
            lines.append("“always” will also allow:")
            lines.extend(f"  {s}" for s in save)
        metadata = req.get("metadata")
        if isinstance(metadata, dict) and metadata:
            try:
                lines.append(f"input: {json.dumps(metadata, ensure_ascii=False)[:300]}")
            except (TypeError, ValueError):
                pass
        message = str(req.get("message") or "").strip()
        if message:
            lines.append(message)
        lines.append("")
        lines.append("o = allow once · r / esc = reject · always via button")
        return "\n".join(lines)

    def compose(self) -> ComposeResult:
        with Vertical(id="perm-box"):
            yield Label("permission requested", id="perm-title")
            yield Static(self._body(), id="perm-body", markup=False)
            with Horizontal(id="perm-btns"):
                yield Button("Allow once", id="perm-once", variant="success")
                yield Button("Allow always", id="perm-always", variant="primary")
                yield Button("Reject", id="perm-reject", variant="error")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss({
            "perm-once": "once",
            "perm-always": "always",
        }.get(event.button.id or "", "reject"))

    def action_decide_once(self) -> None:
        self.dismiss("once")

    def action_reject(self) -> None:
        self.dismiss("reject")


class PromptScreen(ModalScreen[str | None]):
    DEFAULT_CSS = """
    PromptScreen { align: center middle; background: $background 60%; }
    #prompt-box {
        width: 66; max-width: 92%; height: auto;
        border: solid $oc-border-subtle; background: $panel; padding: 1 2;
    }
    #prompt-title { height: 1; text-style: bold; color: $foreground; }
    #prompt-label { height: auto; color: $oc-muted; margin: 1 0; }
    #prompt-input { margin-bottom: 1; }
    #prompt-btns { height: 3; align: right middle; }
    #prompt-btns Button { margin-left: 1; min-width: 16; }
    """

    BINDINGS = [Binding("escape", "cancel", "cancel", show=False)]

    def __init__(self, title: str, label: str, value: str = "",
                 placeholder: str = "", password: bool = False) -> None:
        super().__init__()
        self._title = title
        self._label = label
        self._value = value
        self._placeholder = placeholder
        self._password = password

    def compose(self) -> ComposeResult:
        with Vertical(id="prompt-box"):
            yield Label(self._title, id="prompt-title")
            if self._label:
                yield Static(self._label, id="prompt-label")
            yield Input(value=self._value, placeholder=self._placeholder,
                        password=self._password, id="prompt-input")
            with Horizontal(id="prompt-btns"):
                yield Button("Cancel", id="prompt-cancel")
                yield Button("OK", id="prompt-ok", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#prompt-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "prompt-ok":
            self.dismiss(self.query_one("#prompt-input", Input).value)
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class RecipePreviewScreen(ModalScreen[dict[str, str] | None]):
    """Show a recipe's changes and let the user toggle each setting."""

    DEFAULT_CSS = """
    RecipePreviewScreen { align: center middle; background: $background 60%; }
    #recipe-box {
        width: 72; max-width: 94%; height: 80%; max-height: 30;
        border: solid $oc-border-subtle; background: $panel; padding: 1 2;
    }
    #recipe-title { height: 1; text-style: bold; color: $foreground; }
    #recipe-note { height: auto; max-height: 5; color: $oc-muted; margin: 1 0; }
    #recipe-list { height: 1fr; background: $panel; }
    #recipe-btns { height: 3; align: right middle; margin-top: 1; }
    #recipe-btns Button { margin-left: 1; min-width: 16; }
    """

    BINDINGS = [Binding("escape", "cancel", "cancel", show=False)]

    def __init__(self, title: str, note: str, updates: dict[str, str]) -> None:
        super().__init__()
        self._title = title
        self._note = note
        self._updates = updates

    def compose(self) -> ComposeResult:
        with Vertical(id="recipe-box"):
            yield Label(self._title, id="recipe-title")
            yield Static(self._note, id="recipe-note")
            yield SelectionList(id="recipe-list")
            with Horizontal(id="recipe-btns"):
                yield Button("Cancel", id="recipe-cancel")
                yield Button("Apply selected", id="recipe-apply", variant="primary")

    def on_mount(self) -> None:
        selection = self.query_one("#recipe-list", SelectionList)
        if not self._updates:
            selection.add_option(Selection("(no settings produced)", None, disabled=True))
        for key, value in self._updates.items():
            selection.add_option(Selection(
                Text.assemble((key, "bold"), (" = ", "dim"), (value, "green")),
                (key, value), initial_state=True))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "recipe-apply":
            self.dismiss(None)
            return
        selected = {key: value for key, value in self.query_one("#recipe-list", SelectionList).selected
                    if key is not None}
        self.dismiss(selected)

    def action_cancel(self) -> None:
        self.dismiss(None)


class HelpScreen(ModalScreen[None]):
    DEFAULT_CSS = """
    HelpScreen { align: center middle; background: $background 70%; }
    #help-box {
        width: 82; max-width: 94%; height: 86%; max-height: 40;
        border: solid $oc-border-subtle; background: $panel; padding: 1 2;
    }
    #help-title { height: 1; text-style: bold; color: $foreground; }
    #help-scroll { height: 1fr; margin-top: 1; scrollbar-size-vertical: 0; }
    #help-hint { height: 1; color: $oc-muted; margin-top: 1; }
    """

    BINDINGS = [
        Binding("escape", "close", "close", show=False),
        Binding("q", "close", "close", show=False),
    ]

    HELP = """[b]keys[/b]
  ctrl+p        command palette (all actions are selectable)
  ctrl+r / f5   refresh status, logs, config, ssh, downloads list
  ctrl+b        show/hide sidebar
  ctrl+,        settings (backend, ssh, paths, theme)
  ?             this help
  1–6           jump to status/download/install/config/test/agent tab
  ctrl+q        quit

[b]agent tab[/b]
  Connect       attach to the opencode harness (shared service, spawned
                `opencode serve`, or the URL in settings)
  New           start a session in the workspace dir (agent/model apply
                to new sessions only)
  permission    o = allow once · r = reject · always via button

[b]tables[/b]
  arrows / enter  move and select rows
  hf search      enter searches; pick repo, then file
  model rows     highlight shows details; Load/Unload buttons act on it

[b]config editor[/b]
  pick a section in the top toolbar
  “Pick key…”         choose a known llama.cpp flag
  value picker        choose known values (on/off, KV types, ctx sizes…)
  “Preview” recipes   toggle individual generated settings before applying
  Save                makes a timestamped backup on the server first
  Save + Restart      writes and restarts the router in one step

[b]warnings[/b]
  Restart drops every active inference session, including opencode agents.
  Unload drops sessions for that model only.
"""

    def compose(self) -> ComposeResult:
        with Vertical(id="help-box"):
            yield Label("llama-tui · help", id="help-title")
            with VerticalScroll(id="help-scroll"):
                yield Static(self.HELP)
            yield Static("esc closes", id="help-hint")

    def action_close(self) -> None:
        self.dismiss(None)


class SettingsScreen(ModalScreen[dict[str, Any] | None]):
    DEFAULT_CSS = """
    SettingsScreen { align: center middle; background: $background 70%; }
    #settings-box {
        width: 82; max-width: 94%; height: 90%; max-height: 38;
        border: solid $oc-border-subtle; background: $panel; padding: 1 2;
    }
    #settings-title { height: 1; text-style: bold; color: $foreground; }
    #settings-scroll { height: 1fr; margin-top: 1; scrollbar-size-vertical: 0; }
    .settings-label { height: 1; color: $oc-muted; text-style: bold; margin-top: 1; margin-bottom: 1; }
    .settings-row { height: 3; margin-bottom: 1; }
    .settings-row > Input { width: 1fr; margin-right: 1; }
    .settings-row > Select { width: 1fr; margin-right: 1; }
    .settings-row > Checkbox { margin-left: 1; }
    #settings-cfghint { height: auto; color: $oc-muted; margin-bottom: 1; }
    #settings-cmd { height: 4; margin-bottom: 1; }
    #settings-btns { height: 3; align: right middle; margin-top: 1; }
    #settings-btns Button { margin-left: 1; min-width: 16; }
    """

    BINDINGS = [Binding("escape", "cancel", "cancel", show=False)]

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self._cfg = dict(cfg)
        self._original_theme = self.app.theme
        self._configs = self._load_engine_configs()
        self._cfg_engine = self._initial_cfg_engine()
        live = str(self._cfg.get("_engine_id") or "").strip().lower()
        self._live_engine = live if live in ENGINE_IDS else self._cfg_engine

    def _load_engine_configs(self) -> dict[str, dict[str, str]]:
        raw = self._cfg.get("_engine_configs")
        if not isinstance(raw, dict):
            raw = self._cfg.get("engine_configs")
        fallback = {field: self._cfg.get(field, "")
                    for field in ENGINE_CONFIG_FIELDS}
        return normalize_engine_configs(raw, fallback, self._cfg.get("models_dir"))

    def _initial_cfg_engine(self) -> str:
        for key in ("_engine_id", "engine"):
            value = str(self._cfg.get(key) or "").strip().lower()
            if value in ENGINE_IDS:
                return value
        return "llama"

    def _collect_engine_config(self) -> None:
        slot = self._configs.setdefault(self._cfg_engine, {})
        try:
            for wid, field in (("#set-ini", "ini_path"),
                               ("#set-models", "models_dir"),
                               ("#set-log", "log_path")):
                slot[field] = self.query_one(wid, Input).value.strip()
            slot["router_cmd"] = self.query_one("#settings-cmd", TextArea).text.strip()
        except Exception:
            pass

    def _show_engine_config(self) -> None:
        slot = self._configs.get(self._cfg_engine) or {}
        try:
            self.query_one("#set-ini", Input).value = slot.get("ini_path", "")
            self.query_one("#set-models", Input).value = slot.get("models_dir", "")
            self.query_one("#set-log", Input).value = slot.get("log_path", "")
            self.query_one("#settings-cmd", TextArea).text = slot.get("router_cmd", "")
        except Exception:
            pass

    def compose(self) -> ComposeResult:
        cfg = self._cfg
        slot = self._configs.get(self._cfg_engine) or {}
        with Vertical(id="settings-box"):
            yield Label("settings", id="settings-title")
            with VerticalScroll(id="settings-scroll"):
                yield Label("server profile", classes="settings-label")
                yield Input(cfg.get("_profile_name", ""), id="set-servername",
                            placeholder="profile name")
                yield Label("backend", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("backend_url", ""), id="set-backend",
                                placeholder="http(s)://host:port")
                    yield Input(cfg.get("backend_token", ""), id="set-token",
                                placeholder="api token (optional)", password=True)
                yield Label("engine", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Select(
                        [("auto (detect)", "auto"), ("llama.cpp", "llama"),
                         ("Strata", "strata"), ("Basalt", "basalt"),
                         ("Ollama", "ollama")],
                        value=cfg.get("engine", "auto"),
                        allow_blank=False, id="set-engine")
                yield Label("ssh", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("ssh_user", ""), id="set-sshuser", placeholder="user")
                    yield Input(cfg.get("ssh_host", ""), id="set-sshhost", placeholder="host")
                    yield Input(str(cfg.get("ssh_port", 22)), id="set-sshport", placeholder="22")
                yield Label("remote paths / config", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Select(
                        [(ENGINE_LABELS[engine_id], engine_id)
                         for engine_id in ENGINE_IDS],
                        value=self._cfg_engine, allow_blank=False,
                        id="set-cfgengine")
                yield Static(
                    "these paths belong to the selected engine · "
                    "Ollama paths can stay empty", id="settings-cfghint")
                with Horizontal(classes="settings-row"):
                    yield Input(slot.get("ini_path", ""), id="set-ini",
                                placeholder="models.ini or config JSON")
                with Horizontal(classes="settings-row"):
                    yield Input(slot.get("models_dir", ""), id="set-models",
                                placeholder="models dir")
                with Horizontal(classes="settings-row"):
                    yield Input(slot.get("log_path", ""), id="set-log",
                                placeholder="router log")
                yield Label("opencode", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("opencode_config", ""), id="set-occonfig",
                                placeholder=str(default_opencode_config()))
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("opencode_provider", OPENCODE_DEFAULT_PROVIDER),
                                id="set-ocprovider", placeholder="provider id")
                    yield Checkbox("sync models on Save",
                                   value=bool(cfg.get("opencode_auto_sync", True)),
                                   id="set-ocsync")
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("opencode_server_url", ""), id="set-ocserver",
                                placeholder="agent server URL (empty = auto)")
                    yield Input(cfg.get("opencode_dir", ""), id="set-ocdir",
                                placeholder="agent workspace dir (empty = cwd)")
                yield Label("router restart command", classes="settings-label")
                yield TextArea(slot.get("router_cmd", ""), id="settings-cmd")
                yield Label("appearance", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Select([(name, name) for name in THEME_NAMES],
                                 value=cfg.get("theme", "opencode"),
                                 allow_blank=False, id="set-theme")
                    yield Select([("dark", "dark"), ("light", "light")],
                                 value=cfg.get("theme_mode", "dark"),
                                 allow_blank=False, id="set-mode")
            with Horizontal(id="settings-btns"):
                yield Button("Cancel", id="settings-cancel")
                yield Button("Save", id="settings-save", variant="primary")

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id == "set-cfgengine":
            engine = select_value(event.select) or "llama"
            if engine != self._cfg_engine:
                self._collect_engine_config()
                self._cfg_engine = engine if engine in ENGINE_IDS else "llama"
                self._show_engine_config()
            return
        if event.select.id in ("set-theme", "set-mode"):
            self._preview_theme()

    def _preview_theme(self) -> None:
        base = select_value(self.query_one("#set-theme", Select))
        mode = select_value(self.query_one("#set-mode", Select))
        name = f"oc-{base}" + ("" if mode == "dark" else "-light")
        if name in self.app.available_themes:
            self.app.theme = name

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "settings-cancel":
            self.app.theme = self._original_theme
            self.dismiss(None)
            return
        backend = normalize_url(self.query_one("#set-backend", Input).value)
        ssh_host = self.query_one("#set-sshhost", Input).value.strip()
        if not backend:
            self.app.notify("backend URL is required", severity="error")
            return
        if not ssh_host:
            self.app.notify("ssh host is required", severity="error")
            return
        try:
            port = int(self.query_one("#set-sshport", Input).value.strip() or "22")
        except ValueError:
            self.app.notify("ssh port must be a number", severity="error")
            return
        self._collect_engine_config()
        engine_configs = {engine_id: dict(values)
                          for engine_id, values in self._configs.items()}
        edited = engine_configs.get(self._live_engine) or {}
        result = {
            "server_name": self.query_one("#set-servername", Input).value.strip(),
            "backend_url": backend,
            "backend_token": self.query_one("#set-token", Input).value.strip(),
            "engine": select_value(self.query_one("#set-engine", Select)) or "auto",
            "ssh_user": self.query_one("#set-sshuser", Input).value.strip(),
            "ssh_host": self.query_one("#set-sshhost", Input).value.strip(),
            "ssh_port": port,
            "ini_path": edited.get("ini_path", ""),
            "models_dir": edited.get("models_dir", ""),
            "log_path": edited.get("log_path", ""),
            "router_cmd": edited.get("router_cmd", ""),
            "engine_configs": engine_configs,
            "opencode_config": self.query_one("#set-occonfig", Input).value.strip(),
            "opencode_provider": (
                self.query_one("#set-ocprovider", Input).value.strip()
                or OPENCODE_DEFAULT_PROVIDER),
            "opencode_auto_sync": bool(self.query_one("#set-ocsync", Checkbox).value),
            "opencode_server_url": normalize_url(
                self.query_one("#set-ocserver", Input).value.strip()),
            "opencode_dir": self.query_one("#set-ocdir", Input).value.strip(),
            "theme": select_value(self.query_one("#set-theme", Select)) or "opencode",
            "theme_mode": select_value(self.query_one("#set-mode", Select)) or "dark",
        }
        self.dismiss(result)

    def action_cancel(self) -> None:
        self.app.theme = self._original_theme
        self.dismiss(None)
