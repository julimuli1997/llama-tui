"""models.ini editing, OpenCode sync, and recipe presets."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import stat
import time
from pathlib import Path
from typing import Any

from textual import work
from textual.containers import Horizontal
from textual.widgets import (
    Button,
    Input,
    Label,
    Select,
    Static,
    TabbedContent,
    TextArea,
)

from .constants import COMMON_KEYS, KEY_CHOICES, KEY_DESCRIPTIONS, RECIPES
from .engines import ENGINES
from .helpers import (
    human_ctx,
    human_size,
    looks_non_chat,
    normalize_alias,
    select_value,
    short,
)
from .ini import IniDoc
from .opencode import (
    OPENCODE_DEFAULT_PROVIDER,
    OPENCODE_SCHEMA,
    default_opencode_config,
    sync_opencode_config,
)
from .screens import (
    ConfirmScreen,
    PickerScreen,
    PromptScreen,
    RecipePreviewScreen,
)

class ConfigEditorMixin:

    # ---------------- engine config mode ----------------

    def _engine_config_label(self) -> str:
        return ENGINES.get(self.engine_id, ENGINES["llama"]).config_label

    def _apply_engine_ui(self) -> None:
        """Show the raw JSON editor for Strata/Basalt, the INI editor for llama.cpp.

        Ollama keeps no editable config here: its models are managed by the
        Ollama server, so only an explanatory hint is shown.
        """
        is_ini = self.is_ini_engine()
        is_ollama = self.engine_id == "ollama"
        is_json = not is_ini and not is_ollama
        try:
            wrap = self.query_one("#configwrap")
            wrap.set_class(is_json, "json-engine")
            wrap.set_class(is_ollama, "server-managed")
        except Exception:
            return
        try:
            hint = self.query_one("#rawhint", Static)
            if is_ini:
                hint.update("")
            elif is_ollama:
                hint.update(
                    f"[b]{self.engine_label()}[/b] — models are managed by the "
                    "Ollama server\n"
                    "No config file is edited here. Pull or remove models with "
                    "the ollama CLI; /api/tags is the source of truth")
            else:
                hint.update(
                    f"[b]{self.engine_label()}[/b] — {self.ini_path}\n"
                    f"{self._engine_config_label()}: Save validates JSON; "
                    "Restart applies")
        except Exception:
            pass
        try:
            self.query_one("#tab-install").disabled = not is_ini
        except Exception:
            pass
        buttons = []
        for button_id in ("#inisave", "#inisaverestart"):
            try:
                buttons.append(self.query_one(button_id, Button))
            except Exception:
                return
        for button in buttons:
            button.display = not is_ollama

    def on_text_area_changed(self, event: TextArea.Changed) -> None:
        if event.text_area.id != "rawconfig":
            return
        # Compare against the text last loaded or saved: an exact revert is clean,
        # any real edit is dirty. No timer or suppression flag.
        self._dirty = event.text_area.text != self.ini_text
        self._update_config_label()

    # ---------------- models.ini ----------------

    @work(exclusive=True, group="ini")
    async def load_ini(self) -> None:
        if getattr(self, "_dirty", False):
            self.notify("unsaved config changes — reload skipped", severity="warning")
            return
        session = getattr(self, "_session", 0)
        if not str(self.ini_path or "").strip():
            self.ini = IniDoc()
            self.ini_text = ""
            self._strata_config_text = ""
            self._strata_config_path = ""
            try:
                area = self.query_one("#rawconfig", TextArea)
            except Exception:
                area = None
            if area is not None:
                try:
                    area.load_text("")
                except Exception:
                    pass
            self._dirty = False
            self._update_config_label()
            self._apply_engine_ui()
            self._set_status("no config file configured for this engine")
            return
        rc, out, err = await self._ssh(f"cat {shlex.quote(self.ini_path)}")
        if session != getattr(self, "_session", 0):
            return
        if rc != 0:
            self._set_status(f"cannot read {self.ini_path}: {short(err, 140)}")
            return
        if not self.is_ini_engine():
            self.ini = IniDoc()
            # Set the baseline before loading so the load event compares equal.
            self.ini_text = out
            self._strata_config_text = out
            self._strata_config_path = self.ini_path
            try:
                area = self.query_one("#rawconfig", TextArea)
            except Exception:
                area = None
            if area is not None:
                try:
                    area.load_text(out)
                except Exception:
                    pass
            self._dirty = False
            self._update_config_label()
            self._apply_engine_ui()
            self._set_status(
                f"loaded {self.ini_path} · {self.engine_label()} config")
            self._auto_sync_opencode()
            return
        previous = self.current_section()
        self.ini_text = out
        self.ini = IniDoc(out)
        self._refresh_ini_selects(previous)
        self._dirty = False
        self._update_config_label()
        self.render_keys()
        self._set_status(f"loaded {self.ini_path} — {len(self.ini.sections)} sections")
        if self.ini.sections:
            self.inst_features()
        self._auto_sync_opencode()

    def _refresh_ini_selects(self, preferred: str = "") -> None:
        sections = self.ini.sections
        sel = self.query_one("#sectionselect", Select)
        options = []
        for section in sections:
            model = self.ini.section_values(section).get("model")
            label = f"{section} · {Path(model).name}" if model else section
            options.append((label, section))
        sel.set_options(options)
        if not sections:
            sel.clear()
        elif preferred in sections:
            sel.value = preferred
        elif select_value(sel) in sections:
            sel.value = select_value(sel)
        else:
            sel.value = sections[0]
        inst = self.query_one("#instmodel", Select)
        model_sections = [s for s in sections
                          if s != "*" and self.ini.section_values(s).get("model")]
        inst_current = select_value(inst)
        inst.set_options([(s, s) for s in model_sections] or [("(none)", "")])
        if model_sections:
            inst.value = inst_current if inst_current in model_sections else model_sections[0]
        else:
            inst.clear()

    def current_section(self) -> str:
        try:
            return select_value(self.query_one("#sectionselect", Select))
        except Exception:
            return ""

    def render_keys(self) -> None:
        section = self.current_section()
        self._rendered_section = section
        try:
            container = self.query_one("#keys")
            query = self.query_one("#keyfilter", Input).value.strip().lower()
        except Exception:
            return
        self._rendering = True
        try:
            container.remove_children()
            if not section:
                return
            rows = []
            for idx, key, value in self.ini.kv_items(section):
                if query and query not in f"{key} {value}".lower():
                    continue
                rows.append(Horizontal(
                    Label(key),
                    Input(value=value, id=f"kv-{idx}"),
                    Button("⋯", id=f"pick-{idx}", classes="pick"),
                    Button("x", id=f"del-{idx}", classes="del", variant="error"),
                    classes="kvrow"))
            if rows:
                container.mount(*rows)
            else:
                container.mount(Static("[dim](no matching settings)[/dim]"))
        finally:
            self._rendering = False

    def _collect_keys(self) -> None:
        """Pull edited Input values back into the ini before switching/saving."""
        for idx, _key, _value in self.ini.kv_items(getattr(self, "_rendered_section", "")):
            try:
                inp = self.query_one(f"#kv-{idx}", Input)
            except Exception:
                continue
            self.ini.set_value(idx, inp.value)
        # Inputs hidden by the key filter still exist only while mounted, so
        # unmounted edits are already in the document by construction.

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._update_config_label()

    def _update_config_label(self) -> None:
        try:
            tab = self.query_one("#mainpane", TabbedContent).get_tab("tab-config")
            tab.label = "config*" if self._dirty else "config"
        except Exception:
            pass

    def _set_ini_kv(self, section: str, key: str, value: str) -> None:
        for idx, existing_key, _ in self.ini.kv_items(section):
            if existing_key == key:
                self.ini.set_value(idx, value)
                return
        self.ini.add_kv(section, key, value)

    def _recipe_desc(self, text: str) -> None:
        try:
            self.query_one("#recipedesc", Static).update(f"[dim]{text}[/dim]")
        except Exception:
            pass

    @work(exclusive=True, group="cfg")
    async def pick_new_key(self) -> None:
        key = await self.push_screen_wait(PickerScreen(
            "Add a setting",
            [(k, k, KEY_DESCRIPTIONS.get(k, "")) for k in COMMON_KEYS]
            + [("__custom__", "Custom key…", "type a flag not in the list")],
            subtitle="known llama.cpp flags for models.ini"))
        if not key:
            return
        if key == "__custom__":
            key = await self.push_screen_wait(PromptScreen(
                "Custom setting", "llama.cpp flag name", placeholder="e.g. top-nsigma"))
            if not key:
                return
        value = await self._pick_value(key)
        if value is None:
            return
        self.query_one("#newkey", Input).value = key
        self.query_one("#newvalue", Input).value = value
        self.add_key()

    @work(exclusive=True, group="cfg")
    async def pick_existing_value(self, idx: int) -> None:
        key = ""
        for line_idx, existing_key, _ in self.ini.kv_items(self.current_section()):
            if line_idx == idx:
                key = existing_key
                break
        if not key:
            return
        value = await self._pick_value(key)
        if value is None:
            return
        try:
            self.query_one(f"#kv-{idx}", Input).value = value
        except Exception:
            self.ini.set_value(idx, value)
        else:
            self.ini.set_value(idx, value)
        self._mark_dirty()
        self._set_status(f"{key} = {value} — press Save to write")

    async def _pick_value(self, key: str) -> str | None:
        choices = KEY_CHOICES.get(key)
        if choices:
            picked = await self.push_screen_wait(PickerScreen(
                f"{key} value",
                [(value, label, desc) for value, label, desc in choices]
                + [("__custom__", "Custom value…", "type a value")],
                subtitle=f"choose a value for {key}"))
            if picked is None:
                return None
            if picked != "__custom__":
                return picked
        return await self.push_screen_wait(PromptScreen(
            f"{key} value", f"value for {key}", placeholder="value"))

    @work(exclusive=True, group="cfg")
    async def browse_model(self) -> None:
        if not str(self.models_dir or "").strip():
            self.notify("set models dir in settings first", severity="error")
            return
        self._set_status("listing .gguf files on the server …")
        rc, out, err = await self._ssh(
            f"find {shlex.quote(self.models_dir)} -maxdepth 4 -type f -name '*.gguf' "
            f"-printf '%s\\t%p\\n' 2>/dev/null | sort -k2 | head -300", timeout=30)
        if rc != 0:
            self.notify(f"ssh failed: {short(err, 120)}", severity="error")
            return
        options: list[tuple[str, str, str]] = []
        for line in out.splitlines():
            if "\t" not in line:
                continue
            size, path = line.split("\t", 1)
            if looks_non_chat(path):
                continue
            try:
                size_text = human_size(int(size))
            except ValueError:
                size_text = "?"
            options.append((path, Path(path).name, size_text))
        if not options:
            self.notify("no .gguf files found", severity="warning")
            return
        path = await self.push_screen_wait(PickerScreen(
            "Choose a model file", options, subtitle=self.models_dir))
        if path:
            self.query_one("#newmodel", Input).value = path

    def add_key(self) -> None:
        self._collect_keys()
        section = self.current_section()
        key = self.query_one("#newkey", Input).value.strip()
        value = self.query_one("#newvalue", Input).value.strip()
        if not section or not key:
            self.notify("need a section and a key name", severity="error")
            return
        existing = {k for _, k, _ in self.ini.kv_items(section)}
        if key in existing:
            self.notify(f"{key} already in [{section}] — edit it instead", severity="warning")
            return
        self.ini.add_kv(section, key, value)
        self.query_one("#newkey", Input).value = ""
        self.query_one("#newvalue", Input).value = ""
        self._mark_dirty()
        self.render_keys()
        self._set_status(f"added {key} to [{section}] — press Save to write")

    def add_section(self, model_path: str | None) -> None:
        self._collect_keys()
        name = normalize_alias(self.query_one("#newsection", Input).value)
        if not name:
            self.notify("alias cannot be empty", severity="error")
            return
        if name in self.ini.sections:
            self.notify(f"[{name}] already exists", severity="warning")
            return
        self.ini.add_section(name)
        if model_path:
            self.ini.add_kv(name, "model", model_path)
        self.query_one("#newsection", Input).value = ""
        self.query_one("#newmodel", Input).value = ""
        self._refresh_ini_selects(name)
        self._mark_dirty()
        self.render_keys()
        self._set_status(f"added [{name}] — press Save to write")

    @work(exclusive=True, group="cfg")
    async def duplicate_section(self) -> None:
        source = self.current_section()
        name = self.query_one("#dupsectionname", Input).value.strip()
        if not source:
            self.notify("pick a section first", severity="error")
            return
        if not name:
            name = await self.push_screen_wait(PromptScreen(
                "Duplicate section", f"new name for [{source}]",
                value=f"{source}-copy", placeholder="letters, digits, . _ -"))
        if not name:
            return
        name = normalize_alias(name)
        if not name:
            self.notify("alias cannot be empty", severity="error")
            return
        if name in self.ini.sections:
            self.notify(f"[{name}] already exists", severity="warning")
            return
        self._collect_keys()
        self.ini.add_section(name)
        for _idx, key, value in self.ini.kv_items(source):
            self.ini.add_kv(name, key, value)
        self.query_one("#dupsectionname", Input).value = ""
        self._refresh_ini_selects(name)
        self._mark_dirty()
        self.render_keys()
        self._set_status(f"duplicated [{source}] → [{name}] — press Save")

    @work(exclusive=True, group="cfg")
    async def delete_section(self) -> None:
        section = self.current_section()
        if not section:
            self.notify("pick a section first", severity="error")
            return
        if section == "*":
            self.notify("refusing to delete global defaults [*]", severity="error")
            return
        ok = await self.push_screen_wait(ConfirmScreen(
            f"Delete [{section}]?",
            "The section and all its settings are removed from the in-memory config.\n"
            "Nothing is written until you press Save.",
            danger=True, yes="Delete section"))
        if not ok:
            return
        self.ini.remove_section(section)
        self._dirty = True
        self._refresh_ini_selects()
        self._update_config_label()
        self.render_keys()
        self._set_status(f"deleted [{section}] — press Save to write")

    @staticmethod
    def _validate_config_json(text: str) -> str:
        """Return an empty string when text is a JSON object, else a short error."""
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            return short(f"{exc.msg} at line {exc.lineno} column {exc.colno}", 80)
        if not isinstance(value, dict):
            return "top-level value must be a JSON object"
        return ""

    def _current_config_text(self) -> str:
        if self.is_ini_engine():
            self._collect_keys()
            return self.ini.render()
        try:
            return self.query_one("#rawconfig", TextArea).text
        except Exception:
            # Never fall back to stale ini_text for JSON engines: an empty
            # document fails JSON validation, so nothing gets written.
            return ""

    async def _save_ini_now(self, confirm: bool = True) -> bool:
        if self.engine_id == "ollama":
            message = "Ollama models are server-managed; nothing to save here"
            self._set_status(message)
            self.notify(message, severity="warning")
            return False
        is_ini = self.is_ini_engine()
        new_text = self._current_config_text()
        if not is_ini:
            error = self._validate_config_json(new_text)
            if error:
                self._set_status(f"config JSON invalid: {error}")
                self.notify(f"config JSON invalid: {error}", severity="error")
                return False
        if confirm:
            if is_ini:
                title = "Write models.ini?"
            else:
                title = f"Write {self.engine_label()} config JSON?"
            ok = await self.push_screen_wait(ConfirmScreen(
                title,
                f"{self._engine_config_label()} at {self.ini_path}.\n"
                "A timestamped backup is made on the remote box first.\n"
                "Changes take effect only after a router restart.",
                danger=False, yes="Save"))
            if not ok:
                return False
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = f"{self.ini_path}.bak-tui-{stamp}"
        marker = f"LLAMATUI_EOF_{hashlib.sha1(new_text.encode()).hexdigest()[:16]}"
        quoted = shlex.quote(self.ini_path)
        quoted_backup = shlex.quote(backup)
        parent = shlex.quote(str(Path(self.ini_path).parent))
        tail = "" if new_text.endswith("\n") else "\n"
        cmd = (
            f"mkdir -p {parent} && "
            f"if test -e {quoted}; then cp {quoted} {quoted_backup} || exit 3; fi; "
            f"cat > {quoted} <<'{marker}'\n{new_text}{tail}{marker}\necho SAVED"
        )
        rc, out, err = await self._ssh(cmd)
        if "SAVED" not in out:
            self._set_status(f"save failed: {short(err, 160)}")
            self.notify("save failed", severity="error")
            return False
        self.ini_text = new_text
        if not is_ini:
            self._strata_config_text = new_text
            self._strata_config_path = self.ini_path
        self._dirty = False
        self._update_config_label()
        if self.opencode_auto_sync:
            message, severity = self._sync_opencode_models(explicit=False)
            if message and (severity in ("warning", "error") or "added" in message):
                self.notify(message, severity=severity or "information")
        self._set_status(f"saved (backup: {backup}) — restart router to apply")
        self.notify(f"saved, backup at {backup}")
        return True

    @work(exclusive=True, group="cfg")
    async def save_ini(self) -> None:
        await self._save_ini_now()

    @work(exclusive=True, group="cfg")
    async def save_and_restart(self) -> None:
        if await self._save_ini_now():
            await self._restart_router(confirm=False)

    # ---------------- opencode sync ----------------

    def _ini_effective_values(self, section: str) -> dict[str, str]:
        values = self.ini.section_values("*").copy()
        if section != "*":
            values.update(self.ini.section_values(section))
        return values

    @staticmethod
    def _int_setting(values: dict[str, str], key: str) -> int:
        raw = str(values.get(key, "") or "").strip()
        if not raw:
            return 0
        try:
            return int(float(raw))
        except ValueError:
            return 0

    @staticmethod
    def _opencode_model_name(section: str, path: str, context: int) -> str:
        stem = Path(path).name
        if stem.lower().endswith(".gguf"):
            stem = stem[:-5]
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
        stem = re.sub(r"[_]+", " ", stem)
        stem = re.sub(r"\s+", " ", stem).strip()
        name = stem or section
        if context:
            suffix = human_ctx(context)
            if suffix.endswith("k"):
                suffix = suffix[:-1] + "K"
            name += f" ({suffix})"
        return name

    def _opencode_api_entries(self) -> dict[str, dict]:
        """Build OpenCode entries from the live API model list (non-INI engines)."""
        entries: dict[str, dict] = {}
        for model in self._models:
            model_id = str(model.get("id", "") or "").strip()
            if not model_id:
                continue
            try:
                context = int(model.get("context_length") or 0)
            except (TypeError, ValueError):
                context = 0
            if not context:
                context = 32768
            key = (model_id if re.fullmatch(r"[A-Za-z0-9._-]+", model_id)
                   else normalize_alias(model_id))
            if not key:
                continue
            entry: dict[str, Any] = {
                "name": model_id,
                "capabilities": {"tools": True},
                "limit": {"context": context, "output": min(context, 32768)},
            }
            if key != model_id:
                entry["modelID"] = model_id
            entries[key] = entry
        return entries

    def _opencode_model_entries(self) -> dict[str, dict]:
        if not self.is_ini_engine() or not self.ini.sections:
            return self._opencode_api_entries()
        api_context: dict[str, int] = {}
        for model in self._models:
            model_id = str(model.get("id", ""))
            try:
                context = int(model.get("context_length") or 0)
            except (TypeError, ValueError):
                context = 0
            if model_id and context:
                api_context[model_id] = context
        entries: dict[str, dict] = {}
        for section in self.ini.sections:
            if section == "*":
                continue
            values = self._ini_effective_values(section)
            model_path = str(values.get("model", "") or "").strip()
            if not model_path or looks_non_chat(model_path):
                continue
            key = section if re.fullmatch(r"[A-Za-z0-9._-]+", section) else normalize_alias(section)
            if not key:
                continue
            context = self._int_setting(values, "ctx-size")
            if not context:
                context = api_context.get(section, 0)
            if not context:
                context = 32768
            entry: dict[str, Any] = {
                "name": self._opencode_model_name(section, model_path, context),
                "capabilities": {"tools": True},
                "limit": {"context": context, "output": min(context, 32768)},
            }
            if key != section:
                entry["modelID"] = section
            entries[key] = entry
        return entries

    def _opencode_api_key(self, engine_id: str, token: str) -> str:
        """Per-engine key: never write the token, only its env var reference."""
        if engine_id == "strata" and token:
            return "{env:STRATA_API_KEY}"
        if engine_id == "basalt" and token:
            return "{env:BASALT_API_KEY}"
        if engine_id == "llama" and token:
            return "{env:LLAMACPP_API_KEY}"
        return "no-key-required"

    def _auto_sync_opencode(self) -> None:
        """Best-effort sync after a connect or config load; never recurses."""
        if not getattr(self, "opencode_auto_sync", False):
            return
        try:
            message, severity = self._sync_opencode_models(explicit=False)
        except Exception:
            return
        if not message or "added" not in message:
            return
        try:
            self.notify(message, severity=severity or "information")
        except Exception:
            pass

    def _sync_opencode_models(self, explicit: bool = False) -> tuple[str, str]:
        path = Path(self.opencode_config or default_opencode_config()).expanduser()
        entries = self._opencode_model_entries()
        if not entries:
            return ("opencode: no configured models to sync", "warning") if explicit else ("", "")
        if not path.exists() and not explicit:
            return "", ""
        try:
            if path.exists():
                original = path.read_text(encoding="utf-8")
            else:
                original = json.dumps({"$schema": OPENCODE_SCHEMA}, indent=2) + "\n"
            engine_id = str(getattr(self, "engine_id", "") or "")
            token = (self.cfg.get("backend_token") or "").strip()
            api_key = self._opencode_api_key(engine_id, token)
            new_text, provider_id, added = sync_opencode_config(
                original,
                self.opencode_provider or OPENCODE_DEFAULT_PROVIDER,
                self.backend_url,
                entries,
                create_provider=True,
                api_key=api_key,
                provider_name=self.engine_label(),
            )
            if not added:
                return f"opencode: {provider_id} already has {len(entries)} model(s)", "information"
            backup: Path | None = None
            if path.exists():
                stamp = time.strftime("%Y%m%d-%H%M%S")
                backup = path.with_name(f"{path.name}.bak-llama-tui-{stamp}")
                counter = 1
                while backup.exists():
                    backup = path.with_name(f"{path.name}.bak-llama-tui-{stamp}-{counter}")
                    counter += 1
                shutil.copy2(path, backup)
                shutil.copymode(path, backup)
                try:
                    os.chmod(backup, 0o600)
                except OSError:
                    try:
                        backup.unlink()
                    except OSError:
                        pass
                    return (f"opencode sync failed: cannot secure backup "
                            f"{backup.name} (chmod 600)", "error")
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".llama-tui.tmp")
            tmp.write_text(new_text, encoding="utf-8")
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                return (f"opencode sync failed: cannot secure {path.name} "
                        f"(chmod 600)", "error")
            tmp.replace(path)
            try:
                os.chmod(path, 0o600)
            except OSError:
                try:
                    secured = stat.S_IMODE(path.stat().st_mode) == 0o600
                except OSError:
                    secured = False
                if not secured:
                    # Roll back so a partially secured file never survives.
                    restored = False
                    if backup is not None:
                        try:
                            backup.replace(path)
                            restored = True
                        except OSError:
                            pass
                    if not restored:
                        try:
                            path.unlink()
                        except OSError:
                            pass
                    return (f"opencode sync failed: cannot secure {path.name} "
                            f"(chmod 600)", "error")
        except Exception as exc:
            return f"opencode sync failed: {short(str(exc), 160)}", "error"
        return (f"opencode: added {len(added)} model(s) to {provider_id} · {path.name}",
                "information")

    def sync_opencode_models(self) -> None:
        if self._dirty:
            self.notify("save the config first — OpenCode would reference unsaved presets",
                        severity="warning")
            return
        message, severity = self._sync_opencode_models(explicit=True)
        if message:
            self.notify(message, severity=severity or "information")
        if severity == "information" and "added" in message:
            self._set_status(message)

    # ---------------- recipes ----------------

    async def _compute_recipe(self, rid: str, section: str) -> tuple[dict[str, str], str]:
        kvs = self.ini.section_values(section)
        updates: dict[str, str] = {}
        note = ""
        if rid == "auto":
            model_path = kvs.get("model", "")
            script = (
                "V=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits "
                "2>/dev/null | awk '{s+=$1} END {print s+0}');"
                "R=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo);"
                f"M=$(stat -c %s {shlex.quote(model_path)} 2>/dev/null || echo 0);"
                "echo \"VRAM_MIB=$V RAM_MIB=$R MODEL_B=$M\"")
            rc, out, err = await self._ssh(script, timeout=30)
            if rc != 0:
                return {}, f"probe failed: {short(err, 120)}"
            vals = dict(line.split("=", 1) for line in out.split() if "=" in line)
            vram_mib = int(vals.get("VRAM_MIB", 0) or 0)
            ram_mib = int(vals.get("RAM_MIB", 0) or 0)
            model_b = int(vals.get("MODEL_B", 0) or 0)
            has_mmproj = bool(kvs.get("mmproj"))
            mmproj_b = 0
            if has_mmproj:
                rc2, out2, _ = await self._ssh(
                    f"stat -c %s {shlex.quote(kvs['mmproj'])} 2>/dev/null || echo 0",
                    timeout=15)
                try:
                    mmproj_b = int(out2.strip() or 0)
                except ValueError:
                    mmproj_b = 0
            total_b = model_b + mmproj_b
            vram_b = vram_mib * 1024 * 1024
            kv_type = "q4_0" if (vram_b == 0 or total_b > vram_b * 0.8) else "q8_0"
            try:
                ctx = int(kvs.get("ctx-size", "0"))
            except ValueError:
                ctx = 0
            if ctx >= 131072:
                kv_type = "q4_0"
                note = " (large ctx-size → q4_0 KV)"
            if ram_mib and total_b > ram_mib * 1024 * 1024 * 0.9:
                note = " (model near RAM limit — keep ctx modest)"
            updates = {"flash-attn": "on", "n-gpu-layers": "99",
                       "cache-type-k": kv_type, "cache-type-v": kv_type,
                       "ubatch-size": "256" if kv_type == "q4_0" else "512"}
            if has_mmproj and "mmproj-device" not in kvs:
                updates["mmproj-device"] = "none"
            note = (f"detected GPU {vram_mib / 1024:.0f} GiB, RAM {ram_mib / 1024:.0f} GiB, "
                    f"model {total_b / 2**30:.1f} GiB → {kv_type} KV cache{note}")
        elif rid == "safe":
            updates = {"flash-attn": "on", "jinja": "true", "n-gpu-layers": "99",
                       "cache-type-k": "q8_0", "cache-type-v": "q8_0"}
        elif rid == "bigctx":
            updates = {"flash-attn": "on", "n-gpu-layers": "99",
                       "cache-type-k": "q4_0", "cache-type-v": "q4_0",
                       "ubatch-size": "256"}
        elif rid == "speed":
            updates = {"flash-attn": "on", "n-gpu-layers": "99",
                       "cache-type-k": "q8_0", "cache-type-v": "q8_0",
                       "ubatch-size": "512"}
        elif rid == "vision":
            updates = {"flash-attn": "on", "n-gpu-layers": "99",
                       "cache-type-k": "q4_0", "cache-type-v": "q4_0",
                       "mmproj-device": "none"}
        return updates, note

    def _apply_updates(self, section: str, updates: dict[str, str]) -> None:
        for key, value in updates.items():
            self._set_ini_kv(section, key, value)
        self._mark_dirty()
        if self.current_section() == section:
            self.render_keys()

    @work(exclusive=True, group="cfg")
    async def preview_recipe(self) -> None:
        rid = select_value(self.query_one("#recipe", Select))
        section = self.current_section()
        if rid not in RECIPES:
            self.notify("pick a preset first", severity="error")
            return
        if not section:
            self.notify("pick a model section first", severity="error")
            return
        self._collect_keys()
        self._set_status(f"computing '{rid}' for [{section}] …")
        updates, note = await self._compute_recipe(rid, section)
        if not updates:
            self.notify(note or "recipe produced no settings", severity="error")
            self._set_status(note or "recipe failed")
            return
        chosen = await self.push_screen_wait(RecipePreviewScreen(
            f"Apply '{rid}' to [{section}]",
            note or RECIPES[rid], updates))
        if not chosen:
            return
        self._apply_updates(section, chosen)
        self._set_status(
            f"applied {len(chosen)} settings to [{section}] — review, then Save + Restart")
        self._recipe_desc(
            f"applied {len(chosen)} settings to [{section}]. Review below, then Save + Restart.")
        self.notify(f"preset applied to [{section}] — review, then Save")

    @work(exclusive=True, group="cfg")
    async def apply_recipe(self) -> None:
        """Apply the selected recipe directly (used by scripts/live test)."""
        rid = select_value(self.query_one("#recipe", Select))
        section = self.current_section()
        if rid not in RECIPES:
            self.notify("pick a preset first", severity="error")
            return
        if not section:
            self.notify("pick a model section first", severity="error")
            return
        self._collect_keys()
        updates, note = await self._compute_recipe(rid, section)
        if not updates:
            self.notify(note or "recipe failed", severity="error")
            return
        self._apply_updates(section, updates)
        self._set_status(f"applied '{rid}' to [{section}] — review rows, then Save + Restart")
        self._recipe_desc(f"applied {len(updates)} settings to [{section}]. {note} "
                          f"Review below, then Save + Restart.")
        self.notify(f"preset applied to [{section}] — review, then Save")

