"""Settings dialog handling and one-shot prompt tests."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
from textual import work
from textual.widgets import Checkbox, Select, Static, TextArea

from llama_themes import THEMES, THEME_NAMES
from .config import (
    ENGINE_CONFIG_FIELDS,
    SERVER_FIELDS,
    active_profile,
    normalize_engine_configs,
    save_profile_name,
)
from .helpers import select_value, short
from .screens import PickerScreen, SettingsScreen

class SettingsTestMixin:

    # ---------------- settings / theme ----------------

    @work(exclusive=True, group="settings")
    async def open_settings(self) -> None:
        profile = active_profile(self.cfg) or {}
        dialog_server = self.active_server
        dialog_profile = profile.get("id")
        dialog_cfg = dict(self.cfg)
        dialog_cfg["_profile_name"] = profile.get("name", "")
        dialog_cfg["_engine_id"] = self.engine_id
        dialog_engine_configs = normalize_engine_configs(
            profile.get("engine_configs"),
            {field: self.cfg.get(field) for field in ENGINE_CONFIG_FIELDS},
            self.cfg.get("models_dir"))
        dialog_cfg["_engine_configs"] = dialog_engine_configs
        dialog_fields = {field: self.cfg.get(field) for field in SERVER_FIELDS}
        result = await self.push_screen_wait(SettingsScreen(dialog_cfg))
        if not result:
            return
        if (self.active_server != dialog_server
                or self.cfg.get("active_server") != dialog_server
                or (active_profile(self.cfg) or {}).get("id") != dialog_profile):
            self.notify("server changed while settings were open — nothing saved",
                        severity="warning")
            return
        if any(self.cfg.get(field) != value
               for field, value in dialog_fields.items()):
            self.notify(
                "server settings changed while the dialog was open — nothing saved",
                severity="warning")
            return
        current_engine_configs = normalize_engine_configs(
            (active_profile(self.cfg) or {}).get("engine_configs"),
            {field: self.cfg.get(field) for field in ENGINE_CONFIG_FIELDS},
            self.cfg.get("models_dir"))
        if current_engine_configs != dialog_engine_configs:
            self.notify(
                "server settings changed while the dialog was open — nothing saved",
                severity="warning")
            return
        new_name = str(result.pop("server_name", "")).strip()
        if new_name and new_name != profile.get("name", ""):
            save_profile_name(self.cfg, new_name)
        engine_configs = result.pop("engine_configs", None)
        if isinstance(engine_configs, dict):
            normalized = normalize_engine_configs(
                engine_configs,
                {field: self.cfg.get(field) for field in ENGINE_CONFIG_FIELDS},
                self.cfg.get("models_dir"))
            profile["engine_configs"] = normalized
            self.cfg["engine_configs"] = normalized
        self.cfg.update(result)
        self._sync_from_cfg()
        self._apply_theme()
        self._persist()
        self._sync_sidebar_inputs()
        self._refresh_server_select()
        self._reset_backend_state("settings saved — reconnecting")
        self.connect()

    @work(exclusive=True, group="settings")
    async def pick_theme(self) -> None:
        options: list[tuple[str, str, str]] = []
        for name in THEME_NAMES:
            for mode in ("dark", "light"):
                colors = THEMES[name][mode]
                options.append((
                    f"{name}|{mode}",
                    f"{name} · {mode}",
                    f"primary {colors['primary']}  bg {colors['background']}"))
        picked = await self.push_screen_wait(PickerScreen(
            "OpenCode themes", options,
            subtitle="palettes extracted from the opencode TUI"))
        if not picked or "|" not in picked:
            return
        base, mode = picked.split("|", 1)
        self.cfg["theme"] = base
        self.cfg["theme_mode"] = mode
        self._apply_theme()
        self._persist()
        self._set_status(f"theme: {base} ({mode})")
        self.notify(f"theme: {base} ({mode})")

    # ---------------- test prompt ----------------

    def cancel_test(self) -> None:
        if self._test_cancel is not None:
            self._test_cancel.set()
            self._set_status("stopping test prompt…")

    def clear_test(self) -> None:
        try:
            self.query_one("#testresult", Static).update("")
            self.query_one("#testmeta", Static).update("")
        except Exception:
            pass

    @work(exclusive=True, group="test")
    async def send_test(self) -> None:
        self._test_done = False
        self._test_cancel = asyncio.Event()
        self._test_text = ""
        self._test_usage = {}
        model = select_value(self.query_one("#testmodel", Select)) if self._models else ""
        if not model and self._models:
            model = str(self._models[0].get("id", ""))
        prompt = self.query_one("#testprompt", TextArea).text
        result = self.query_one("#testresult", Static)
        meta = self.query_one("#testmeta", Static)
        if not model:
            self.notify("no model selected", severity="error")
            self._test_done = True
            return
        try:
            max_tokens = int(select_value(self.query_one("#testmaxtokens", Select)) or 256)
        except ValueError:
            max_tokens = 256
        try:
            temperature = float(select_value(self.query_one("#testtemp", Select)) or 0.2)
        except ValueError:
            temperature = 0.2
        stream = bool(self.query_one("#teststream", Checkbox).value)
        result.update("")
        meta.update("generating …")
        self._set_status(f"test prompt → {model} …")
        t0 = time.time()
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
        }
        error_text = ""
        try:
            timeout = httpx.Timeout(600, connect=15)
            async with httpx.AsyncClient(timeout=timeout,
                                         headers=self._auth_headers()) as client:
                if stream:
                    async with client.stream(
                            "POST", f"{self.backend_url}/v1/chat/completions",
                            json=payload) as resp:
                        resp.raise_for_status()
                        last_update = 0.0
                        async for line in resp.aiter_lines():
                            if self._test_cancel.is_set():
                                break
                            if not line.startswith("data:"):
                                continue
                            raw = line[5:].strip()
                            if not raw or raw == "[DONE]":
                                continue
                            try:
                                chunk = json.loads(raw)
                            except json.JSONDecodeError:
                                continue
                            usage = chunk.get("usage")
                            if isinstance(usage, dict):
                                self._test_usage.update(usage)
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue
                            delta = choices[0].get("delta") or {}
                            piece = delta.get("content") or ""
                            if piece:
                                self._test_text += piece
                            now = time.time()
                            if now - last_update > 0.08:
                                last_update = now
                                result.update(self._test_text)
                                elapsed = now - t0
                                meta.update(f"{elapsed:.1f}s · streaming · "
                                            f"{len(self._test_text)} chars")
                else:
                    resp = await client.post(
                        f"{self.backend_url}/v1/chat/completions", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    choices = data.get("choices") or [{}]
                    self._test_text = (choices[0].get("message") or {}).get("content", "")
                    self._test_usage = data.get("usage") or {}
                    result.update(self._test_text)
        except Exception as exc:
            error_text = str(exc)
            result.update(f"error: {exc}")
        elapsed = time.time() - t0
        if error_text:
            meta.update(f"[red]error after {elapsed:.1f}s[/red]")
            self._set_status(f"test failed: {short(error_text, 140)}")
            self.notify(error_text, severity="error")
        else:
            usage = self._test_usage or {}
            tokens = usage.get("completion_tokens")
            if tokens:
                speed = f"{float(tokens) / elapsed:.1f} tok/s"
            else:
                approx = max(1, len(self._test_text) // 4)
                speed = f"~{approx / elapsed:.1f} tok/s"
            if self._test_cancel.is_set():
                meta.update(f"[yellow]stopped[/yellow] · {elapsed:.1f}s · {speed}")
                self._set_status(f"test stopped after {elapsed:.1f}s")
            else:
                meta.update(f"{elapsed:.1f}s · {speed} · "
                            f"{usage.get('completion_tokens', '?')} tokens")
                self._set_status(f"test ok — {elapsed:.1f}s {speed}")
        self._test_done = True
        self._test_cancel = None

