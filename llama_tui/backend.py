"""Backend status, model actions, live events, logs, SSH machine info."""

from __future__ import annotations

import asyncio
import json
import shlex
import time

import httpx
from rich.markup import escape
from textual import work
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Input,
    Select,
    Static,
    TabbedContent,
    TextArea,
)

from .engines import (
    AUTO_ENGINE,
    ENGINE_LABELS,
    ENGINES,
    engine_from_processes,
    load_requests,
    model_state,
    parse_models,
    parse_ollama_models,
    process_grep_command,
    resolve_engine,
    unload_requests,
    strata_config_models,
)
from .helpers import ANSI_RE, human_ctx, select_value, short
from .screens import ConfirmScreen

class BackendMixin:

    # ---------------- backend status ----------------

    @work(exclusive=True, group="connect")
    async def connect(self, attempts: int = 1, delay: float = 2.0) -> None:
        session = getattr(self, "_session", 0)
        self._set_status(f"checking {self.backend_url} …")
        ok = False
        for attempt in range(1, max(1, attempts) + 1):
            ok = await self._fetch_models()
            if session != getattr(self, "_session", 0):
                return
            if ok or attempt >= attempts:
                break
            self._set_status(
                f"waiting for backend … retry {attempt}/{attempts} in {delay:.0f}s")
            await asyncio.sleep(delay)
            if session != getattr(self, "_session", 0):
                return
        if not ok:
            self._update_chips()
            return
        self._set_status(
            f"backend up — {len(self._models)} model(s) registered · loading ssh/config…")
        self.fetch_logs()
        self.load_ini()
        self.test_ssh()
        self.stream_events()

    def _client_timeout(self, value: float = 12) -> httpx.Timeout:
        return httpx.Timeout(value, connect=8)

    async def _strata_config_models(self, health: object) -> list[dict]:
        """Offer the run config's model while Strata reports an empty list.

        Strata unloads the engine when another program takes the GPU, and
        /v1/models is then empty. The configured run JSON still names the
        model, so the profile stays selectable and Load can restart the engine.
        """
        path = str(getattr(self, "ini_path", "") or "").strip()
        if not path:
            return []
        text = str(getattr(self, "_strata_config_text", "") or "")
        if not text or getattr(self, "_strata_config_path", "") != path:
            try:
                rc, out, _err = await self._ssh(
                    f"cat {shlex.quote(path)}", timeout=10)
            except Exception:
                return []
            if rc != 0 or not out.strip():
                return []
            text = out
            self._strata_config_text = text
            self._strata_config_path = path
        loaded = isinstance(health, dict) and bool(health.get("loaded"))
        return strata_config_models(text, loaded)

    async def _fetch_models(self) -> bool:
        session = getattr(self, "_session", 0)
        url = self.backend_url
        health: object = {}
        headers: dict[str, str] = {}
        payload: object = {}
        tags_payload: object = None
        ps_payload: object = None
        ollama_native = False
        ollama_version_hint = False
        self._ollama_version_hint = False

        processes = ""
        if self.configured_engine == AUTO_ENGINE:
            # Probe before test_ssh() runs at startup, so do not gate on ssh_ok.
            try:
                rc, out, _err = await self._ssh(process_grep_command(), timeout=10)
                if rc == 0:
                    processes = out
            except Exception:
                processes = ""
        if session != getattr(self, "_session", 0):
            return False

        try:
            async with httpx.AsyncClient(timeout=self._client_timeout(10),
                                         headers=self._auth_headers()) as client:
                try:
                    health_resp = await client.get(f"{url}/health")
                    headers.update({str(k).lower(): str(v)
                                    for k, v in health_resp.headers.items()})
                    if health_resp.status_code < 400:
                        try:
                            health = health_resp.json()
                        except Exception:
                            health = health_resp.text
                except Exception:
                    health = {}
                engine_id = resolve_engine(
                    self.configured_engine, health, headers, processes)
                if (engine_id == "llama"
                        and self.configured_engine == AUTO_ENGINE):
                    # Ollama has no /health. Its version probe is a detection
                    # hint when the SSH process probe found nothing.
                    try:
                        version_resp = await client.get(f"{url}/api/version")
                        if version_resp.status_code < 400:
                            try:
                                version = version_resp.json()
                            except Exception:
                                version = None
                            if isinstance(version, dict) and "version" in version:
                                headers["x-engine-hint"] = "ollama"
                                ollama_version_hint = True
                                engine_id = "ollama"
                    except Exception:
                        pass
                if engine_id == "ollama":
                    # Prefer the native model list; /v1/models stays a fallback.
                    try:
                        tags_resp = await client.get(f"{url}/api/tags")
                        headers.update({str(k).lower(): str(v)
                                        for k, v in tags_resp.headers.items()})
                        tags_resp.raise_for_status()
                        tags_payload = tags_resp.json()
                        if not (isinstance(tags_payload, dict)
                                and isinstance(tags_payload.get("models"), list)):
                            raise ValueError("unexpected /api/tags payload")
                        ollama_native = True
                        try:
                            ps_resp = await client.get(f"{url}/api/ps")
                            if ps_resp.status_code < 400:
                                ps_payload = ps_resp.json()
                                if not (isinstance(ps_payload, dict)
                                        and isinstance(ps_payload.get("models"), list)):
                                    ps_payload = None
                        except Exception:
                            ps_payload = None
                    except Exception:
                        ollama_native = False
                        tags_payload = None
                if (engine_id == "ollama" and not ollama_native
                        and self.configured_engine == AUTO_ENGINE):
                    # Auto-detected Ollama that does not answer /api/tags is a
                    # llama.cpp lookalike (e.g. a stale process line).
                    engine_id = "llama"
                # Keep the version probe result: the restart guard needs it even
                # when the engine id was rewritten to llama above.
                self._ollama_version_hint = ollama_version_hint
                if not ollama_native:
                    resp = await client.get(f"{url}/v1/models")
                    if resp.status_code in (404, 405):
                        resp = await client.get(f"{url}/models")
                    headers.update({str(k).lower(): str(v)
                                    for k, v in resp.headers.items()})
                    resp.raise_for_status()
                    payload = resp.json()
        except Exception as exc:
            if session != getattr(self, "_session", 0):
                return False
            self.backend_up = False
            self._models = []
            self._update_model_table()
            self._update_chips()
            self._set_status(f"backend down: {short(str(exc), 160)}")
            return False

        if session != getattr(self, "_session", 0):
            return False
        was_connected = bool(getattr(self, "backend_up", False))
        self.engine_id = engine_id
        apply_config = getattr(self, "_apply_engine_config", None)
        ini_changed = bool(apply_config(engine_id)) if apply_config else False
        self.backend_up = True
        if engine_id == "ollama" and ollama_native:
            self._models = parse_ollama_models(tags_payload, ps_payload)
        else:
            self._models = parse_models(engine_id, payload)
        if not self._models and engine_id == "strata":
            strata_models = await self._strata_config_models(health)
            if session != getattr(self, "_session", 0):
                return False
            self._models = strata_models
        self._last_models_refresh = time.time()
        self._update_model_table()
        self._update_model_selects()
        apply_engine_ui = getattr(self, "_apply_engine_ui", None)
        if apply_engine_ui is not None:
            apply_engine_ui()
        self._update_chips()
        loaded = sum(1 for m in self._models if model_state(engine_id, m) == "loaded")
        self._set_status(
            f"backend up · {self.engine_label()} — {len(self._models)} preset(s), "
            f"{loaded} loaded · {self.backend_url}")
        load_ini = getattr(self, "load_ini", None)
        if ini_changed and was_connected and load_ini is not None:
            load_ini()
        return True

    @work(exclusive=True, group="models-refresh")
    async def fetch_models(self) -> None:
        await self._fetch_models()

    def _update_model_table(self) -> None:
        try:
            table = self.query_one("#models-table", DataTable)
        except Exception:
            return
        current = self._selected_model_id
        if not current and self._models:
            current = str(self._models[0].get("id", ""))
            self._selected_model_id = current
        table.clear(columns=False)
        if not self._models:
            table.add_row("(none)", "-", "-", "-")
        for model in self._models:
            table.add_row(
                str(model.get("id", "?")),
                model_state(self.engine_id, model),
                human_ctx(model.get("context_length")),
                str(model.get("source", "-")),
            )
        if current:
            for row, model in enumerate(self._models):
                if str(model.get("id", "")) == current:
                    table.move_cursor(row=row, animate=False)
                    self._show_model_details(model)
                    break
        try:
            states = [model_state(self.engine_id, m) for m in self._models]
            loaded = states.count("loaded")
            loading = states.count("loading")
            summary = f"{escape(self.engine_label())} · {len(self._models)} presets · {loaded} loaded"
            if loading:
                summary += f" · {loading} loading"
            url_text = self.backend_url if self.size.width >= 80 else short(self.backend_url, 30)
            summary += f" · {escape(url_text)}"
            self.query_one("#status-summary", Static).update(summary)
            self.query_one("#sb-models", Static).update(
                f"{escape(self.engine_label())} · {len(self._models)} presets · {loaded} loaded")
        except Exception:
            pass
        self._update_model_actions()

    def _update_model_actions(self) -> None:
        try:
            model = self._selected_model()
            state = model_state(self.engine_id, model or {})
            load = self.query_one("#loadmodel", Button)
            unload = self.query_one("#unloadmodel", Button)
            load.disabled = not model or state in ("loaded", "loading") or not self.backend_up
            unload.disabled = not model or state != "loaded" or not self.backend_up
        except Exception:
            pass

    def _update_model_selects(self) -> None:
        ids = [str(m.get("id", "")) for m in self._models if m.get("id")]
        try:
            test = self.query_one("#testmodel", Select)
            current = select_value(test)
            test.set_options([(mid, mid) for mid in ids] or [("(none)", "")])
            if current in ids:
                test.value = current
            elif ids:
                test.value = ids[0]
        except Exception:
            pass

    def _selected_model(self) -> dict | None:
        for model in self._models:
            if str(model.get("id", "")) == self._selected_model_id:
                return model
        return self._models[0] if self._models else None

    def _show_model_details(self, model: dict) -> None:
        status = model.get("status") or {}
        state = model_state(self.engine_id, model)
        arch = model.get("architecture") or {}
        lines = [
            f"[b]{escape(str(model.get('id', '?')))}[/b]",
            f"[dim]engine[/dim]     {escape(self.engine_label())}",
            f"[dim]state[/dim]      {escape(str(state))}",
            f"[dim]context[/dim]    {human_ctx(model.get('context_length'))} tokens",
            f"[dim]source[/dim]     {escape(str(model.get('source', '-')))}",
            f"[dim]modalities[/dim] {escape(', '.join(arch.get('input_modalities') or ['text']))}",
        ]
        memory = model.get("memory") or {}
        if memory:
            lines.append(f"[dim]memory[/dim]     {escape(str(memory.get('status', '?')))}")
        preset = status.get("preset")
        if preset:
            lines += ["", "[b]preset[/b]"]
            preset_lines = str(preset).strip().splitlines()
            lines += [f"[dim]{escape(short(line, 52))}[/dim]" for line in preset_lines[:30]]
        args = status.get("args")
        if args:
            lines += ["", "[b]launch args[/b]"]
            lines.append(f"[dim]{escape(short(' '.join(str(a) for a in args), 160))}[/dim]")
        if not preset and not args:
            lines += ["", "[dim]preset metadata not reported by this router build[/dim]"]
        try:
            self.query_one("#model-details", Static).update("\n".join(lines))
        except Exception:
            pass
        self._update_model_actions()

    def use_selected_for_test(self) -> None:
        model = self._selected_model()
        if not model:
            self.notify("no model selected", severity="error")
            return
        mid = str(model.get("id", ""))
        try:
            select = self.query_one("#testmodel", Select)
            select.value = mid
            self.query_one("#mainpane", TabbedContent).active = "tab-test"
        except Exception:
            pass

    def use_selected_for_config(self) -> None:
        model = self._selected_model()
        if not model:
            self.notify("no model selected", severity="error")
            return
        mid = str(model.get("id", ""))
        try:
            if mid in self.ini.sections:
                self.query_one("#sectionselect", Select).value = mid
            self.query_one("#mainpane", TabbedContent).active = "tab-config"
        except Exception:
            pass

    @work(exclusive=True, group="model-action")
    async def load_selected_model(self) -> None:
        model = self._selected_model()
        if not model:
            self.notify("no model selected", severity="error")
            return
        await self._change_model_state(str(model.get("id", "")), "load")

    @work(exclusive=True, group="model-action")
    async def unload_selected_model(self) -> None:
        model = self._selected_model()
        if not model:
            self.notify("no model selected", severity="error")
            return
        mid = str(model.get("id", ""))
        ok = await self.push_screen_wait(ConfirmScreen(
            "Unload model?",
            f"Unload [b]{escape(mid)}[/b]?\n\n"
            "Active inference sessions for this model stop. Other models stay loaded.",
            danger=True, yes="Unload"))
        if ok:
            await self._change_model_state(mid, "unload")

    async def _change_model_state(self, model_id: str, action: str) -> None:
        session = getattr(self, "_session", 0)
        self._set_status(f"{action}ing {model_id} …")
        candidates = (load_requests(self.engine_id, model_id) if action == "load"
                      else unload_requests(self.engine_id, model_id))
        payload: object = {}
        last_error = ""
        async with httpx.AsyncClient(timeout=self._client_timeout(30),
                                     headers=self._auth_headers()) as client:
            for path, body in candidates:
                try:
                    resp = await client.post(f"{self.backend_url}{path}", json=body)
                except Exception as exc:
                    last_error = short(str(exc), 160)
                    continue
                if resp.status_code in (404, 405, 422):
                    last_error = f"{path}: HTTP {resp.status_code}"
                    continue
                try:
                    payload = resp.json() if resp.content else {}
                except Exception:
                    payload = {}
                if resp.status_code >= 400:
                    last_error = f"{path}: HTTP {resp.status_code}"
                    break
                last_error = ""
                break
        if session != getattr(self, "_session", 0):
            return
        if last_error:
            self._set_status(f"{action} failed: {last_error}")
            self.notify(f"{action} failed: {last_error}", severity="error")
            return
        if isinstance(payload, dict) and payload.get("success") is False:
            self._set_status(f"{action} failed: {payload}")
            self.notify(f"{action} failed: {payload}", severity="error")
            return
        self._set_status(f"{action} requested for {model_id}")
        self.notify(f"{action} requested: {model_id}")
        await asyncio.sleep(1.0)
        if session != getattr(self, "_session", 0):
            return
        await self._fetch_models()

    @work(exclusive=True, group="sse")
    async def stream_events(self) -> None:
        """Follow llama.cpp /models/sse so load/download state updates live."""
        if self.engine_id != "llama":
            return
        session = getattr(self, "_session", 0)
        sse_path = ENGINES["llama"].sse_path
        backoff = 3
        self._sse_running = True
        try:
            while (not self._closing and self.engine_id == "llama"
                   and session == getattr(self, "_session", 0)):
                try:
                    async with httpx.AsyncClient(timeout=None,
                                                 headers=self._auth_headers()) as client:
                        async with client.stream("GET", f"{self.backend_url}{sse_path}") as resp:
                            if resp.status_code == 404:
                                return
                            resp.raise_for_status()
                            backoff = 3
                            async for line in resp.aiter_lines():
                                if session != getattr(self, "_session", 0):
                                    return
                                if self._closing:
                                    return
                                if self.engine_id != "llama":
                                    return
                                if not line.startswith("data:"):
                                    continue
                                raw = line[5:].strip()
                                if not raw or raw == "[DONE]":
                                    continue
                                try:
                                    event = json.loads(raw)
                                except json.JSONDecodeError:
                                    continue
                                self._handle_sse(event)
                except asyncio.CancelledError:
                    raise
                except Exception:
                    if (self._closing or self.engine_id != "llama"
                            or session != getattr(self, "_session", 0)):
                        return
                    await asyncio.sleep(backoff)
                    backoff = min(30, backoff * 2)
        finally:
            self._sse_running = False

    def _handle_sse(self, event: dict) -> None:
        if not isinstance(event, dict):
            return
        kind = str(event.get("event", ""))
        if kind in ("model_status", "download_finished", "download_failed",
                    "download_progress", "model_removed", "model_added"):
            now = time.time()
            if now - self._last_models_refresh > 1.0:
                self._last_models_refresh = now
                self.fetch_models()

    # ---------------- logs ----------------

    @work(exclusive=True, group="logs")
    async def fetch_logs(self) -> None:
        session = getattr(self, "_session", 0)
        if not str(self.log_path or "").strip():
            self._log_raw = "(no log path configured for this engine)"
            self._render_logs()
            return
        rc, out, err = await self._ssh(
            f"tail -n 400 {shlex.quote(self.log_path)} 2>/dev/null")
        if session != getattr(self, "_session", 0):
            return
        if rc != 0:
            self._log_raw = f"(cannot read {self.log_path})\n{err}"
        else:
            self._log_raw = out or "(empty log)"
        self._render_logs()

    def _render_logs(self) -> None:
        try:
            query = self.query_one("#logfilter", Input).value.strip().lower()
            clean = ANSI_RE.sub("", self._log_raw).replace("\r", "")
            lines = clean.splitlines()
            if query:
                lines = [line for line in lines if query in line.lower()]
            text = "\n".join(lines) if lines else "(no log lines match)"
            area = self.query_one("#logarea", TextArea)
            area.load_text(text)
            if bool(self.query_one("#logfollow", Checkbox).value):
                area.scroll_end(animate=False)
        except Exception:
            pass

    # ---------------- ssh machine info ----------------

    @work(exclusive=True, group="ssh")
    async def test_ssh(self) -> None:
        session = getattr(self, "_session", 0)
        models_dir = str(self.models_dir or "").strip()
        disk_probe = (
            f"echo ---DISK---; df -h {shlex.quote(models_dir)} | tail -1; "
            if models_dir
            else "echo ---DISK---; echo 'disk not configured'; ")
        script = (
            f"{disk_probe}"
            "echo ---GPU---; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu "
            "--format=csv,noheader 2>/dev/null || echo 'no nvidia-smi'; "
            f"echo ---PROC---; {process_grep_command()}"
        )
        rc, out, err = await self._ssh(script, timeout=30)
        if session != getattr(self, "_session", 0):
            return
        if rc != 0:
            self.ssh_ok = False
            self._update_chips()
            try:
                self.query_one("#machineinfo", Static).update(
                    f"[red]SSH failed[/red]\n[dim]{escape(short(err, 180))}[/dim]")
            except Exception:
                pass
            self._set_status("ssh failed — check user/host")
            return
        self.ssh_ok = True
        self._update_chips()
        parts: dict[str, list[str]] = {}
        current = ""
        for line in out.splitlines():
            if line.startswith("---") and line.endswith("---"):
                current = line.strip("-")
                parts[current] = []
            elif current and line.strip():
                parts[current].append(line.strip())
        disk = parts.get("DISK", [""])[0]
        gpus = parts.get("GPU", [])
        procs = parts.get("PROC", [])
        lines = [f"[dim]disk[/dim] {escape(disk)}"]
        if gpus and gpus[0] != "no nvidia-smi":
            for gpu in gpus[:3]:
                lines.append(f"[dim]gpu[/dim]  {escape(short(gpu, 46))}")
        else:
            lines.append("[dim]gpu  none reported[/dim]")
        detected = engine_from_processes("\n".join(procs))
        engine_changed = bool(
            detected and self.configured_engine == AUTO_ENGINE
            and detected != self.engine_id)
        if engine_changed:
            self.engine_id = detected
            apply_config = getattr(self, "_apply_engine_config", None)
            ini_changed = bool(apply_config(detected)) if apply_config else False
            if ini_changed and getattr(self, "backend_up", False):
                load_ini = getattr(self, "load_ini", None)
                if load_ini is not None:
                    load_ini()
            self.fetch_models()
            self._update_model_table()
            self._update_model_selects()
            self._update_chips()
            apply_engine_ui = getattr(self, "_apply_engine_ui", None)
            if apply_engine_ui is not None:
                apply_engine_ui()
        label = ENGINE_LABELS.get(detected or self.engine_id, self.engine_id)
        if procs:
            lines.append(f"[green]{escape(label)} running[/green]")
            for proc in procs[:3]:
                lines.append(f"[dim]{escape(short(proc, 60))}[/dim]")
        else:
            lines.append("[red]router not running[/red]")
        try:
            self.query_one("#machineinfo", Static).update("\n".join(lines))
            self.query_one("#modelsdir", Static).update(
                f"[dim]{escape(self.models_dir)}[/dim]\n[dim]{escape(self.log_path)}[/dim]")
        except Exception:
            pass
        if engine_changed:
            self._set_status(f"engine: {self.engine_label()} (detected)")
            if detected == "llama" and not self._sse_running:
                self.stream_events()
        else:
            self._set_status("ssh ok")

