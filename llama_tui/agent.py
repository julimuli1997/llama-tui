"""OpenCode harness sidecar: HTTP client, service lifecycle, agent tab logic.

The harness runs as a separate ``opencode serve`` process (or the shared
background service). This module only talks HTTP to it: sessions, prompts,
the SSE event stream, permission replies and interrupts. Inference still
goes through the configured providers (e.g. the llama.cpp router).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import secrets
import shutil
import socket
import time
from pathlib import Path
from typing import Any, AsyncIterator
from urllib.parse import urlsplit

import httpx
from rich.markup import escape
from textual import work
from textual.widgets import Input, Select, Static, TextArea

from .helpers import LOOPBACK_HOSTS, normalize_url, select_value, short, strip_userinfo
from .screens import PermissionScreen

# Model <Select> values pack provider and id with a unit separator; model ids
# may contain "/" but not control characters.
MODEL_SEP = "\x1f"


def find_opencode_bin() -> str:
    """Locate the opencode CLI: PATH first, then the installer default."""
    found = shutil.which("opencode")
    if found:
        return found
    candidate = Path.home() / ".opencode" / "bin" / "opencode"
    if candidate.exists():
        return str(candidate)
    return ""


def service_password() -> str:
    """Shared-service Basic password from ~/.config/opencode/service.json."""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    root = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    try:
        data = json.loads((root / "opencode" / "service.json").read_text())
    except Exception:
        return ""
    password = data.get("password") if isinstance(data, dict) else ""
    return password if isinstance(password, str) else ""


def password_for_url(url: str) -> str:
    """Server password for a URL.

    The env password is only sent over https or to loopback — never in
    cleartext to a remote host. The local service file password is
    loopback-only.
    """
    parts = urlsplit(normalize_url(url))
    host = (parts.hostname or "").lower()
    loopback = host in LOOPBACK_HOSTS
    env_pw = os.environ.get("OPENCODE_SERVER_PASSWORD", "").strip()
    if env_pw and (loopback or parts.scheme.lower() == "https"):
        return env_pw
    if loopback:
        return service_password()
    return ""


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def parse_service_url(text: str) -> str:
    """First http(s) URL in `opencode service status` output, or ""."""
    for token in re.split(r"\s+", text or ""):
        token = token.strip().strip(".,;\"'")
        if token.startswith(("http://", "https://")):
            return token.rstrip("/")
    return ""


def model_select_value(info: dict) -> str:
    provider = str(info.get("providerID") or "")
    model_id = str(info.get("id") or info.get("modelID") or "")
    if not provider or not model_id:
        return ""
    return provider + MODEL_SEP + model_id


def parse_model_select(value: str) -> dict | None:
    if not value or MODEL_SEP not in value:
        return None
    provider, model_id = value.split(MODEL_SEP, 1)
    if not provider or not model_id:
        return None
    return {"id": model_id, "providerID": provider}


def _tool_input_short(value: Any, width: int = 120) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False)
    except (TypeError, ValueError):
        text = str(value)
    return short(text, width)


def _content_text(content: Any) -> str:
    parts: list[str] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, dict):
                text = item.get("text") or item.get("content") or ""
                if isinstance(text, str) and text:
                    parts.append(text)
    elif isinstance(content, str):
        parts.append(content)
    return "\n".join(parts)


def transcript_from_messages(messages: list[dict]) -> str:
    """Render session messages as plain transcript text (no markup)."""
    blocks: list[str] = []
    for message in messages or []:
        if not isinstance(message, dict):
            continue
        mtype = str(message.get("type") or "")
        if mtype == "user":
            text = str(message.get("text") or "").strip()
            if text:
                blocks.append(f"you:\n{text}")
        elif mtype == "assistant":
            for part in message.get("content") or []:
                if not isinstance(part, dict):
                    continue
                ptype = str(part.get("type") or "")
                if ptype == "text":
                    text = str(part.get("text") or "").strip()
                    if text:
                        blocks.append(text)
                elif ptype == "reasoning":
                    text = str(part.get("text") or "").strip()
                    if text:
                        blocks.append(f"[thinking]\n{text}")
                elif ptype == "tool":
                    name = str(part.get("name") or "tool")
                    state = part.get("state") if isinstance(part.get("state"), dict) else {}
                    status = str(state.get("status") or "running")
                    line = f"⚙ {name} ({status})"
                    inp = _tool_input_short(state.get("input")) if state.get("input") else ""
                    if inp and inp != "{}":
                        line += f"  {inp}"
                    if status == "completed":
                        out = _content_text(state.get("content")).strip()
                        if out:
                            line += f"\n{short(out, 500)}"
                    elif status == "error":
                        err = state.get("error") if isinstance(state.get("error"), dict) else {}
                        line += f"\n✗ {short(str(err.get('message') or 'tool failed'), 300)}"
                    blocks.append(line)
            err = message.get("error")
            if isinstance(err, dict) and err.get("message"):
                blocks.append(f"error: {short(str(err['message']), 300)}")
        elif mtype == "shell":
            text = _content_text(message.get("content")).strip()
            if text:
                blocks.append(f"$ {short(text, 300)}")
    return "\n\n".join(blocks)


def event_session_id(event: dict) -> str:
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    return str(data.get("sessionID") or "")


def format_event_line(event: dict) -> str:
    """One transcript line for a live event, or "" when it adds nothing."""
    etype = str(event.get("type") or "")
    data = event.get("data") if isinstance(event.get("data"), dict) else {}
    if etype == "session.tool.input.started":
        return f"⚙ {data.get('name') or 'tool'} …"
    if etype == "session.tool.called":
        inp = _tool_input_short(data.get("input"))
        return f"⚙ {inp}" if inp and inp != "{}" else ""
    if etype == "session.tool.success":
        out = _content_text(data.get("content")).strip()
        return f"✓ {short(out, 300)}" if out else "✓ done"
    if etype == "session.tool.failed":
        err = data.get("error") if isinstance(data.get("error"), dict) else {}
        return f"✗ {short(str(err.get('message') or 'tool failed'), 300)}"
    if etype == "session.execution.failed":
        err = data.get("error") if isinstance(data.get("error"), dict) else {}
        return f"error: {short(str(err.get('message') or 'execution failed'), 300)}"
    if etype == "session.execution.interrupted":
        return "interrupted"
    if etype == "session.retry.scheduled":
        return "retrying …"
    if etype == "session.compaction.started":
        return "compacting context …"
    return ""


class OpenCodeClient:
    """Thin async HTTP client for the OpenCode V2 service API."""

    def __init__(self, base_url: str, transport: Any = None,
                 password: str = "") -> None:
        self.base_url = normalize_url(base_url)
        self._transport = transport
        self._password = password

    def _client(self, timeout: float = 30) -> httpx.AsyncClient:
        headers = {}
        if self._password:
            token = base64.b64encode(
                f"opencode:{self._password}".encode()).decode()
            headers["Authorization"] = f"Basic {token}"
        # Never route loopback harness traffic (Basic credentials included)
        # through HTTP_PROXY/HTTPS_PROXY from the inherited environment.
        host = (urlsplit(self.base_url).hostname or "").lower()
        return httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout, connect=10),
            transport=self._transport,
            headers=headers,
            trust_env=host not in LOOPBACK_HOSTS,
        )

    @staticmethod
    def _unwrap(resp: httpx.Response) -> Any:
        try:
            body = resp.json()
        except ValueError:
            body = None
        if resp.status_code >= 400:
            message = ""
            if isinstance(body, dict):
                for key in ("message", "error", "detail"):
                    value = body.get(key)
                    if isinstance(value, str) and value:
                        message = value
                        break
                    if isinstance(value, dict) and value.get("message"):
                        message = str(value["message"])
                        break
            if not message:
                message = resp.text.strip()[:200] or f"HTTP {resp.status_code}"
            raise RuntimeError(f"opencode {resp.status_code}: {short(message, 220)}")
        if isinstance(body, dict) and "data" in body:
            return body["data"]
        return body

    async def request(self, method: str, path: str, json_body: Any = None,
                      timeout: float = 30, params: dict | None = None) -> Any:
        async with self._client(timeout) as client:
            resp = await client.request(method, path, json=json_body, params=params)
        return self._unwrap(resp)

    async def info(self) -> dict:
        data = await self.request("GET", "/api/info", timeout=10)
        return data if isinstance(data, dict) else {}

    async def list_sessions(self) -> list[dict]:
        data = await self.request("GET", "/api/session?limit=50&parentID=null")
        return data if isinstance(data, list) else []

    async def create_session(self, directory: str, agent: str = "",
                             model: dict | None = None, title: str = "") -> dict:
        body: dict[str, Any] = {"location": {"directory": directory}}
        if title:
            body["title"] = title
        if agent:
            body["agent"] = agent
        if model:
            body["model"] = model
        data = await self.request("POST", "/api/session", body)
        return data if isinstance(data, dict) else {}

    async def list_messages(self, session_id: str) -> list[dict]:
        data = await self.request(
            "GET", f"/api/session/{session_id}/message?limit=200&order=asc")
        return data if isinstance(data, list) else []

    async def list_models(self, directory: str = "") -> list[dict]:
        params = {"location[directory]": directory} if directory else None
        data = await self.request("GET", "/api/model", params=params)
        return data if isinstance(data, list) else []

    async def list_agents(self, directory: str = "") -> list[dict]:
        params = {"location[directory]": directory} if directory else None
        data = await self.request("GET", "/api/agent", params=params)
        return data if isinstance(data, list) else []

    async def prompt(self, session_id: str, text: str) -> None:
        await self.request("POST", f"/api/session/{session_id}/prompt",
                           {"text": text})

    async def interrupt(self, session_id: str) -> None:
        await self.request("POST", f"/api/session/{session_id}/interrupt")

    async def reply_permission(self, session_id: str, request_id: str,
                               decision: str) -> None:
        await self.request(
            "POST",
            f"/api/session/{session_id}/permission/{request_id}/reply",
            {"decision": decision})

    async def stream_events(self) -> AsyncIterator[dict]:
        """Yield parsed V2Event dicts from the SSE stream until cancelled."""
        async with self._client(timeout=httpx.Timeout(600, connect=10)) as client:
            async with client.stream("GET", "/api/event") as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    self._unwrap(resp)  # raises with server message
                buffer: list[str] = []
                async for line in resp.aiter_lines():
                    if line.startswith("data:"):
                        buffer.append(line[5:].strip())
                    elif not line and buffer:
                        raw = "\n".join(buffer)
                        buffer = []
                        try:
                            event = json.loads(raw)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(event, dict):
                            yield event
                if buffer:
                    try:
                        event = json.loads("\n".join(buffer))
                    except json.JSONDecodeError:
                        event = None
                    if isinstance(event, dict):
                        yield event


class AgentMixin:
    """Agent tab: connect to the harness, drive sessions, show the stream."""

    # ---------------- connection / lifecycle ----------------

    def _agent_dir(self) -> str:
        raw = ""
        try:
            raw = self.query_one("#agentdir", Input).value.strip()
        except Exception:
            pass
        raw = raw or str(getattr(self, "opencode_dir", "") or "")
        return str(Path(raw).expanduser().resolve()) if raw else str(Path.cwd())

    async def _agent_spawn(self, directory: str) -> tuple[str, Any]:
        binary = find_opencode_bin()
        if not binary:
            raise RuntimeError(
                "opencode CLI not found — install OpenCode or set a server URL "
                "in settings (opencode_server_url)")
        if not Path(directory).is_dir():
            raise RuntimeError(f"workspace directory does not exist: {directory}")
        # free_port() has a TOCTOU race: another process may win the port
        # before serve binds. Retry with a fresh port, and only trust a
        # server whose /api/info advertises the port we asked for.
        last_error = "opencode serve did not answer within 25s"
        for _attempt in range(3):
            self._agent_shutdown()
            port = free_port()
            password = secrets.token_hex(24)
            env = dict(os.environ)
            env["OPENCODE_SERVER_PASSWORD"] = password
            proc = await asyncio.create_subprocess_exec(
                binary, "serve", "--hostname", "127.0.0.1", "--port", str(port),
                cwd=directory, env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL)
            self._agent_proc = proc
            url = f"http://127.0.0.1:{port}"
            self._agent_spawn_url = url
            self._agent_spawn_password = password
            client = OpenCodeClient(url, password=password)
            deadline = time.time() + 25
            info: dict = {}
            while time.time() < deadline:
                if proc.returncode is not None:
                    last_error = (
                        f"opencode serve exited early (code {proc.returncode})")
                    break
                try:
                    info = await client.info()
                    break
                except Exception:
                    await asyncio.sleep(0.4)
            else:
                proc.kill()
                await proc.wait()
                continue
            advertised = info.get("urls") if isinstance(info.get("urls"), list) else []
            server_pid = info.get("pid")
            pid_ok = (not isinstance(server_pid, int)
                      or getattr(proc, "pid", None) in (None, server_pid))
            if proc.returncode is None and pid_ok and any(
                    str(u).rstrip("/").endswith(f":{port}") for u in advertised):
                return url, proc
            if proc.returncode is None:
                last_error = "server on the chosen port did not identify as ours"
                proc.kill()
                await proc.wait()
        raise RuntimeError(last_error)

    async def _agent_discover_shared(self) -> str:
        binary = find_opencode_bin()
        if not binary:
            return ""
        try:
            proc = await asyncio.create_subprocess_exec(
                binary, "service", "status",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT)
            out, _ = await asyncio.wait_for(proc.communicate(), 10)
        except Exception:
            return ""
        return parse_service_url(out.decode(errors="replace"))

    @work(exclusive=True, group="agent")
    async def agent_connect(self) -> None:
        self._agent_set_meta("connecting …")
        directory = self._agent_dir()
        configured = strip_userinfo(
            normalize_url(str(getattr(self, "opencode_server_url", "") or "")))
        url = configured
        try:
            if url:
                client = OpenCodeClient(url, password=password_for_url(url))
                await client.info()
            else:
                shared = await self._agent_discover_shared()
                if shared:
                    url = shared
                    client = OpenCodeClient(
                        url, password=password_for_url(url))
                    await client.info()
                else:
                    url, proc = await self._agent_spawn(directory)
                    self._agent_proc = proc
                    client = OpenCodeClient(
                        url, password=getattr(self, "_agent_spawn_password", ""))
        except Exception as exc:
            self._agent_client = None
            self._agent_set_meta(f"connect failed: {exc}")
            self.notify(str(exc), severity="error", markup=False)
            self._agent_chip(False)
            return
        host = (urlsplit(url).hostname or "").lower()
        if host in LOOPBACK_HOSTS and not Path(directory).is_dir():
            self._agent_client = None
            self._agent_shutdown()
            self._agent_chip(False)
            self._agent_set_meta(
                f"connect failed: workspace does not exist locally: {directory}")
            self.notify("workspace directory does not exist on this machine",
                        severity="error")
            return
        if getattr(self, "_agent_proc", None) is not None and \
                url != getattr(self, "_agent_spawn_url", ""):
            # Reconnecting elsewhere: retire the previously spawned serve.
            # (Same-URL spawn just above must NOT be shut down here.)
            self._agent_shutdown()
        self._agent_client = client
        self._agent_url = url
        self._agent_chip(True)
        self._agent_set_meta(f"{url} · {directory}")
        self._set_status(f"opencode harness connected at {escape(url)}")
        self._agent_events()
        self._agent_perm_loop()
        await self._agent_refresh_lists_impl()

    @work(exclusive=True, group="agent")
    async def _agent_refresh_lists(self) -> None:
        await self._agent_refresh_lists_impl()

    async def _agent_refresh_lists_impl(self) -> None:
        client = getattr(self, "_agent_client", None)
        if client is None:
            return
        directory = self._agent_dir()
        try:
            sessions = await client.list_sessions()
            agents = []
            models = []
            # Model/agent lists are scoped to the workspace location and can
            # lag plugin settlement on a fresh server; retry briefly.
            for _attempt in range(4):
                agents = await client.list_agents(directory)
                models = await client.list_models(directory)
                if agents or models:
                    break
                await asyncio.sleep(0.8)
        except Exception as exc:
            self._agent_set_meta(f"list failed: {exc}")
            return
        self._agent_sessions = sessions
        self._agent_session_ids = [str(s.get("id") or "") for s in sessions
                                   if isinstance(s, dict)]
        self._agent_agents = agents
        self._agent_models = models
        self._agent_loading_select = True
        try:
            session_select = self.query_one("#agentsession", Select)
            options = []
            for session in sessions:
                sid = str(session.get("id") or "")
                title = str(session.get("title") or "").strip() or sid[-8:]
                options.append((f"{short(title, 48)}", sid))
            current = select_value(session_select)
            session_select.set_options(options)
            if current and any(v == current for _l, v in options):
                session_select.value = current
            elif options:
                session_select.value = options[0][1]
            else:
                session_select.clear()
        except Exception:
            pass
        finally:
            self._agent_loading_select = False
        try:
            agent_select = self.query_one("#agentagent", Select)
            agent_options = []
            for agent in agents:
                if not isinstance(agent, dict) or agent.get("hidden"):
                    continue
                aid = str(agent.get("id") or agent.get("name") or "")
                if aid:
                    name = str(agent.get("name") or "").strip()
                    label = name or ("Build" if aid == "build" else aid)
                    agent_options.append((label, aid))
            current = select_value(agent_select)
            agent_select.set_options(agent_options)
            if agent_options:
                picked = current if current in {v for _l, v in agent_options} else None
                if picked is None and "build" in {v for _l, v in agent_options}:
                    picked = "build"
                agent_select.value = picked or agent_options[0][1]
            else:
                agent_select.clear()
        except Exception:
            pass
        try:
            model_select = self.query_one("#agentmodel", Select)
            model_options = [("(server default)", "")]
            for model in models:
                if not isinstance(model, dict):
                    continue
                value = model_select_value(model)
                if not value:
                    continue
                label = str(model.get("name") or model.get("modelID") or value)
                provider = str(model.get("providerID") or "")
                model_options.append((f"{label} · {provider}" if provider else label, value))
            current = select_value(model_select)
            model_select.set_options(model_options)
            model_select.value = current if current in {v for _l, v in model_options} else ""
        except Exception:
            pass
        try:
            selected = select_value(self.query_one("#agentsession", Select))
        except Exception:
            selected = ""
        if selected:
            await self._agent_load_session_impl(selected)

    # ---------------- session actions ----------------

    def _agent_current_session(self) -> str:
        # The loaded session id is authoritative; the Select can lag behind
        # it (e.g. refresh after New). Fall back to the Select only pre-load.
        sid = str(getattr(self, "_agent_session_id", "") or "")
        if sid:
            return sid
        try:
            return select_value(self.query_one("#agentsession", Select))
        except Exception:
            return ""

    def _agent_set_meta(self, text: str) -> None:
        try:
            self.query_one("#agentmeta", Static).update(short(text, 160))
        except Exception:
            pass

    def _agent_chip(self, up: bool) -> None:
        try:
            chip = self.query_one("#agentchip", Static)
            chip.update("[green]●[/green] agent" if up else "[red]●[/red] agent")
        except Exception:
            pass

    def _agent_render(self, text: str) -> None:
        try:
            area = self.query_one("#agentlog", TextArea)
            area.text = text
            area.scroll_end(animate=False)
        except Exception:
            pass
        self._agent_transcript = text
        self._agent_stream_buf = ""

    def _agent_append(self, block: str) -> None:
        # Flush any streamed-but-uncommitted text first, or _agent_render
        # (which resets the buffer) would erase it.
        current = str(getattr(self, "_agent_transcript", "") or "")
        buf = str(getattr(self, "_agent_stream_buf", "") or "")
        if buf:
            current = f"{current}\n\n{buf}" if current else buf
        if not block:
            if buf:
                self._agent_render(current)
            return
        self._agent_render(f"{current}\n\n{block}" if current else block)

    @work(exclusive=True, group="agent-session")
    async def agent_load_session(self, session_id: str) -> None:
        await self._agent_load_session_impl(session_id)

    async def _agent_load_session_impl(self, session_id: str) -> None:
        client = getattr(self, "_agent_client", None)
        if client is None or not session_id:
            return
        self._agent_session_id = session_id
        try:
            messages = await client.list_messages(session_id)
        except Exception as exc:
            self._agent_set_meta(f"load failed: {exc}")
            return
        self._agent_render(transcript_from_messages(messages))
        self._agent_set_meta(
            f"{getattr(self, '_agent_url', '')} · session {session_id[-8:]} · "
            f"{len(messages)} messages")

    @work(exclusive=True, group="agent-session")
    async def agent_new_session(self) -> None:
        client = getattr(self, "_agent_client", None)
        if client is None:
            self.notify("not connected — press Connect first", severity="warning")
            return
        directory = self._agent_dir()
        agent = ""
        model = None
        try:
            agent = select_value(self.query_one("#agentagent", Select))
            model = parse_model_select(
                select_value(self.query_one("#agentmodel", Select)))
        except Exception:
            pass
        try:
            session = await client.create_session(directory, agent, model)
        except Exception as exc:
            self.notify(f"session create failed: {exc}", severity="error",
                        markup=False)
            return
        sid = str(session.get("id") or "")
        if not sid:
            self.notify("server returned a session without an id", severity="error")
            return
        self._agent_session_id = sid
        self._agent_render("")
        self._set_status(f"agent session created in {directory}")
        await self._agent_refresh_lists_impl()
        self._agent_loading_select = True
        try:
            if sid in (getattr(self, "_agent_session_ids", []) or []):
                self.query_one("#agentsession", Select).value = sid
        except Exception:
            pass
        finally:
            self._agent_loading_select = False
        await self._agent_load_session_impl(sid)

    @work(exclusive=True, group="agent-send")
    async def agent_send(self) -> None:
        client = getattr(self, "_agent_client", None)
        if client is None:
            self.notify("not connected — press Connect first", severity="warning")
            return
        try:
            prompt_area = self.query_one("#agentprompt", TextArea)
            text = prompt_area.text.strip()
        except Exception:
            text = ""
        if not text:
            return
        session_id = self._agent_current_session()
        if not session_id:
            self.notify("create a session first (New)", severity="warning")
            return
        prompt_area.text = ""
        self._agent_append(f"you:\n{text}")
        self._agent_set_meta("running …")
        try:
            await client.prompt(session_id, text)
        except Exception as exc:
            self._agent_append(f"error: {exc}")
            self._agent_set_meta("idle")

    @work(exclusive=True, group="agent-send")
    async def agent_interrupt(self) -> None:
        client = getattr(self, "_agent_client", None)
        session_id = self._agent_current_session()
        if client is None or not session_id:
            return
        try:
            await client.interrupt(session_id)
            self._agent_append("interrupted")
            self._agent_set_meta("idle")
        except Exception as exc:
            self.notify(f"interrupt failed: {exc}", severity="error", markup=False)

    # ---------------- event stream + permissions ----------------

    @work(exclusive=True, group="agent-events")
    async def _agent_events(self) -> None:
        client = getattr(self, "_agent_client", None)
        if client is None:
            return
        try:
            async for event in client.stream_events():
                etype = str(event.get("type") or "")
                sid = event_session_id(event)
                data = event.get("data") if isinstance(event.get("data"), dict) else {}
                if sid and sid != self._agent_current_session():
                    if etype == "permission.asked" and data.get("id"):
                        # Fail closed instead of leaving other sessions hanging.
                        try:
                            await client.reply_permission(
                                sid, str(data["id"]), "reject")
                        except Exception:
                            pass
                    continue
                if etype == "session.text.delta":
                    delta = str(data.get("delta") or "")
                    if delta:
                        buf = (
                            str(getattr(self, "_agent_stream_buf", "") or "") + delta)
                        # Cap memory: a misbehaving server must not grow the
                        # buffer (and whole-transcript copies) without bound.
                        self._agent_stream_buf = buf[-1_000_000:]
                        base = str(getattr(self, "_agent_transcript", "") or "")
                        area = self.query_one("#agentlog", TextArea)
                        area.text = (f"{base}\n\n{self._agent_stream_buf}"
                                     if base else self._agent_stream_buf)
                        area.scroll_end(animate=False)
                elif etype == "session.text.ended":
                    self._agent_stream_buf = ""
                    if sid:
                        await self._agent_load_session_impl(sid)
                elif etype == "session.idle":
                    self._agent_stream_buf = ""
                    self._agent_set_meta("idle")
                    if sid:
                        await self._agent_load_session_impl(sid)
                elif etype == "permission.asked":
                    queue = getattr(self, "_agent_perm_queue", None)
                    if queue is None:
                        queue = self._agent_perm_queue = asyncio.Queue()
                    if queue.qsize() >= 8:
                        # Never let requests pile up behind an unanswered
                        # modal: fail closed.
                        try:
                            await client.reply_permission(
                                str(data.get("sessionID") or ""),
                                str(data.get("id") or ""), "reject")
                        except Exception:
                            pass
                        self._agent_append(
                            "permission auto-rejected (queue full)")
                    else:
                        await queue.put(data)
                else:
                    line = format_event_line(event)
                    if line:
                        self._agent_append(line)
                    if etype in ("session.execution.failed",
                                 "session.execution.interrupted",
                                 "session.execution.succeeded"):
                        self._agent_set_meta("idle")
                        if sid:
                            await self._agent_load_session_impl(sid)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if not getattr(self, "_closing", False):
                self._agent_chip(False)
                self._agent_set_meta(f"event stream ended: {short(str(exc), 120)}")

    @work(exclusive=True, group="agent-perms")
    async def _agent_perm_loop(self) -> None:
        queue = getattr(self, "_agent_perm_queue", None)
        if queue is None:
            queue = self._agent_perm_queue = asyncio.Queue()
        client = getattr(self, "_agent_client", None)
        if client is None:
            return
        pending: tuple[str, str] | None = None
        try:
            while True:
                data = await queue.get()
                request_id = str(data.get("id") or "")
                session_id = str(data.get("sessionID") or "")
                if not request_id or not session_id:
                    continue
                pending = (session_id, request_id)
                self._agent_append(
                    f"permission: {data.get('action')} "
                    f"{short(' '.join(data.get('resources') or []), 120)}")
                try:
                    decision = await self.push_screen_wait(PermissionScreen(data))
                except Exception as exc:
                    self._agent_set_meta(f"permission prompt failed: {exc}")
                    decision = "reject"
                if decision not in ("once", "always", "reject"):
                    decision = "reject"
                try:
                    await client.reply_permission(session_id, request_id, decision)
                except Exception as exc:
                    self._agent_append(f"permission reply failed: {exc}")
                pending = None
        except asyncio.CancelledError:
            # Never leave the harness waiting on an undecided request.
            if pending is not None:
                try:
                    await asyncio.shield(
                        client.reply_permission(pending[0], pending[1], "reject"))
                except Exception:
                    pass
            return

    def _agent_shutdown(self) -> None:
        proc = getattr(self, "_agent_proc", None)
        self._agent_proc = None
        self._agent_spawn_url = ""
        self._agent_spawn_password = ""
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
