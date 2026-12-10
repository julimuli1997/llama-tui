#!/usr/bin/env python3
"""Headless smoke test: INI parser round-trip + app boots without backend."""
import asyncio
import json
import os
import re
import stat
import sys
import tempfile
import types
from unittest.mock import patch

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from llama_tui import (
    AUTO_ENGINE,
    ENGINES,
    IniDoc,
    LlamaTUI,
    PickerScreen,
    THEMES,
    engine_from_processes,
    load_jsonc,
    load_requests,
    model_state,
    parse_models,
    parse_ollama_models,
    process_grep_command,
    resolve_engine,
    stop_command,
    strata_config_models,
    sync_opencode_config,
    unload_requests,
)
from textual.widgets import Input, Select, TextArea

SAMPLE = """version = 1

[*]
# global defaults
flash-attn = on
cache-type-k = q8_0

[mistral-small-3.1-24b]
model = /var/home/user/models/Mistral.gguf
; semicolon comment too
ctx-size = 131072
temp = 0.15  # sampling temperature
"""


def test_parser():
    doc = IniDoc(SAMPLE)
    assert doc.sections == ["*", "mistral-small-3.1-24b"], doc.sections
    items = doc.kv_items("mistral-small-3.1-24b")
    keys = [k for _, k, _ in items]
    assert keys == ["model", "ctx-size", "temp"], keys
    # comment lines preserved
    text = doc.render()
    assert "# global defaults" in text and "; semicolon" in text
    # edit keeps the inline comment
    idx = [i for i, k, _ in items if k == "temp"][0]
    doc.set_value(idx, "0.7")
    assert "temp = 0.7  # sampling temperature" in doc.render()
    # add key to section with existing comments (insert after last kv)
    doc.add_kv("mistral-small-3.1-24b", "top-p", "0.9")
    doc2 = IniDoc(doc.render())
    assert [k for _, k, _ in doc2.kv_items("mistral-small-3.1-24b")] == \
        ["model", "ctx-size", "temp", "top-p"]
    assert doc2.kv_items("mistral-small-3.1-24b")[2][2] == "0.7"
    assert doc2.kv_items("mistral-small-3.1-24b")[2][2] == "0.7"
    # add section
    doc2.add_section("new-model")
    doc2.add_kv("new-model", "model", "/x/y.gguf")
    doc3 = IniDoc(doc2.render())
    assert doc3.sections == ["*", "mistral-small-3.1-24b", "new-model"], doc3.sections
    # delete one key and one section
    items = doc3.kv_items("new-model")
    doc3.remove(items[0][0])
    assert doc3.kv_items("new-model") == []
    assert doc3.remove_section("new-model")
    assert "new-model" not in doc3.sections
    print("parser: OK")


def test_opencode_sync():
    original = """{
  "$schema": "https://opencode.ai/config.json",
  // keep this comment
  "providers": {
    "llamacpp": {
      "name": "Local",
      "settings": {"baseURL": "https://box.example/v1"},
      "models": {
        "old": {"name": "Old",}, // trailing comma plus comment
      },
    },
  },
}
"""
    entries = {
        "old": {"name": "must not overwrite"},
        "new-model": {
            "name": "New",
            "capabilities": {"tools": True},
            "limit": {"context": 131072, "output": 32768},
        },
    }
    new_text, provider, added = sync_opencode_config(
        original, "llamacpp", "https://box.example", entries, create_provider=True)
    assert provider == "llamacpp", provider
    assert added == ["new-model"], added
    assert "// keep this comment" in new_text
    config = load_jsonc(new_text)
    models = config["providers"]["llamacpp"]["models"]
    assert models["old"]["name"] == "Old", models["old"]
    assert models["new-model"]["limit"]["context"] == 131072

    # A missing provider is scaffolded with the OpenAI-compatible package.
    empty = '{\n  "$schema": "https://opencode.ai/config.json"\n}\n'
    new_text, provider, added = sync_opencode_config(
        empty, "llamacpp", "https://box.example", entries, create_provider=True)
    config = load_jsonc(new_text)
    remote = config["providers"][provider]
    assert remote["settings"]["baseURL"] == "https://box.example/v1"
    assert remote["package"] == "@opencode/ai/providers/openai-compatible"
    assert sorted(added) == ["new-model", "old"]

    # A provider without a models map gets one; existing fields stay untouched.
    no_models = '{"providers": {"local": {"name": "Local"}}}'
    new_text, provider, added = sync_opencode_config(
        no_models, "local", "http://127.0.0.1:8080", entries, create_provider=False)
    assert provider == "local" and added == ["old", "new-model"]
    assert load_jsonc(new_text)["providers"]["local"]["name"] == "Local"
    print("opencode sync: OK")


def test_engines():
    # explicit configuration always wins
    assert resolve_engine("strata", {"engine": "basalt"}, {}) == "strata"
    assert resolve_engine("basalt", {}, {"server": "strata"}) == "basalt"
    assert resolve_engine("bogus", {}, {}) == "llama"
    # auto detection: header, health payload, process text; basalt first
    assert resolve_engine(AUTO_ENGINE, {"engine": "Basalt"}, {}) == "basalt"
    assert resolve_engine(AUTO_ENGINE, {}, {"server": "strata/0.1"}) == "strata"
    assert resolve_engine(AUTO_ENGINE, {"status": "ok"}, {"x-engine": "basalt"}) == "basalt"
    assert resolve_engine(
        AUTO_ENGINE, {}, {}, "python -m serve.server --engine strata") == "strata"
    assert resolve_engine(AUTO_ENGINE, {}, {}, "bin/basalt serve; strata") == "basalt"
    assert resolve_engine(AUTO_ENGINE, {"status": "ok"}, {}, "llama serve") == "llama"
    assert engine_from_processes("nothing here") == ""
    # Ollama contains "llama": detect it first, never as llama.cpp
    assert engine_from_processes("ollama serve") == "ollama"
    assert resolve_engine("ollama", {}, {}) == "ollama"
    assert resolve_engine(AUTO_ENGINE, {}, {}, "ollama serve") == "ollama"
    # health/header metadata wins over unrelated process text
    assert resolve_engine(
        AUTO_ENGINE, {"engine": "llama.cpp"}, {}, "ollama serve") == "llama"
    assert resolve_engine(
        AUTO_ENGINE, {}, {"x-engine-hint": "ollama"}, "llama-server") == "ollama"
    assert resolve_engine(
        AUTO_ENGINE, {}, {"server": "ollama/0.3.9"}, "") == "ollama"
    assert resolve_engine(AUTO_ENGINE, {}, {}, "/usr/local/bin/ollama serve") == "ollama"
    # non-identity metadata must never decide the engine
    assert resolve_engine(
        AUTO_ENGINE, {"status": "ok", "model": "ollama-llama"}, {},
        "strata serve") == "strata"
    assert resolve_engine(
        AUTO_ENGINE, {},
        {"content-disposition": "attachment; filename=ollama.gguf"},
        "llama-server") == "llama"
    print("engine resolve: OK")

    # llama.cpp shape: status dict preserved and enriched
    llama = parse_models("llama", {"data": [{
        "id": "m1", "status": {"value": "loaded", "preset": "x"},
        "context_length": 4096, "source": "/models/m1.gguf"}]})
    assert llama[0]["id"] == "m1"
    assert llama[0]["status"]["value"] == "loaded"
    assert llama[0]["status"]["preset"] == "x"
    assert llama[0]["context_length"] == 4096
    assert model_state("llama", llama[0]) == "loaded"

    # Strata shape: models list, flat loaded/context/path fields
    strata = parse_models("strata", {"models": [{
        "name": "s1", "loaded": True, "context": 8192, "path": "/s1.gguf"}]})
    assert strata[0]["id"] == "s1"
    assert strata[0]["status"] == {"value": "loaded"}
    assert strata[0]["context_length"] == 8192
    assert strata[0]["source"] == "/s1.gguf"
    assert model_state("strata", strata[0]) == "loaded"

    # Basalt shape: data list, status string + limit.context + state fallback
    basalt = parse_models("basalt", {"data": [
        {"id": "b1", "status": "loading", "limit": {"context": 16384}},
        {"id": "b2", "state": "unloaded"},
    ]})
    assert basalt[0]["status"]["value"] == "loading"
    assert basalt[0]["context_length"] == 16384
    assert basalt[1]["status"]["value"] == "unloaded"
    assert parse_models("llama", {"data": []}) == []
    print("engine parse: OK")

    # Ollama native shapes: /api/tags for every pulled model, /api/ps for
    # running ones with context length.
    tags = {"models": [
        {"name": "gemma4", "model": "gemma4", "modified_at": "2026-01-01",
         "size": 1, "digest": "abc",
         "details": {"format": "gguf", "family": "gemma4",
                     "families": ["gemma4"], "parameter_size": "8.0B",
                     "quantization_level": "Q4_K_M"}},
        {"name": "llama3.2", "model": "llama3.2", "details": {}},
    ]}
    ps = {"models": [
        {"name": "gemma4", "model": "gemma4", "expires_at": "never",
         "size_vram": 1, "context_length": 4096,
         "details": {"family": "gemma4", "parameter_size": "8.0B",
                     "quantization_level": "Q4_K_M"}},
    ]}
    ollama = parse_ollama_models(tags, ps)
    assert [m["id"] for m in ollama] == ["gemma4", "llama3.2"], ollama
    assert model_state("ollama", ollama[0]) == "loaded", ollama[0]
    assert ollama[0]["context_length"] == 4096, ollama[0]
    assert model_state("ollama", ollama[1]) == "unloaded", ollama[1]
    assert ollama[1]["context_length"] == 0, ollama[1]
    assert "gemma4" in ollama[0]["source"], ollama[0]
    assert "8.0B" in ollama[0]["source"], ollama[0]
    assert "Q4_K_M" in ollama[0]["source"], ollama[0]
    assert ollama[1]["source"] == "-", ollama[1]
    # /api/ps-only models still appear; malformed payloads never crash
    ps_only = parse_ollama_models({}, {"models": [
        {"name": "mistral", "context_length": "8192"}]})
    assert ps_only[0]["id"] == "mistral", ps_only
    assert model_state("ollama", ps_only[0]) == "loaded", ps_only
    assert ps_only[0]["context_length"] == 8192, ps_only
    assert parse_ollama_models({"models": "nope"}) == []
    assert parse_ollama_models("nope", 7) == []
    assert parse_ollama_models([{"name": "x"}])[0]["id"] == "x"
    # a failed /api/ps probe means unknown residency, not "unloaded"
    unknown = parse_ollama_models({"models": [{"name": "gemma4"}]})
    assert model_state("ollama", unknown[0]) == "?", unknown[0]
    empty_ps = parse_ollama_models({"models": [{"name": "gemma4"}]},
                                   {"models": []})
    assert model_state("ollama", empty_ps[0]) == "unloaded", empty_ps[0]
    # blank model ids never become blank rows
    kept = parse_ollama_models({"models": [
        {"name": ""}, {"model": ""}, {}, {"name": "keep"}]})
    assert [m["id"] for m in kept] == ["keep"], kept
    print("ollama parse: OK")

    # status strings such as "false" must not read as loaded
    falsy = parse_models("strata", {"models": [
        {"name": "f", "loaded": "false", "loading": "0", "failed": "no"}]})
    assert model_state("strata", falsy[0]) == "?", falsy[0]["status"]
    truthy = parse_models("strata", {"models": [{"name": "t", "loaded": "yes"}]})
    assert model_state("strata", truthy[0]) == "loaded"

    # a model id used as the source fallback must not leak into the source column
    src = parse_models("llama", {"data": [{"model": "/x/y.gguf"}]})
    assert src[0]["id"] == "/x/y.gguf"
    assert src[0]["source"] == "-", src[0]
    print("engine state: OK")

    # request candidates
    assert load_requests("llama", "m")[0] == ("/models/load", {"model": "m"})
    assert unload_requests("llama", "m")[0] == ("/models/unload", {"model": "m"})
    assert load_requests("strata", "s")[0] == ("/v1/load", {"model": "s"})
    assert unload_requests("strata", "s")[0] == ("/v1/unload", {"model": "s"})
    assert any(body == {"name": "s"} for _path, body in load_requests("strata", "s"))
    assert load_requests("basalt", "b")[0] == ("/models/load", {"model": "b"})
    assert any(body == {"name": "b"} for _path, body in unload_requests("basalt", "b"))
    assert load_requests("ollama", "m")[0] == (
        "/api/generate", {"model": "m", "keep_alive": -1})
    assert unload_requests("ollama", "m")[0] == (
        "/api/generate", {"model": "m", "keep_alive": 0})
    print("engine requests: OK")

    # stop patterns match executable position, not arbitrary substrings
    launches = {
        "llama": ["/opt/llama.cpp/llama serve", "llama-server",
                  "llama-server --port 8080"],
        "strata": ["/home/u/bin/strata --serve", "strata --serve",
                   "/home/u/bin/strata-hy4 --serve",
                   "/home/u/bin/strata-inkling"],
        "basalt": ["bin/basalt serve", "/home/u/bin/basalt serve",
                   "bin/basalt-vision"],
        "ollama": ["ollama serve", "/usr/local/bin/ollama serve"],
    }

    def py_pattern(pattern):
        # POSIX character classes are not valid Python re syntax.
        return pattern.replace("[[:alnum:]]", "[A-Za-z0-9]") \
                      .replace("[[:space:]]", r"\s")
    noise = ["tail -f /var/log/strata.log", "vim /etc/basalt/config.json",
             "grep basalt", "tail -f /var/log/ollama.log"]
    for engine_id, pattern in ((eid, ENGINES[eid].stop_pattern)
                               for eid in ("llama", "strata", "basalt", "ollama")):
        cmd = stop_command(engine_id)
        assert pattern in cmd, (engine_id, cmd)
        assert "pkill -9 -f" in cmd and "sleep 3" in cmd, cmd
        py_pat = py_pattern(pattern)
        assert not re.search(py_pat, cmd), ("self-match", engine_id, cmd)
        for text in launches[engine_id]:
            assert re.search(py_pat, text), (engine_id, text, pattern)
        for text in noise:
            assert not re.search(py_pat, text), (engine_id, text, pattern)
    assert ENGINES["ollama"].health_path == "/api/version"
    assert ENGINES["ollama"].models_path == "/v1/models"
    assert ENGINES["ollama"].sse_path == "" and not ENGINES["ollama"].uses_ini
    # The Ollama pattern must never claim a llama.cpp server.
    assert not re.search(py_pattern(ENGINES["ollama"].stop_pattern), "llama-server")
    # Ollama stop targets the server only: pull/run/tray clients survive
    ollama_stop = py_pattern(ENGINES["ollama"].stop_pattern)
    assert re.search(ollama_stop, "ollama serve"), ollama_stop
    assert re.search(ollama_stop, "/usr/local/bin/ollama serve"), ollama_stop
    for text in ("ollama run mistral", "ollama pull x",
                 "/usr/bin/ollama ps", "ollama"):
        assert not re.search(ollama_stop, text), (text, ollama_stop)
    grep = process_grep_command()
    grep_pattern = grep.split("'")[1]
    py_grep = py_pattern(grep_pattern)
    assert "pgrep -af" in grep and "head -5" in grep, grep
    # pgrep patterns obfuscate the engine token as [o]llama to avoid self-match
    assert "[o]llama" in grep, grep
    for text in [line for lines in launches.values() for line in lines]:
        assert re.search(py_grep, text), (text, grep_pattern)
    for text in noise:
        assert not re.search(py_grep, text), (text, grep_pattern)
    # One shared constant feeds both the stop pattern and the pgrep command,
    # so a change to a constant is reflected in both outputs.
    from llama_tui.engines import (
        BASALT_PATTERN,
        LLAMA_PATTERN,
        OLLAMA_PATTERN,
        STRATA_PATTERN,
    )
    shared = {"llama": LLAMA_PATTERN, "strata": STRATA_PATTERN,
              "basalt": BASALT_PATTERN, "ollama": OLLAMA_PATTERN}
    for engine_id, const in shared.items():
        assert const, engine_id  # an empty constant would match everything
        assert ENGINES[engine_id].stop_pattern.startswith(const), engine_id
        assert const in stop_command(engine_id), engine_id
        assert const in grep, engine_id
    assert "-m[[:space:]]+serve[.]server" in grep, grep
    print("engine stop: OK")


def test_strata_config_fallback():
    """An empty Strata model list still offers the configured run model."""
    cfg = json.dumps({
        "exe": "component:strata-inkling",
        "model_name": "inkling-2-mini-sq-10",
        "args_derived": ["--native", "/models/Inkling-2-Mini-SQ-10.strata",
                         "--max-context", "32768"],
    })
    models = strata_config_models(cfg)
    assert len(models) == 1, models
    model = models[0]
    assert model["id"] == "inkling-2-mini-sq-10", model
    assert model_state("strata", model) == "unloaded", model
    assert model["context_length"] == 32768, model
    assert model["source"] == "/models/Inkling-2-Mini-SQ-10.strata", model
    loaded = strata_config_models(cfg, True)
    assert model_state("strata", loaded[0]) == "loaded", loaded
    # malformed or unnamed configs offer nothing
    assert strata_config_models("{not json") == []
    assert strata_config_models({"args": ["--max-context", "1"]}) == []
    print("strata config fallback: OK")


def test_startup_detection():
    """Auto engine must probe SSH before test_ssh() has run."""
    from llama_tui.backend import BackendMixin

    class Response:
        status_code = 200
        headers = {}
        content = b"x"
        text = ""

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

        def raise_for_status(self):
            return None

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            if str(url).endswith("/health"):
                return Response({"status": "ok"})
            return Response({"models": [
                {"name": "s1", "loaded": True, "context": 8192}]})

    class Fake:
        configured_engine = AUTO_ENGINE
        backend_url = "http://example.invalid"
        engine_id = "llama"
        backend_up = False
        ssh_ok = False
        _models = []
        _selected_model_id = ""
        _last_models_refresh = 0.0

        def __init__(self):
            self.ssh_calls = []
            self.statuses = []

        def _client_timeout(self, value=12):
            return None

        def _auth_headers(self):
            return {}

        async def _ssh(self, cmd, timeout=60):
            self.ssh_calls.append(cmd)
            return 0, "1234 /home/u/bin/strata --serve", ""

        def _set_status(self, text):
            self.statuses.append(text)

        def _update_model_table(self):
            pass

        def _update_model_selects(self):
            pass

        def _update_chips(self):
            pass

        def engine_label(self):
            return "Strata"

    class BrokenSSH(Fake):
        async def _ssh(self, cmd, timeout=60):
            raise RuntimeError("ssh timeout")

    fake = Fake()
    fake._fetch_models = types.MethodType(BackendMixin._fetch_models, fake)

    async def run():
        with patch("llama_tui.backend.httpx.AsyncClient", Client):
            return await fake._fetch_models()

    assert asyncio.run(run()) is True
    assert fake.ssh_ok is False
    assert len(fake.ssh_calls) == 1, fake.ssh_calls
    assert fake.engine_id == "strata", fake.engine_id
    assert fake._models and fake._models[0]["id"] == "s1"

    fallback = BrokenSSH()
    fallback._fetch_models = types.MethodType(BackendMixin._fetch_models, fallback)
    fallback.configured_engine = AUTO_ENGINE

    async def run_broken():
        with patch("llama_tui.backend.httpx.AsyncClient", Client):
            return await fallback._fetch_models()

    assert asyncio.run(run_broken()) is True
    assert fallback.engine_id == "llama", fallback.engine_id
    print("startup detection: OK")


def test_model_state_failure():
    """A JSON success=false payload must surface in the status bar too."""
    from llama_tui.backend import BackendMixin

    class Response:
        status_code = 200
        content = b"x"

        def json(self):
            return {"success": False}

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            return Response()

    class Fake:
        engine_id = "llama"
        backend_url = "http://example.invalid"

        def __init__(self):
            self.statuses = []
            self.notes = []

        def _client_timeout(self, value=12):
            return None

        def _auth_headers(self):
            return {}

        def _set_status(self, text):
            self.statuses.append(text)

        def notify(self, text, severity=None):
            self.notes.append((text, severity))

        async def _fetch_models(self):
            raise AssertionError("must not refresh after a failed action")

    fake = Fake()
    fake._change_model_state = types.MethodType(
        BackendMixin._change_model_state, fake)

    async def run():
        with patch("llama_tui.backend.httpx.AsyncClient", Client):
            await fake._change_model_state("m1", "load")

    asyncio.run(run())
    assert any("load failed" in text for text in fake.statuses), fake.statuses
    assert fake.notes and "load failed" in fake.notes[0][0]
    print("model-state failure: OK")


def test_backend_session_recheck():
    """A profile switch during a backend await must discard the late result."""
    from llama_tui.backend import BackendMixin

    class Response:
        status_code = 200
        headers = {}
        content = b"x"

        def json(self):
            return {"models": []}

        def raise_for_status(self):
            return None

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            return Response()

    class FetchFake:
        configured_engine = "strata"
        backend_url = "http://example.invalid"
        engine_id = "strata"
        backend_up = False
        ssh_ok = False
        _models = []
        _selected_model_id = ""
        _last_models_refresh = 0.0
        ini_path = "/s/config.json"
        _session = 3

        def _client_timeout(self, value=12):
            return None

        def _auth_headers(self):
            return {}

        async def _strata_config_models(self, health):
            self._session += 1
            return [{"id": "late"}]

        def _set_status(self, text):
            pass

        def _update_model_table(self):
            pass

        def _update_model_selects(self):
            pass

        def _update_chips(self):
            pass

        def engine_label(self):
            return "Strata"

    fetched = FetchFake()
    fetched._fetch_models = types.MethodType(BackendMixin._fetch_models, fetched)

    async def run_fetch():
        with patch("llama_tui.backend.httpx.AsyncClient", Client):
            return await fetched._fetch_models()

    assert asyncio.run(run_fetch()) is False
    assert fetched._models == [], fetched._models
    assert fetched._last_models_refresh == 0.0
    print("fetch models session recheck: OK")


def test_change_model_state_session_recheck():
    """Model actions must not refresh after a profile switch."""
    from llama_tui.backend import BackendMixin

    class Response:
        status_code = 200
        content = b"x"

        def json(self):
            return {"success": True}

    class Fake:
        engine_id = "llama"
        backend_url = "http://example.invalid"
        _session = 1

        def __init__(self):
            self.notes = []

        def _client_timeout(self, value=12):
            return None

        def _auth_headers(self):
            return {}

        def _set_status(self, text):
            pass

        def notify(self, text, severity=None):
            self.notes.append((text, severity))

        async def _fetch_models(self):
            raise AssertionError("must not refresh a stale session")

    class PostClient:
        holder = None

        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, url, json=None):
            PostClient.holder._session += 1
            return Response()

    fake = Fake()
    PostClient.holder = fake
    fake._change_model_state = types.MethodType(
        BackendMixin._change_model_state, fake)

    async def run_post_change():
        with patch("llama_tui.backend.httpx.AsyncClient", PostClient):
            await fake._change_model_state("m1", "load")

    asyncio.run(run_post_change())
    assert fake._session == 2, fake._session
    assert fake.notes == [], fake.notes

    # The session can also change during the settle sleep: the second check
    # must catch it before _fetch_models runs.
    class SleepClient(PostClient):
        async def post(self, url, json=None):
            return Response()

    sleeper = Fake()
    SleepClient.holder = sleeper
    sleeper._change_model_state = types.MethodType(
        BackendMixin._change_model_state, sleeper)

    async def fake_sleep(_seconds):
        sleeper._session += 1

    async def run_sleep_change():
        with patch("llama_tui.backend.httpx.AsyncClient", SleepClient), \
                patch("llama_tui.backend.asyncio.sleep", fake_sleep):
            await sleeper._change_model_state("m1", "load")

    asyncio.run(run_sleep_change())
    assert sleeper._session == 2, sleeper._session
    assert sleeper.notes and "load requested" in sleeper.notes[0][0], sleeper.notes
    print("model state session recheck: OK")


def test_ssh_session_guard():
    """A stale session is refused before any ssh process is spawned."""
    from llama_tui.app import _Core

    class Fake:
        _session = 5
        ssh_user = "live"
        ssh_host = "live.example"
        ssh_port = 22

    fake = Fake()
    fake._ssh = types.MethodType(_Core._ssh, fake)

    async def run():
        return await fake._ssh("true", session=4)

    rc, out, err = asyncio.run(run())
    assert (rc, out, err) == (130, "", "stale session"), (rc, out, err)
    print("ssh session guard: OK")


def test_restart_session_guard():
    """A profile switch while the confirm dialog is open refuses the restart."""
    from llama_tui.app import _Core

    class Fake:
        engine_id = "llama"
        router_cmd = "llama serve"
        _ollama_version_hint = False
        ssh_user = "live"
        ssh_host = "live.example"
        ssh_port = 22
        _session = 1

        def __init__(self):
            self.calls = []
            self.notes = []
            self.statuses = []

        async def push_screen_wait(self, screen):
            self._session += 1
            return True

        async def _ssh(self, cmd, timeout=60, session=None, target=None):
            self.calls.append((cmd, session, target))
            return 0, "", ""

        def _set_status(self, text):
            self.statuses.append(text)

        def notify(self, text, severity=None):
            self.notes.append((text, severity))

        def _update_chips(self):
            pass

    fake = Fake()
    fake._restart_router = types.MethodType(_Core._restart_router, fake)

    asyncio.run(fake._restart_router(confirm=True))
    assert fake.calls == [], fake.calls
    assert any("refused" in text for text, _severity in fake.notes), fake.notes
    print("restart session guard: OK")


def test_current_config_text_missing_widget():
    """JSON engines must never fall back to stale ini_text."""
    from llama_tui.config_editor import ConfigEditorMixin

    class Fake(ConfigEditorMixin):
        ini_text = "STALE"

        def is_ini_engine(self):
            return False

        def query_one(self, *args, **kwargs):
            raise RuntimeError("no widget")

    assert Fake()._current_config_text() == ""
    print("config text fallback: OK")


def test_load_ini_dirty_guard():
    """A dirty editor must never be replaced by a background reload."""
    from llama_tui.config_editor import ConfigEditorMixin

    class Fake:
        _dirty = True
        _session = 1
        ini_path = "/s/models.ini"

        def __init__(self):
            self.notes = []
            self.ssh_calls = []

        def notify(self, text, severity=None):
            self.notes.append((text, severity))

        async def _ssh(self, cmd, timeout=60):
            self.ssh_calls.append(cmd)
            return 0, "should not run", ""

    fake = Fake()
    asyncio.run(ConfigEditorMixin.load_ini.__wrapped__(fake))
    assert fake.ssh_calls == [], fake.ssh_calls
    assert fake.notes and "reload skipped" in fake.notes[0][0], fake.notes
    print("load_ini dirty guard: OK")


def test_server_profiles():
    """Server profiles: migration, sanitizing, and field round-trips."""
    from llama_tui.config import (
        SERVER_FIELDS,
        active_profile,
        apply_profile,
        normalize_server_profiles,
        save_profile_name,
        sync_active_profile,
    )

    flat = {
        "engine": "strata", "backend_url": "http://box:8081",
        "backend_token": "tok", "ssh_user": "u", "ssh_host": "h",
        "ssh_port": "2222", "ini_path": "/s/x.json",
        "models_dir": "/s/models", "log_path": "/s/log",
        "router_cmd": "strata serve",
    }

    # empty servers: migrate the flat settings into one profile
    cfg = dict(flat)
    profiles = normalize_server_profiles(cfg)
    assert len(profiles) == 1, profiles
    assert cfg["active_server"] == "strata", cfg["active_server"]
    migrated = profiles[0]
    assert migrated["name"] == "Strata", migrated
    assert migrated["ssh_port"] == 2222, migrated
    assert migrated["opencode_provider"] == "llamacpp", migrated
    assert set(SERVER_FIELDS) <= set(migrated), migrated
    assert active_profile(cfg) is migrated

    # invalid active falls back to the first profile
    cfg["active_server"] = "missing"
    normalize_server_profiles(cfg)
    assert cfg["active_server"] == "strata"

    # duplicate ids, missing fields, and invalid engines are sanitized
    cfg = dict(flat)
    cfg["servers"] = [
        {"id": "strata", "name": "A", "engine": "bogus"},
        {"id": "strata", "name": "B", "engine": "llama", "ssh_port": "x"},
        {"id": "", "name": ""},
        "junk",
    ]
    profiles = normalize_server_profiles(cfg)
    ids = [p["id"] for p in profiles]
    assert len(ids) == 3 and len(set(ids)) == 3, ids
    assert profiles[0]["engine"] == "auto", profiles[0]
    assert profiles[1]["ssh_port"] == 22, profiles[1]
    assert all(p["name"] for p in profiles), profiles

    # sync / apply / rename round-trip keeps ids stable
    cfg = dict(flat)
    cfg["servers"] = [
        {"id": "llama", "name": "llama.cpp", "engine": "llama",
         "backend_url": "http://l:8080", "backend_token": "",
         "ssh_user": "u", "ssh_host": "l", "ssh_port": 22,
         "ini_path": "/l/models.ini", "models_dir": "/l/models",
         "log_path": "/l/log", "router_cmd": "llama serve",
         "opencode_provider": "llamacpp"},
        {"id": "strata", "name": "Strata", "engine": "strata",
         "backend_url": "http://box:8081", "backend_token": "tok",
         "ssh_user": "u", "ssh_host": "h", "ssh_port": 2222,
         "ini_path": "/s/x.json", "models_dir": "/s/models",
         "log_path": "/s/log", "router_cmd": "strata serve",
         "opencode_provider": "strata"},
    ]
    cfg["active_server"] = "strata"
    cfg["opencode_provider"] = "strata"
    normalize_server_profiles(cfg)
    cfg["backend_url"] = "http://changed:9999"
    cfg["models_dir"] = "/changed"
    sync_active_profile(cfg)
    strata = active_profile(cfg)
    assert strata["backend_url"] == "http://changed:9999", strata
    assert strata["opencode_provider"] == "strata", strata
    assert cfg["servers"][0]["backend_url"] == "http://l:8080"
    assert apply_profile(cfg, "llama") is True
    assert cfg["backend_url"] == "http://l:8080"
    assert cfg["active_server"] == "llama"
    assert cfg["opencode_provider"] == "llamacpp", cfg["opencode_provider"]
    assert cfg["ssh_port"] == 22
    assert apply_profile(cfg, "missing") is False
    assert save_profile_name(cfg, "Local llama") is True
    assert cfg["servers"][0]["name"] == "Local llama"
    assert cfg["servers"][0]["id"] == "llama"
    assert save_profile_name(cfg, "   ") is False
    print("server profiles: OK")


def test_merged_config_active_profile():
    """Startup merge pushes the active profile's fields onto the flat config."""
    from llama_tui.config import (
        apply_profile,
        normalize_server_profiles,
    )

    profiles = [
        {"id": "first", "name": "First", "engine": "llama",
         "backend_url": "http://first:8080", "backend_token": "",
         "ssh_user": "u", "ssh_host": "first", "ssh_port": 22,
         "ini_path": "/first/models.ini", "models_dir": "/first/models",
         "log_path": "/first/log", "router_cmd": "llama serve"},
        {"id": "second", "name": "Second", "engine": "strata",
         "backend_url": "http://second:8081", "backend_token": "t2",
         "ssh_user": "v", "ssh_host": "second", "ssh_port": 2222,
         "ini_path": "/second/x.json", "models_dir": "/second/models",
         "log_path": "/second/log", "router_cmd": "strata serve"},
    ]
    cfg = {"servers": profiles, "active_server": "second"}
    normalize_server_profiles(cfg)
    assert apply_profile(cfg, cfg["active_server"]) is True
    assert cfg["backend_url"] == "http://second:8081", cfg["backend_url"]
    assert cfg["ssh_host"] == "second", cfg["ssh_host"]
    assert cfg["ssh_user"] == "v", cfg["ssh_user"]
    assert cfg["ssh_port"] == 2222, cfg["ssh_port"]
    assert cfg["ini_path"] == "/second/x.json", cfg["ini_path"]
    assert cfg["models_dir"] == "/second/models", cfg["models_dir"]
    assert "second" in str(cfg["log_path"])
    assert cfg["engine"] == "strata", cfg["engine"]
    print("merged config active profile: OK")


def test_neutral_defaults():
    """Shipped defaults must not point at the author's machine."""
    from llama_tui.constants import DEFAULTS

    assert DEFAULTS["backend_url"] == "http://localhost:8080"
    assert DEFAULTS["ssh_host"] == "localhost"
    assert DEFAULTS["ssh_user"] == ""
    for field in ("ini_path", "models_dir", "log_path", "router_cmd"):
        assert DEFAULTS[field] == "", (field, DEFAULTS[field])
    blob = json.dumps(DEFAULTS)
    assert "ts.net" not in blob and "/home/" not in blob, blob
    print("neutral defaults: OK")


def test_neutral_runtime_paths():
    """Neutral defaults must not build an invalid ssh target or a "." path."""
    from llama_tui.app import LlamaTUI
    from llama_tui.constants import DEFAULTS

    # Empty ssh_user: destination is the bare host, never "@host".
    class Proc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    captured = {}

    async def fake_exec(*args, **kwargs):
        captured["args"] = args
        return Proc()

    class SSHFake:
        ssh_user = ""
        ssh_host = "localhost"
        ssh_port = 22

    class UserSSHFake(SSHFake):
        ssh_user = "someone"

    async def run_ssh(fake):
        captured.clear()
        with patch("llama_tui.app.asyncio.create_subprocess_exec", fake_exec):
            return await LlamaTUI._ssh(fake, "true")

    asyncio.run(run_ssh(SSHFake()))
    assert captured["args"][-2] == "localhost", captured["args"]
    asyncio.run(run_ssh(UserSSHFake()))
    assert captured["args"][-2] == "someone@localhost", captured["args"]

    # Empty router_cmd: refuse before any ssh call or confirm dialog.
    class RestartFake:
        router_cmd = ""
        engine_id = "llama"
        _ollama_version_hint = False
        backend_up = False

        def __init__(self):
            self.statuses = []
            self.notes = []
            self.ssh_calls = []

        def _set_status(self, text):
            self.statuses.append(text)

        def notify(self, text, severity=None):
            self.notes.append((text, severity))

        def _update_chips(self):
            pass

        async def _ssh(self, cmd, timeout=60):
            self.ssh_calls.append(cmd)
            return 0, "", ""

        async def push_screen_wait(self, *args, **kwargs):
            raise AssertionError("must not ask to restart without a command")

    restart = RestartFake()
    restart._restart_router = types.MethodType(LlamaTUI._restart_router, restart)
    asyncio.run(restart._restart_router(confirm=True))
    assert restart.ssh_calls == [], restart.ssh_calls
    assert restart.notes and restart.notes[0][1] == "error", restart.notes
    assert "no router command" in restart.notes[0][0], restart.notes
    assert any("no router command" in text for text in restart.statuses), \
        restart.statuses

    # Empty profile paths: models_dir stays empty, never ".".
    class CfgFake:
        def __init__(self, **cfg):
            self.cfg = dict(DEFAULTS, **cfg)

    for overrides in ({"ini_path": "", "models_dir": ""},
                      {"ini_path": "", "models_dir": "", "engine": "llama"}):
        fake = CfgFake(**overrides)
        fake._apply_engine_config = types.MethodType(
            LlamaTUI._apply_engine_config, fake)
        LlamaTUI._sync_from_cfg(fake)
        assert fake.models_dir == "", (overrides, fake.models_dir)
        assert fake.models_dir != ".", (overrides, fake.models_dir)

    parented = CfgFake(ini_path="/home/u/models/models.ini", models_dir="")
    parented._apply_engine_config = types.MethodType(
        LlamaTUI._apply_engine_config, parented)
    LlamaTUI._sync_from_cfg(parented)
    assert parented.models_dir == "/home/u/models", parented.models_dir

    explicit = CfgFake(ini_path="/home/u/models/models.ini",
                       models_dir="/srv/models")
    explicit._apply_engine_config = types.MethodType(
        LlamaTUI._apply_engine_config, explicit)
    LlamaTUI._sync_from_cfg(explicit)
    assert explicit.models_dir == "/srv/models", explicit.models_dir
    print("neutral runtime paths: OK")


def test_empty_models_dir_guards():
    """Empty models dir must short-circuit before any ssh/find command."""
    from llama_tui.config_editor import ConfigEditorMixin
    from llama_tui.downloads import DownloadMixin

    class Fake:
        models_dir = ""
        _session = 0
        ssh_user = "u"
        ssh_host = "h"
        ssh_port = 22

        def __init__(self):
            self.notes = []
            self.ssh_calls = []
            self.updates = []
            self._features_text = ""

        def is_ini_engine(self):
            return True

        def notify(self, text, severity=None):
            self.notes.append((text, severity))

        def _set_status(self, text):
            pass

        async def _ssh(self, script, timeout=30):
            self.ssh_calls.append(script)
            return 0, "4096\n", ""

    async def guarded(method, fake):
        await method(fake)
        assert fake.ssh_calls == [], fake.ssh_calls
        assert fake.notes and fake.notes[0][1] == "error", fake.notes
        assert "set models dir in settings first" in fake.notes[0][0], fake.notes

    for method in (DownloadMixin.start_download.__wrapped__,
                   DownloadMixin.inst_install.__wrapped__,
                   DownloadMixin.scan_local_models.__wrapped__,
                   ConfigEditorMixin.browse_model.__wrapped__):
        asyncio.run(guarded(method, Fake()))

    # inst_features still checks file sizes but skips the sibling find clause
    class Ini:
        def section_values(self, section):
            return {"model": "/models/x-Q4.gguf"}

    class Widget:
        def __init__(self, fake):
            self.fake = fake

        def update(self, text):
            self.fake.updates.append(text)

    class FeaturesFake(Fake):
        ini = Ini()

        def inst_current_model(self):
            return "m"

        def query_one(self, *args, **kwargs):
            return Widget(self)

    feats = FeaturesFake()
    asyncio.run(DownloadMixin.inst_features.__wrapped__(feats))
    assert feats.ssh_calls, "features must still stat model files"
    script = feats.ssh_calls[0]
    assert "find ''" not in script, script
    assert "---SIBLINGS---" not in script, script
    assert "4.0 KB" in feats._features_text, feats._features_text
    print("empty models dir guards: OK")


def test_engine_configs():
    """Per-engine config slots: migration, round-trips, Ollama isolation."""
    from llama_tui.config import (
        ENGINE_CONFIG_FIELDS,
        apply_profile,
        engine_config_for,
        normalize_engine_configs,
        normalize_server_profiles,
        save_engine_config,
        sync_active_profile,
    )

    flat = {
        "engine": "llama", "backend_url": "http://l:8080", "backend_token": "",
        "ssh_user": "u", "ssh_host": "l", "ssh_port": 22,
        "ini_path": "/l/models.ini", "models_dir": "/l/models",
        "log_path": "/l/log", "router_cmd": "llama serve",
        "opencode_provider": "llamacpp",
    }

    # migration seeds every engine and leaves llama.cpp values untouched
    cfg = dict(flat)
    profiles = normalize_server_profiles(cfg)
    configs = profiles[0]["engine_configs"]
    assert set(configs) == {"llama", "strata", "basalt", "ollama"}, configs
    assert all(set(slot) == set(ENGINE_CONFIG_FIELDS) for slot in configs.values())
    assert configs["llama"] == {
        "ini_path": "/l/models.ini", "models_dir": "/l/models",
        "log_path": "/l/log", "router_cmd": "llama serve"}
    assert configs["strata"]["ini_path"] == "/l/models.ini"
    assert configs["ollama"] == {
        "ini_path": "", "models_dir": "/l/models", "log_path": "",
        "router_cmd": "ollama serve"}
    assert isinstance(configs["ollama"]["ini_path"], str)

    # a second normalization preserves explicit slots
    cfg["servers"][0]["engine_configs"]["llama"]["ini_path"] = "/l/custom.ini"
    cfg["servers"][0]["engine_configs"]["strata"]["router_cmd"] = "strata serve /x"
    normalize_server_profiles(cfg)
    configs = cfg["servers"][0]["engine_configs"]
    assert configs["llama"]["ini_path"] == "/l/custom.ini", configs["llama"]
    assert configs["strata"]["router_cmd"] == "strata serve /x", configs["strata"]
    assert configs["ollama"]["router_cmd"] == "ollama serve", configs["ollama"]

    # malformed maps and non-string values are repaired, never raise
    cfg["servers"][0]["engine_configs"] = ["junk"]
    normalize_server_profiles(cfg)
    configs = cfg["servers"][0]["engine_configs"]
    assert configs["llama"]["ini_path"] == "/l/models.ini", configs["llama"]
    repaired = normalize_engine_configs(
        {"llama": {"ini_path": 5, "models_dir": ["x"]}, "ollama": "junk"}, flat)
    assert repaired["llama"]["ini_path"] == "/l/models.ini", repaired["llama"]
    assert repaired["llama"]["models_dir"] == "/l/models", repaired["llama"]
    assert repaired["ollama"]["ini_path"] == "", repaired["ollama"]

    # an explicit clear ("") is a value, not a missing field: it survives
    cleared = normalize_engine_configs({"llama": {"ini_path": ""}}, flat)
    assert cleared["llama"]["ini_path"] == "", cleared["llama"]
    again = normalize_engine_configs({"llama": {"ini_path": ""}}, cleared["llama"])
    assert again["llama"]["ini_path"] == "", again["llama"]

    cfg = dict(flat)
    normalize_server_profiles(cfg)
    cfg["servers"][0]["engine_configs"]["llama"]["ini_path"] = ""
    normalize_server_profiles(cfg)
    assert cfg["servers"][0]["engine_configs"]["llama"]["ini_path"] == "", \
        cfg["servers"][0]["engine_configs"]["llama"]
    normalize_server_profiles(cfg)
    assert cfg["servers"][0]["engine_configs"]["llama"]["ini_path"] == "", \
        cfg["servers"][0]["engine_configs"]["llama"]
    assert cfg["servers"][0]["engine_configs"]["llama"]["models_dir"] == "/l/models", \
        cfg["servers"][0]["engine_configs"]["llama"]

    # save/sync/apply round-trip: updating llama never overwrites strata
    cfg = dict(flat)
    normalize_server_profiles(cfg)
    save_engine_config(cfg, "llama", {
        "ini_path": "/p/models.ini", "models_dir": "/p/models",
        "log_path": "/p/log", "router_cmd": "llama serve /p"})
    save_engine_config(cfg, "strata", {
        "ini_path": "/s/config.json", "models_dir": "/s/models",
        "log_path": "/s/log", "router_cmd": "strata serve /s"})
    save_engine_config(cfg, "llama", {
        "ini_path": "/p2/models.ini", "models_dir": "/p/models",
        "log_path": "/p/log", "router_cmd": "llama serve /p2"})
    sync_active_profile(cfg)
    profile = cfg["servers"][0]
    assert profile["engine_configs"]["llama"]["ini_path"] == "/p2/models.ini"
    assert profile["engine_configs"]["strata"]["ini_path"] == "/s/config.json"
    assert profile["engine_configs"]["ollama"]["ini_path"] == ""
    cfg["engine_configs"] = {}
    assert apply_profile(cfg, profile["id"]) is True
    assert cfg["engine_configs"]["strata"]["ini_path"] == "/s/config.json"
    assert cfg["engine_configs"]["llama"]["ini_path"] == "/p2/models.ini"

    # resolution: the llama slot, server-managed Ollama defaults, explicit wins
    assert engine_config_for(cfg, "llama")["ini_path"] == "/p2/models.ini"
    ollama_cfg = engine_config_for(cfg, "ollama")
    assert ollama_cfg["ini_path"] == "" and ollama_cfg["log_path"] == ""
    assert ollama_cfg["router_cmd"] == "ollama serve", ollama_cfg
    assert ollama_cfg["models_dir"] == "/l/models", ollama_cfg
    save_engine_config(cfg, "ollama", {
        "ini_path": "/opt/ollama.ini", "log_path": "/opt/ollama.log",
        "router_cmd": "ollama serve --host 0.0.0.0"})
    explicit = engine_config_for(cfg, "ollama")
    assert explicit["ini_path"] == "/opt/ollama.ini", explicit
    assert explicit["log_path"] == "/opt/ollama.log", explicit
    assert explicit["router_cmd"] == "ollama serve --host 0.0.0.0", explicit
    assert engine_config_for(cfg, "bogus")["ini_path"] == "/p2/models.ini"
    print("engine configs: OK")


def test_profile_engine_configs_authoritative():
    """The active profile's engine_configs beat a stale top-level map."""
    from llama_tui.config import (
        active_profile,
        normalize_server_profiles,
        sync_active_profile,
    )

    cfg = {
        "engine": "llama", "backend_url": "http://l:8080", "backend_token": "",
        "ssh_user": "u", "ssh_host": "l", "ssh_port": 22,
        "ini_path": "/l/models.ini", "models_dir": "/l/models",
        "log_path": "/l/log", "router_cmd": "llama serve",
    }
    normalize_server_profiles(cfg)
    profile = active_profile(cfg)
    profile["engine_configs"]["llama"] = {
        "ini_path": "/profile/models.ini", "models_dir": "/profile/models",
        "log_path": "/profile/log", "router_cmd": "llama serve /profile"}
    cfg["engine_configs"] = {
        "llama": {"ini_path": "/stale/models.ini", "models_dir": "/stale/models",
                  "log_path": "/stale/log", "router_cmd": "llama serve /stale"}}
    sync_active_profile(cfg)
    assert profile["engine_configs"]["llama"]["ini_path"] == "/profile/models.ini", \
        profile["engine_configs"]["llama"]
    assert cfg["engine_configs"]["llama"]["ini_path"] == "/profile/models.ini", \
        cfg["engine_configs"]["llama"]
    assert cfg["engine_configs"]["llama"]["router_cmd"] == "llama serve /profile", \
        cfg["engine_configs"]["llama"]
    print("profile engine configs: OK")


def test_config_text_strings_only():
    """Non-string config scalars and containers normalize to empty strings."""
    from llama_tui.config import _config_text, normalize_engine_configs

    assert _config_text(5) == ""
    assert _config_text(None) == ""
    assert _config_text(["x"]) == ""
    assert _config_text({"x": 1}) == ""
    assert _config_text("5") == "5"
    normalized = normalize_engine_configs(
        {"llama": {"ini_path": 5, "models_dir": None,
                   "log_path": ["x"], "router_cmd": "kept cmd"}}, {})
    assert normalized["llama"]["ini_path"] == "", normalized["llama"]
    assert normalized["llama"]["models_dir"] == "", normalized["llama"]
    assert normalized["llama"]["log_path"] == "", normalized["llama"]
    assert normalized["llama"]["router_cmd"] == "kept cmd", normalized["llama"]
    print("config text strings only: OK")


def test_auto_sync_from_cfg_engine():
    """AUTO _sync_from_cfg drops the previous profile's detected engine id."""
    from llama_tui.app import LlamaTUI
    from llama_tui.config import active_profile, normalize_server_profiles

    cfg = {
        "engine": AUTO_ENGINE, "backend_url": "http://l:8080",
        "backend_token": "", "ssh_user": "u", "ssh_host": "l", "ssh_port": 22,
        "ini_path": "/l/models.ini", "models_dir": "/l/models",
        "log_path": "/l/log", "router_cmd": "llama serve",
    }
    normalize_server_profiles(cfg)
    slots = active_profile(cfg)["engine_configs"]
    slots["llama"].update(ini_path="/llama/auto.ini",
                          models_dir="/llama/models",
                          log_path="/llama/auto.log",
                          router_cmd="llama serve /llama")
    slots["ollama"].update(ini_path="/ollama/auto.ini",
                           models_dir="/ollama/models",
                           log_path="/ollama/auto.log",
                           router_cmd="ollama serve")
    cfg.update(ini_path="/flat/models.ini", models_dir="/flat/models",
               log_path="/flat/log", router_cmd="flat serve")

    class Fake:
        pass

    fake = Fake()
    fake.cfg = cfg
    fake.engine_id = "ollama"
    fake._apply_engine_config = types.MethodType(
        LlamaTUI._apply_engine_config, fake)
    LlamaTUI._sync_from_cfg(fake)
    assert fake.engine_id == "llama", fake.engine_id
    assert fake.ini_path == "/llama/auto.ini", fake.ini_path
    assert fake.log_path == "/llama/auto.log", fake.log_path
    assert fake.router_cmd == "llama serve /llama", fake.router_cmd
    assert fake.models_dir == "/llama/models", fake.models_dir

    # an explicit engine keeps its own slot and is never reset
    cfg["engine"] = "ollama"
    fake.engine_id = "llama"
    LlamaTUI._sync_from_cfg(fake)
    assert fake.engine_id == "ollama", fake.engine_id
    assert fake.ini_path == "/ollama/auto.ini", fake.ini_path
    assert fake.router_cmd == "ollama serve", fake.router_cmd
    print("auto sync_from_cfg engine: OK")


def test_empty_config_paths():
    """Empty ini path must not become '.' and empty models dir skips df -h."""
    from llama_tui.app import LlamaTUI
    from llama_tui.backend import BackendMixin

    class Fake:
        pass

    cfg = {
        "engine": "llama", "backend_url": "http://l:8080", "active_server": "p",
        "servers": [{
            "id": "p", "name": "P", "engine": "llama",
            "ini_path": "", "models_dir": "",
            "engine_configs": {"llama": {"ini_path": "", "models_dir": "",
                                         "log_path": "", "router_cmd": ""}},
        }],
    }
    fake = Fake()
    fake.cfg = cfg
    fake.engine_id = "llama"
    fake.ini_path = "/old/models.ini"
    fake.models_dir = "/old/models"
    fake._apply_engine_config = types.MethodType(LlamaTUI._apply_engine_config, fake)
    LlamaTUI._apply_engine_config(fake, "llama")
    assert fake.ini_path == "", fake.ini_path
    assert fake.models_dir == "", fake.models_dir
    assert fake.models_dir != ".", fake.models_dir

    # non-empty ini path falls back to its parent directory
    cfg["servers"][0]["engine_configs"]["llama"]["ini_path"] = "/srv/llama/models.ini"
    LlamaTUI._apply_engine_config(fake, "llama")
    assert fake.ini_path == "/srv/llama/models.ini", fake.ini_path
    assert fake.models_dir == "/srv/llama", fake.models_dir

    # ini parent outranks the profile even when the slot is explicitly cleared
    cfg["servers"][0]["models_dir"] = "/profile/models"
    LlamaTUI._apply_engine_config(fake, "llama")
    assert fake.models_dir == "/srv/llama", fake.models_dir
    cfg["servers"][0]["engine_configs"]["llama"]["ini_path"] = ""

    # empty engine slot inherits the active profile's models dir
    LlamaTUI._apply_engine_config(fake, "llama")
    assert fake.models_dir == "/profile/models", fake.models_dir

    # SSH probe: no models dir, no df -h invocation
    captured = {}

    async def fake_ssh(script, timeout=30):
        captured["script"] = script
        return 0, "---DISK---\ndisk not configured\n---GPU---\nno nvidia-smi\n---PROC---", ""

    fake._session = 0
    fake.models_dir = ""
    fake.configured_engine = "llama"
    fake.backend_up = False
    fake._update_chips = lambda: None
    fake._set_status = lambda text: None
    fake.query_one = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("no ui"))
    fake._ssh = fake_ssh
    fake.test_ssh = types.MethodType(BackendMixin.test_ssh.__wrapped__, fake)
    asyncio.run(fake.test_ssh())
    assert "df -h" not in captured["script"], captured["script"]
    assert "disk not configured" in captured["script"], captured["script"]
    print("empty config paths: OK")


def test_engine_detection_applies_config():
    """Auto-detected Ollama switches the live paths away from models.ini."""
    from llama_tui.backend import BackendMixin
    from llama_tui.config import normalize_server_profiles

    class Response:
        status_code = 200
        headers = {}
        content = b"x"

        def __init__(self, payload):
            self._payload = payload

        def json(self):
            return self._payload

        def raise_for_status(self):
            return None

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            url = str(url)
            if url.endswith("/health"):
                return Response({"status": "ok"})
            if url.endswith("/api/version"):
                return Response({"version": "0.3.9"})
            if url.endswith("/api/tags"):
                return Response({"models": [{"name": "gemma4"}]})
            if url.endswith("/api/ps"):
                return Response({"models": []})
            return Response({"data": []})

    class Fake:
        configured_engine = AUTO_ENGINE
        backend_url = "http://ollama.invalid"
        backend_up = True
        ssh_ok = True
        _models = []
        _selected_model_id = ""
        _last_models_refresh = 0.0

        def __init__(self, cfg):
            self.cfg = cfg
            self.engine_id = "llama"
            self.ini_path = cfg["ini_path"]
            self.models_dir = cfg["models_dir"]
            self.log_path = cfg["log_path"]
            self.router_cmd = cfg["router_cmd"]
            self.statuses = []
            self.reloaded = 0

        def _client_timeout(self, value=12):
            return None

        def _auth_headers(self):
            return {}

        async def _ssh(self, cmd, timeout=60):
            return 0, "1234 llama serve", ""

        def _set_status(self, text):
            self.statuses.append(text)

        def _update_model_table(self):
            pass

        def _update_model_selects(self):
            pass

        def _update_chips(self):
            pass

        def engine_label(self):
            return "Ollama"

        def load_ini(self):
            self.reloaded += 1

    cfg = {
        "engine": AUTO_ENGINE, "backend_url": "http://ollama.invalid",
        "backend_token": "", "ssh_user": "u", "ssh_host": "h", "ssh_port": 22,
        "ini_path": "/l/models.ini", "models_dir": "/l/models",
        "log_path": "/l/log", "router_cmd": "llama serve",
    }
    normalize_server_profiles(cfg)
    fake = Fake(cfg)
    fake._fetch_models = types.MethodType(BackendMixin._fetch_models, fake)
    fake._apply_engine_config = types.MethodType(
        LlamaTUI._apply_engine_config, fake)

    async def run():
        with patch("llama_tui.backend.httpx.AsyncClient", Client):
            return await fake._fetch_models()

    assert asyncio.run(run()) is True
    assert fake.engine_id == "ollama", fake.engine_id
    assert fake.ini_path == "", fake.ini_path
    assert fake.log_path == "", fake.log_path
    assert fake.router_cmd == "ollama serve", fake.router_cmd
    assert fake.models_dir == "/l/models", fake.models_dir
    assert fake.reloaded == 1, fake.reloaded
    print("engine detection config: OK")


def test_per_server_provider_sync():
    """Each server profile syncs into its own OpenCode provider."""
    from pathlib import Path

    from llama_tui.config_editor import ConfigEditorMixin

    class Fake(ConfigEditorMixin):
        def __init__(self, path, provider, engine, token, models):
            self.opencode_config = str(path)
            self.opencode_provider = provider
            self.engine_id = engine
            self.backend_url = "http://100.64.0.10:8081"
            self.cfg = {"backend_token": token}
            self._models = models
            self.ini = IniDoc()

        def is_ini_engine(self):
            return False

        def engine_label(self):
            return {"strata": "Strata", "llama": "llama.cpp"}.get(self.engine_id, "x")

    original = """{
  "$schema": "https://opencode.ai/config.json",
  // keep this comment
  "providers": {
    "llamacpp": {
      "name": "Local",
      "settings": {"baseURL": "https://box.example/v1", "apiKey": "no-key-required"},
      "models": {
        "mistral-small-3.1-24b": {"name": "Old",}, // trailing comma
      },
    },
  },
}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        path = Path(tmpdir) / "opencode.jsonc"
        path.write_text(original)
        os.chmod(path, 0o644)

        strata = Fake(path, "strata", "strata", "secret-token",
                      [{"id": "inkling-2-mini-sq-10", "context_length": 32768}])
        message, severity = strata._sync_opencode_models(explicit=True)
        assert severity == "information" and "added 1" in message, (message, severity)
        config = load_jsonc(path.read_text())
        provider = config["providers"]["strata"]
        assert provider["name"] == "Strata", provider
        assert provider["package"] == "@opencode/ai/providers/openai-compatible"
        assert provider["settings"]["baseURL"] == "http://100.64.0.10:8081/v1"
        assert provider["settings"]["apiKey"] == "{env:STRATA_API_KEY}", provider["settings"]
        assert "inkling-2-mini-sq-10" in provider["models"]
        assert provider["models"]["inkling-2-mini-sq-10"]["limit"]["context"] == 32768
        # the existing provider and its comment survive untouched
        assert "// keep this comment" in path.read_text()
        assert config["providers"]["llamacpp"]["models"]["mistral-small-3.1-24b"]["name"] == "Old"
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

        # Same file, llama profile: additive into llamacpp, existing model kept.
        llama = Fake(path, "llamacpp", "llama", "",
                     [{"id": "mistral-small-3.1-24b", "context_length": 131072},
                      {"id": "qwen4-35b-a3b", "context_length": 262144}])
        message, severity = llama._sync_opencode_models(explicit=True)
        assert "added 1" in message, (message, severity)
        config = load_jsonc(path.read_text())
        models = config["providers"]["llamacpp"]["models"]
        assert models["mistral-small-3.1-24b"]["name"] == "Old", models["mistral-small-3.1-24b"]
        assert "qwen4-35b-a3b" in models
        assert config["providers"]["llamacpp"]["settings"]["apiKey"] == "no-key-required"
        assert "llamacpp" in config["providers"]
        assert stat.S_IMODE(os.stat(path).st_mode) == 0o600

        # llama.cpp with a token keeps the env reference; a fresh provider is created.
        fresh = Path(tmpdir) / "fresh.jsonc"
        fresh.write_text('{"$schema": "https://opencode.ai/config.json"}\n')
        env_fake = Fake(fresh, "llamacpp", "llama", "tok",
                        [{"id": "m", "context_length": 4096}])
        env_fake._sync_opencode_models(explicit=True)
        config = load_jsonc(fresh.read_text())
        assert config["providers"]["llamacpp"]["settings"]["apiKey"] == "{env:LLAMACPP_API_KEY}"
    print("per-server provider sync: OK")


def test_auto_sync_triggers():
    """Auto-sync fires after fetch/load only when the toggle is on and models were added."""
    from llama_tui.backend import BackendMixin
    from llama_tui.config_editor import ConfigEditorMixin

    class SyncFake:
        opencode_auto_sync = True

        def __init__(self, message):
            self.message = message
            self.calls = []
            self.notes = []

        def _sync_opencode_models(self, explicit=False):
            self.calls.append(explicit)
            return self.message, "information"

        def notify(self, message, severity=None):
            self.notes.append((message, severity))

    fake = SyncFake("opencode: added 1 model(s) to llamacpp · opencode.jsonc")
    fake._auto_sync_opencode = types.MethodType(
        ConfigEditorMixin._auto_sync_opencode, fake)
    fake._auto_sync_opencode()
    assert fake.calls == [False], fake.calls
    assert fake.notes and "added 1" in fake.notes[0][0], fake.notes

    quiet = SyncFake("opencode: llamacpp already has 5 model(s)")
    quiet._auto_sync_opencode = types.MethodType(
        ConfigEditorMixin._auto_sync_opencode, quiet)
    quiet._auto_sync_opencode()
    assert quiet.calls == [False] and quiet.notes == [], quiet.notes

    off = SyncFake(("", ""))
    off.opencode_auto_sync = False
    off._auto_sync_opencode = types.MethodType(
        ConfigEditorMixin._auto_sync_opencode, off)
    off._auto_sync_opencode()
    assert off.calls == [], off.calls

    # _fetch_models must not auto-sync; load_ini is the only auto-sync path
    # (its on/off behavior is covered by the headless app test).
    class Response:
        status_code = 200
        headers = {}
        content = b"x"

        def json(self):
            return {"data": [{"id": "s1", "context_length": 8192}]}

        def raise_for_status(self):
            return None

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def get(self, url):
            return Response()

    class FetchFake(SyncFake):
        configured_engine = "strata"
        backend_url = "http://example.invalid"
        engine_id = "strata"
        backend_up = False
        ssh_ok = False
        _models = []
        _selected_model_id = ""
        _last_models_refresh = 0.0

        def _client_timeout(self, value=12):
            return None

        def _auth_headers(self):
            return {}

        def _set_status(self, text):
            pass

        def _update_model_table(self):
            pass

        def _update_model_selects(self):
            pass

        def _update_chips(self):
            pass

        def engine_label(self):
            return "Strata"

    fetched = FetchFake(("", ""))
    fetched._fetch_models = types.MethodType(BackendMixin._fetch_models, fetched)
    fetched._auto_sync_opencode = types.MethodType(
        ConfigEditorMixin._auto_sync_opencode, fetched)

    async def run_fetch():
        with patch("llama_tui.backend.httpx.AsyncClient", Client):
            return await fetched._fetch_models()

    assert asyncio.run(run_fetch()) is True
    assert fetched.calls == [], fetched.calls
    assert fetched.notes == [], fetched.notes
    print("auto-sync triggers: OK")


@patch("llama_tui.app.save_config", new=lambda cfg: True)
async def test_boot():
    # Keep auto-sync away from the developer's real OpenCode config.
    smoke_oc_dir = tempfile.mkdtemp(prefix="llama-tui-smoke-")
    app = LlamaTUI()
    app.opencode_config = os.path.join(smoke_oc_dir, "opencode.jsonc")
    async with app.run_test(size=(140, 45)) as pilot:
        for wid in ("#backendurl", "#connect", "#restart", "#sshuser", "#sshhost",
                    "#serverselect", "#servernew", "#serverdelete",
                    "#models-table", "#logarea", "#hfsearch", "#repos-table",
                    "#files-table", "#dlbar", "#sectionselect", "#keys",
                    "#newkey", "#newsection", "#testmodel", "#testprompt", "#statusbar",
                    "#quantfilter", "#insttype", "#recipe", "#loadmodel", "#unloadmodel",
                    "#testmaxtokens", "#testtemp", "#teststream",
                    "#agentsession", "#agentconnect", "#agentnew", "#agentstop",
                    "#agentdir", "#agentagent", "#agentmodel", "#agentlog",
                    "#agentprompt", "#agentsend", "#agentmeta", "#agentchip"):
            app.query_one(wid)
        # no backend reachable in CI: app must survive, status shows failure or connects
        for _ in range(30):
            await pilot.pause(0.2)
            if "backend" in getattr(app, "_status_text", "").lower():
                break
        print("boot: OK, status:", getattr(app, "_status_text", "")[:80])

        # ---- non-INI engines: raw JSON config editor ----
        # Pin BOTH engine fields so a late auto-detection/connect worker cannot
        # flip the app back to INI mode while the JSON save path is tested.
        real_configured_engine = app.configured_engine
        real_engine_id = app.engine_id
        app.configured_engine = "strata"
        app.engine_id = "strata"
        app._apply_engine_ui()
        await pilot.pause(0.1)
        app.query_one("#configwrap")
        app.query_one("#rawconfig")
        app.query_one("#rawhint")
        assert app.query_one("#configwrap").has_class("json-engine")
        assert app.query_one("#rawconfigwrap")
        assert app.query_one("#rawconfigwrap").styles.display != "none"
        assert app.query_one("#configscroll").styles.display == "none"
        assert app.query_one("#sectionselect").styles.display == "none"
        assert app.query_one("#recipedesc").styles.display == "none"
        app._models = [{"id": "strata-model", "context_length": 8192}]
        app.ini = IniDoc()
        entries = app._opencode_model_entries()
        assert entries["strata-model"]["limit"]["context"] == 8192, entries
        assert entries["strata-model"]["capabilities"] == {"tools": True}, entries
        # JSON validation is a pure helper
        assert LlamaTUI._validate_config_json('{"models": []}') == ""
        assert LlamaTUI._validate_config_json('{"models": [}') != ""
        assert LlamaTUI._validate_config_json('[]') != ""

        # load_ini keeps the raw document without marking the config dirty
        real_ssh = app._ssh
        loaded = '{"models": []}\n'

        async def fake_ssh(cmd, timeout=60):
            return 0, loaded, ""

        app._ssh = fake_ssh
        app.load_ini()
        await pilot.pause(0.4)
        app._ssh = real_ssh
        area = app.query_one("#rawconfig", TextArea)
        assert area.text == loaded, area.text
        assert app._dirty is False, app._dirty
        # a real user edit after loading marks it dirty
        area.insert(" ", area.document.end)
        await pilot.pause(0.1)
        assert app._dirty is True, app._dirty
        # reverting exactly to the loaded document is clean again
        area.text = loaded
        await pilot.pause(0.1)
        assert app._dirty is False, app._dirty

        # JSON save writes the exact text with a backup; invalid JSON writes nothing
        app.opencode_auto_sync = False
        saved_commands = []

        async def fake_save_ssh(cmd, timeout=60):
            saved_commands.append(cmd)
            return 0, "SAVED", ""

        app._ssh = fake_save_ssh
        area.text = '{"models": [{"id": "x"}]}\n'
        await pilot.pause(0.1)
        assert await app._save_ini_now(confirm=False) is True
        assert saved_commands and ".bak-tui-" in saved_commands[-1]
        assert '{"models": [{"id": "x"}]}' in saved_commands[-1]
        assert app._dirty is False
        attempted = len(saved_commands)
        area.text = '{"models": [}'
        await pilot.pause(0.1)
        assert await app._save_ini_now(confirm=False) is False
        assert len(saved_commands) == attempted
        app._ssh = real_ssh
        app.opencode_auto_sync = True
        app._dirty = False
        app._update_config_label()

        # restore the engine selection captured before the JSON checks
        app.configured_engine = real_configured_engine
        app.engine_id = real_engine_id
        app._apply_engine_ui()
        await pilot.pause(0.1)

        # engine UI still switches back to INI mode when pinned to llama.cpp
        app.configured_engine = "llama"
        app.engine_id = "llama"
        app._models = []
        app.ini = IniDoc()
        app._apply_engine_ui()
        await pilot.pause(0.1)
        assert not app.query_one("#configwrap").has_class("json-engine")
        assert app.query_one("#rawconfigwrap").styles.display == "none"
        assert app.query_one("#configscroll").styles.display != "none"
        assert app.query_one("#sectionselect").styles.display != "none"
        # leave the original engine selection active for the rest of the test
        app.configured_engine = real_configured_engine
        app.engine_id = real_engine_id
        app._apply_engine_ui()
        await pilot.pause(0.1)
        print("json config mode: OK")

        # load_ini triggers a best-effort sync only when auto-sync is on.
        sync_calls = []
        real_sync = app._sync_opencode_models
        app._sync_opencode_models = (
            lambda explicit=False: (sync_calls.append(explicit) or ("", "")))

        async def fake_empty_ini(cmd, timeout=60):
            return 0, "", ""

        app.opencode_auto_sync = True
        app._ssh = fake_empty_ini
        app.load_ini()
        await pilot.pause(0.5)
        assert sync_calls == [False], sync_calls
        sync_calls.clear()
        app.opencode_auto_sync = False
        app.load_ini()
        await pilot.pause(0.5)
        assert sync_calls == [], sync_calls
        app._sync_opencode_models = real_sync
        app._ssh = real_ssh
        app.opencode_auto_sync = True
        print("load_ini auto-sync: OK")

        # every embedded opencode palette applies
        for name in THEMES:
            for mode in ("dark", "light"):
                app.cfg["theme"] = name
                app.cfg["theme_mode"] = mode
                app._apply_theme()
                assert app.theme in app.available_themes, (name, mode)
        app.cfg["theme"] = "opencode"
        app.cfg["theme_mode"] = "dark"
        app._apply_theme()
        print("themes: OK", len(THEMES))

        # shard expansion
        files = [
            {"path": "repo/UD-Q4/M-00001-of-00002.gguf", "size": 10},
            {"path": "repo/UD-Q4/M-00002-of-00002.gguf", "size": 20},
            {"path": "repo/other.gguf", "size": 5},
        ]
        shards = app._file_shards(files, files[0])
        assert [f["path"] for f in shards] == [files[0]["path"], files[1]["path"]]
        print("shards: OK")

        # every tab composes and resizes; table model has no hidden overflow crash
        for tab in ("status", "download", "install", "config", "test"):
            app.query_one("#mainpane").active = f"tab-{tab}"
            await pilot.pause(0.1)
        for width, height in ((160, 50), (110, 32), (90, 26), (62, 20), (38, 12)):
            await pilot.resize_terminal(width, height)
            await pilot.pause(0.1)
            sidebar = app.query_one("#sidebar")
            hidden = sidebar.has_class("sidebar-hidden")
            assert hidden == (width < 104), (width, hidden)
            assert app.query_one("#mainpane").size.width > 0
        print("resize: OK")

        # ---- server profiles: switching clears backend-scoped state ----
        from llama_tui.config import normalize_server_profiles

        app.cfg.setdefault("servers", [])
        normalize_server_profiles(app.cfg)
        app.cfg["servers"].append({
            "id": "second", "name": "Second", "engine": "llama",
            "backend_url": "http://second.invalid:8080", "backend_token": "",
            "ssh_user": "user", "ssh_host": "second.invalid", "ssh_port": 22,
            "ini_path": "/home/user/other/models.ini",
            "models_dir": "/home/user/other",
            "log_path": "/home/user/other.log",
            "router_cmd": "llama serve",
        })
        app._models = [{"id": "old", "context_length": 1}]
        app._update_model_table()
        app._log_raw = "old log"
        app._dirty = True
        session_before = app._session
        app.connect = lambda *args, **kwargs: None
        with patch("llama_tui.app.save_config") as saved:
            app.switch_server("second")
            assert saved.called
        assert app.active_server == "second", app.active_server
        assert app.cfg["active_server"] == "second"
        assert app.cfg["engine"] == "llama", app.cfg["engine"]
        assert app.engine_id == "llama", app.engine_id
        assert app.ini_path == "/home/user/other/models.ini", app.ini_path
        assert app.backend_url == "http://second.invalid:8080", app.backend_url
        assert app._models == [] and app._selected_model_id == ""
        assert app._log_raw == "" and app._dirty is False
        assert app.ini.sections == [] and app.ini_text == ""
        assert app._session == session_before + 1, app._session
        assert app.query_one("#serverselect", Select).value == "second"
        assert (app.query_one("#backendurl", Input).value
                == "http://second.invalid:8080")
        print("server switch: OK")

        # picker renders and dismisses; its internal method must not override Widget._render
        app.push_screen(PickerScreen("test", [("a", "A", "aa"), ("b", "B", "bb")]))
        await pilot.pause(0.2)
        picker = app.screen
        assert isinstance(picker, PickerScreen)
        picker.query_one("#picker-filter", Input).value = "b"
        await pilot.pause(0.1)
        assert picker.query_one("#picker-list").option_count == 1
        picker.dismiss("b")
        await pilot.pause(0.1)
        print("picker: OK")

    import shutil
    shutil.rmtree(smoke_oc_dir, ignore_errors=True)


def test_config_corruption():
    """Corrupt settings are backed up; save failures return False, never raise."""
    from unittest.mock import patch
    from llama_tui import load_config, save_config

    with tempfile.TemporaryDirectory() as tmpdir:
        path = __import__("pathlib").Path(tmpdir) / "settings.json"
        with patch("llama_tui.config.CONFIG_PATH", path):
            path.write_text("{not json")
            assert load_config() == {}
            backups = sorted(path.parent.glob("settings.json.bak-*"))
            assert len(backups) == 1, backups
            assert backups[0].read_text() == "{not json"

            assert save_config({"backend_token": "x"}) is True
            assert json.loads(path.read_text()) == {"backend_token": "x"}

            # Parent is a regular file, so mkdir/write fails with OSError.
            blocker = path.parent / "blocker"
            blocker.write_text("")
            bad = blocker / "settings.json"
            with patch("llama_tui.config.CONFIG_PATH", bad):
                assert save_config({"backend_token": "y"}) is False

    # Non-UTF-8 bytes must be treated as corruption and backed up.
    with tempfile.TemporaryDirectory() as tmpdir:
        path = __import__("pathlib").Path(tmpdir) / "settings.json"
        raw = b"\xff\xfe{"
        with patch("llama_tui.config.CONFIG_PATH", path):
            path.write_bytes(raw)
            assert load_config() == {}
            backups = sorted(path.parent.glob("settings.json.bak-*"))
            assert len(backups) == 1, backups
            assert backups[0].read_bytes() == raw
    print("config corruption: OK")


def test_download_single_flight():
    """Pending reservation blocks a second start before any await."""
    from llama_tui.downloads import DownloadMixin

    class Fake(DownloadMixin):
        _session = 0
        ssh_user = "u"
        ssh_host = "h"
        ssh_port = 22
        models_dir = "/models"

        def __init__(self):
            self._active_downloads = {}
            self._notified = []

        def notify(self, message, **kwargs):
            self._notified.append((message, kwargs))

        def is_ini_engine(self):
            return True

    fake = Fake()
    assert fake._reserve_download("dl") is True
    assert fake._reserve_download("dl") is False
    fake._active_downloads.pop("dl", None)

    fake._active_downloads["dl"] = DownloadMixin._pending_download_marker()
    asyncio.run(DownloadMixin.start_download.__wrapped__(fake))
    assert fake._notified and "already running" in fake._notified[-1][0], fake._notified

    fake._active_downloads["inst"] = DownloadMixin._pending_download_marker()
    asyncio.run(DownloadMixin.inst_install.__wrapped__(fake))
    assert "install download is already running" in fake._notified[-1][0], fake._notified

    class FakeEarly(Fake):
        ssh_ok = False

        def _visible_hf_files(self):
            return []

        def query_one(self, *args, **kwargs):
            class Cursor:
                cursor_row = -1

            return Cursor()

    early = FakeEarly()
    asyncio.run(DownloadMixin.start_download.__wrapped__(early))
    assert "dl" not in early._active_downloads, early._active_downloads

    # Cancel during _prepare_destination must stop before wget is spawned.
    class CancelDuringPrepare(Fake):
        ssh_ok = True

        def __init__(self):
            super().__init__()
            self._download_cancelled = set()
            self._hf_files = None
            self.ssh_calls = []

        def _visible_hf_files(self):
            return [{"path": "repo/model.gguf", "size": 10}]

        def _download_dest(self, filename, prefer_templates=False):
            return "/remote/" + filename

        def _file_shards(self, files, selected):
            return [selected]

        def _set_status(self, message):
            self._notified.append(("status:" + message, {}))

        async def _ssh(self, *args, **kwargs):
            self.ssh_calls.append(args)
            return 0, "", ""

        async def _prepare_destination(self, dest, size, session=None, target=None):
            # Simulates cancel_download landing while the user decides.
            self._download_cancelled.add("dl")
            self._active_downloads.pop("dl", None)
            return "fresh"

        def query_one(self, *args, **kwargs):
            class Widget:
                cursor_row = 0
                value = ""

                def update(self, *a, **k):
                    pass

            return Widget()

    canceling = CancelDuringPrepare()
    asyncio.run(DownloadMixin.start_download.__wrapped__(canceling))
    assert canceling.ssh_calls == [], canceling.ssh_calls
    assert "dl" not in canceling._active_downloads, canceling._active_downloads

    # _run_download itself refuses a pre-cancelled key without any SSH.
    direct = Fake()
    direct._download_cancelled = {"dl"}
    direct.ssh_calls = []

    async def record_ssh(*args, **kwargs):
        direct.ssh_calls.append(args)
        return 0, "", ""

    direct._ssh = record_ssh
    ok = asyncio.run(DownloadMixin._run_download(
        direct, "dl", "https://example/x", "/remote/x", 10,
        "#dlbar", "#dlstatus", "x"))
    assert ok is False
    assert direct.ssh_calls == [], direct.ssh_calls
    print("download single flight: OK")


def test_install_repo_check():
    """Install compatibility is checked against the install repo, not the HF repo."""
    from llama_tui.downloads import DownloadMixin

    class Fake(DownloadMixin):
        _session = 0

        def __init__(self):
            self._active_downloads = {}
            self._hf_repo = "org/hf-picked"
            self._inst_repo = "org/inst-picked"
            self.ssh_ok = True
            self.checked = []
            self.ssh_user = "u"
            self.ssh_host = "h"
            self.ssh_port = 22
            self.models_dir = "/models"

        def is_ini_engine(self):
            return True

        def _visible_inst_files(self):
            return [{"path": "model.gguf", "size": 1}]

        def query_one(self, *args, **kwargs):
            class Cursor:
                cursor_row = 0

            return Cursor()

        async def _confirm_task_compatible(self, repo_id):
            self.checked.append(repo_id)
            return False

    fake = Fake()
    asyncio.run(DownloadMixin.inst_install.__wrapped__(fake))
    assert fake.checked == ["org/inst-picked"], fake.checked
    assert "org/hf-picked" not in fake.checked, fake.checked
    print("install repo check: OK")


def test_find_injection():
    """Sibling find glob is shell-quoted; a stem quote cannot inject."""
    import shlex
    from llama_tui.downloads import DownloadMixin

    stem = "a'$(id).gguf"
    cmd = DownloadMixin._sibling_find_command("/models", stem)
    quoted = shlex.quote("*" + stem + "*")
    assert f"-iname {quoted} 2>/dev/null" in cmd, cmd
    tokens = shlex.split(cmd)
    assert tokens[tokens.index("-iname") + 1] == "*" + stem + "*", tokens
    assert "'*a'$(id).gguf*'" not in cmd, cmd
    assert "'$(id)'" not in cmd, cmd
    print("find injection: OK")


def test_config_permissions():
    """Settings must be written 0600 and loose modes tightened on load."""
    from unittest.mock import patch
    from llama_tui import load_config, save_config

    with tempfile.TemporaryDirectory() as tmpdir:
        path = __import__("pathlib").Path(tmpdir) / "settings.json"
        with patch("llama_tui.config.CONFIG_PATH", path):
            save_config({"backend_token": "test-token"})
            mode = stat.S_IMODE(os.stat(path).st_mode)
            assert mode == 0o600, oct(mode)
            assert not (path.parent / "settings.tmp").exists()
            assert not list(path.parent.glob("settings.json.*.tmp"))

            os.chmod(path, 0o644)
            load_config()
            mode = stat.S_IMODE(os.stat(path).st_mode)
            assert mode == 0o600, oct(mode)
    print("config permissions: OK")


def test_auth_headers():
    """Bearer token only over https or loopback; scheme-less URLs become https."""
    from llama_tui import auth_headers, normalize_url

    assert normalize_url("box.example:8081") == "https://box.example:8081"
    assert normalize_url("http://box.example:8081") == "http://box.example:8081"
    assert normalize_url("") == ""

    assert auth_headers("https://box.example:8081", "tok") == {
        "Authorization": "Bearer tok"}
    assert auth_headers("http://box.example:8081", "tok") == {}
    assert auth_headers("http://localhost:8081", "tok") == {
        "Authorization": "Bearer tok"}
    assert auth_headers("http://127.0.0.1:8081", "tok") == {
        "Authorization": "Bearer tok"}
    assert auth_headers("http://[::1]:8081", "tok") == {
        "Authorization": "Bearer tok"}
    assert auth_headers("box.example:8081", "tok") == {
        "Authorization": "Bearer tok"}
    assert auth_headers("https://box.example:8081", "") == {}
    print("auth headers: OK")


def test_ssh_control_path():
    """ssh control socket must live under ~/.ssh, not in predictable /tmp."""
    from llama_tui import app as app_module

    assert app_module._ssh_control_path() == "~/.ssh/llamatui-cm-%C"
    if os.name == "nt":
        print("ssh control path: OK (windows, no ControlPath)")
        return

    captured = {}

    class FakeProc:
        returncode = 0

        async def communicate(self):
            return b"", b""

    async def fake_exec(*args, **kwargs):
        captured["args"] = args
        return FakeProc()

    fake = types.SimpleNamespace(ssh_user="u", ssh_host="h.example", ssh_port=22)
    with patch("llama_tui.app.asyncio.create_subprocess_exec", new=fake_exec):
        rc, _out, _err = asyncio.run(app_module._Core._ssh(fake, "true"))
    assert rc == 0, rc
    args = captured["args"]
    assert "ControlPath=~/.ssh/llamatui-cm-%C" in args, args
    assert "ControlMaster=auto" in args and "ControlPersist=300" in args, args
    assert not any("/tmp/llamatui-cm-" in arg for arg in args), args
    print("ssh control path: OK")


def test_sse_events():
    """Known live events refresh models; unknown events and the throttle do not."""
    from llama_tui.backend import BackendMixin

    class FakeBackend:
        _last_models_refresh = 0.0

        def __init__(self):
            self.refreshes = 0

        def fetch_models(self):
            self.refreshes += 1

    fake = FakeBackend()
    known = ("model_status", "download_finished", "download_failed",
             "download_progress", "model_removed", "model_added")
    with patch("llama_tui.backend.time.time", return_value=100.0):
        for kind in known:
            BackendMixin._handle_sse(fake, {"event": kind})
    # All known kinds inside the throttle window collapse into one refresh.
    assert fake.refreshes == 1, fake.refreshes
    # Exactly 1.0s later is still blocked; only >1.0s refreshes.
    with patch("llama_tui.backend.time.time", return_value=101.0):
        BackendMixin._handle_sse(fake, {"event": "model_status"})
    assert fake.refreshes == 1, fake.refreshes
    with patch("llama_tui.backend.time.time", return_value=101.5):
        BackendMixin._handle_sse(fake, {"event": "download_progress"})
    assert fake.refreshes == 2, fake.refreshes
    # Unknown, blank, and non-mapping events never refresh.
    with patch("llama_tui.backend.time.time", return_value=200.0):
        BackendMixin._handle_sse(fake, {"event": "not_an_event"})
        BackendMixin._handle_sse(fake, {"event": ""})
        BackendMixin._handle_sse(fake, {})
        BackendMixin._handle_sse(fake, "model_status")
        BackendMixin._handle_sse(fake, None)
    assert fake.refreshes == 2, fake.refreshes
    print("sse events: OK")


def test_download_planning():
    """Shard expansion order and destination templates need no network."""
    from llama_tui.downloads import DownloadMixin

    def entry(path, size=10):
        return {"path": path, "size": size}

    files = [
        entry("dir/model-00002-of-00003.gguf", 20),
        entry("dir/model-00003-of-00003.gguf", 30),
        entry("dir/model-00001-of-00003.gguf", 10),
        entry("other/model-00001-of-00003.gguf", 40),
        entry("dir/chat.jinja", 5),
        entry("dir/notes.txt", 7),
    ]
    shards = DownloadMixin._file_shards(object(), files, files[0])
    assert [os.path.basename(s["path"]) for s in shards] == [
        "model-00001-of-00003.gguf",
        "model-00002-of-00003.gguf",
        "model-00003-of-00003.gguf",
    ], shards
    # Other directories, non-shard siblings, and other bases stay out.
    assert [s["path"] for s in shards] == [
        "dir/model-00001-of-00003.gguf",
        "dir/model-00002-of-00003.gguf",
        "dir/model-00003-of-00003.gguf",
    ], shards
    # A selection that is not a shard is returned unchanged.
    alone = DownloadMixin._file_shards(object(), files, files[4])
    assert alone == [files[4]], alone

    fake = types.SimpleNamespace(models_dir="/srv/models")
    dest = DownloadMixin._download_dest(fake, "sub/model.gguf")
    assert dest == "/srv/models/model.gguf", dest
    assert DownloadMixin._download_dest(fake, "chat.jinja") == \
        "/srv/models/chat.jinja"
    assert DownloadMixin._download_dest(fake, "chat.jinja", prefer_templates=True) == \
        "/srv/models/templates/chat.jinja"
    assert DownloadMixin._download_dest(fake, "sub/model.gguf", prefer_templates=True) == \
        "/srv/models/templates/model.gguf"
    print("download planning: OK")


def test_agent():
    import base64

    import httpx

    from llama_tui import (
        OpenCodeClient,
        format_event_line,
        model_select_value,
        parse_model_select,
        parse_service_url,
        transcript_from_messages,
    )

    assert parse_service_url("http://127.0.0.1:49374\n") == "http://127.0.0.1:49374"
    assert parse_service_url("no url here") == ""
    value = model_select_value({"providerID": "llamacpp", "id": "qwen/x.gguf"})
    assert parse_model_select(value) == {"id": "qwen/x.gguf", "providerID": "llamacpp"}
    assert parse_model_select("(server default)") is None

    transcript = transcript_from_messages([
        {"type": "user", "text": "run ls"},
        {"type": "assistant", "content": [
            {"type": "reasoning", "text": "thinking"},
            {"type": "text", "text": "one moment"},
            {"type": "tool", "name": "bash", "state": {
                "status": "completed", "input": {"command": "ls"},
                "content": [{"type": "text", "text": "a.txt"}]}},
            {"type": "tool", "name": "bad", "state": {
                "status": "error", "input": {},
                "error": {"message": "nope"}}},
        ]},
        {"type": "idle", "outcome": "succeeded"},
    ])
    assert "you:\nrun ls" in transcript
    assert "one moment" in transcript
    assert "bash (completed)" in transcript and "a.txt" in transcript
    assert "bad (error)" in transcript and "nope" in transcript

    assert format_event_line({"type": "session.tool.failed", "data": {
        "error": {"message": "boom"}}}) == "✗ boom"
    assert format_event_line({"type": "server.connected", "data": {}}) == ""

    calls = []

    def handler(request):
        calls.append(request)
        path = request.url.path
        if path == "/api/session" and request.method == "POST":
            return httpx.Response(200, json={"data": {"id": "ses_1"}})
        if path.endswith("/prompt"):
            return httpx.Response(200, json={"data": {"id": "msg_1"}})
        if path.endswith("/permission/perm_1/reply"):
            return httpx.Response(204)
        if path.endswith("/interrupt"):
            return httpx.Response(200, json={})
        if path == "/api/info":
            return httpx.Response(401, json={
                "_tag": "UnauthorizedError", "message": "Authentication required"})
        return httpx.Response(200, json={"data": []})

    async def run_client():
        client = OpenCodeClient(
            "http://127.0.0.1:9", transport=httpx.MockTransport(handler),
            password="secretpw")
        session = await client.create_session(
            "/work", "build", {"id": "m1", "providerID": "llamacpp"})
        assert session == {"id": "ses_1"}, session
        await client.prompt("ses_1", "hello")
        await client.reply_permission("ses_1", "perm_1", "once")
        await client.interrupt("ses_1")
        try:
            await client.info()
        except RuntimeError as exc:
            assert "Authentication required" in str(exc), exc
        else:
            raise AssertionError("401 must raise")

    asyncio.run(run_client())
    auth = "Basic " + base64.b64encode(b"opencode:secretpw").decode()
    assert all(c.headers.get("authorization") == auth for c in calls), calls
    create = json.loads(calls[0].content)
    assert create["location"] == {"directory": "/work"}, create
    assert create["agent"] == "build"
    assert create["model"] == {"id": "m1", "providerID": "llamacpp"}
    assert json.loads(calls[1].content) == {"text": "hello"}
    assert calls[2].url.path == "/api/session/ses_1/permission/perm_1/reply"
    assert json.loads(calls[2].content) == {"decision": "once"}
    print("agent: OK")


@patch("llama_tui.app.save_config", new=lambda cfg: True)
async def test_agent_pilot():
    import httpx

    from llama_tui import OpenCodeClient

    prompted = []
    session_rows = [{"id": "ses_1", "title": "First session"}]

    def handler(request):
        path = request.url.path
        if path == "/api/info":
            return httpx.Response(200, json={
                "version": "test", "urls": ["http://127.0.0.1:9"]})
        if path == "/api/event":
            return httpx.Response(
                200, content='data: {"type": "server.connected", "data": {}}\n\n')
        if path == "/api/session" and request.method == "POST":
            session_rows.append({"id": "ses_2", "title": "llama-tui session"})
            return httpx.Response(200, json={"data": {"id": "ses_2"}})
        if path == "/api/session" and request.method == "GET":
            return httpx.Response(200, json={"data": list(session_rows)})
        if path == "/api/agent":
            return httpx.Response(200, json={"data": [
                {"id": "build", "name": "Build", "hidden": False},
                {"id": "compaction", "name": "Compaction", "hidden": True}]})
        if path == "/api/model":
            return httpx.Response(200, json={"data": [
                {"id": "m1", "modelID": "m1", "providerID": "llamacpp",
                 "name": "Model One"}]})
        if path.endswith("/message"):
            return httpx.Response(200, json={"data": [
                {"type": "user", "text": "earlier question"},
                {"type": "assistant", "content": [
                    {"type": "text", "text": "earlier answer"}]}]})
        if path.endswith("/prompt"):
            prompted.append(json.loads(request.content))
            return httpx.Response(200, json={"data": {"id": "msg_2"}})
        return httpx.Response(404, json={"message": "nope"})

    app = LlamaTUI()
    app._agent_client = OpenCodeClient(
        "http://127.0.0.1:9", transport=httpx.MockTransport(handler))
    async with app.run_test(size=(140, 45)) as pilot:
        app._agent_refresh_lists()
        for _ in range(40):
            await pilot.pause(0.1)
            if "earlier answer" in app.query_one("#agentlog", TextArea).text:
                break
        log = app.query_one("#agentlog", TextArea).text
        assert "earlier question" in log and "earlier answer" in log, log
        assert app._agent_current_session() == "ses_1"
        agent_select = app.query_one("#agentagent", Select)
        assert agent_select.value == "build"
        assert ("Build", "build") in agent_select._options
        app.query_one("#agentprompt", TextArea).text = "next please"
        app.agent_send()
        for _ in range(40):
            await pilot.pause(0.1)
            if prompted:
                break
        assert prompted == [{"text": "next please"}], prompted
        assert "you:\nnext please" in app.query_one("#agentlog", TextArea).text
        # interrupt with no mock route still surfaces instead of crashing
        app.agent_interrupt()
        await pilot.pause(0.3)

        # tab key + full connect/new-session flow through the @work boundary
        await pilot.press("6")
        await pilot.pause(0.3)
        assert app.query_one("#mainpane").active == "tab-agent"
        import llama_tui.agent as agent_module

        def factory(url, password=""):
            return OpenCodeClient(
                url, transport=httpx.MockTransport(handler), password=password)

        app.opencode_server_url = "http://127.0.0.1:9"
        with patch("llama_tui.agent.OpenCodeClient", factory):
            app.agent_connect()
            for _ in range(60):
                await pilot.pause(0.1)
                if "earlier answer" in app.query_one("#agentlog", TextArea).text:
                    break
            assert app._agent_client is not None
            assert app._agent_current_session() == "ses_1"
            app.agent_new_session()
            for _ in range(60):
                await pilot.pause(0.1)
                if app._agent_current_session() == "ses_2":
                    break
            assert app._agent_current_session() == "ses_2"
        print("agent pilot: OK")


@patch("llama_tui.app.save_config", new=lambda cfg: True)
async def test_agent_layout():
    """Agent controls stay labeled, ordered, and visible down to 44 columns."""
    app = LlamaTUI()
    app.connect = lambda: None
    app.hf_search = lambda: None
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.press("6")
        agent_select = app.query_one("#agentagent", Select)
        agent_select.set_options([("Build", "build")])
        agent_select.value = "build"
        for width, height in ((140, 45), (100, 35), (75, 32), (60, 28), (44, 24)):
            await pilot.resize_terminal(width, height)
            await pilot.pause(0.1)
            tab = app.query_one("#tab-agent")
            for wid in ("#agentsession", "#agentnew", "#agentconnect", "#agentstop",
                        "#agentdir", "#agentagent", "#agentmodel", "#agentlog",
                        "#agentprompt", "#agentsend"):
                widget = app.query_one(wid)
                region = widget.region
                assert widget.styles.display != "none", (width, wid)
                assert region.width > 0 and region.height > 0, (width, wid, region)
                assert tab.region.x <= region.x and region.right <= tab.region.right, \
                    (width, wid, region, tab.region)
                assert tab.region.y <= region.y and region.bottom <= tab.region.bottom, \
                    (width, wid, region, tab.region)
            for field_id, title in (("#agent-session-field", "Session"),
                                    ("#agent-workspace-field", "Workspace"),
                                    ("#agent-agent-field", "Agent"),
                                    ("#agent-model-field", "Model")):
                label = app.query_one(field_id).query_one(".agent-field-label")
                assert str(label.render()) == title
                assert label.region.width >= len(title), (width, title, label.region)
            for wid in ("#agentnew", "#agentconnect", "#agentstop", "#agentsend"):
                button = app.query_one(wid)
                assert button.region.width >= len(str(button.label)) + 2, \
                    (width, wid, button.region)
                rendered = "\n".join(
                    button.render_line(y).text for y in range(button.size.height))
                assert str(button.label) in rendered, (width, wid, rendered)
            prompt = app.query_one("#agentprompt")
            send = app.query_one("#agentsend")
            assert prompt.region.y == send.region.y, (width, prompt.region, send.region)
            assert prompt.region.right <= send.region.x
            if width < 76:
                assert prompt.content_region.height > 0, (width, "unfocused")
                prompt.focus()
                await pilot.pause(0.05)
                assert prompt.has_focus
                assert prompt.content_region.height > 0, (width, "focused")
                app.query_one("#agentdir").focus()
                await pilot.pause(0.05)
            log = app.query_one("#agentlog")
            assert log.region.height >= prompt.region.height * 2, \
                (width, log.region, prompt.region)

        # Long errors wrap completely at micro width. The transcript keeps its
        # minimum height, and the tab scrolls to keep the composer reachable.
        meta = app.query_one("#agentmeta")
        long_meta = (
            "connect failed: opencode 503: provider unavailable while loading "
            "workspace agents and models; check the harness URL, credentials, "
            "and local service logs")
        meta.update(long_meta)
        await pilot.pause(0.1)
        assert meta.region.height > 1
        rendered = " ".join(
            meta.render_line(y).text.strip() for y in range(meta.size.height))
        assert rendered.split() == long_meta.split(), (rendered, long_meta)
        assert app.query_one("#agent-transcript-head").region.height == \
            meta.region.height
        assert app.query_one("#agentlog").content_region.height >= 4
        assert tab.max_scroll_y > 0
        tab.scroll_end(animate=False)
        await pilot.pause(0.1)
        assert send.region.bottom <= tab.region.bottom, (send.region, tab.region)
        print("agent layout: OK (140/100/75/60/44 columns; focus + metadata)")


if __name__ == "__main__":
    test_parser()
    test_opencode_sync()
    test_engines()
    test_strata_config_fallback()
    test_config_corruption()
    test_download_single_flight()
    test_install_repo_check()
    test_find_injection()
    test_config_permissions()
    test_auth_headers()
    test_ssh_control_path()
    test_startup_detection()
    test_model_state_failure()
    test_backend_session_recheck()
    test_change_model_state_session_recheck()
    test_ssh_session_guard()
    test_restart_session_guard()
    test_current_config_text_missing_widget()
    test_load_ini_dirty_guard()
    test_server_profiles()
    test_merged_config_active_profile()
    test_neutral_defaults()
    test_neutral_runtime_paths()
    test_empty_models_dir_guards()
    test_engine_configs()
    test_profile_engine_configs_authoritative()
    test_config_text_strings_only()
    test_auto_sync_from_cfg_engine()
    test_empty_config_paths()
    test_engine_detection_applies_config()
    test_per_server_provider_sync()
    test_auto_sync_triggers()
    test_sse_events()
    test_download_planning()
    test_agent()
    asyncio.run(test_boot())
    asyncio.run(test_agent_pilot())
    asyncio.run(test_agent_layout())
    print("SMOKE PASS")
