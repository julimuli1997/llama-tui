"""Inference engine adapters: llama.cpp router, Strata, Basalt, and Ollama.

Pure definitions and helpers only. No Textual imports, no I/O.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from typing import Any

ENGINE_IDS = ("llama", "strata", "basalt", "ollama")
AUTO_ENGINE = "auto"

ENGINE_LABELS = {
    "llama": "llama.cpp",
    "strata": "Strata",
    "basalt": "Basalt",
    "ollama": "Ollama",
}

# Engine process-name cores shared by the stop patterns and ``pgrep``.
# The engine token must sit at executable position: start of the command line
# or after a path separator. Bracketed tokens such as ``[l]lama`` keep the
# command line from matching the shell that runs it.
LLAMA_PATTERN = r"(^|/)([l]lama(-server)?)([[:space:]]|$)"
STRATA_PATTERN = r"(^|/)([s]trata(-[[:alnum:]]+)*)([[:space:]]|$)"
BASALT_PATTERN = r"(^|/)([b]asalt(-[[:alnum:]]+)*)([[:space:]]|$)"
OLLAMA_PATTERN = r"(^|/)([o]llama)"


@dataclass(frozen=True)
class Engine:
    id: str
    label: str
    stop_pattern: str
    uses_ini: bool
    config_label: str
    sse_path: str
    load_candidates: tuple[tuple[str, str], ...]
    unload_candidates: tuple[tuple[str, str], ...]
    health_path: str
    models_path: str
    load_extra: tuple[tuple[str, Any], ...] = ()
    unload_extra: tuple[tuple[str, Any], ...] = ()


ENGINES: dict[str, Engine] = {
    "llama": Engine(
        id="llama",
        label="llama.cpp",
        stop_pattern=LLAMA_PATTERN + r"|[l]lama[.]cpp.*[s]erve",
        uses_ini=True,
        config_label="models.ini",
        sse_path="/models/sse",
        load_candidates=(
            ("/models/load", "model"),
            ("/v1/load", "model"),
            ("/models/load", "name"),
        ),
        unload_candidates=(
            ("/models/unload", "model"),
            ("/v1/unload", "model"),
            ("/models/unload", "name"),
        ),
        health_path="/health",
        models_path="/v1/models",
    ),
    "strata": Engine(
        id="strata",
        label="Strata",
        stop_pattern=STRATA_PATTERN + r"|[s]erve[.]server.*--engine[[:space:]]+[s]trata",
        uses_ini=False,
        config_label="config JSON",
        sse_path="",
        load_candidates=(
            ("/v1/load", "model"),
            ("/v1/load", "name"),
            ("/models/load", "model"),
        ),
        unload_candidates=(
            ("/v1/unload", "model"),
            ("/v1/unload", "name"),
            ("/models/unload", "model"),
        ),
        health_path="/health",
        models_path="/v1/models",
    ),
    "basalt": Engine(
        id="basalt",
        label="Basalt",
        stop_pattern=BASALT_PATTERN + r"|[s]erve[.]server.*[b]asalt",
        uses_ini=False,
        config_label="config JSON",
        sse_path="",
        load_candidates=(
            ("/models/load", "model"),
            ("/v1/load", "model"),
            ("/models/load", "name"),
        ),
        unload_candidates=(
            ("/models/unload", "model"),
            ("/v1/unload", "model"),
            ("/models/unload", "name"),
        ),
        health_path="/health",
        models_path="/v1/models",
    ),
    "ollama": Engine(
        id="ollama",
        label="Ollama",
        stop_pattern=OLLAMA_PATTERN + r"[[:space:]]+[s]erve([[:space:]]|$)",
        uses_ini=False,
        config_label="server-managed models",
        sse_path="",
        load_candidates=(("/api/generate", "model"),),
        unload_candidates=(("/api/generate", "model"),),
        health_path="/api/version",
        models_path="/v1/models",
        load_extra=(("keep_alive", -1),),
        unload_extra=(("keep_alive", 0),),
    ),
}


def engine_from_processes(text: str) -> str:
    """Return the engine mentioned in process text, or "" when none matches.

    Basalt wins over Strata, Strata over Ollama, Ollama over llama.cpp: python
    wrappers may mention several names on one command line, and ``ollama``
    contains the substring ``llama``.
    """
    lowered = str(text or "").lower()
    if "basalt" in lowered:
        return "basalt"
    if "strata" in lowered:
        return "strata"
    if "ollama" in lowered:
        return "ollama"
    if "llama" in lowered:
        return "llama"
    return ""


IDENTITY_HEALTH_KEYS = ("engine", "engine_name", "service")
IDENTITY_HEADER_KEYS = ("x-engine", "x-engine-hint", "server", "x-powered-by")


def _metadata_engine(health: Any, headers: Any) -> str:
    """Engine named by health JSON or HTTP headers, or "" when none matches.

    Checked before process text so a server that answers with its own identity
    wins over an unrelated startup command line. Only identity fields count:
    unrelated values such as a model name or a content-disposition filename
    must not decide the engine.
    """
    values: list[str] = []
    if isinstance(health, dict):
        for key in IDENTITY_HEALTH_KEYS:
            value = health.get(key)
            if value not in (None, ""):
                values.append(str(value))
    if isinstance(headers, dict):
        for key, value in headers.items():
            if str(key).lower() in IDENTITY_HEADER_KEYS and value not in (None, ""):
                values.append(str(value))
    return engine_from_processes("\n".join(values))


def resolve_engine(configured: Any, health: Any, headers: Any,
                   processes: str = "") -> str:
    """Pick an engine id. Explicit valid configuration always wins.

    Auto-detects from health payload, HTTP headers, and process text, checking
    Basalt before Strata before Ollama before llama.cpp. Health and header
    metadata win over process text. Falls back to llama.
    """
    choice = str(configured or "").strip().lower()
    if choice in ENGINE_IDS:
        return choice
    return (_metadata_engine(health, headers)
            or engine_from_processes(processes) or "llama")


def _first(*values: Any) -> Any:
    for value in values:
        if value not in (None, ""):
            return value
    return None


def _limit_context(entry: dict) -> Any:
    limit = entry.get("limit")
    if isinstance(limit, dict):
        return limit.get("context")
    return None


def _truthy(value: Any) -> bool:
    """Boolean from JSON-ish values, treating "false"/"0"/"no"/"off" as false."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    if isinstance(value, (int, float)):
        return value != 0
    if isinstance(value, str):
        return value.strip().lower() not in ("", "false", "0", "no", "off")
    return bool(value)


def _status_value(entry: dict) -> str:
    status = entry.get("status")
    if isinstance(status, dict):
        value = status.get("value")
        if value not in (None, ""):
            return str(value)
    elif isinstance(status, str) and status:
        return status
    state = entry.get("state")
    if isinstance(state, str) and state:
        return state
    if _truthy(entry.get("loaded")):
        return "loaded"
    if _truthy(entry.get("loading")):
        return "loading"
    if _truthy(entry.get("failed")):
        return "failed"
    return "?"


def parse_models(engine_id: str, payload: Any) -> list[dict]:
    """Normalize an OpenAI-compatible model list across all engines."""
    if isinstance(payload, dict):
        raw = payload.get("data")
        if raw is None:
            raw = payload.get("models")
    elif isinstance(payload, list):
        raw = payload
    else:
        raw = None
    if not isinstance(raw, list):
        raw = []

    models: list[dict] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        model = dict(entry)
        mid = _first(entry.get("id"), entry.get("name"), entry.get("model"))
        model["id"] = str(mid) if mid is not None else ""

        value = _status_value(entry)
        status = entry.get("status")
        if isinstance(status, dict):
            status = dict(status)
            status["value"] = value
        else:
            status = {"value": value}
        model["status"] = status

        raw_ctx = _first(entry.get("context_length"), entry.get("context"),
                         _limit_context(entry))
        try:
            model["context_length"] = int(raw_ctx) if raw_ctx is not None else 0
        except (TypeError, ValueError):
            model["context_length"] = 0

        source = _first(entry.get("source"), entry.get("path"))
        model["source"] = str(source) if source is not None else "-"
        models.append(model)
    return models


def parse_ollama_models(tags_payload: Any,
                        ps_payload: Any = None) -> list[dict]:
    """Normalize Ollama ``/api/tags`` and optional ``/api/ps`` payloads.

    ``/api/tags`` lists every pulled model; ``/api/ps`` lists the ones resident
    in memory. Merge them into the same shape ``parse_models`` returns, with
    ``loaded``/``unloaded`` state and the resident context length when known.
    A ``None`` ``ps_payload`` means the probe failed, so residency is ``?``.
    """
    def raw_models(payload: Any) -> list:
        if isinstance(payload, dict):
            models = payload.get("models")
        elif isinstance(payload, list):
            models = payload
        else:
            models = None
        return models if isinstance(models, list) else []

    running: dict[str, dict] = {}
    for entry in raw_models(ps_payload):
        if not isinstance(entry, dict):
            continue
        mid = _first(entry.get("name"), entry.get("model"), entry.get("id"))
        if mid is not None:
            running[str(mid)] = entry

    def row(model_id: str, entry: dict, live: dict) -> dict:
        details = entry.get("details")
        if not isinstance(details, dict):
            details = {}
        parts = [details.get("family"), details.get("parameter_size"),
                 details.get("quantization_level")]
        source = " · ".join(str(part) for part in parts if part) or "-"
        raw_ctx = live.get("context_length") if isinstance(live, dict) else None
        try:
            context = int(raw_ctx) if raw_ctx is not None else 0
        except (TypeError, ValueError):
            context = 0
        merged = dict(entry)
        merged["id"] = model_id
        if ps_payload is None:
            # /api/ps failed: residency is unknown, not "unloaded".
            merged["status"] = {"value": "?"}
        else:
            merged["status"] = {"value": "loaded" if live else "unloaded"}
        merged["context_length"] = context
        merged["source"] = source
        return merged

    rows: list[dict] = []
    seen: set[str] = set()
    for entry in raw_models(tags_payload):
        if not isinstance(entry, dict):
            continue
        mid = _first(entry.get("name"), entry.get("model"), entry.get("id"))
        model_id = str(mid) if mid is not None else ""
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        rows.append(row(model_id, entry, running.get(model_id, {})))
    for model_id, entry in running.items():
        if not model_id or model_id in seen:
            continue
        seen.add(model_id)
        rows.append(row(model_id, entry, entry))
    return parse_models("ollama", {"data": rows})


def strata_config_models(config_text: Any, loaded: Any = False) -> list[dict]:
    """Normalized models from a Strata launch/run JSON.

    Strata's /v1/models is empty while no engine is resident, but its run
    config still names the configured model and context. Offer that model so
    the profile stays selectable and Load can bring the engine back.
    """
    if isinstance(config_text, (bytes, bytearray)):
        config_text = config_text.decode("utf-8", "replace")
    try:
        cfg = json.loads(config_text) if isinstance(config_text, str) else config_text
    except (TypeError, ValueError):
        return []
    if not isinstance(cfg, dict):
        return []
    name = _first(cfg.get("model_name"), cfg.get("model"), cfg.get("alias"))
    name = str(name).strip() if name is not None else ""
    if not name:
        return []
    args = cfg.get("args_derived") or cfg.get("args") or []
    if not isinstance(args, list):
        args = []

    def arg_value(flag: str) -> str:
        try:
            index = args.index(flag)
        except ValueError:
            return ""
        return str(args[index + 1]) if index + 1 < len(args) else ""

    try:
        context = int(arg_value("--max-context") or cfg.get("max_context") or 0)
    except (TypeError, ValueError):
        context = 0
    source = arg_value("--native") or str(cfg.get("exe") or "") or "-"
    return parse_models("strata", {"data": [{
        "id": name,
        "status": {"value": "loaded" if loaded else "unloaded"},
        "context_length": context,
        "source": source,
    }]})


def model_state(engine_id: str, model: dict) -> str:
    """Current state string for a normalized model."""
    if not isinstance(model, dict):
        return "?"
    return _status_value(model)


def _requests(candidates: tuple[tuple[str, str], ...],
              model_id: str,
              extra: tuple[tuple[str, Any], ...] = ()
              ) -> list[tuple[str, dict[str, Any]]]:
    requests: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for path, body_key in candidates:
        marker = (path, body_key)
        if marker in seen:
            continue
        seen.add(marker)
        body: dict[str, Any] = {body_key: model_id}
        for key, value in extra:
            body[key] = value
        requests.append((path, body))
    return requests


def load_requests(engine_id: str,
                  model_id: str) -> list[tuple[str, dict[str, Any]]]:
    """Ordered (path, json_body) POST candidates for loading a model."""
    engine = ENGINES.get(engine_id, ENGINES["llama"])
    return _requests(engine.load_candidates, model_id, engine.load_extra)


def unload_requests(engine_id: str,
                    model_id: str) -> list[tuple[str, dict[str, Any]]]:
    """Ordered (path, json_body) POST candidates for unloading a model."""
    engine = ENGINES.get(engine_id, ENGINES["llama"])
    return _requests(engine.unload_candidates, model_id, engine.unload_extra)


def stop_command(engine_id: str) -> str:
    """Shell command that stops the engine without matching itself.

    Bracketed patterns such as ``[l]lama`` keep the command line from matching
    the shell that runs it. Stop and start must stay separate SSH calls.
    """
    engine = ENGINES.get(engine_id, ENGINES["llama"])
    quoted = shlex.quote(engine.stop_pattern)
    return (f"pkill -f {quoted} 2>/dev/null; sleep 3; "
            f"pkill -9 -f {quoted} 2>/dev/null; true")


def process_grep_command() -> str:
    """pgrep command that lists engine processes without matching itself.

    The engine token must sit at executable position: start of the command line
    or after a path separator. A trailing space or end-of-line keeps log tails
    such as ``llama-serve.log`` and editor arguments out of the result.
    """
    pattern = "|".join((
        LLAMA_PATTERN,
        STRATA_PATTERN,
        BASALT_PATTERN,
        OLLAMA_PATTERN + r"([[:space:]]|$)",
        r"-m[[:space:]]+serve[.]server",
    ))
    return f"pgrep -af {shlex.quote(pattern)} | head -5"
