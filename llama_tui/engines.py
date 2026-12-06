"""Inference engine adapters: llama.cpp router, Strata, and Basalt.

Pure definitions and helpers only. No Textual imports, no I/O.
"""

from __future__ import annotations

import json
import shlex
from dataclasses import dataclass
from typing import Any

ENGINE_IDS = ("llama", "strata", "basalt")
AUTO_ENGINE = "auto"

ENGINE_LABELS = {
    "llama": "llama.cpp",
    "strata": "Strata",
    "basalt": "Basalt",
}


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


ENGINES: dict[str, Engine] = {
    "llama": Engine(
        id="llama",
        label="llama.cpp",
        stop_pattern=(
            r"(^|/)([l]lama(-server)?)([[:space:]]|$)"
            r"|[l]lama[.]cpp.*[s]erve"),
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
        stop_pattern=(
            r"(^|/)([s]trata(-[[:alnum:]]+)*)([[:space:]]|$)"
            r"|[s]erve[.]server.*--engine[[:space:]]+[s]trata"),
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
        stop_pattern=(
            r"(^|/)([b]asalt(-[[:alnum:]]+)*)([[:space:]]|$)"
            r"|[s]erve[.]server.*[b]asalt"),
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
}


def engine_from_processes(text: str) -> str:
    """Return the engine mentioned in process text, or "" when none matches.

    Basalt wins over Strata, Strata over llama.cpp: python-based wrappers may
    mention several names on one command line.
    """
    lowered = str(text or "").lower()
    if "basalt" in lowered:
        return "basalt"
    if "strata" in lowered:
        return "strata"
    if "llama" in lowered:
        return "llama"
    return ""


def resolve_engine(configured: Any, health: Any, headers: Any,
                   processes: str = "") -> str:
    """Pick an engine id. Explicit valid configuration always wins.

    Auto-detects from health payload, HTTP headers, and process text, checking
    Basalt before Strata before llama.cpp. Falls back to llama.
    """
    choice = str(configured or "").strip().lower()
    if choice in ENGINE_IDS:
        return choice
    try:
        text = json.dumps(health, default=str)
    except Exception:
        text = str(health)
    text += "\n" + str(headers or "") + "\n" + str(processes or "")
    return engine_from_processes(text) or "llama"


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
              model_id: str) -> list[tuple[str, dict[str, Any]]]:
    requests: list[tuple[str, dict[str, Any]]] = []
    seen: set[tuple[str, str]] = set()
    for path, body_key in candidates:
        marker = (path, body_key)
        if marker in seen:
            continue
        seen.add(marker)
        requests.append((path, {body_key: model_id}))
    return requests


def load_requests(engine_id: str,
                  model_id: str) -> list[tuple[str, dict[str, Any]]]:
    """Ordered (path, json_body) POST candidates for loading a model."""
    engine = ENGINES.get(engine_id, ENGINES["llama"])
    return _requests(engine.load_candidates, model_id)


def unload_requests(engine_id: str,
                    model_id: str) -> list[tuple[str, dict[str, Any]]]:
    """Ordered (path, json_body) POST candidates for unloading a model."""
    engine = ENGINES.get(engine_id, ENGINES["llama"])
    return _requests(engine.unload_candidates, model_id)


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
    pattern = (
        r"(^|/)([l]lama(-server)?)([[:space:]]|$)"
        r"|(^|/)([s]trata(-[[:alnum:]]+)*)([[:space:]]|$)"
        r"|(^|/)([b]asalt(-[[:alnum:]]+)*)([[:space:]]|$)"
        r"|-m[[:space:]]+serve[.]server"
    )
    return f"pgrep -af {shlex.quote(pattern)} | head -5"
