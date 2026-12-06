"""OpenCode JSONC config sync (comments and trailing commas preserved)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .helpers import normalize_url

OPENCODE_SCHEMA = "https://opencode.ai/config.json"
OPENCODE_PACKAGE = "@opencode/ai/providers/openai-compatible"
OPENCODE_DEFAULT_PROVIDER = "llamacpp"


def default_opencode_config() -> Path:
    """Locate the global OpenCode config without guessing an existing file."""
    override = os.environ.get("OPENCODE_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    root = Path(xdg).expanduser() if xdg else Path.home() / ".config"
    folder = root / "opencode"
    for name in ("opencode.jsonc", "opencode.json"):
        candidate = folder / name
        if candidate.exists():
            return candidate
    return folder / "opencode.jsonc"


def _strip_jsonc_comments(text: str) -> str:
    out: list[str] = []
    index = 0
    length = len(text)
    in_string = False
    escaped = False
    while index < length:
        char = text[index]
        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < length and text[index + 1] == "/":
            newline = text.find("\n", index + 2)
            if newline < 0:
                break
            out.append("\n")
            index = newline + 1
            continue
        if char == "/" and index + 1 < length and text[index + 1] == "*":
            end = text.find("*/", index + 2)
            if end < 0:
                break
            out.append("\n" * text.count("\n", index, end + 2))
            index = end + 2
            continue
        out.append(char)
        index += 1
    return "".join(out)


def _strip_jsonc_trailing_commas(text: str) -> str:
    out: list[str] = []
    index = 0
    length = len(text)
    in_string = False
    escaped = False
    while index < length:
        char = text[index]
        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            out.append(char)
            index += 1
            continue
        if char == ",":
            look = index + 1
            while look < length and text[look] in " \t\r\n":
                look += 1
            if look < length and text[look] in "}]":
                index += 1
                continue
        out.append(char)
        index += 1
    return "".join(out)


def load_jsonc(text: str) -> Any:
    """Parse JSONC (comments + trailing commas) into normal Python values."""
    cleaned = _strip_jsonc_trailing_commas(_strip_jsonc_comments(text.lstrip("\ufeff")))
    return json.loads(cleaned)


def _jsonc_skip(text: str, index: int) -> int:
    length = len(text)
    while index < length:
        char = text[index]
        if char in " \t\r\n":
            index += 1
        elif text.startswith("//", index):
            newline = text.find("\n", index + 2)
            index = length if newline < 0 else newline + 1
        elif text.startswith("/*", index):
            end = text.find("*/", index + 2)
            index = length if end < 0 else end + 2
        else:
            break
    return index


def _jsonc_scan_string(text: str, index: int) -> int:
    """Return the index just past the closing quote of the string at index."""
    cursor = index + 1
    escaped = False
    length = len(text)
    while cursor < length:
        char = text[cursor]
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif char == '"':
            return cursor + 1
        cursor += 1
    raise ValueError("unterminated JSON string")


def _jsonc_scan_value(text: str, index: int) -> int:
    index = _jsonc_skip(text, index)
    if index >= len(text):
        raise ValueError("unexpected end of JSON")
    char = text[index]
    if char == "{":
        return _jsonc_scan_object(text, index)[2]
    if char == "[":
        return _jsonc_scan_array(text, index)[1]
    if char == '"':
        return _jsonc_scan_string(text, index)
    cursor = index
    while cursor < len(text):
        current = text[cursor]
        if current in ",]}" or current in " \t\r\n":
            break
        if text.startswith("//", cursor) or text.startswith("/*", cursor):
            break
        cursor += 1
    if cursor == index:
        raise ValueError("empty JSON value")
    return cursor


def _jsonc_scan_object(text: str, index: int) -> tuple[list[tuple[str, int, int, int]], int, int]:
    """Return (members, closing_brace_index, end_index) for the object at index."""
    members: list[tuple[str, int, int, int]] = []
    cursor = _jsonc_skip(text, index + 1)
    if cursor < len(text) and text[cursor] == "}":
        return members, cursor, cursor + 1
    while True:
        cursor = _jsonc_skip(text, cursor)
        if cursor >= len(text) or text[cursor] != '"':
            raise ValueError("expected JSON object key")
        key_start = cursor
        key_end = _jsonc_scan_string(text, cursor)
        try:
            key = json.loads(text[key_start:key_end])
        except json.JSONDecodeError:
            key = text[key_start + 1:key_end - 1]
        cursor = _jsonc_skip(text, key_end)
        if cursor >= len(text) or text[cursor] != ":":
            raise ValueError("expected ':' after JSON object key")
        value_start = _jsonc_skip(text, cursor + 1)
        value_end = _jsonc_scan_value(text, value_start)
        members.append((key, key_start, value_start, value_end))
        cursor = _jsonc_skip(text, value_end)
        if cursor >= len(text):
            raise ValueError("unterminated JSON object")
        if text[cursor] == ",":
            cursor += 1
            after = _jsonc_skip(text, cursor)
            if after < len(text) and text[after] == "}":
                return members, after, after + 1
            continue
        if text[cursor] == "}":
            return members, cursor, cursor + 1
        raise ValueError("expected ',' or '}' in JSON object")


def _jsonc_scan_array(text: str, index: int) -> tuple[int, int]:
    """Return (closing_bracket_index, end_index) for the array at index."""
    cursor = _jsonc_skip(text, index + 1)
    if cursor < len(text) and text[cursor] == "]":
        return cursor, cursor + 1
    while True:
        cursor = _jsonc_scan_value(text, cursor)
        cursor = _jsonc_skip(text, cursor)
        if cursor >= len(text):
            raise ValueError("unterminated JSON array")
        if text[cursor] == ",":
            cursor += 1
            continue
        if text[cursor] == "]":
            return cursor, cursor + 1
        raise ValueError("expected ',' or ']' in JSON array")


def _jsonc_root_start(text: str) -> int:
    index = _jsonc_skip(text, 0)
    if index >= len(text) or text[index] != "{":
        raise ValueError("OpenCode config must be a JSON object")
    return index


def _jsonc_find_member(text: str, path: list[str]) -> tuple[str, int, int, int] | None:
    """Find the member tuple (key, key_start, value_start, value_end) at path."""
    if not path:
        return None
    root = _jsonc_root_start(text)
    members, _close, _end = _jsonc_scan_object(text, root)
    for depth, key in enumerate(path):
        found = next((member for member in members if member[0] == key), None)
        if found is None:
            return None
        if depth == len(path) - 1:
            return found
        value_start = found[2]
        if value_start >= len(text) or text[value_start] != "{":
            return None
        members, _close, _end = _jsonc_scan_object(text, value_start)
    return None


def _line_indent(text: str, index: int) -> str:
    start = text.rfind("\n", 0, index) + 1
    prefix = text[start:index]
    return prefix[:len(prefix) - len(prefix.lstrip(" \t"))]


def _jsonc_member_text(key: str, value: Any, indent: str) -> str:
    dumped = json.dumps(value, indent=2, ensure_ascii=False)
    lines = dumped.splitlines()
    head = json.dumps(key, ensure_ascii=False) + ": " + lines[0]
    tail = [indent + line for line in lines[1:]]
    return "\n".join([head] + tail)


def _jsonc_insert_member(text: str, object_start: int, key: str, value: Any) -> str:
    members, close, _end = _jsonc_scan_object(text, object_start)
    indent = _line_indent(text, object_start)
    member_indent = indent + "  "
    member = _jsonc_member_text(key, value, member_indent)
    if not members:
        insertion = "\n" + member_indent + member + "\n" + indent
        return text[:object_start + 1] + insertion + text[object_start + 1:]
    position = members[-1][3]
    after = _jsonc_skip(text, position)
    if after < len(text) and text[after] == ",":
        insertion = "\n" + member_indent + member
        return text[:after + 1] + insertion + text[after + 1:]
    insertion = ",\n" + member_indent + member
    return text[:position] + insertion + text[position:]


def opencode_endpoint_key(url: str) -> str:
    normalized = normalize_url(url)
    if normalized.endswith("/v1"):
        normalized = normalized[:-3]
    return normalized.rstrip("/")


def opencode_provider_id(config: dict, wanted: str, backend_url: str) -> str:
    providers = config.get("providers")
    if isinstance(providers, dict):
        if wanted in providers:
            return wanted
        target = opencode_endpoint_key(backend_url)
        for provider_id, provider in providers.items():
            if not isinstance(provider, dict):
                continue
            settings = provider.get("settings")
            base_url = settings.get("baseURL") if isinstance(settings, dict) else ""
            if base_url and opencode_endpoint_key(str(base_url)) == target:
                return str(provider_id)
    return wanted


def sync_opencode_config(text: str, provider_id: str, backend_url: str,
                         entries: dict[str, dict], create_provider: bool = False,
                         api_key: str = "no-key-required",
                         provider_name: str = "llama.cpp") -> tuple[str, str, list[str]]:
    """Add missing model entries to an OpenCode JSONC config, keeping the rest."""
    config = load_jsonc(text)
    if not isinstance(config, dict):
        raise ValueError("OpenCode config must be a JSON object")
    providers = config.get("providers")
    if providers is None:
        providers = {}
    elif not isinstance(providers, dict):
        raise ValueError("OpenCode config 'providers' must be an object")
    chosen = opencode_provider_id(config, provider_id, backend_url)
    provider = providers.get(chosen)
    if provider is not None and not isinstance(provider, dict):
        raise ValueError(f"OpenCode provider '{chosen}' must be an object")
    existing = provider.get("models") if isinstance(provider, dict) else None
    if existing is not None and not isinstance(existing, dict):
        raise ValueError(f"OpenCode provider '{chosen}' models must be an object")
    used = set(existing or {})
    for model in (existing or {}).values():
        if isinstance(model, dict) and model.get("modelID"):
            used.add(str(model["modelID"]))
    missing = {key: value for key, value in entries.items() if key not in used}
    if not missing:
        return text, chosen, []
    if provider is None:
        if not create_provider:
            return text, chosen, []
        base_url = normalize_url(backend_url)
        if not base_url.endswith("/v1"):
            base_url += "/v1"
        provider_object = {
            "name": provider_name,
            "package": OPENCODE_PACKAGE,
            "settings": {"baseURL": base_url, "apiKey": api_key or "no-key-required"},
            "models": missing,
        }
        if isinstance(config.get("providers"), dict):
            parent = _jsonc_find_member(text, ["providers"])
            if parent is None:
                raise ValueError("OpenCode providers object not found")
            text = _jsonc_insert_member(text, parent[2], chosen, provider_object)
        else:
            root = _jsonc_root_start(text)
            text = _jsonc_insert_member(text, root, "providers", {chosen: provider_object})
        return text, chosen, list(missing)
    if not isinstance(provider.get("models"), dict):
        parent = _jsonc_find_member(text, ["providers", chosen])
        if parent is None:
            raise ValueError(f"OpenCode provider '{chosen}' not found")
        text = _jsonc_insert_member(text, parent[2], "models", missing)
        return text, chosen, list(missing)
    for key, value in missing.items():
        parent = _jsonc_find_member(text, ["providers", chosen, "models"])
        if parent is None:
            raise ValueError(f"OpenCode provider '{chosen}' models object not found")
        text = _jsonc_insert_member(text, parent[2], key, value)
    return text, chosen, list(missing)

