"""Load, merge, and persist user settings."""

from __future__ import annotations

import json
import os
import re

from llama_themes import THEMES
from .constants import CONFIG_PATH, DEFAULTS, HF_LIMITS, HF_SORTS
from .engines import AUTO_ENGINE, ENGINE_IDS, ENGINE_LABELS

SERVER_FIELDS = ("engine", "backend_url", "backend_token", "ssh_user", "ssh_host",
                 "ssh_port", "ini_path", "models_dir", "log_path", "router_cmd",
                 "opencode_provider")
SERVER_ENGINES = (AUTO_ENGINE,) + ENGINE_IDS


def _slug(text: str) -> str:
    """Lowercase id from arbitrary text: [a-z0-9-] only, never empty."""
    slug = re.sub(r"[^a-z0-9-]+", "-", str(text or "").strip().lower()).strip("-")
    return slug or "server"


def _unique_id(base: str, taken: set[str]) -> str:
    candidate = base
    suffix = 2
    while candidate in taken:
        candidate = f"{base}-{suffix}"
        suffix += 1
    return candidate


def unique_server_id(cfg: dict, text: str) -> str:
    """Free profile id derived from text and not used by another profile."""
    taken = {str(p.get("id", "")) for p in cfg.get("servers") or []
             if isinstance(p, dict)}
    return _unique_id(_slug(text), taken)


def _field_value(field: str, value, fallback) -> object:
    if value in (None, ""):
        value = fallback
    if field == "ssh_port":
        try:
            return int(value)
        except (TypeError, ValueError):
            return 22
    return str(value if value is not None else "")


def normalize_server_profiles(cfg: dict) -> list[dict]:
    """Sanitize cfg["servers"], migrate flat settings when empty, fix active id."""
    profiles: list[dict] = []
    taken: set[str] = set()
    raw = cfg.get("servers")
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            server_id = _unique_id(
                _slug(entry.get("id") or entry.get("name") or "server"), taken)
            taken.add(server_id)
            engine = str(entry.get("engine") or AUTO_ENGINE).strip().lower()
            if engine not in SERVER_ENGINES:
                engine = AUTO_ENGINE
            name = str(entry.get("name") or "").strip()
            profile: dict = {
                "id": server_id,
                "name": name or ENGINE_LABELS.get(engine, "server"),
                "engine": engine,
            }
            for field in SERVER_FIELDS[1:]:
                profile[field] = _field_value(
                    field, entry.get(field), DEFAULTS.get(field, ""))
            profiles.append(profile)
    if not profiles:
        engine = str(cfg.get("engine") or AUTO_ENGINE).strip().lower()
        if engine not in SERVER_ENGINES:
            engine = AUTO_ENGINE
        label = ENGINE_LABELS.get(engine, "server")
        profile = {
            "id": _unique_id(_slug(label), taken),
            "name": label,
            "engine": engine,
        }
        for field in SERVER_FIELDS[1:]:
            profile[field] = _field_value(
                field, cfg.get(field), DEFAULTS.get(field, ""))
        profiles.append(profile)

    active = str(cfg.get("active_server") or "").strip()
    if active not in {profile["id"] for profile in profiles}:
        active = profiles[0]["id"]
    cfg["servers"] = profiles
    cfg["active_server"] = active
    return profiles


def active_profile(cfg: dict) -> dict | None:
    """Profile dict for cfg["active_server"], falling back to the first."""
    profiles = [p for p in cfg.get("servers") or [] if isinstance(p, dict)]
    active = str(cfg.get("active_server") or "")
    for profile in profiles:
        if str(profile.get("id", "")) == active:
            return profile
    return profiles[0] if profiles else None


def sync_active_profile(cfg: dict) -> dict | None:
    """Copy the current flat SERVER_FIELDS into the active profile."""
    profile = active_profile(cfg)
    if profile is None:
        return None
    for field in SERVER_FIELDS:
        profile[field] = _field_value(field, cfg.get(field), profile.get(field))
    return profile


def apply_profile(cfg: dict, server_id: str) -> bool:
    """Copy a profile's fields into flat cfg and make it active."""
    for profile in cfg.get("servers") or []:
        if not isinstance(profile, dict) or str(profile.get("id", "")) != str(server_id):
            continue
        for field in SERVER_FIELDS:
            cfg[field] = _field_value(field, profile.get(field), DEFAULTS.get(field, ""))
        cfg["active_server"] = str(profile["id"])
        return True
    return False


def save_profile_name(cfg: dict, name: str) -> bool:
    """Rename the active profile; the id stays stable."""
    profile = active_profile(cfg)
    name = str(name or "").strip()
    if profile is None or not name:
        return False
    profile["name"] = name
    return True


def _tighten_config_permissions() -> None:
    """Best-effort: strip group/other access from an existing settings file."""
    try:
        if CONFIG_PATH.exists() and CONFIG_PATH.stat().st_mode & 0o077:
            os.chmod(CONFIG_PATH, 0o600)
    except OSError:
        pass


def load_config() -> dict:
    _tighten_config_permissions()
    try:
        data = json.loads(CONFIG_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_config(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    os.chmod(tmp, 0o600)
    tmp.replace(CONFIG_PATH)
    os.chmod(CONFIG_PATH, 0o600)


def merged_config() -> dict:
    cfg = dict(DEFAULTS)
    cfg.update(load_config())
    if cfg.get("theme") not in THEMES:
        cfg["theme"] = "opencode"
    if cfg.get("theme_mode") not in ("dark", "light"):
        cfg["theme_mode"] = "dark"
    if cfg.get("hf_sort") not in {value for value, _label in HF_SORTS}:
        cfg["hf_sort"] = "downloads"
    try:
        cfg["hf_limit"] = int(cfg.get("hf_limit", 25))
    except (TypeError, ValueError):
        cfg["hf_limit"] = 25
    if cfg["hf_limit"] not in HF_LIMITS:
        cfg["hf_limit"] = 25
    try:
        cfg["test_max_tokens"] = int(cfg.get("test_max_tokens", 256))
    except (TypeError, ValueError):
        cfg["test_max_tokens"] = 256
    if cfg["test_max_tokens"] not in (32, 64, 128, 256, 512, 1024, 2048):
        cfg["test_max_tokens"] = 256
    try:
        cfg["test_temperature"] = float(cfg.get("test_temperature", 0.2))
    except (TypeError, ValueError):
        cfg["test_temperature"] = 0.2
    if round(cfg["test_temperature"], 1) not in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0):
        cfg["test_temperature"] = 0.2
    try:
        cfg["ssh_port"] = int(cfg.get("ssh_port", 22))
    except (TypeError, ValueError):
        cfg["ssh_port"] = 22
    cfg["opencode_provider"] = str(cfg.get("opencode_provider") or "llamacpp").strip() or "llamacpp"
    cfg["opencode_config"] = str(cfg.get("opencode_config") or "").strip()
    auto_sync = cfg.get("opencode_auto_sync", True)
    if isinstance(auto_sync, str):
        auto_sync = auto_sync.strip().lower() not in ("", "0", "false", "no", "off")
    cfg["opencode_auto_sync"] = bool(auto_sync)
    engine = str(cfg.get("engine") or AUTO_ENGINE).strip().lower()
    cfg["engine"] = engine if engine in ENGINE_IDS else AUTO_ENGINE
    normalize_server_profiles(cfg)
    return cfg
