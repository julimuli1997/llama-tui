"""Load, merge, and persist user settings."""

from __future__ import annotations

import json
import os
import re
import shutil
import time

from llama_themes import THEMES
from .helpers import strip_userinfo
from .constants import CONFIG_PATH, DEFAULTS, HF_LIMITS, HF_SORTS
from .engines import AUTO_ENGINE, ENGINE_IDS, ENGINE_LABELS

SERVER_FIELDS = ("engine", "backend_url", "backend_token", "ssh_user", "ssh_host",
                 "ssh_port", "ini_path", "models_dir", "log_path", "router_cmd",
                 "opencode_provider")
SERVER_ENGINES = (AUTO_ENGINE,) + ENGINE_IDS

# Per-engine remote paths and commands, stored inside each server profile.
ENGINE_CONFIG_FIELDS = ("ini_path", "models_dir", "log_path", "router_cmd")

# Ollama manages its model store itself: no models.ini and no llama command.
OLLAMA_CONFIG_DEFAULTS = {
    "ini_path": "",
    "models_dir": "",
    "log_path": "",
    "router_cmd": "ollama serve",
}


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


def _config_text(value) -> str:
    """String for a config value; anything that is not a str becomes empty."""
    return value if isinstance(value, str) else ""


def _engine_fallback(fallback, cfg: dict | None = None) -> dict[str, str]:
    """The four flat path/command values used when an engine slot is empty."""
    source = fallback if isinstance(fallback, dict) else {}
    extra = cfg if isinstance(cfg, dict) else {}
    values: dict[str, str] = {}
    for field in ENGINE_CONFIG_FIELDS:
        value = source.get(field)
        if value in (None, ""):
            value = extra.get(field)
        values[field] = _config_text(value)
    return values


def normalize_engine_configs(raw, fallback,
                             models_fallback=None) -> dict[str, dict[str, str]]:
    """Build the per-engine map for every engine id.

    A present string value wins, including ``""``, so a user-cleared path stays
    cleared. An absent field, or a field whose value is not a string, inherits
    the flat/profile value. Ollama is the exception: its ini path and log path
    default to empty because the server manages them, and an empty command
    becomes ``ollama serve`` instead of inheriting llama.cpp's router command.
    """
    base = _engine_fallback(fallback)
    if not base["models_dir"]:
        base["models_dir"] = _config_text(models_fallback)
    slots = raw if isinstance(raw, dict) else {}
    configs: dict[str, dict[str, str]] = {}
    for engine_id in ENGINE_IDS:
        slot = slots.get(engine_id)
        slot = slot if isinstance(slot, dict) else {}
        defaults = dict(base)
        if engine_id == "ollama":
            defaults.update(OLLAMA_CONFIG_DEFAULTS)
            defaults["models_dir"] = base["models_dir"]
        values: dict[str, str] = {}
        for field in ENGINE_CONFIG_FIELDS:
            value = slot.get(field)
            if field in slot and isinstance(value, str):
                # Present strings win, including "": an explicit clear persists.
                values[field] = value
            else:
                # Absent or non-string value: fall back to the default.
                values[field] = defaults[field]
        configs[engine_id] = values
    return configs


def engine_config_for(cfg: dict, engine_id: str) -> dict[str, str]:
    """Effective four fields for one engine on the active server profile."""
    engine_id = str(engine_id or "").strip().lower()
    if engine_id not in ENGINE_IDS:
        engine_id = "llama"
    profile = active_profile(cfg) or {}
    raw = profile.get("engine_configs")
    if not isinstance(raw, dict):
        raw = cfg.get("engine_configs")
    fallback = _engine_fallback(profile, cfg)
    configs = normalize_engine_configs(
        raw, fallback, profile.get("models_dir") or cfg.get("models_dir"))
    return dict(configs[engine_id])


def save_engine_config(cfg: dict, engine_id: str,
                       values) -> dict[str, str]:
    """Write one engine slot on the active profile and return it."""
    engine_id = str(engine_id or "").strip().lower()
    if engine_id not in ENGINE_IDS:
        engine_id = "llama"
    profile = active_profile(cfg)
    if profile is None:
        return {}
    fallback = _engine_fallback(profile, cfg)
    configs = normalize_engine_configs(
        profile.get("engine_configs"), fallback,
        profile.get("models_dir") or cfg.get("models_dir"))
    slot = configs[engine_id]
    if isinstance(values, dict):
        for field in ENGINE_CONFIG_FIELDS:
            value = values.get(field)
            if isinstance(value, str):
                slot[field] = value
    profile["engine_configs"] = configs
    cfg["engine_configs"] = configs
    return dict(slot)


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
            profile["engine_configs"] = normalize_engine_configs(
                entry.get("engine_configs"),
                {field: profile.get(field) for field in ENGINE_CONFIG_FIELDS},
                profile.get("models_dir"))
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
        profile["engine_configs"] = normalize_engine_configs(
            cfg.get("engine_configs"),
            {field: profile.get(field) for field in ENGINE_CONFIG_FIELDS},
            profile.get("models_dir"))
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
    """Copy the current flat SERVER_FIELDS and engine configs into the profile."""
    profile = active_profile(cfg)
    if profile is None:
        return None
    for field in SERVER_FIELDS:
        profile[field] = _field_value(field, cfg.get(field), profile.get(field))
    raw = profile.get("engine_configs")
    if not isinstance(raw, dict):
        raw = cfg.get("engine_configs")
    configs = normalize_engine_configs(
        raw, _engine_fallback(profile, cfg),
        profile.get("models_dir") or cfg.get("models_dir"))
    profile["engine_configs"] = configs
    cfg["engine_configs"] = configs
    return profile


def apply_profile(cfg: dict, server_id: str) -> bool:
    """Copy a profile's fields into flat cfg and make it active."""
    for profile in cfg.get("servers") or []:
        if not isinstance(profile, dict) or str(profile.get("id", "")) != str(server_id):
            continue
        for field in SERVER_FIELDS:
            cfg[field] = _field_value(field, profile.get(field), DEFAULTS.get(field, ""))
        fallback = {}
        for field in ENGINE_CONFIG_FIELDS:
            value = profile.get(field)
            if value in (None, ""):
                value = cfg.get(field, DEFAULTS.get(field, ""))
            fallback[field] = _config_text(value)
        configs = normalize_engine_configs(
            profile.get("engine_configs"), fallback,
            profile.get("models_dir") or cfg.get("models_dir"))
        profile["engine_configs"] = configs
        cfg["engine_configs"] = configs
        engine = str(profile.get("engine") or "").strip().lower()
        if engine in ENGINE_IDS:
            cfg.update(configs[engine])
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


def _backup_corrupt_config() -> None:
    """Best-effort: keep a timestamped copy before a corrupt file is replaced."""
    try:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        shutil.copy2(CONFIG_PATH, CONFIG_PATH.with_name(
            f"{CONFIG_PATH.name}.bak-{stamp}"))
    except OSError:
        pass


def load_config() -> dict:
    _tighten_config_permissions()
    try:
        data = json.loads(CONFIG_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        _backup_corrupt_config()
        return {}
    except Exception:
        return {}


def save_config(cfg: dict) -> bool:
    """Write settings; False on I/O failure instead of raising into the TUI."""
    tmp = None
    try:
        CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
        data = (json.dumps(cfg, indent=2) + "\n").encode()
        # Unique name plus O_EXCL: the file is created 0600, so the token is
        # never readable by others, not even for the instant before a chmod.
        tmp = CONFIG_PATH.with_name(
            f"{CONFIG_PATH.name}.{os.getpid()}-{os.urandom(4).hex()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        tmp.replace(CONFIG_PATH)
        os.chmod(CONFIG_PATH, 0o600)
    except (OSError, TypeError, ValueError):
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass
        return False
    return True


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
    cfg["opencode_server_url"] = strip_userinfo(
        str(cfg.get("opencode_server_url") or "").strip())
    cfg["opencode_dir"] = str(cfg.get("opencode_dir") or "").strip()
    auto_sync = cfg.get("opencode_auto_sync", True)
    if isinstance(auto_sync, str):
        auto_sync = auto_sync.strip().lower() not in ("", "0", "false", "no", "off")
    cfg["opencode_auto_sync"] = bool(auto_sync)
    engine = str(cfg.get("engine") or AUTO_ENGINE).strip().lower()
    cfg["engine"] = engine if engine in ENGINE_IDS else AUTO_ENGINE
    normalize_server_profiles(cfg)
    apply_profile(cfg, cfg["active_server"])
    return cfg
