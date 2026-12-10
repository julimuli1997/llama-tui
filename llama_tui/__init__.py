"""llama-tui package. Public API kept flat for tests and the console script."""

from __future__ import annotations

from llama_themes import THEMES, THEME_NAMES

from .app import LlamaTUI, main
from .config import load_config, merged_config, save_config
from .constants import *  # noqa: F401,F403
from .engines import (
    AUTO_ENGINE,
    ENGINE_IDS,
    ENGINE_LABELS,
    ENGINES,
    Engine,
    engine_from_processes,
    load_requests,
    model_state,
    parse_models,
    parse_ollama_models,
    process_grep_command,
    resolve_engine,
    stop_command,
    strata_config_models,
    unload_requests,
)
from .helpers import *  # noqa: F401,F403
from .ini import IniDoc
from .opencode import (
    OPENCODE_DEFAULT_PROVIDER,
    OPENCODE_PACKAGE,
    OPENCODE_SCHEMA,
    default_opencode_config,
    load_jsonc,
    opencode_endpoint_key,
    opencode_provider_id,
    sync_opencode_config,
)
from .screens import (
    ConfirmScreen,
    HelpScreen,
    PickerScreen,
    PromptScreen,
    RecipePreviewScreen,
    SettingsScreen,
)

__all__ = [
    "LlamaTUI", "main", "IniDoc", "load_jsonc", "sync_opencode_config",
    "default_opencode_config", "opencode_endpoint_key", "opencode_provider_id",
    "OPENCODE_DEFAULT_PROVIDER", "OPENCODE_PACKAGE", "OPENCODE_SCHEMA",
    "PickerScreen", "ConfirmScreen", "PromptScreen", "RecipePreviewScreen",
    "HelpScreen", "SettingsScreen", "THEMES", "THEME_NAMES",
    "load_config", "save_config", "merged_config",
    "AUTO_ENGINE", "ENGINE_IDS", "ENGINE_LABELS", "ENGINES", "Engine",
    "engine_from_processes", "load_requests", "model_state", "parse_models",
    "parse_ollama_models", "process_grep_command", "resolve_engine",
    "stop_command", "unload_requests", "strata_config_models",
]
