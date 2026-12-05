#!/usr/bin/env python3
"""llama-tui: manage a remote llama.cpp router (llama serve) from your terminal.

An OpenCode-flavoured terminal UI for the llama.cpp router.

- Status: backend health, registered/loaded models, live router events, logs
- Download: search/filter HuggingFace GGUF repos and pull files to the box
- Install: attach mmproj / chat templates / draft models / quants to a preset
- Configure: edit the router's models.ini with pickers instead of typing flags
- Apply: save + restart the router (WARNING: drops active inference sessions)
- Test: one-shot streaming prompt to sanity-check a model

Management goes over SSH; status/test go over the OpenAI-compatible HTTP API.

Run:  llama-tui [backend_url]   (or: python llama_tui.py [backend_url])
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shlex
import time
from pathlib import Path
from typing import Any, Iterable

import httpx
from rich.markup import escape
from rich.text import Text
from textual import work
from textual.app import App, ComposeResult, SystemCommand
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.theme import Theme
from textual.widgets import (
    Button,
    Checkbox,
    DataTable,
    Footer,
    Input,
    Label,
    OptionList,
    ProgressBar,
    Rule,
    Select,
    SelectionList,
    Static,
    TabbedContent,
    TabPane,
    TextArea,
)
from textual.widgets.option_list import Option
from textual.widgets.selection_list import Selection

from llama_themes import THEMES, THEME_NAMES

CONFIG_PATH = Path.home() / ".config" / "llama-tui" / "settings.json"

HF_API = "https://huggingface.co/api"

DEFAULTS: dict[str, Any] = {
    "backend_url": "https://your-host.tailnet.ts.net",
    "backend_token": "",
    "ssh_user": "user",
    "ssh_host": "your-host.tailnet.ts.net",
    "ssh_port": 22,
    "ini_path": "/home/user/models/models.ini",
    "models_dir": "/home/user/models",
    "log_path": "/home/user/llama-serve.log",
    "router_cmd": (
        "cd /home/user && setsid nohup "
        "/home/user/llama.cpp-b12977/llama-b12977/llama serve "
        "> /home/user/llama-serve.log 2>&1 < /dev/null &"
    ),
    "theme": "opencode",
    "theme_mode": "dark",
    "hf_sort": "downloads",
    "hf_limit": 25,
    "hf_query": "gguf",
    "test_max_tokens": 256,
    "test_temperature": 0.2,
    "test_stream": True,
    "log_follow": True,
    "log_auto": False,
}

# Keys the config editor offers as quick-add suggestions.
COMMON_KEYS = [
    "model", "mmproj", "mmproj-device", "ctx-size", "n-gpu-layers",
    "temp", "top-p", "top-k", "min-p", "repeat-penalty",
    "frequency-penalty", "presence-penalty", "seed",
    "cache-type-k", "cache-type-v", "flash-attn",
    "batch-size", "ubatch-size", "threads",
    "rope-scaling", "rope-scale", "yarn-orig-ctx",
    "split-mode", "tensor-split", "main-gpu",
    "spec-type", "spec-draft-n-max",
    "chat-template-file", "load-mode", "lazy-mode", "jinja",
    "reasoning-effort", "reasoning-format", "reasoning",
    "override-tensor", "no-mmap", "mlock", "parallel",
    "chat-template", "control-vector", "control-vector-layer-range",
]

KEY_DESCRIPTIONS = {
    "model": "path to the .gguf model file",
    "mmproj": "multimodal projector for image/video input",
    "mmproj-device": "where to run the projector, e.g. none = CPU",
    "ctx-size": "context window in tokens",
    "n-gpu-layers": "layers offloaded to GPU; 99 = all",
    "temp": "sampling temperature",
    "top-p": "nucleus sampling probability",
    "top-k": "top-k sampling cutoff",
    "min-p": "minimum probability relative to best token",
    "repeat-penalty": "penalty for repeated tokens",
    "cache-type-k": "KV cache type for keys",
    "cache-type-v": "KV cache type for values",
    "flash-attn": "flash attention (on/off/auto)",
    "batch-size": "logical batch size",
    "ubatch-size": "physical micro-batch size",
    "threads": "CPU threads",
    "split-mode": "how to split a model across GPUs",
    "tensor-split": "GPU split proportions, e.g. 0.34,0.66",
    "jinja": "use the model's Jinja chat template",
    "chat-template-file": "path to a .jinja chat template",
    "load-mode": "mmap, mlock or none",
    "lazy-mode": "lazy tensor loading",
    "reasoning-format": "how thinking output is returned",
    "reasoning-effort": "reasoning effort hint",
    "spec-type": "speculative decoding method",
    "spec-draft-n-max": "max speculative draft tokens",
    "override-tensor": "per-tensor placement, e.g. embd=CPU",
}

# Values offered by pickers for the keys where there is a small known set.
KEY_CHOICES: dict[str, list[tuple[str, str, str]]] = {
    "flash-attn": [
        ("on", "on", "enable flash attention"),
        ("off", "off", "disable it"),
        ("auto", "auto", "let llama.cpp decide"),
    ],
    "jinja": [("true", "true", "use Jinja templates"), ("false", "false", "disable")],
    "lazy-mode": [("on", "on", "lazy load tensors"), ("off", "off", "eager load")],
    "no-mmap": [("true", "true", "disable mmap"), ("false", "false", "use mmap")],
    "mlock": [("true", "true", "lock model in RAM"), ("false", "false", "do not lock")],
    "cache-type-k": [
        ("q8_0", "q8_0", "8-bit KV, best quality"),
        ("q4_0", "q4_0", "4-bit KV, half the VRAM"),
        ("f16", "f16", "full precision KV, most VRAM"),
        ("bf16", "bf16", "bfloat16 KV"),
        ("iq4_nl", "iq4_nl", "4-bit non-linear KV"),
    ],
    "cache-type-v": [
        ("q8_0", "q8_0", "8-bit KV, best quality"),
        ("q4_0", "q4_0", "4-bit KV, half the VRAM"),
        ("f16", "f16", "full precision KV, most VRAM"),
        ("bf16", "bf16", "bfloat16 KV"),
        ("iq4_nl", "iq4_nl", "4-bit non-linear KV"),
    ],
    "ctx-size": [
        ("4096", "4k", "tiny"),
        ("8192", "8k", "small"),
        ("16384", "16k", "small"),
        ("32768", "32k", "medium"),
        ("65536", "64k", "medium"),
        ("131072", "128k", "large"),
        ("262144", "256k", "very large"),
        ("524288", "512k", "huge"),
        ("1048576", "1M", "extreme"),
    ],
    "n-gpu-layers": [
        ("99", "99", "all layers on GPU"),
        ("999", "999", "all layers (legacy spelling)"),
        ("0", "0", "CPU only"),
    ],
    "split-mode": [
        ("layer", "layer", "split by layers"),
        ("row", "row", "split by rows"),
        ("none", "none", "single GPU"),
    ],
    "load-mode": [
        ("mmap", "mmap", "memory-map the file"),
        ("mlock", "mlock", "lock in RAM"),
        ("none", "none", "read fully into RAM"),
    ],
    "mmproj-device": [
        ("none", "none", "run projector on CPU"),
        ("CUDA0", "CUDA0", "run projector on GPU 0"),
        ("CUDA1", "CUDA1", "run projector on GPU 1"),
    ],
    "reasoning-format": [
        ("none", "none", "leave thoughts in content"),
        ("deepseek", "deepseek", "separate reasoning_content"),
        ("deepseek-legacy", "deepseek-legacy", "keep tags and content"),
        ("auto", "auto", "detect from template"),
    ],
    "reasoning-effort": [
        ("low", "low", "quick answers"),
        ("medium", "medium", "balanced"),
        ("high", "high", "more thinking"),
    ],
    "reasoning": [
        ("on", "on", "enable reasoning"),
        ("off", "off", "disable reasoning"),
        ("auto", "auto", "detect from template"),
    ],
    "spec-type": [
        ("none", "none", "no speculative decoding"),
        ("draft-simple", "draft-simple", "simple draft model"),
        ("draft-mtp", "draft-mtp", "multi-token prediction"),
        ("draft-dflash", "draft-dflash", "DFlash draft"),
        ("draft-eagle3", "draft-eagle3", "EAGLE3 draft"),
        ("draft-dspark", "draft-dspark", "DSpark draft"),
    ],
    "temp": [
        ("0.0", "0.0", "deterministic"),
        ("0.1", "0.1", "precise"),
        ("0.2", "0.2", "precise"),
        ("0.4", "0.4", "focused"),
        ("0.6", "0.6", "balanced"),
        ("0.8", "0.8", "creative"),
        ("1.0", "1.0", "very creative"),
        ("1.2", "1.2", "wild"),
    ],
    "top-p": [
        ("0.90", "0.90", "tight"),
        ("0.95", "0.95", "balanced"),
        ("0.98", "0.98", "wide"),
        ("1.0", "1.0", "no cutoff"),
    ],
    "top-k": [
        ("10", "10", "tight"),
        ("20", "20", "narrow"),
        ("40", "40", "balanced"),
        ("80", "80", "wide"),
        ("0", "0", "no cutoff"),
    ],
    "seed": [
        ("-1", "-1", "random seed"),
        ("42", "42", "reproducible"),
        ("1337", "1337", "reproducible"),
    ],
}

# One-click setting bundles for the config tab.
RECIPES = {
    "auto": "Auto-tune: detect server GPU/RAM + model size, pick KV cache, "
            "offload and batch settings",
    "safe": "Safe defaults: flash-attn on, all layers on GPU, q8_0 KV cache",
    "bigctx": "Big context: q4_0 KV cache + small ubatch so large ctx fits in VRAM",
    "speed": "Speed: q8_0 KV cache, flash-attn on, bigger ubatch",
    "vision": "Vision model: mmproj on CPU (mmproj-device none), q4_0 KV cache",
}

# Short labels for the Select; the full text goes in #recipedesc.
RECIPE_LABELS = {
    "auto": "auto-tune",
    "safe": "safe defaults",
    "bigctx": "big context",
    "speed": "speed",
    "vision": "vision",
}

HF_SORTS = [
    ("downloads", "downloads"),
    ("likes", "likes"),
    ("lastModified", "recently updated"),
    ("createdAt", "newest"),
]
HF_LIMITS = [10, 25, 50, 100]
HF_QUICK = [
    ("Popular GGUF", "gguf"),
    ("Qwen", "qwen gguf"),
    ("Gemma", "gemma gguf"),
    ("Llama", "llama gguf"),
    ("Mistral", "mistral gguf"),
    ("Vision projectors", "mmproj"),
    ("Chat templates", "chat template"),
    ("Small / fast", "1b gguf"),
]
HF_QUANT_FILTERS = [
    ("all files", "all"),
    ("Q4 only", "Q4"),
    ("Q5 only", "Q5"),
    ("Q6 only", "Q6"),
    ("Q8 only", "Q8"),
]
INST_TYPE_FILTERS = [
    ("all files", "all"),
    ("models (.gguf)", "gguf"),
    ("templates (.jinja)", "jinja"),
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def load_config() -> dict:
    try:
        data = json.loads(CONFIG_PATH.read_text())
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_config(cfg: dict) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = CONFIG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    tmp.replace(CONFIG_PATH)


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
    return cfg


def human_size(n: float | int | None) -> str:
    try:
        n = float(n or 0)
    except (TypeError, ValueError):
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{int(n)} B" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def human_ctx(n: int | float | None) -> str:
    if not n:
        return "-"
    n = int(n)
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1024:
        return f"{n / 1024:.0f}k"
    return str(n)


CHAT_TASKS = {
    "", "text-generation", "text2text-generation", "image-text-to-text",
    "any-to-any", "visual-question-answering",
}
BAD_TASK_WORDS = ("text-to-video", "image-to-video", "video-to-video",
                  "text-to-image", "image-to-image", "text-to-audio",
                  "audio-to-audio", "image-segmentation")
BAD_REPO_TAGS = {
    "stable-diffusion.cpp", "diffusion-single-file", "diffusers", "comfyui",
    "text-to-video", "image-to-video", "video-to-video", "video-generation",
    "image-to-video", "text-to-image", "image-to-image", "image-generation",
    "audio-video-generation", "text-to-audio", "audio-to-audio",
    "lora", "onnx", "vae",
}
CHAT_REPO_TAGS = {
    "conversational", "text-generation", "text2text-generation",
    "image-text-to-text", "visual-question-answering",
}


def task_warning(task: str) -> str:
    task = (task or "").strip()
    if task and task not in CHAT_TASKS:
        return f"⚠ {task} — not a llama.cpp chat model"
    return ""


NON_CHAT_NAME_HINTS = (
    "minimax_h3", "fl2va", "ref2va", "diffusion", "text_encoder",
    "text-encoder", "clip_vision", "clip-vision", "umt5", "t5xxl",
    "_vae", "-vae", "audio_vae", "mmproj",
)


def repo_is_llama_compatible(repo: dict) -> bool:
    """Keep chat GGUF repos; drop diffusion/video/audio/ComfyUI repos."""
    task = str(repo.get("pipeline_tag") or "").strip()
    tags = {str(tag).lower() for tag in (repo.get("tags") or [])}
    if task and task not in CHAT_TASKS:
        return False
    if tags & BAD_REPO_TAGS:
        return False
    if task:
        return True
    return bool(tags & CHAT_REPO_TAGS)


def looks_non_chat(path: str) -> bool:
    name = Path(path).name.lower()
    return any(hint in name for hint in NON_CHAT_NAME_HINTS)


def normalize_url(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if url and "://" not in url:
        url = "http://" + url
    return url


def select_value(sel: Select) -> str:
    value = getattr(sel, "value", None)
    if value in (None, Select.BLANK, Select.NULL):
        return ""
    return str(value)


ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")


def short(text: str, width: int = 70) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= width else text[: width - 1] + "…"


def normalize_alias(raw: str) -> str:
    """Turn a friendly model name into a valid models.ini alias."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", (raw or "").strip()).strip("-")


def split_value_comment(rest: str) -> tuple[str, str]:
    """Split "value  # comment" without touching URLs/quoted paths."""
    match = re.search(r"\s+([#;])", rest)
    if not match:
        return rest.strip(), ""
    return rest[: match.start()].strip(), rest[match.start():].rstrip()


# --------------------------------------------------------------------------
# models.ini line-preserving parser
# --------------------------------------------------------------------------

class IniDoc:
    """Line-oriented INI model that preserves comments, blanks, and order."""

    def __init__(self, text: str = ""):
        self.lines: list[dict] = []
        self.parse(text)

    def parse(self, text: str) -> None:
        self.lines = []
        section = ""
        for raw in text.splitlines():
            stripped = raw.strip()
            if not stripped or stripped.startswith(("#", ";")):
                self.lines.append({"kind": "line", "text": raw})
            elif stripped.startswith("[") and stripped.endswith("]"):
                section = stripped[1:-1].strip()
                self.lines.append({"kind": "section", "name": section, "text": raw})
            elif "=" in stripped:
                key, _, rest = stripped.partition("=")
                value, comment = split_value_comment(rest)
                self.lines.append({
                    "kind": "kv", "section": section,
                    "key": key.strip(), "value": value, "comment": comment,
                    "text": raw,
                })
            else:
                self.lines.append({"kind": "line", "text": raw})

    @property
    def sections(self) -> list[str]:
        seen: list[str] = []
        for ln in self.lines:
            if ln["kind"] == "section" and ln["name"] not in seen:
                seen.append(ln["name"])
        return seen

    def kv_items(self, section: str) -> list[tuple[int, str, str]]:
        """[(line_index, key, value)] for a section."""
        return [(i, ln["key"], ln["value"]) for i, ln in enumerate(self.lines)
                if ln["kind"] == "kv" and ln["section"] == section]

    def section_values(self, section: str) -> dict[str, str]:
        return {key: value for _, key, value in self.kv_items(section)}

    def set_value(self, line_index: int, value: str) -> None:
        ln = self.lines[line_index]
        ln["value"] = value
        comment = ln.get("comment", "")
        ln["text"] = f"{ln['key']} = {value}{comment}"

    def remove(self, line_index: int) -> None:
        del self.lines[line_index]

    def remove_section(self, name: str) -> bool:
        start = None
        for i, ln in enumerate(self.lines):
            if ln["kind"] == "section" and ln["name"] == name:
                start = i
                break
        if start is None:
            return False
        end = len(self.lines)
        for j in range(start + 1, len(self.lines)):
            if self.lines[j]["kind"] == "section":
                end = j
                break
        del self.lines[start:end]
        return True

    def add_section(self, name: str) -> None:
        while self.lines and self.lines[-1]["kind"] == "line" and not self.lines[-1]["text"].strip():
            self.lines.pop()
        if self.lines:
            self.lines.append({"kind": "line", "text": ""})
        self.lines.append({"kind": "section", "name": name, "text": f"[{name}]"})

    def add_kv(self, section: str, key: str, value: str) -> None:
        insert_at = None
        for i, ln in enumerate(self.lines):
            if ln["kind"] == "section" and ln["name"] == section:
                insert_at = i + 1
            if ln["kind"] == "kv" and ln["section"] == section:
                insert_at = i + 1
        if insert_at is None:
            self.add_section(section)
            insert_at = len(self.lines)
        self.lines.insert(insert_at, {
            "kind": "kv", "section": section, "key": key,
            "value": value, "comment": "", "text": f"{key} = {value}",
        })

    def render(self) -> str:
        return "\n".join(ln["text"] for ln in self.lines) + "\n"


# --------------------------------------------------------------------------
# modal screens
# --------------------------------------------------------------------------

class PickerScreen(ModalScreen[str | None]):
    """Searchable list picker used everywhere instead of free-form typing."""

    DEFAULT_CSS = """
    PickerScreen { align: center middle; background: $background 70%; }
    #picker {
        width: 78; max-width: 94%; height: 80%; max-height: 32;
        border: round $oc-border-active; background: $surface; padding: 1 1;
    }
    #picker-title { height: 1; text-style: bold; color: $primary; }
    #picker-sub { height: auto; max-height: 4; color: $oc-muted; margin-bottom: 1; }
    #picker-filter { margin-bottom: 1; }
    #picker-list { height: 1fr; background: $surface; border: none; }
    #picker-list > .option-list--option { padding: 0 1; }
    #picker-list > .option-list--option-highlighted { background: $primary 35%; color: $foreground; }
    #picker-hint { height: 1; color: $oc-muted; margin-top: 1; }
    """

    BINDINGS = [Binding("escape", "cancel", "cancel", show=False)]

    def __init__(self, title: str, options: Iterable[tuple[str, str, str]],
                 subtitle: str = "", placeholder: str = "type to filter…") -> None:
        super().__init__()
        self._title = title
        self._options = list(options)
        self._subtitle = subtitle
        self._placeholder = placeholder
        self._visible: list[tuple[str, str, str]] = []

    def compose(self) -> ComposeResult:
        with Vertical(id="picker"):
            yield Label(self._title, id="picker-title")
            if self._subtitle:
                yield Static(self._subtitle, id="picker-sub")
            yield Input(placeholder=self._placeholder, id="picker-filter")
            yield OptionList(id="picker-list")
            yield Static("type to filter · enter picks first · tab lists · esc cancels",
                         id="picker-hint")

    def on_mount(self) -> None:
        self._render_options("")
        self.query_one("#picker-filter", Input).focus()

    def _render_options(self, query: str) -> None:
        query = query.strip().lower()
        self._visible = [item for item in self._options
                         if not query or query in (item[0] + " " + item[1] + " " + item[2]).lower()]
        options = self.query_one("#picker-list", OptionList)
        options.clear_options()
        for index, (_value, label, desc) in enumerate(self._visible):
            prompt = Text.assemble((label, "bold"), ("  " + desc, "dim") if desc else "")
            options.add_option(Option(prompt, id=str(index)))
        if not self._visible:
            options.add_option(Option(Text("(no matches)", style="dim"), id=None, disabled=True))

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id == "picker-filter":
            self._render_options(event.value)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "picker-filter" and self._visible:
            self.dismiss(self._visible[0][0])

    def on_option_list_option_selected(self, event: OptionList.OptionSelected) -> None:
        if event.option.id is None:
            return
        index = int(event.option.id)
        if 0 <= index < len(self._visible):
            self.dismiss(self._visible[index][0])

    def action_cancel(self) -> None:
        self.dismiss(None)


class ConfirmScreen(ModalScreen[bool]):
    DEFAULT_CSS = """
    ConfirmScreen { align: center middle; background: $background 60%; }
    #box {
        width: 68; max-width: 92%; height: auto; max-height: 80%;
        border: round $error; background: $surface; padding: 1 2;
    }
    #box-title { height: auto; text-style: bold; color: $error; }
    #box-body { height: auto; margin-top: 1; }
    #btns { height: auto; align: center middle; margin-top: 1; }
    #btns Button { margin: 0 1; }
    """

    BINDINGS = [
        Binding("escape", "no", "cancel", show=False),
        Binding("n", "no", "cancel", show=False),
    ]

    def __init__(self, title: str, body: str, danger: bool = True,
                 yes: str = "Yes, do it", no: str = "Cancel") -> None:
        super().__init__()
        self._title = title
        self._body = body
        self._danger = danger
        self._yes = yes
        self._no = no

    def compose(self) -> ComposeResult:
        with Vertical(id="box"):
            yield Label(f"[b]{escape(self._title)}[/b]", id="box-title")
            yield Static(self._body, id="box-body")
            with Horizontal(id="btns"):
                yield Button(self._yes, id="yes",
                             variant="error" if self._danger else "primary")
                yield Button(self._no, id="no")

    def on_button_pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")

    def action_no(self) -> None:
        self.dismiss(False)


class PromptScreen(ModalScreen[str | None]):
    DEFAULT_CSS = """
    PromptScreen { align: center middle; background: $background 60%; }
    #prompt-box {
        width: 66; max-width: 92%; height: auto;
        border: round $oc-border-active; background: $surface; padding: 1 2;
    }
    #prompt-title { height: 1; text-style: bold; color: $primary; }
    #prompt-label { height: auto; color: $oc-muted; margin: 1 0; }
    #prompt-input { margin-bottom: 1; }
    #prompt-btns { height: auto; align: right middle; }
    """

    BINDINGS = [Binding("escape", "cancel", "cancel", show=False)]

    def __init__(self, title: str, label: str, value: str = "",
                 placeholder: str = "", password: bool = False) -> None:
        super().__init__()
        self._title = title
        self._label = label
        self._value = value
        self._placeholder = placeholder
        self._password = password

    def compose(self) -> ComposeResult:
        with Vertical(id="prompt-box"):
            yield Label(self._title, id="prompt-title")
            if self._label:
                yield Static(self._label, id="prompt-label")
            yield Input(value=self._value, placeholder=self._placeholder,
                        password=self._password, id="prompt-input")
            with Horizontal(id="prompt-btns"):
                yield Button("Cancel", id="prompt-cancel")
                yield Button("OK", id="prompt-ok", variant="primary")

    def on_mount(self) -> None:
        self.query_one("#prompt-input", Input).focus()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.dismiss(event.value)

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "prompt-ok":
            self.dismiss(self.query_one("#prompt-input", Input).value)
        else:
            self.dismiss(None)

    def action_cancel(self) -> None:
        self.dismiss(None)


class RecipePreviewScreen(ModalScreen[dict[str, str] | None]):
    """Show a recipe's changes and let the user toggle each setting."""

    DEFAULT_CSS = """
    RecipePreviewScreen { align: center middle; background: $background 60%; }
    #recipe-box {
        width: 72; max-width: 94%; height: 80%; max-height: 30;
        border: round $oc-border-active; background: $surface; padding: 1 2;
    }
    #recipe-title { height: 1; text-style: bold; color: $primary; }
    #recipe-note { height: auto; max-height: 5; color: $oc-muted; margin: 1 0; }
    #recipe-list { height: 1fr; background: $surface; }
    #recipe-btns { height: auto; align: right middle; margin-top: 1; }
    """

    BINDINGS = [Binding("escape", "cancel", "cancel", show=False)]

    def __init__(self, title: str, note: str, updates: dict[str, str]) -> None:
        super().__init__()
        self._title = title
        self._note = note
        self._updates = updates

    def compose(self) -> ComposeResult:
        with Vertical(id="recipe-box"):
            yield Label(self._title, id="recipe-title")
            yield Static(self._note, id="recipe-note")
            yield SelectionList(id="recipe-list")
            with Horizontal(id="recipe-btns"):
                yield Button("Cancel", id="recipe-cancel")
                yield Button("Apply selected", id="recipe-apply", variant="primary")

    def on_mount(self) -> None:
        selection = self.query_one("#recipe-list", SelectionList)
        if not self._updates:
            selection.add_option(Selection("(no settings produced)", None, disabled=True))
        for key, value in self._updates.items():
            selection.add_option(Selection(
                Text.assemble((key, "bold"), (" = ", "dim"), (value, "green")),
                (key, value), initial_state=True))

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id != "recipe-apply":
            self.dismiss(None)
            return
        selected = {key: value for key, value in self.query_one("#recipe-list", SelectionList).selected
                    if key is not None}
        self.dismiss(selected)

    def action_cancel(self) -> None:
        self.dismiss(None)


class HelpScreen(ModalScreen[None]):
    DEFAULT_CSS = """
    HelpScreen { align: center middle; background: $background 70%; }
    #help-box {
        width: 82; max-width: 94%; height: 86%; max-height: 40;
        border: round $oc-border-active; background: $surface; padding: 1 2;
    }
    #help-title { height: 1; text-style: bold; color: $primary; }
    #help-scroll { height: 1fr; margin-top: 1; }
    #help-hint { height: 1; color: $oc-muted; margin-top: 1; }
    """

    BINDINGS = [
        Binding("escape", "close", "close", show=False),
        Binding("q", "close", "close", show=False),
    ]

    HELP = """[b]keys[/b]
  ctrl+p        command palette (all actions are selectable)
  ctrl+r / f5   refresh status, logs, config, ssh, downloads list
  ctrl+b        show/hide sidebar
  ctrl+,        settings (backend, ssh, paths, theme)
  ?             this help
  1–6           jump to status/download/install/config/test/settings tab
  ctrl+q        quit

[b]tables[/b]
  arrows / enter  move and select rows
  hf search      enter searches; pick repo, then file
  model rows     highlight shows details; Load/Unload buttons act on it

[b]config editor[/b]
  pick a section in the top toolbar
  “Pick key…”         choose a known llama.cpp flag
  value picker        choose known values (on/off, KV types, ctx sizes…)
  “Preview” recipes   toggle individual generated settings before applying
  Save                makes a timestamped backup on the server first
  Save + Restart      writes and restarts the router in one step

[b]warnings[/b]
  Restart drops every active inference session, including opencode agents.
  Unload drops sessions for that model only.
"""

    def compose(self) -> ComposeResult:
        with Vertical(id="help-box"):
            yield Label("llama-tui · help", id="help-title")
            with VerticalScroll(id="help-scroll"):
                yield Static(self.HELP)
            yield Static("esc closes", id="help-hint")

    def action_close(self) -> None:
        self.dismiss(None)


class SettingsScreen(ModalScreen[dict[str, Any] | None]):
    DEFAULT_CSS = """
    SettingsScreen { align: center middle; background: $background 70%; }
    #settings-box {
        width: 82; max-width: 94%; height: 90%; max-height: 38;
        border: round $oc-border-active; background: $surface; padding: 1 2;
    }
    #settings-title { height: 1; text-style: bold; color: $primary; }
    #settings-scroll { height: 1fr; margin-top: 1; }
    .settings-label { height: 1; color: $oc-muted; margin-top: 1; }
    .settings-row { height: auto; }
    .settings-row > Input { width: 1fr; }
    .settings-row > Select { width: 1fr; }
    #settings-cmd { height: 4; }
    #settings-btns { height: auto; align: right middle; margin-top: 1; }
    """

    BINDINGS = [Binding("escape", "cancel", "cancel", show=False)]

    def __init__(self, cfg: dict[str, Any]) -> None:
        super().__init__()
        self._cfg = dict(cfg)
        self._original_theme = self.app.theme

    def compose(self) -> ComposeResult:
        cfg = self._cfg
        with Vertical(id="settings-box"):
            yield Label("settings", id="settings-title")
            with VerticalScroll(id="settings-scroll"):
                yield Label("backend", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("backend_url", ""), id="set-backend",
                                placeholder="http(s)://host:port")
                    yield Input(cfg.get("backend_token", ""), id="set-token",
                                placeholder="api token (optional)", password=True)
                yield Label("ssh", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("ssh_user", ""), id="set-sshuser", placeholder="user")
                    yield Input(cfg.get("ssh_host", ""), id="set-sshhost", placeholder="host")
                    yield Input(str(cfg.get("ssh_port", 22)), id="set-sshport", placeholder="22")
                yield Label("remote paths", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("ini_path", ""), id="set-ini", placeholder="models.ini")
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("models_dir", ""), id="set-models", placeholder="models dir")
                with Horizontal(classes="settings-row"):
                    yield Input(cfg.get("log_path", ""), id="set-log", placeholder="router log")
                yield Label("router restart command", classes="settings-label")
                yield TextArea(cfg.get("router_cmd", ""), id="settings-cmd")
                yield Label("appearance", classes="settings-label")
                with Horizontal(classes="settings-row"):
                    yield Select([(name, name) for name in THEME_NAMES],
                                 value=cfg.get("theme", "opencode"),
                                 allow_blank=False, id="set-theme")
                    yield Select([("dark", "dark"), ("light", "light")],
                                 value=cfg.get("theme_mode", "dark"),
                                 allow_blank=False, id="set-mode")
            with Horizontal(id="settings-btns"):
                yield Button("Cancel", id="settings-cancel")
                yield Button("Save", id="settings-save", variant="primary")

    def on_select_changed(self, event: Select.Changed) -> None:
        if event.select.id in ("set-theme", "set-mode"):
            self._preview_theme()

    def _preview_theme(self) -> None:
        base = select_value(self.query_one("#set-theme", Select))
        mode = select_value(self.query_one("#set-mode", Select))
        name = f"oc-{base}" + ("" if mode == "dark" else "-light")
        if name in self.app.available_themes:
            self.app.theme = name

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "settings-cancel":
            self.app.theme = self._original_theme
            self.dismiss(None)
            return
        backend = normalize_url(self.query_one("#set-backend", Input).value)
        ssh_host = self.query_one("#set-sshhost", Input).value.strip()
        if not backend:
            self.app.notify("backend URL is required", severity="error")
            return
        if not ssh_host:
            self.app.notify("ssh host is required", severity="error")
            return
        try:
            port = int(self.query_one("#set-sshport", Input).value.strip() or "22")
        except ValueError:
            self.app.notify("ssh port must be a number", severity="error")
            return
        result = {
            "backend_url": backend,
            "backend_token": self.query_one("#set-token", Input).value.strip(),
            "ssh_user": self.query_one("#set-sshuser", Input).value.strip(),
            "ssh_host": self.query_one("#set-sshhost", Input).value.strip(),
            "ssh_port": port,
            "ini_path": self.query_one("#set-ini", Input).value.strip(),
            "models_dir": self.query_one("#set-models", Input).value.strip(),
            "log_path": self.query_one("#set-log", Input).value.strip(),
            "router_cmd": self.query_one("#settings-cmd", TextArea).text.strip(),
            "theme": select_value(self.query_one("#set-theme", Select)) or "opencode",
            "theme_mode": select_value(self.query_one("#set-mode", Select)) or "dark",
        }
        self.dismiss(result)

    def action_cancel(self) -> None:
        self.app.theme = self._original_theme
        self.dismiss(None)


# --------------------------------------------------------------------------
# app
# --------------------------------------------------------------------------

class LlamaTUI(App):
    TITLE = "llama-tui"
    SUB_TITLE = "remote llama.cpp router manager"
    ENABLE_COMMAND_PALETTE = True

    CSS = """
    Screen {
        background: $background;
        color: $foreground;
        overflow: hidden;
    }

    /* ---- top bar ------------------------------------------------------ */
    #topbar {
        height: 1;
        background: $background;
        padding: 0 1;
    }
    #brand {
        width: auto;
        color: $primary;
        text-style: bold;
        margin-right: 2;
    }
    .chip {
        width: auto;
        margin-right: 2;
        color: $oc-muted;
    }
    #clock {
        dock: right;
        width: auto;
        color: $oc-muted;
    }

    /* ---- shell -------------------------------------------------------- */
    #body { height: 1fr; }
    #sidebar {
        width: 34;
        min-width: 26;
        background: $background;
        border-right: solid $oc-border-subtle;
        padding: 0 1;
        scrollbar-size-vertical: 1;
    }
    #sidebar.sidebar-hidden { display: none; }
    #sidebar .section {
        height: 1;
        text-style: bold;
        color: $accent;
        margin-top: 1;
    }
    #sidebar Input {
        height: 1;
        margin-bottom: 1;
        border: none;
        background: $surface;
    }
    #sidebar Select {
        margin-bottom: 1;
        border: none;
        background: $surface;
    }
    #sidebar .toolbar { height: auto; }
    #mainpane { width: 1fr; min-width: 20; }

    /* ---- tabs --------------------------------------------------------- */
    TabbedContent { height: 1fr; }
    Tabs {
        height: 2;
        background: $background;
        border-bottom: solid $oc-border-subtle;
    }
    Tab {
        height: 2;
        padding: 0 2;
        background: $background;
        color: $oc-muted;
    }
    Tab.-active {
        color: $primary;
        text-style: bold underline;
    }
    TabPane {
        height: 1fr;
        padding: 1 2;
        overflow: auto;
    }

    /* ---- generic controls -------------------------------------------- */
    .toolbar { height: auto; }
    .toolbar > Input { width: 1fr; min-width: 0; }
    .toolbar > Select { width: 24; min-width: 10; }
    .toolbar > Select.grow { width: 1fr; min-width: 16; }
    .toolbar > Checkbox { width: auto; margin-left: 1; }
    .toolbar > ProgressBar { width: 1fr; min-width: 8; margin: 0 1; }
    .toolbar > Button { margin-left: 1; }
    .row { height: auto; }
    .row > Input { width: 1fr; min-width: 0; }
    .row > Select { width: 1fr; min-width: 0; }
    .row > Button { width: auto; min-width: 6; margin-left: 1; }

    Input {
        height: 1;
        border: none;
        background: $surface;
        color: $foreground;
        padding: 0 1;
    }
    Input:focus { background: $panel; color: $foreground; }
    Select {
        height: 1;
        border: none;
        background: $surface;
    }
    Select > SelectCurrent {
        height: 1;
        border: none;
        background: $surface;
    }
    Select:focus > SelectCurrent { background: $panel; }
    Checkbox { background: transparent; }
    Button {
        height: 1;
        min-height: 1;
        min-width: 7;
        border: none;
        background: $panel;
        color: $foreground;
        padding: 0 1;
    }
    Button:hover { background: $primary 30%; }
    Button.-primary { background: $primary; color: $background; text-style: bold; }
    Button.-success { background: $success 35%; color: $foreground; }
    Button.-error { background: $error 35%; color: $foreground; }
    Button.-warning { background: $warning 35%; color: $background; }
    Button:disabled { opacity: 0.45; }
    ProgressBar { height: 1; margin: 1 0; }
    ProgressBar > .bar--bar { color: $primary; }
    ProgressBar > .bar--complete { color: $success; }
    TextArea {
        background: $surface;
        border: tall $oc-border;
        color: $foreground;
    }
    TextArea:focus { border: tall $primary; }
    Rule { color: $oc-border-subtle; }
    Label.section { color: $accent; text-style: bold; margin-top: 1; height: 1; }

    /* ---- tables ------------------------------------------------------- */
    .tables { height: 1fr; min-height: 6; }
    .tablebox { width: 1fr; height: 100%; }
    DataTable {
        width: 1fr;
        height: 1fr;
        background: $background;
        border: none;
        scrollbar-size-vertical: 1;
        scrollbar-size-horizontal: 0;
    }
    DataTable > .datatable--header {
        background: $surface;
        color: $oc-muted;
        text-style: bold;
    }
    DataTable > .datatable--cursor { background: $primary 35%; color: $foreground; }
    DataTable > .datatable--hover { background: $surface; }
    DataTable:focus > .datatable--cursor { background: $primary 50%; color: $background; }
    DataTable > .datatable--odd-row { background: $background; }
    DataTable > .datatable--even-row { background: $surface 40%; }

    /* ---- status ------------------------------------------------------- */
    #status-summary { height: auto; min-height: 1; color: $oc-muted; margin-bottom: 1; }
    .split { height: 1fr; min-height: 8; }
    #detailpanel {
        width: 42;
        height: 100%;
        background: $surface;
        border: solid $oc-border-subtle;
        padding: 0 1;
    }
    #model-details { height: auto; }
    #logpanel { height: 10; min-height: 5; margin-top: 1; }
    #logpanel .toolbar { height: 3; }
    #logarea { height: 1fr; }

    /* ---- download / install ------------------------------------------ */
    #dlstatus, #inststatus { height: auto; min-height: 1; color: $oc-muted; }
    #featuresscroll {
        height: auto;
        max-height: 12;
        border: solid $oc-border-subtle;
        background: $surface;
        padding: 0 1;
        margin: 1 0;
    }
    #features { height: auto; }

    /* ---- config ------------------------------------------------------- */
    #configscroll { height: 1fr; }
    #keys { height: auto; }
    .kvrow { height: auto; }
    .kvrow > Label {
        width: 22;
        min-width: 12;
        height: 1;
        content-align: left middle;
        color: $oc-muted;
    }
    .kvrow > Input { width: 1fr; min-width: 0; }
    .kvrow > Button { width: 5; min-width: 5; height: 1; margin-left: 1; }
    .kvrow > Button.del { background: $error 30%; }
    #recipedesc { height: auto; min-height: 1; color: $oc-muted; margin: 0 0 1 0; }
    #config-section-label { color: $oc-muted; }
    .spacer { height: 1; }

    /* ---- test --------------------------------------------------------- */
    #testscroll { height: 1fr; }
    #testprompt { height: 5; }
    #testmeta { height: auto; min-height: 1; color: $oc-muted; margin: 1 0; }
    #testresult {
        height: auto;
        background: $surface;
        border: solid $oc-border-subtle;
        padding: 1 1;
        min-height: 4;
    }
    #test-btns { height: auto; }

    /* ---- footer / status --------------------------------------------- */
    #statusbar { height: 1; background: $surface; color: $oc-muted; padding: 0 1; }
    Footer { height: 1; background: $surface; color: $oc-muted; }
    FooterKey { background: transparent; }
    FooterLabel { background: transparent; }
    FooterKey > .footer-key--key {
        background: transparent;
        color: $primary;
        text-style: bold;
    }
    FooterKey > .footer-key--description { color: $oc-muted; }

    /* ---- responsive --------------------------------------------------- */
    Screen.narrow TabPane { padding: 0 1; }
    Screen.narrow #detailpanel { width: 28; }
    Screen.narrow .toolbar > Select { width: 18; }
    Screen.narrow .toolbar > Select.grow { width: 1fr; }
    Screen.narrow .tables { layout: vertical; }
    Screen.narrow .tables > .tablebox { height: 1fr; }
    Screen.narrow #logpanel { height: 8; }
    Screen.narrow .kvrow > Label { width: 14; }
    Screen.narrow #topbar .chip { display: none; }

    Screen.tiny #clock { display: none; }
    Screen.tiny Footer { display: none; }
    Screen.tiny Tab { padding: 0 1; }
    Screen.tiny TabPane { padding: 0; }
    Screen.tiny .toolbar { layout: vertical; height: auto; }
    Screen.tiny .toolbar > Input,
    Screen.tiny .toolbar > Select,
    Screen.tiny .toolbar > Checkbox,
    Screen.tiny .toolbar > Button { width: 1fr; margin-left: 0; margin-top: 1; }
    Screen.tiny .toolbar > Button { height: 2; }
    Screen.tiny .split { layout: vertical; }
    Screen.tiny #detailpanel { display: none; }
    Screen.tiny #logpanel { height: 6; }
    Screen.tiny #logpanel .toolbar { layout: horizontal; height: auto; }
    Screen.tiny #logpanel .toolbar > Input { width: 1fr; }
    Screen.tiny #logpanel .toolbar > Button { display: none; }
    Screen.tiny #logpanel .toolbar > Checkbox { display: none; }
    Screen.micro #logpanel { display: none; }
    Screen.micro #status-summary { display: none; }
    Screen.micro .split { min-height: 3; }
    Screen.tiny #testprompt { height: 3; }
    Screen.tiny .kvrow > Button.pick { display: none; }
    Screen.tiny .kvrow > Label { width: 11; }

    /* very small terminals: 1-line controls so more fits */
    Screen.tiny Input { height: 1; border: none; background: $surface; }
    Screen.tiny Select { height: 1; border: none; }
    Screen.tiny Select > SelectCurrent { height: 1; border: none; }
    Screen.tiny Button { height: 1; border: none; min-height: 1; padding: 0 1; }
    Screen.tiny TextArea { border: none; }
    Screen.tiny .toolbar > Button { margin-top: 0; }
    Screen.tiny #tab-status .toolbar { layout: horizontal; }
    Screen.tiny #tab-status .toolbar > Button { width: auto; margin-left: 1; }
    /* status action row is always horizontal */
    #tab-status .toolbar { layout: horizontal; }
    Screen.tiny .kvrow > Label,
    Screen.tiny .kvrow > Input,
    Screen.tiny .kvrow > Button { height: 1; }
    Screen.tiny #status-summary { height: 1; }

    Screen.short #logpanel { height: 6; }
    Screen.short #detailpanel { height: 8; }
    Screen.short #testprompt { height: 3; }
    """

    BINDINGS = [
        Binding("ctrl+r", "refresh_all", "refresh", show=True),
        Binding("f5", "refresh_all", "refresh", show=False),
        Binding("ctrl+b", "toggle_sidebar", "sidebar", show=True),
        Binding("ctrl+comma", "settings", "settings", show=True),
        Binding("question_mark", "show_help", "help", show=True),
        Binding("ctrl+q", "quit", "quit", show=True),
        Binding("1", "tab_status", "status", show=False),
        Binding("2", "tab_download", "download", show=False),
        Binding("3", "tab_install", "install", show=False),
        Binding("4", "tab_config", "config", show=False),
        Binding("5", "tab_test", "test", show=False),
        Binding("6", "tab_settings", "settings", show=False),
    ]

    def __init__(self) -> None:
        super().__init__()
        self.cfg = merged_config()
        self.backend_url = normalize_url(self.cfg["backend_url"])
        self.ssh_user = self.cfg["ssh_user"]
        self.ssh_host = self.cfg["ssh_host"]
        self.ssh_port = int(self.cfg.get("ssh_port", 22))
        self.ini_path = self.cfg["ini_path"]
        self.models_dir = self.cfg["models_dir"] or str(Path(self.ini_path).parent)
        self.log_path = self.cfg["log_path"]
        self.router_cmd = self.cfg["router_cmd"]
        self.ini = IniDoc()
        self.ini_text = ""
        self.backend_up = False
        self.ssh_ok = False
        self._models: list[dict] = []
        self._selected_model_id = ""
        self._log_raw = ""
        self._hf_repos: list[dict] = []
        self._hf_files: list[dict] = []
        self._hf_repo = ""
        self._inst_repos: list[dict] = []
        self._inst_files: list[dict] = []
        self._inst_repo = ""
        self._features_text = ""
        self._active_downloads: dict[str, dict] = {}
        self._download_cancelled: set[str] = set()
        self._test_cancel: asyncio.Event | None = None
        self._test_done = True
        self._test_text = ""
        self._test_usage: dict = {}
        self._closing = False
        self._rendering = False
        self._rendered_section = ""
        self._dirty = False
        self._sidebar_hidden_by_user = False
        self._log_timer = None
        self._last_models_refresh = 0.0
        self._last_status = "ready"
        self._register_themes()
        self._apply_theme()

    # ---------------- theme ----------------

    def _register_themes(self) -> None:
        def color(value: str, fallback: str) -> str:
            return value if isinstance(value, str) and value.startswith("#") else fallback
        for name, modes in THEMES.items():
            for mode, colors in modes.items():
                theme_name = f"oc-{name}" + ("" if mode == "dark" else "-light")
                dark = mode == "dark"
                bg = color(colors["background"], "#0a0a0a" if dark else "#ffffff")
                surface = color(colors["surface"], "#141414" if dark else "#fafafa")
                panel = color(colors["panel"], "#1e1e1e" if dark else "#f5f5f5")
                self.register_theme(Theme(
                    theme_name,
                    primary=color(colors["primary"], "#fab283"),
                    secondary=color(colors["secondary"], "#5c9cf5"),
                    accent=color(colors["accent"], "#9d7cd8"),
                    warning=color(colors["warning"], "#f5a742"),
                    error=color(colors["error"], "#e06c75"),
                    success=color(colors["success"], "#7fd88f"),
                    foreground=color(colors["foreground"], "#eeeeee" if dark else "#1a1a1a"),
                    background=bg,
                    surface=surface,
                    panel=panel,
                    dark=dark,
                    variables={
                        "oc-muted": colors["muted"],
                        "oc-border": colors["border"],
                        "oc-border-active": colors["border_active"],
                        "oc-border-subtle": colors["border_subtle"],
                        "oc-info": colors["info"],
                        "oc-added": colors["diff_added"],
                        "oc-removed": colors["diff_removed"],
                    },
                ))

    def _apply_theme(self) -> None:
        base = self.cfg.get("theme", "opencode")
        if base not in THEMES:
            base = "opencode"
        mode = self.cfg.get("theme_mode", "dark")
        name = f"oc-{base}" + ("" if mode == "dark" else "-light")
        if name not in self.available_themes:
            name = f"oc-{base}"
        self.theme = name

    # ---------------- config persistence ----------------

    def _sync_from_cfg(self) -> None:
        self.backend_url = normalize_url(self.cfg["backend_url"])
        self.ssh_user = self.cfg["ssh_user"]
        self.ssh_host = self.cfg["ssh_host"]
        self.ssh_port = int(self.cfg.get("ssh_port", 22))
        self.ini_path = self.cfg["ini_path"]
        self.models_dir = self.cfg["models_dir"] or str(Path(self.ini_path).parent)
        self.log_path = self.cfg["log_path"]
        self.router_cmd = self.cfg["router_cmd"]

    def _persist(self) -> None:
        self.cfg.update(
            backend_url=self.backend_url,
            ssh_host=self.ssh_host,
            ssh_user=self.ssh_user,
            ssh_port=self.ssh_port,
            ini_path=self.ini_path,
            models_dir=self.models_dir,
            log_path=self.log_path,
            router_cmd=self.router_cmd,
        )
        save_config(self.cfg)

    def _auth_headers(self) -> dict[str, str]:
        token = (self.cfg.get("backend_token") or "").strip()
        return {"Authorization": f"Bearer {token}"} if token else {}

    # ---------------- layout ----------------

    def get_system_commands(self, screen) -> Iterable[SystemCommand]:
        yield from super().get_system_commands(screen)
        yield SystemCommand("Refresh everything", "Status, logs, ssh, config, downloads",
                            self.action_refresh_all)
        yield SystemCommand("Change theme", "Pick an OpenCode colour theme",
                            self.action_theme)
        yield SystemCommand("Settings", "Backend, SSH and remote paths",
                            self.action_settings)
        yield SystemCommand("Reload models.ini", "Read the preset file again",
                            self.load_ini)
        yield SystemCommand("Scan model files on disk",
                            "Find .gguf files not registered in models.ini",
                            self.scan_local_models)
        yield SystemCommand("Reload HuggingFace list", "Re-run the download search",
                            self.hf_search)
        yield SystemCommand("Show logs", "Jump to the router log",
                            self.action_show_logs)
        yield SystemCommand("Restart router", "WARNING: drops active inference sessions",
                            self.ask_restart)
        yield SystemCommand("Toggle sidebar", "Show or hide the sidebar",
                            self.action_toggle_sidebar)
        yield SystemCommand("Help", "Keys and workflow", self.action_show_help)

    def compose(self) -> ComposeResult:
        with Horizontal(id="topbar"):
            yield Static("llama-tui", id="brand")
            yield Static("● backend", id="connchip", classes="chip")
            yield Static("● ssh", id="sshchip", classes="chip")
            yield Static("", id="clock", classes="chip")
        with Horizontal(id="body"):
            with VerticalScroll(id="sidebar"):
                yield Label("BACKEND", classes="section")
                yield Input(value=self.backend_url, id="backendurl", placeholder="https://host")
                with Horizontal(classes="toolbar"):
                    yield Button("Connect", id="connect", variant="primary")
                    yield Button("Settings", id="opensettings")
                yield Label("SSH", classes="section")
                yield Input(value=self.ssh_user, id="sshuser", placeholder="user")
                yield Input(value=self.ssh_host, id="sshhost", placeholder="host")
                with Horizontal(classes="toolbar"):
                    yield Button("Test SSH", id="testssh")
                    yield Button("Logs", id="logs")
                yield Label("MACHINE", classes="section")
                yield Static("(press Test SSH)", id="machineinfo")
                yield Label("SUMMARY", classes="section")
                yield Static("", id="sb-models")
                yield Static("", id="modelsdir")
                yield Label("ACTIONS", classes="section")
                with Horizontal(classes="toolbar"):
                    yield Button("Refresh", id="refresh")
                with Horizontal(classes="toolbar"):
                    yield Button("Theme", id="theme")
                with Horizontal(classes="toolbar"):
                    yield Button("Restart", id="restart", variant="error")
            with TabbedContent(id="mainpane"):
                with TabPane("status", id="tab-status"):
                    yield Static("", id="status-summary")
                    with Horizontal(classes="split"):
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="models-table", cursor_type="row")
                            with Horizontal(classes="toolbar"):
                                yield Button("Load", id="loadmodel", variant="success")
                                yield Button("Unload", id="unloadmodel", variant="warning")
                                yield Button("Test", id="usetest")
                                yield Button("Config", id="useconfig")
                                yield Button("Disk", id="scanlocal")
                        with VerticalScroll(id="detailpanel"):
                            yield Static("[dim]highlight a model to see details[/dim]",
                                         id="model-details")
                    with Vertical(id="logpanel"):
                        with Horizontal(classes="toolbar"):
                            yield Input(placeholder="filter log lines…", id="logfilter")
                            yield Button("Refresh", id="refreshlogs")
                            yield Checkbox("follow", value=bool(self.cfg.get("log_follow", True)),
                                           id="logfollow")
                            yield Checkbox("auto", value=bool(self.cfg.get("log_auto", False)),
                                           id="logauto")
                        yield TextArea("", id="logarea", read_only=True,
                                       show_line_numbers=False)
                with TabPane("download", id="tab-download"):
                    with Horizontal(classes="toolbar"):
                        yield Input(placeholder="search HuggingFace (llama.cpp chat models only)",
                                    value=self.cfg.get("hf_query", "gguf"), id="hfsearch")
                        yield Button("Search", id="hfsearchbtn", variant="primary")
                    with Horizontal(classes="toolbar"):
                        yield Select([(label, value) for label, value in HF_QUICK],
                                     prompt="quick query", id="hfquick", allow_blank=True)
                        yield Select([(label, value) for value, label in HF_SORTS],
                                     value=self.cfg.get("hf_sort", "downloads"),
                                     allow_blank=False, id="hfsort")
                        yield Select([(str(n), n) for n in HF_LIMITS],
                                     value=int(self.cfg.get("hf_limit", 25)),
                                     allow_blank=False, id="hflimit")
                        yield Select([(label, value) for label, value in HF_QUANT_FILTERS],
                                     value="all", allow_blank=False, id="quantfilter")
                    with Horizontal(classes="tables"):
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="repos-table", cursor_type="row")
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="files-table", cursor_type="row")
                    with Horizontal(classes="toolbar"):
                        yield ProgressBar(total=100, id="dlbar", show_eta=True)
                        yield Button("Download", id="dlbtn", variant="success")
                        yield Button("Cancel", id="dlcancel", variant="error")
                    yield Static("", id="dlstatus")
                with TabPane("install", id="tab-install"):
                    yield Static("[dim]attach extras to a preset: vision projector (mmproj), "
                                 "chat template, draft model, or a different quant.[/dim]")
                    with Horizontal(classes="toolbar"):
                        yield Select([], id="instmodel", prompt="which model", classes="grow")
                        yield Button("Check", id="instcheck")
                        yield Button("Guess search", id="instguess")
                    with VerticalScroll(id="featuresscroll"):
                        yield Static("[dim](pick a model to see its features)[/dim]",
                                     id="features")
                    with Horizontal(classes="toolbar"):
                        yield Input(placeholder="search HuggingFace repo", id="instsearch")
                        yield Button("Search", id="instsearchbtn", variant="primary")
                    with Horizontal(classes="toolbar"):
                        yield Select([(label, value) for label, value in INST_TYPE_FILTERS],
                                     value="all", allow_blank=False, id="insttype")
                    with Horizontal(classes="tables"):
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="instrepos", cursor_type="row")
                        with Vertical(classes="tablebox"):
                            yield DataTable(id="instfiles", cursor_type="row")
                    with Horizontal(classes="toolbar"):
                        yield ProgressBar(total=100, id="instbar", show_eta=True)
                        yield Button("Install", id="instinstall", variant="success")
                        yield Button("Cancel", id="instcancel", variant="error")
                    yield Static("", id="inststatus")
                with TabPane("config", id="tab-config"):
                    with Vertical(id="configwrap"):
                        with Horizontal(classes="toolbar"):
                            yield Select([], id="sectionselect", prompt="which model", classes="grow")
                            yield Button("Reload", id="inireload")
                            yield Button("Save", id="inisave", variant="primary")
                            yield Button("Save + Restart", id="inisaverestart", variant="warning")
                            yield Button("Delete", id="delsection", variant="error")
                        with Horizontal(classes="toolbar"):
                            yield Input(placeholder="filter settings…", id="keyfilter")
                            yield Select([(RECIPE_LABELS[rid], rid) for rid in RECIPES],
                                         prompt="recipe", id="recipe", allow_blank=True)
                            yield Button("Preview", id="applyrecipe", variant="success")
                        yield Static("", id="recipedesc")
                        with VerticalScroll(id="configscroll"):
                            yield Static("[dim]models.ini = server settings. [*] = defaults for "
                                         "every model, [name] = one model. Settings are llama.cpp "
                                         "flags such as temp or ctx-size.[/dim]")
                            yield Label("settings for this model", classes="section")
                            yield Vertical(id="keys")
                            with Horizontal(classes="toolbar"):
                                yield Input(placeholder="setting, e.g. temp", id="newkey")
                                yield Input(placeholder="value, e.g. 0.7", id="newvalue")
                                yield Button("Add", id="addkey", variant="primary")
                                yield Button("Pick key…", id="pickkey")
                            Rule()
                            yield Label("new model", classes="section")
                            with Horizontal(classes="toolbar"):
                                yield Input(placeholder="model name (opencode asks for this)",
                                            id="newsection")
                                yield Button("Add", id="addsection")
                            with Horizontal(classes="toolbar"):
                                yield Input(placeholder="gguf file path on server",
                                            id="newmodel")
                                yield Button("Browse…", id="browsemodel")
                                yield Button("Add model", id="addsectionmodel")
                            with Horizontal(classes="toolbar"):
                                yield Input(placeholder="new name to duplicate this section",
                                            id="dupsectionname")
                                yield Button("Duplicate section", id="dupsection")
                with TabPane("test", id="tab-test"):
                    with Horizontal(classes="toolbar"):
                        yield Select([], id="testmodel", prompt="model", classes="grow")
                        yield Select([(str(n), n) for n in (32, 64, 128, 256, 512, 1024, 2048)],
                                     value=int(self.cfg.get("test_max_tokens", 256)),
                                     allow_blank=False, id="testmaxtokens")
                        yield Select([(str(v), v) for v in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0)],
                                     value=float(self.cfg.get("test_temperature", 0.2)),
                                     allow_blank=False, id="testtemp")
                        yield Checkbox("stream", value=bool(self.cfg.get("test_stream", True)),
                                       id="teststream")
                    with VerticalScroll(id="testscroll"):
                        yield TextArea("Reply with exactly one word: ok", id="testprompt")
                        with Horizontal(id="test-btns", classes="toolbar"):
                            yield Button("Send prompt", id="testbtn", variant="success")
                            yield Button("Stop", id="testcancel", variant="error")
                            yield Button("Clear", id="testclear")
                        yield Static("", id="testmeta")
                        yield Static("", id="testresult", markup=False)
        yield Static("ready", id="statusbar")
        yield Footer()

    def on_mount(self) -> None:
        self._apply_theme()
        models = self.query_one("#models-table", DataTable)
        models.add_columns("model", "state", "ctx", "source")
        self.query_one("#files-table", DataTable).add_columns("file", "size")
        self.query_one("#repos-table", DataTable).add_columns("repo", "downloads", "task")
        self.query_one("#instrepos", DataTable).add_columns("repo", "downloads", "task")
        self.query_one("#instfiles", DataTable).add_columns("file", "size")
        self._update_chips()
        self._set_status("ready — connecting…")
        self.set_interval(1.0, self._tick)
        self._apply_responsive()
        self.connect()
        self.hf_search()
        if bool(self.cfg.get("log_auto", False)):
            self._set_log_auto(True)

    def on_unmount(self) -> None:
        self._closing = True

    def on_resize(self, event) -> None:
        self._apply_responsive(event.size.width, event.size.height)

    def _apply_responsive(self, width: int | None = None,
                          height: int | None = None) -> None:
        try:
            width = self.size.width if width is None else width
            height = self.size.height if height is None else height
        except Exception:
            return
        screen = self.screen
        screen.set_class(width >= 110, "wide")
        screen.set_class(width < 110, "narrow")
        screen.set_class(width < 76, "tiny")
        screen.set_class(width < 45, "micro")
        screen.set_class(height < 30, "short")
        try:
            sidebar = self.query_one("#sidebar")
            if width < 104:
                sidebar.add_class("sidebar-hidden")
            elif not self._sidebar_hidden_by_user:
                sidebar.remove_class("sidebar-hidden")
        except Exception:
            pass

    def _tick(self) -> None:
        try:
            self.query_one("#clock", Static).update(time.strftime("%H:%M:%S"))
        except Exception:
            pass

    def _update_chips(self) -> None:
        try:
            conn = self.query_one("#connchip", Static)
            if self.backend_up:
                conn.update("[green]●[/green] backend up")
            else:
                conn.update("[red]●[/red] backend down")
            ssh = self.query_one("#sshchip", Static)
            if self.ssh_ok:
                ssh.update("[green]●[/green] ssh ok")
            else:
                ssh.update("[red]●[/red] ssh")
        except Exception:
            pass

    def _set_status(self, text: str) -> None:
        self._status_text = text
        self._last_status = text
        try:
            self.query_one("#statusbar", Static).update(text)
        except Exception:
            pass

    # ---------------- actions ----------------

    def action_toggle_sidebar(self) -> None:
        try:
            sidebar = self.query_one("#sidebar")
            hidden = sidebar.has_class("sidebar-hidden")
            sidebar.set_class(not hidden, "sidebar-hidden")
            self._sidebar_hidden_by_user = not hidden
        except Exception:
            pass

    def action_refresh_all(self) -> None:
        self.connect()

    def action_show_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_settings(self) -> None:
        self.open_settings()

    def action_theme(self) -> None:
        self.pick_theme()

    def action_show_logs(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-status"
        try:
            self.query_one("#logarea", TextArea).focus()
        except Exception:
            pass

    def action_tab_status(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-status"

    def action_tab_download(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-download"

    def action_tab_install(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-install"

    def action_tab_config(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-config"

    def action_tab_test(self) -> None:
        self.query_one("#mainpane", TabbedContent).active = "tab-test"

    def action_tab_settings(self) -> None:
        self.action_settings()

    # ---------------- ssh plumbing ----------------

    async def _ssh(self, cmd: str, timeout: float = 60) -> tuple[int, str, str]:
        args = [
            "ssh",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=8",
        ]
        if os.name != "nt":
            # connection multiplexing via a unix domain socket; the bundled
            # Win32-OpenSSH client does not support ControlMaster/ControlPath
            digest = hashlib.sha1(
                f"{self.ssh_user}@{self.ssh_host}:{self.ssh_port}".encode()).hexdigest()[:12]
            args += [
                "-o", "ControlMaster=auto",
                "-o", f"ControlPath=/tmp/llamatui-cm-{digest}",
                "-o", "ControlPersist=300",
            ]
        args += [
            "-p", str(self.ssh_port),
            f"{self.ssh_user}@{self.ssh_host}", cmd,
        ]
        try:
            proc = await asyncio.create_subprocess_exec(
                *args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        except FileNotFoundError:
            hint = (" — install the Windows OpenSSH client "
                    "(Settings → System → Optional features)"
                    if os.name == "nt" else "")
            return 127, "", f"ssh executable not found{hint}"
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.wait()
            return 124, "", f"ssh timeout after {timeout}s"
        return proc.returncode or 0, out_b.decode(errors="replace"), err_b.decode(errors="replace")

    async def _ssh_value(self, cmd: str, timeout: float = 30) -> tuple[int, str]:
        rc, out, err = await self._ssh(cmd, timeout)
        return rc, (out.strip() if rc == 0 else err.strip())

    def _remote_exists(self, path: str) -> Any:
        return self._ssh(f"test -e {shlex.quote(path)} && echo EXISTS || echo MISSING")

    # ---------------- global events ----------------

    def on_button_pressed(self, event: Button.Pressed) -> None:
        bid = event.button.id or ""
        if bid.startswith("del-"):
            self._collect_keys()
            try:
                self.ini.remove(int(bid[4:]))
            except (ValueError, IndexError):
                return
            self._mark_dirty()
            self.render_keys()
            self._set_status("setting removed — press Save to write")
            return
        if bid.startswith("pick-"):
            self.pick_existing_value(int(bid[5:]))
            return

        routes = {
            "connect": self._connect_from_sidebar,
            "opensettings": self.open_settings,
            "restart": self.ask_restart,
            "testssh": self._test_ssh_from_sidebar,
            "logs": self.fetch_logs,
            "refresh": self.action_refresh_all,
            "theme": self.pick_theme,
            "refreshlogs": self.fetch_logs,
            "loadmodel": self.load_selected_model,
            "unloadmodel": self.unload_selected_model,
            "usetest": self.use_selected_for_test,
            "useconfig": self.use_selected_for_config,
            "scanlocal": self.scan_local_models,
            "hfsearchbtn": self.hf_search,
            "dlbtn": self.start_download,
            "dlcancel": self.cancel_download,
            "instsearchbtn": self.inst_search,
            "instcheck": self.inst_features,
            "instguess": self.inst_guess,
            "instinstall": self.inst_install,
            "instcancel": self.cancel_install,
            "applyrecipe": self.preview_recipe,
            "inireload": self.load_ini,
            "inisave": self.save_ini,
            "inisaverestart": self.save_and_restart,
            "delsection": self.delete_section,
            "addkey": self.add_key,
            "pickkey": self.pick_new_key,
            "addsection": lambda: self.add_section(None),
            "addsectionmodel": lambda: self.add_section(
                self.query_one("#newmodel", Input).value.strip() or None),
            "browsemodel": self.browse_model,
            "dupsection": self.duplicate_section,
            "testbtn": self.send_test,
            "testclear": self.clear_test,
            "testcancel": self.cancel_test,
        }
        handler = routes.get(bid)
        if handler:
            handler()

    def _connect_from_sidebar(self) -> None:
        self.backend_url = normalize_url(
            self.query_one("#backendurl", Input).value)
        self._persist()
        self.connect()

    def _test_ssh_from_sidebar(self) -> None:
        self.ssh_user = self.query_one("#sshuser", Input).value.strip() or self.ssh_user
        self.ssh_host = self.query_one("#sshhost", Input).value.strip() or self.ssh_host
        self._persist()
        self.test_ssh()

    def on_input_changed(self, event: Input.Changed) -> None:
        iid = event.input.id or ""
        if iid.startswith("kv-") and not self._rendering:
            try:
                idx = int(iid[3:])
            except ValueError:
                idx = -1
            current = next((v for i, _k, v in self.ini.kv_items(self._rendered_section)
                            if i == idx), None)
            if current is not None and current != event.value:
                self._mark_dirty()
        elif iid == "keyfilter":
            self._collect_keys()
            self.render_keys()
        elif iid == "logfilter":
            self._render_logs()
        elif iid == "filefilter":
            self._render_hf_files()
        elif iid == "instfilefilter":
            self._render_inst_files()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        iid = event.input.id or ""
        if iid == "hfsearch":
            self.hf_search()
        elif iid == "instsearch":
            self.inst_search()
        elif iid == "newkey":
            self.add_key()
        elif iid == "newvalue":
            self.add_key()
        elif iid == "newsection":
            self.add_section(None)
        elif iid == "newmodel":
            self.add_section(event.value.strip() or None)
        elif iid == "dupsectionname":
            self.duplicate_section()
        elif iid == "logfilter":
            self._render_logs()

    def on_select_changed(self, event: Select.Changed) -> None:
        iid = event.select.id or ""
        if iid == "sectionselect" and select_value(event.select):
            self._collect_keys()
            self.render_keys()
        elif iid == "instmodel" and select_value(event.select):
            self.inst_features()
        elif iid == "recipe" and select_value(event.select) in RECIPES:
            self._recipe_desc(RECIPES[select_value(event.select)])
        elif iid == "hfquick" and select_value(event.select):
            query = select_value(event.select)
            self.query_one("#hfsearch", Input).value = query
            self.hf_search()
        elif iid == "hfsort":
            self.cfg["hf_sort"] = select_value(event.select) or "downloads"
            self._persist()
        elif iid == "hflimit":
            self.cfg["hf_limit"] = int(select_value(event.select) or 25)
            self._persist()
        elif iid == "quantfilter":
            self._render_hf_files()
        elif iid == "insttype":
            self._render_inst_files()
        elif iid == "testmaxtokens":
            self.cfg["test_max_tokens"] = int(select_value(event.select) or 256)
            self._persist()
        elif iid == "testtemp":
            self.cfg["test_temperature"] = float(select_value(event.select) or 0.2)
            self._persist()
        elif iid == "testmodel":
            pass

    def on_checkbox_changed(self, event: Checkbox.Changed) -> None:
        iid = event.checkbox.id or ""
        if iid == "logfollow":
            self.cfg["log_follow"] = bool(event.value)
            self._render_logs()
            self._persist()
        elif iid == "logauto":
            self.cfg["log_auto"] = bool(event.value)
            self._set_log_auto(bool(event.value))
            self._persist()
        elif iid == "teststream":
            self.cfg["test_stream"] = bool(event.value)
            self._persist()

    def _set_log_auto(self, enabled: bool) -> None:
        if self._log_timer is not None:
            try:
                self._log_timer.stop()
            except Exception:
                pass
            self._log_timer = None
        if enabled:
            self._log_timer = self.set_interval(8.0, self.fetch_logs)

    def on_data_table_row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.data_table.id == "models-table":
            row = event.cursor_row
            if 0 <= row < len(self._models):
                self._selected_model_id = str(self._models[row].get("id", ""))
                self._show_model_details(self._models[row])

    def on_data_table_row_selected(self, event: DataTable.RowSelected) -> None:
        tid = event.data_table.id
        if tid == "models-table":
            row = event.cursor_row
            if 0 <= row < len(self._models):
                self._selected_model_id = str(self._models[row].get("id", ""))
                self._show_model_details(self._models[row])
        elif tid == "repos-table":
            row = event.cursor_row
            if 0 <= row < len(self._hf_repos):
                self._hf_repo = str(self._hf_repos[row].get("id", ""))
                self.hf_files()
        elif tid == "files-table":
            row = event.cursor_row
            if 0 <= row < len(self._visible_hf_files()):
                self._set_status(f"selected {self._visible_hf_files()[row]['path']} — press Download")
        elif tid == "instrepos":
            row = event.cursor_row
            if 0 <= row < len(self._inst_repos):
                self._inst_repo = str(self._inst_repos[row].get("id", ""))
                self.inst_files()
        elif tid == "instfiles":
            files = self._visible_inst_files()
            row = event.cursor_row
            if 0 <= row < len(files):
                self.query_one("#inststatus", Static).update(
                    f"selected {files[row]['path']} — press Install")

    # ---------------- backend status ----------------

    @work(exclusive=True, group="connect")
    async def connect(self) -> None:
        self._set_status(f"checking {self.backend_url} …")
        ok = await self._fetch_models()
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

    async def _fetch_models(self) -> bool:
        url = self.backend_url
        data: list[dict] = []
        try:
            async with httpx.AsyncClient(timeout=self._client_timeout(10),
                                         headers=self._auth_headers()) as client:
                health = await client.get(f"{url}/health")
                health.raise_for_status()
                resp = await client.get(f"{url}/models")
                if resp.status_code == 404:
                    resp = await client.get(f"{url}/v1/models")
                resp.raise_for_status()
                payload = resp.json()
                data = payload.get("data", []) if isinstance(payload, dict) else []
        except Exception as exc:
            self.backend_up = False
            self._models = []
            self._update_model_table()
            self._update_chips()
            self._set_status(f"backend down: {short(str(exc), 160)}")
            return False
        self.backend_up = True
        self._models = [m for m in data if isinstance(m, dict)]
        self._last_models_refresh = time.time()
        self._update_model_table()
        self._update_model_selects()
        self._update_chips()
        loaded = sum(1 for m in self._models
                     if str((m.get("status") or {}).get("value", "")) == "loaded")
        self._set_status(
            f"backend up — {len(self._models)} preset(s), {loaded} loaded · {self.backend_url}")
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
            status = model.get("status") or {}
            state = str(status.get("value", "?"))
            table.add_row(
                str(model.get("id", "?")),
                state,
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
            states = [str((m.get("status") or {}).get("value", "?")) for m in self._models]
            loaded = states.count("loaded")
            loading = states.count("loading")
            summary = f"{len(self._models)} presets · {loaded} loaded"
            if loading:
                summary += f" · {loading} loading"
            url_text = self.backend_url if self.size.width >= 80 else short(self.backend_url, 30)
            summary += f" · {escape(url_text)}"
            self.query_one("#status-summary", Static).update(summary)
            self.query_one("#sb-models", Static).update(
                f"{len(self._models)} presets · {loaded} loaded")
        except Exception:
            pass
        self._update_model_actions()

    def _update_model_actions(self) -> None:
        try:
            model = self._selected_model()
            state = str((model or {}).get("status", {}).get("value", ""))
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
        state = str(status.get("value", "?"))
        arch = model.get("architecture") or {}
        lines = [
            f"[b]{escape(str(model.get('id', '?')))}[/b]",
            f"[dim]state[/dim]      {state}",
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
        self._set_status(f"{action}ing {model_id} …")
        try:
            async with httpx.AsyncClient(timeout=self._client_timeout(30),
                                         headers=self._auth_headers()) as client:
                resp = await client.post(
                    f"{self.backend_url}/models/{action}", json={"model": model_id})
                resp.raise_for_status()
                payload = resp.json() if resp.content else {}
        except Exception as exc:
            self._set_status(f"{action} failed: {short(str(exc), 160)}")
            self.notify(f"{action} failed: {exc}", severity="error")
            return
        if isinstance(payload, dict) and payload.get("success") is False:
            self.notify(f"{action} failed: {payload}", severity="error")
            return
        self._set_status(f"{action} requested for {model_id}")
        self.notify(f"{action} requested: {model_id}")
        await asyncio.sleep(1.0)
        await self._fetch_models()

    @work(exclusive=True, group="sse")
    async def stream_events(self) -> None:
        """Follow /models/sse so load/download state updates live."""
        backoff = 3
        while not self._closing:
            try:
                async with httpx.AsyncClient(timeout=None,
                                             headers=self._auth_headers()) as client:
                    async with client.stream("GET", f"{self.backend_url}/models/sse") as resp:
                        if resp.status_code == 404:
                            return
                        resp.raise_for_status()
                        backoff = 3
                        async for line in resp.aiter_lines():
                            if self._closing:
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
                if self._closing:
                    return
                await asyncio.sleep(backoff)
                backoff = min(30, backoff * 2)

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
        rc, out, err = await self._ssh(
            f"tail -n 400 {shlex.quote(self.log_path)} 2>/dev/null")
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
        models_dir = shlex.quote(self.models_dir)
        script = (
            f"echo ---DISK---; df -h {models_dir} | tail -1; "
            "echo ---GPU---; nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu "
            "--format=csv,noheader 2>/dev/null || echo 'no nvidia-smi'; "
            "echo ---PROC---; pgrep -af 'llama serve' | head -2"
        )
        rc, out, err = await self._ssh(script, timeout=30)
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
        if procs:
            lines.append(f"[green]router running[/green]")
        else:
            lines.append("[red]router not running[/red]")
        try:
            self.query_one("#machineinfo", Static).update("\n".join(lines))
            self.query_one("#modelsdir", Static).update(
                f"[dim]{escape(self.models_dir)}[/dim]\n[dim]{escape(self.log_path)}[/dim]")
        except Exception:
            pass
        self._set_status("ssh ok")

    # ---------------- huggingface ----------------

    @work(exclusive=True, group="hf")
    async def hf_search(self) -> None:
        try:
            query = self.query_one("#hfsearch", Input).value.strip()
        except Exception:
            query = ""
        if not query:
            self.notify("type a search query first", severity="error")
            return
        sort = select_value(self.query_one("#hfsort", Select)) or "downloads"
        try:
            limit = int(select_value(self.query_one("#hflimit", Select)) or 25)
        except ValueError:
            limit = 25
        self.cfg["hf_query"] = query
        self.cfg["hf_sort"] = sort
        self.cfg["hf_limit"] = limit
        self._persist()
        self._set_status(f"searching HuggingFace for {query!r} …")
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.get(
                    f"{HF_API}/models",
                    params={"search": query, "sort": sort, "direction": -1,
                            "limit": 100, "filter": "gguf"})
                resp.raise_for_status()
                payload = resp.json()
                raw = payload if isinstance(payload, list) else []
        except Exception as exc:
            self._set_status(f"hf search failed: {short(str(exc), 140)}")
            self.notify(str(exc), severity="error")
            return
        compatible = [repo for repo in raw if repo_is_llama_compatible(repo)]
        skipped = len(raw) - len(compatible)
        self._hf_repos = compatible[:limit]
        table = self.query_one("#repos-table", DataTable)
        table.clear()
        if not self._hf_repos:
            table.add_row("(no compatible repos)", "")
        for repo in self._hf_repos:
            table.add_row(str(repo.get("id", "?")),
                          f"{int(repo.get('downloads') or 0):,}",
                          str(repo.get("pipeline_tag") or "text-generation"))
        self.query_one("#files-table", DataTable).clear()
        self._hf_files = []
        self._hf_repo = ""
        suffix = f" · hid {skipped} non-chat repo(s)" if skipped else ""
        self._set_status(
            f"{len(self._hf_repos)} llama.cpp-compatible repos — pick one to list GGUF files{suffix}")

    @work(exclusive=True, group="hf")
    async def hf_files(self) -> None:
        if not self._hf_repo:
            return
        self._set_status(f"listing files in {self._hf_repo} …")
        try:
            async with httpx.AsyncClient(timeout=25) as client:
                resp = await client.get(
                    f"{HF_API}/models/{self._hf_repo}/tree/main",
                    params={"recursive": "true"})
                resp.raise_for_status()
                entries = resp.json()
        except Exception as exc:
            self._set_status(f"file listing failed: {short(str(exc), 140)}")
            return
        files = [e for e in entries
                 if isinstance(e, dict) and e.get("path", "").endswith(".gguf")
                 and "mmproj" not in e.get("path", "").lower()
                 and e.get("size")]
        files.sort(key=lambda f: (f["path"].lower(), f["path"]))
        self._hf_files = files
        self._render_hf_files()
        task = str(self._repo_meta(self._hf_repo).get("pipeline_tag") or "")
        warning = task_warning(task)
        suffix = f" · {warning}" if warning else (f" · {task}" if task else "")
        self._set_status(
            f"{len(files)} GGUF files — pick one, press Download{suffix}")
        if warning:
            self.notify(warning, severity="warning")

    def _repo_meta(self, repo_id: str) -> dict:
        for repo in self._hf_repos + self._inst_repos:
            if str(repo.get("id", "")) == repo_id:
                return repo
        return {}

    async def _confirm_task_compatible(self, repo_id: str) -> bool:
        task = str(self._repo_meta(repo_id).get("pipeline_tag") or "")
        if not task_warning(task):
            return True
        return await self.push_screen_wait(ConfirmScreen(
            "Not a llama.cpp chat model",
            f"[b]{escape(repo_id)}[/b] is tagged [b]{escape(task)}[/b].\n\n"
            "llama serve only loads chat/text-generation GGUF models. A diffusion, "
            "video or audio model will download but cannot be registered as a preset.\n\n"
            "Download anyway for use with another tool?",
            danger=False, yes="Download anyway"))

    def _visible_hf_files(self) -> list[dict]:
        try:
            mode = select_value(self.query_one("#quantfilter", Select)) or "all"
        except Exception:
            mode = "all"
        if mode == "all":
            return list(self._hf_files)
        if mode == "mmproj":
            return [f for f in self._hf_files if "mmproj" in f["path"].lower()]
        return [f for f in self._hf_files if mode in f["path"].upper()]

    def _render_hf_files(self) -> None:
        try:
            table = self.query_one("#files-table", DataTable)
        except Exception:
            return
        table.clear()
        files = self._visible_hf_files()
        if not files:
            table.add_row("(no matching files)", "")
        for f in files:
            table.add_row(str(f.get("path", "?")), human_size(f.get("size")))
        if self._hf_files:
            self._set_status(f"{len(files)} shown of {len(self._hf_files)} GGUF files")

    @work(exclusive=True, group="inst")
    async def inst_search(self) -> None:
        query = self.query_one("#instsearch", Input).value.strip()
        if not query:
            self.notify("type a search query first", severity="error")
            return
        self._set_status(f"searching HuggingFace for {query!r} …")
        try:
            async with httpx.AsyncClient(timeout=20) as client:
                resp = await client.get(
                    f"{HF_API}/models",
                    params={"search": query, "sort": "downloads",
                            "direction": -1, "limit": 100, "filter": "gguf"})
                resp.raise_for_status()
                payload = resp.json()
                raw = payload if isinstance(payload, list) else []
        except Exception as exc:
            self._set_status(f"hf search failed: {short(str(exc), 140)}")
            self.notify(str(exc), severity="error")
            return
        compatible = [repo for repo in raw if repo_is_llama_compatible(repo)]
        skipped = len(raw) - len(compatible)
        self._inst_repos = compatible[:50]
        table = self.query_one("#instrepos", DataTable)
        table.clear()
        if not self._inst_repos:
            table.add_row("(no compatible repos)", "")
        for repo in self._inst_repos:
            table.add_row(str(repo.get("id", "?")),
                          f"{int(repo.get('downloads') or 0):,}",
                          str(repo.get("pipeline_tag") or "text-generation"))
        self.query_one("#instfiles", DataTable).clear()
        self._inst_files = []
        self._inst_repo = ""
        suffix = f" · hid {skipped} non-chat repo(s)" if skipped else ""
        self._set_status(
            f"{len(self._inst_repos)} llama.cpp-compatible repos — pick one to list files{suffix}")

    @work(exclusive=True, group="inst")
    async def inst_files(self) -> None:
        if not self._inst_repo:
            return
        self._set_status(f"listing files in {self._inst_repo} …")
        try:
            async with httpx.AsyncClient(timeout=25) as client:
                resp = await client.get(
                    f"{HF_API}/models/{self._inst_repo}/tree/main",
                    params={"recursive": "true"})
                resp.raise_for_status()
                entries = resp.json()
        except Exception as exc:
            self._set_status(f"file listing failed: {short(str(exc), 140)}")
            return
        files = [e for e in entries
                 if isinstance(e, dict) and e.get("size")
                 and e.get("path", "").endswith((".gguf", ".jinja"))]
        files.sort(key=lambda f: (f["path"].lower(), f["path"]))
        self._inst_files = files
        self._render_inst_files()
        self._set_status(f"{len(files)} installable files — pick one, press Install")

    def _visible_inst_files(self) -> list[dict]:
        try:
            mode = select_value(self.query_one("#insttype", Select)) or "all"
        except Exception:
            mode = "all"
        if mode == "gguf":
            return [f for f in self._inst_files if f["path"].endswith(".gguf")]
        if mode == "jinja":
            return [f for f in self._inst_files if f["path"].endswith(".jinja")]
        return list(self._inst_files)

    def _render_inst_files(self) -> None:
        try:
            table = self.query_one("#instfiles", DataTable)
        except Exception:
            pass
        else:
            table.clear()
            files = self._visible_inst_files()
            if not files:
                table.add_row("(no matching files)", "")
            for f in files:
                table.add_row(str(f.get("path", "?")), human_size(f.get("size")))
            if self._inst_files:
                self._set_status(f"{len(files)} shown of {len(self._inst_files)} installable files")

    def inst_current_model(self) -> str:
        try:
            return select_value(self.query_one("#instmodel", Select))
        except Exception:
            return ""

    def _inst_guess_search(self) -> None:
        section = self.inst_current_model()
        if not section:
            return
        path = self.ini.section_values(section).get("model", "")
        name = Path(path).name if path else section
        clean = re.split(r"[-_.](?:UD[-_.])?Q\d", name)[0]
        clean = clean.removesuffix(".gguf").replace("_", " ").strip()
        self.query_one("#instsearch", Input).value = clean

    @work(group="inst")
    async def inst_guess(self) -> None:
        self._inst_guess_search()
        self.inst_search()

    # ---------------- downloads ----------------

    def _download_dest(self, filename: str, prefer_templates: bool = False) -> str:
        name = Path(filename).name
        folder = self.models_dir
        if prefer_templates:
            folder = str(Path(self.models_dir) / "templates")
        return str(Path(folder) / name)

    async def _prepare_destination(self, dest: str, size: int) -> str:
        """Return fresh/resume/restart/skip/cancel for an existing destination."""
        rc, out, _ = await self._ssh(
            f"stat -c %s {shlex.quote(dest)} 2>/dev/null || echo 0")
        try:
            existing = int((out.strip().splitlines() or ["0"])[0] or 0)
        except ValueError:
            existing = 0
        if existing <= 0:
            return "fresh"
        complete = abs(existing - size) <= max(1, size * 0.01) if size else False
        oversize = size > 0 and existing > size * 1.01
        if oversize:
            options = [
                ("restart", "Delete and re-download",
                 f"got {human_size(existing)}, expected {human_size(size)}"),
                ("cancel", "Cancel", "leave the file alone"),
            ]
            title = "File size mismatch — likely corrupt"
        elif complete:
            options = [
                ("skip", "Keep existing", f"{human_size(existing)} — already complete"),
                ("restart", "Overwrite", "delete it and download again"),
                ("cancel", "Cancel", "change nothing"),
            ]
            title = "File already complete"
        else:
            options = [
                ("resume", "Resume download", f"{human_size(existing)} of {human_size(size)}"),
                ("restart", "Restart download", "delete the partial file"),
                ("cancel", "Cancel", "keep the partial file"),
            ]
            title = "Partial download found"
        choice = await self.push_screen_wait(PickerScreen(
            title, [(value, label, desc) for value, label, desc in options],
            subtitle=dest))
        if choice == "restart":
            await self._ssh(f"rm -f {shlex.quote(dest)}")
            return "restart"
        if choice in ("resume", "skip"):
            return choice
        return "cancel"

    def _file_shards(self, files: list[dict], selected: dict) -> list[dict]:
        """Expand "name-00001-of-00002.gguf" into every sibling shard."""
        path = str(selected.get("path", ""))
        name = Path(path).name
        match = re.search(r"-\d{5}-of-\d{5}\.gguf$", name)
        if not match:
            return [selected]
        directory = str(Path(path).parent)
        base = name[:match.start()]
        shards = [
            f for f in files
            if str(Path(str(f.get("path", ""))).parent) == directory
            and Path(str(f.get("path", ""))).name.startswith(base + "-")
            and re.search(r"-\d{5}-of-\d{5}\.gguf$", Path(str(f.get("path", ""))).name)
        ]
        def part(f: dict) -> int:
            found = re.search(r"-(\d{5})-of-\d{5}\.gguf$", Path(str(f.get("path", ""))).name)
            return int(found.group(1)) if found else 0
        shards.sort(key=part)
        return shards or [selected]

    @work(group="dl")
    async def start_download(self) -> None:
        if "dl" in self._active_downloads:
            self.notify("a download is already running", severity="warning")
            return
        files = self._visible_hf_files()
        try:
            row = self.query_one("#files-table", DataTable).cursor_row
        except Exception:
            row = -1
        if not (0 <= row < len(files)):
            self.notify("pick a file first", severity="error")
            return
        if not self.ssh_ok:
            self.notify("ssh not verified — press Test SSH", severity="error")
            return
        self._download_cancelled.discard("dl")
        selected = files[row]
        shards = self._file_shards(self._hf_files or files, selected)
        total_size = sum(int(f.get("size") or 0) for f in shards)
        overall_base = 0
        first_dest = ""
        for index, f in enumerate(shards):
            fname = Path(str(f["path"])).name
            dest = self._download_dest(fname)
            if index == 0:
                first_dest = dest
            size = int(f.get("size") or 0)
            plan = await self._prepare_destination(dest, size)
            if plan == "cancel":
                self._set_status("download cancelled")
                return
            if plan == "skip":
                overall_base += size
                continue
            url = f"https://huggingface.co/{self._hf_repo}/resolve/main/{f['path']}"
            label = fname if len(shards) == 1 else f"{fname} ({index + 1}/{len(shards)})"
            ok = await self._run_download(
                "dl", url, dest, size, "#dlbar", "#dlstatus", label,
                overall_total=total_size, overall_base=overall_base)
            if not ok:
                if "dl" in self._download_cancelled:
                    self._set_status("download cancelled (partial file kept for resume)")
                    self.query_one("#dlstatus", Static).update(
                        "cancelled — partial file kept for resume")
                else:
                    self._set_status("download incomplete — check the remote wget log")
                    self.query_one("#dlstatus", Static).update(
                        "INCOMPLETE — see /tmp/llamatui-wget-*.log on the server")
                return
            overall_base += size
        self._set_status(f"downloaded {first_dest}")
        self.notify(f"done: {first_dest}")
        suffix = f" (+{len(shards) - 1} shards)" if len(shards) > 1 else ""
        self.query_one("#dlstatus", Static).update(f"complete: {first_dest}{suffix}")
        self.query_one("#newmodel", Input).value = first_dest
        self.query_one("#newsection", Input).value = self._default_preset_name(first_dest)
        task = str(self._repo_meta(self._hf_repo).get("pipeline_tag") or "")
        if task_warning(task):
            self.notify(f"saved {first_dest}; {task_warning(task)} — no preset offered",
                        severity="warning")
        else:
            await self._offer_add_preset(first_dest)

    @work(group="inst")
    async def inst_install(self) -> None:
        if "inst" in self._active_downloads:
            self.notify("an install download is already running", severity="warning")
            return
        files = self._visible_inst_files()
        try:
            row = self.query_one("#instfiles", DataTable).cursor_row
        except Exception:
            row = -1
        if not (0 <= row < len(files)):
            self.notify("pick a file first", severity="error")
            return
        if not self.ssh_ok:
            self.notify("ssh not verified — press Test SSH", severity="error")
            return
        if not await self._confirm_task_compatible(self._hf_repo):
            return
        f = files[row]
        fname = Path(str(f["path"])).name
        lower = fname.lower()
        is_template = lower.endswith(".jinja")
        dest = self._download_dest(fname, prefer_templates=is_template)
        url = f"https://huggingface.co/{self._inst_repo}/resolve/main/{f['path']}"
        plan = await self._prepare_destination(dest, int(f["size"]))
        if plan == "cancel":
            return
        if plan == "skip":
            self.query_one("#inststatus", Static).update(f"already complete: {dest}")
            return
        self._download_cancelled.discard("inst")
        self.query_one("#instbar", ProgressBar).update(progress=0)
        ok = await self._run_download("inst", url, dest, int(f["size"]),
                                      "#instbar", "#inststatus", fname)
        if not ok:
            self._set_status("install download incomplete")
            self.query_one("#inststatus", Static).update(
                "INCOMPLETE — see /tmp/llamatui-wget-*.log on the server")
            return

        section = self.inst_current_model()
        if not section:
            self.query_one("#inststatus", Static).update(
                f"complete: {dest} (no model selected — file not wired up)")
            self.notify(f"downloaded to {dest} (nothing wired up)", severity="warning")
            return

        if "mmproj" in lower and lower.endswith(".gguf"):
            options = [("mmproj", "Set as mmproj", "attach vision projector to this preset"),
                       ("skip", "Skip", "keep the file, change nothing")]
            title = "Attach vision projector?"
            body = f"Set mmproj = {dest} on [{section}]?"
        elif is_template:
            options = [("template", "Use chat template", "set chat-template-file and enable jinja"),
                       ("skip", "Skip", "keep the file, change nothing")]
            title = "Use as chat template?"
            body = f"Set chat-template-file = {dest} on [{section}]?"
        else:
            options = [("replace", "Replace model", "quant swap: point the preset at this file"),
                       ("draft", "Draft model", "use for speculative decoding"),
                       ("skip", "Skip", "keep the file, change nothing")]
            title = "What is this model file for?"
            body = f"{dest}\n\nChoose how to wire it into [{section}]."
        choice = await self.push_screen_wait(PickerScreen(
            title, [(value, label, desc) for value, label, desc in options], subtitle=body))
        if not choice or choice == "skip":
            self.query_one("#inststatus", Static).update(
                f"complete: {dest} (not wired up)")
            return
        if choice == "mmproj":
            self._set_ini_kv(section, "mmproj", dest)
        elif choice == "template":
            self._set_ini_kv(section, "chat-template-file", dest)
            self._set_ini_kv(section, "jinja", "true")
        elif choice == "replace":
            self._set_ini_kv(section, "model", dest)
        elif choice == "draft":
            self._set_ini_kv(section, "model-draft", dest)
        self._mark_dirty()
        if self.current_section() == section:
            self.render_keys()
        self.inst_features()
        self._set_status(f"[{section}] updated — press Save, then Restart to apply")
        self.notify("wired into models.ini — Save + Restart to apply")

    async def _run_download(self, key: str, url: str, dest: str, size: int,
                            bar_id: str, status_id: str, label: str,
                            overall_total: int | None = None,
                            overall_base: int = 0) -> bool:
        """wget -c on the remote box with progress polling. True when complete."""
        parent = shlex.quote(str(Path(dest).parent))
        quoted_dest = shlex.quote(dest)
        tag = hashlib.sha1(dest.encode()).hexdigest()[:10]
        log = f"/tmp/llamatui-wget-{tag}.log"
        pidfile = f"/tmp/llamatui-wget-{tag}.pid"
        # Refuse to start a second writer for the same destination. Two wget
        # processes appending to one -O file produce a corrupt oversized file.
        rc, running, _ = await self._ssh(
            "ps -eo pid=,comm=,args= | awk '$2 == \"wget\"' | "
            f"grep -F -- {shlex.quote(dest)} | head -1")
        if running.strip():
            self._set_status(f"already downloading {Path(dest).name} — wait or cancel first")
            self.notify(f"{Path(dest).name} is already downloading", severity="warning")
            return False
        rc, out, err = await self._ssh(
            f"mkdir -p {parent}; "
            f"rm -f {shlex.quote(log)} {shlex.quote(pidfile)}; "
            f"nohup setsid wget -c --progress=dot:mega {shlex.quote(url)} "
            f"-O {quoted_dest} > {shlex.quote(log)} 2>&1 < /dev/null & "
            f"echo $! > {shlex.quote(pidfile)}; cat {shlex.quote(pidfile)}")
        pid = out.strip().splitlines()[-1] if out.strip() else ""
        if not pid.isdigit():
            self._set_status(f"download failed to start: {short(err, 160)}")
            return False
        self._active_downloads[key] = {
            "dest": dest, "pid": pid, "log": log, "pidfile": pidfile,
            "t0": time.time(), "last_t": time.time(), "last_done": 0,
        }
        bar = self.query_one(bar_id, ProgressBar)
        status = self.query_one(status_id, Static)
        start_pct = (overall_base / overall_total * 100) if overall_total else 0
        bar.update(progress=start_pct)
        status.update(f"downloading {label} — {human_size(size)}")
        last_status = 0.0
        while True:
            if key in self._download_cancelled:
                break
            await asyncio.sleep(1.5)
            rc, out, err = await self._ssh(
                f"S=$(stat -c %s {quoted_dest} 2>/dev/null || echo 0); "
                f"P=$(cat {shlex.quote(pidfile)} 2>/dev/null || echo 0); "
                f"if kill -0 \"$P\" 2>/dev/null; then echo \"RUN $S\"; "
                f"else echo \"DONE $S\"; fi")
            parts = out.strip().split()
            running = "RUN" in parts
            try:
                done = int(parts[-1])
            except (ValueError, IndexError):
                done = 0
            info = self._active_downloads.get(key)
            if info is None:
                return False
            now = time.time()
            speed = (done - info["last_done"]) / max(0.1, now - info["last_t"])
            info.update(last_done=done, last_t=now)
            if overall_total:
                pct = min(100.0, (overall_base + done) / max(1, overall_total) * 100)
            else:
                pct = min(100.0, done / max(1, size) * 100)
            bar.update(progress=pct)
            if now - last_status > 1.5:
                last_status = now
                if speed > 0:
                    eta = (size - done) / speed
                    status.update(
                        f"{human_size(done)} / {human_size(size)}  "
                        f"({human_size(speed)}/s, eta {eta / 60:.1f} min)")
                else:
                    status.update(f"{human_size(done)} / {human_size(size)}")
            if not running:
                break
        rc, out, _ = await self._ssh(
            f"stat -c %s {quoted_dest} 2>/dev/null || echo 0")
        try:
            final = int((out.strip() or "0").splitlines()[0] or 0)
        except ValueError:
            final = 0
        self._active_downloads.pop(key, None)
        await self._ssh(f"rm -f {shlex.quote(pidfile)}", timeout=10)
        if key in self._download_cancelled:
            return False
        if final < max(1, size) * 0.999:
            return False
        if size > 0 and final > size * 1.01:
            self._set_status(
                f"size mismatch: expected {human_size(size)}, got {human_size(final)} "
                f"— file may be corrupt")
            return False
        return True

    @work(group="dl-cancel")
    async def cancel_download(self) -> None:
        await self._cancel_download("dl")

    @work(group="inst-cancel")
    async def cancel_install(self) -> None:
        await self._cancel_download("inst")

    async def _cancel_download(self, key: str) -> None:
        info = self._active_downloads.get(key)
        if not info:
            self.notify("no active download", severity="warning")
            return
        await self._ssh(
            f"P=$(cat {shlex.quote(info['pidfile'])} 2>/dev/null || echo {shlex.quote(info['pid'])}); "
            f"kill \"$P\" 2>/dev/null; rm -f {shlex.quote(info['pidfile'])}")
        self._download_cancelled.add(key)
        self._active_downloads.pop(key, None)
        self._set_status("download cancelled (partial file kept for resume)")
        try:
            self.query_one("#dlstatus", Static).update("cancelled — partial file kept")
            self.query_one("#inststatus", Static).update("cancelled — partial file kept")
        except Exception:
            pass

    # ---------------- install features ----------------

    @work(exclusive=True, group="inst")
    async def inst_features(self) -> None:
        section = self.inst_current_model()
        try:
            widget = self.query_one("#features", Static)
        except Exception:
            return
        if not section:
            widget.update("[dim](pick a model)[/dim]")
            return
        widget.update("checking …")
        kvs = self.ini.section_values(section)
        model_path = kvs.get("model", "")
        stem = re.split(r"[-_.](?:UD[-_.])?Q\d", Path(model_path).name)[0] if model_path else section
        keys = [k for k in ("model", "mmproj", "chat-template-file", "model-draft") if kvs.get(k)]
        if not keys:
            widget.update(f"[b][{escape(section)}][/b]\n"
                          "[dim]- model: no model path set[/dim]")
            self._features_text = ""
            return
        script = (
            "for p in " + " ".join(shlex.quote(kvs[k]) for k in keys)
            + "; do if test -e \"$p\"; then stat -c %s \"$p\"; else echo MISSING; fi; done;"
            + f" echo ---SIBLINGS---; find {shlex.quote(self.models_dir)} -maxdepth 3 "
              f"-iname '*{stem}*' 2>/dev/null | head -20"
        )
        rc, out, err = await self._ssh(script, timeout=30)
        if rc != 0:
            widget.update(f"[red]ssh failed:[/red] {escape(short(err, 150))}")
            return
        head, _, siblings = out.partition("---SIBLINGS---")
        sizes = [line.strip() for line in head.strip().splitlines() if line.strip()]
        lines = [f"[b][{escape(section)}][/b]"]
        for key, size in zip(keys, sizes):
            value = kvs[key]
            if size == "MISSING":
                lines.append(
                    f"[red]x[/red] {key}: [dim]{escape(value)}[/dim] "
                    f"[red](file missing on server)[/red]")
            else:
                try:
                    size_text = human_size(int(size))
                except ValueError:
                    size_text = "?"
                lines.append(
                    f"[green]+[/green] {key}: [dim]{escape(value)}[/dim] ({size_text})")
        for key in ("mmproj", "chat-template-file", "model-draft"):
            if key not in keys:
                note = {
                    "mmproj": "no vision — install mmproj for image input",
                    "chat-template-file": "using model built-in template",
                    "model-draft": "no speculative draft model",
                }[key]
                lines.append(f"[dim]- {key}: {note}[/dim]")
        related = [s for s in siblings.strip().splitlines()
                   if s.strip() and s.strip() != model_path]
        if related:
            lines.append("[b]related files on server:[/b]")
            for path in related[:10]:
                lines.append(f"  [dim]{escape(path)}[/dim]")
        lines.append("[dim]search HuggingFace below to add quants, mmproj or templates[/dim]")
        self._features_text = "\n".join(lines)
        widget.update(self._features_text)

    # ---------------- local model files ----------------

    def _default_preset_name(self, path: str) -> str:
        stem = Path(path).name.removesuffix(".gguf")
        stem = re.sub(r"-\d{5}-of-\d{5}$", "", stem)
        stem = re.split(r"[-_.](?:UD[-_.])?(?:Q\d|IQ\d|BF16|F16|F32)", stem)[0]
        stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-").lower()
        return stem[:48] or "new-model"

    async def _create_preset(self, path: str) -> bool:
        if looks_non_chat(path):
            ok = await self.push_screen_wait(ConfirmScreen(
                "This looks like a non-chat model",
                f"[b]{escape(Path(path).name)}[/b]\n\n"
                "The filename looks like a diffusion / video / encoder component, "
                "not a llama.cpp chat model. llama serve will probably fail to load "
                "it and can fail to restart.\n\nAdd a preset anyway?",
                danger=True, yes="Add anyway"))
            if not ok:
                return False
        name = await self.push_screen_wait(PromptScreen(
            "New preset",
            f"models.ini alias for\n{path}",
            value=self._default_preset_name(path),
            placeholder="letters, digits, . _ -"))
        if not name:
            return False
        name = normalize_alias(name)
        if not name:
            self.notify("alias cannot be empty", severity="error")
            return False
        if name in self.ini.sections:
            self.notify(f"[{name}] already exists", severity="warning")
            return False
        self._collect_keys()
        self.ini.add_section(name)
        self.ini.add_kv(name, "model", path)
        self.ini.add_kv(name, "n-gpu-layers", "99")
        self._refresh_ini_selects(name)
        self._mark_dirty()
        self.render_keys()
        self.query_one("#mainpane", TabbedContent).active = "tab-config"
        self._set_status(f"created [{name}] — review settings, then Save + Restart")
        self.notify(f"created [{name}] — Save + Restart to make it visible to opencode")
        return True

    async def _offer_add_preset(self, path: str) -> None:
        choice = await self.push_screen_wait(PickerScreen(
            "Register this model?",
            [("add", "Add to models.ini", "create a preset now"),
             ("later", "Not now", "keep the file, add it later from Disk")],
            subtitle=path))
        if choice == "add":
            await self._create_preset(path)

    @work(exclusive=True, group="local")
    async def scan_local_models(self) -> None:
        """List .gguf files on the server that are not in models.ini."""
        self._set_status("scanning server for model files …")
        registered = set()
        shard_prefixes = set()
        for section in self.ini.sections:
            for _idx, key, value in self.ini.kv_items(section):
                if key in ("model", "model-draft", "mmproj") and value:
                    normalized = str(Path(value))
                    if normalized.startswith("/var/home/"):
                        normalized = "/home/" + normalized[len("/var/home/"):]
                    registered.add(normalized)
                    match = re.search(r"-\d{5}-of-\d{5}\.gguf$", normalized)
                    if match:
                        shard_prefixes.add(normalized[: match.start()])
        rc, out, err = await self._ssh(
            f"find {shlex.quote(self.models_dir)} -maxdepth 4 -type f -name '*.gguf' "
            f"-printf '%s\\t%p\\n' 2>/dev/null | sort -k2", timeout=40)
        if rc != 0:
            self.notify(f"ssh failed: {short(err, 120)}", severity="error")
            return
        files: list[tuple[int, str]] = []
        for line in out.splitlines():
            if "\t" not in line:
                continue
            size_text, path = line.split("\t", 1)
            try:
                size = int(size_text)
            except ValueError:
                continue
            normalized = str(Path(path))
            if normalized.startswith("/var/home/"):
                normalized = "/home/" + normalized[len("/var/home/"):]
            match = re.search(r"-\d{5}-of-\d{5}\.gguf$", normalized)
            shard_known = bool(match and normalized[: match.start()] in shard_prefixes)
            if normalized not in registered and not shard_known:
                files.append((size, path))
        compatible_files = [(size, path) for size, path in files if not looks_non_chat(path)]
        hidden = len(files) - len(compatible_files)
        if not compatible_files:
            message = "no unregistered llama.cpp-compatible .gguf files found"
            if hidden:
                message += f" ({hidden} non-chat file(s) hidden)"
            self.notify(message, severity="warning")
            self._set_status("disk scan: every compatible .gguf is in models.ini")
            return
        options = [
            (path, Path(path).name, f"{human_size(size)} · not in models.ini")
            for size, path in compatible_files
        ]
        subtitle = f"{len(options)} .gguf file(s) not referenced by {self.ini_path}"
        if hidden:
            subtitle += f" · {hidden} non-chat file(s) hidden"
        path = await self.push_screen_wait(PickerScreen(
            "Model files on the server", options, subtitle=subtitle))
        if not path:
            return
        size = next((size for size, candidate in compatible_files if candidate == path), 0)
        action = await self.push_screen_wait(PickerScreen(
            "Model file action",
            [("add", "Add as preset", "create a models.ini section for this file"),
             ("delete", "Delete file", "remove it from the server"),
             ("cancel", "Cancel", "change nothing")],
            subtitle=f"{path}\n{human_size(size)}"))
        if action == "add":
            await self._create_preset(path)
        elif action == "delete":
            ok = await self.push_screen_wait(ConfirmScreen(
                "Delete model file?",
                f"[b]{escape(Path(path).name)}[/b]\n{human_size(size)}\n\n"
                "This permanently deletes the file from the server.\n"
                "It is not referenced by models.ini.",
                danger=True, yes="Delete file"))
            if not ok:
                return
            rc, out, err = await self._ssh(f"rm -f {shlex.quote(path)}")
            if rc != 0:
                self.notify(f"delete failed: {short(err, 120)}", severity="error")
                return
            self._set_status(f"deleted {path}")
            self.notify(f"deleted {Path(path).name}")

    # ---------------- models.ini ----------------

    @work(exclusive=True, group="ini")
    async def load_ini(self) -> None:
        rc, out, err = await self._ssh(f"cat {shlex.quote(self.ini_path)}")
        if rc != 0:
            self._set_status(f"cannot read {self.ini_path}: {short(err, 140)}")
            return
        previous = self.current_section()
        self.ini_text = out
        self.ini = IniDoc(out)
        self._refresh_ini_selects(previous)
        self._dirty = False
        self._update_config_label()
        self.render_keys()
        self._set_status(f"loaded {self.ini_path} — {len(self.ini.sections)} sections")
        if self.ini.sections:
            self.inst_features()

    def _refresh_ini_selects(self, preferred: str = "") -> None:
        sections = self.ini.sections
        sel = self.query_one("#sectionselect", Select)
        options = []
        for section in sections:
            model = self.ini.section_values(section).get("model")
            label = f"{section} · {Path(model).name}" if model else section
            options.append((label, section))
        sel.set_options(options)
        if not sections:
            sel.value = Select.BLANK
        elif preferred in sections:
            sel.value = preferred
        elif select_value(sel) in sections:
            sel.value = select_value(sel)
        else:
            sel.value = sections[0]
        inst = self.query_one("#instmodel", Select)
        model_sections = [s for s in sections
                          if s != "*" and self.ini.section_values(s).get("model")]
        inst_current = select_value(inst)
        inst.set_options([(s, s) for s in model_sections] or [("(none)", "")])
        if model_sections:
            inst.value = inst_current if inst_current in model_sections else model_sections[0]
        else:
            inst.value = Select.BLANK

    def current_section(self) -> str:
        try:
            return select_value(self.query_one("#sectionselect", Select))
        except Exception:
            return ""

    def render_keys(self) -> None:
        section = self.current_section()
        self._rendered_section = section
        try:
            container = self.query_one("#keys")
            query = self.query_one("#keyfilter", Input).value.strip().lower()
        except Exception:
            return
        self._rendering = True
        try:
            container.remove_children()
            if not section:
                return
            rows = []
            for idx, key, value in self.ini.kv_items(section):
                if query and query not in f"{key} {value}".lower():
                    continue
                rows.append(Horizontal(
                    Label(key),
                    Input(value=value, id=f"kv-{idx}"),
                    Button("⋯", id=f"pick-{idx}", classes="pick"),
                    Button("x", id=f"del-{idx}", classes="del", variant="error"),
                    classes="kvrow"))
            if rows:
                container.mount(*rows)
            else:
                container.mount(Static("[dim](no matching settings)[/dim]"))
        finally:
            self._rendering = False

    def _collect_keys(self) -> None:
        """Pull edited Input values back into the ini before switching/saving."""
        for idx, _key, _value in self.ini.kv_items(getattr(self, "_rendered_section", "")):
            try:
                inp = self.query_one(f"#kv-{idx}", Input)
            except Exception:
                continue
            self.ini.set_value(idx, inp.value)
        # Inputs hidden by the key filter still exist only while mounted, so
        # unmounted edits are already in the document by construction.

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._update_config_label()

    def _update_config_label(self) -> None:
        try:
            tab = self.query_one("#mainpane", TabbedContent).get_tab("tab-config")
            tab.label = "config*" if self._dirty else "config"
        except Exception:
            pass

    def _set_ini_kv(self, section: str, key: str, value: str) -> None:
        for idx, existing_key, _ in self.ini.kv_items(section):
            if existing_key == key:
                self.ini.set_value(idx, value)
                return
        self.ini.add_kv(section, key, value)

    def _recipe_desc(self, text: str) -> None:
        try:
            self.query_one("#recipedesc", Static).update(f"[dim]{text}[/dim]")
        except Exception:
            pass

    @work(exclusive=True, group="cfg")
    async def pick_new_key(self) -> None:
        key = await self.push_screen_wait(PickerScreen(
            "Add a setting",
            [(k, k, KEY_DESCRIPTIONS.get(k, "")) for k in COMMON_KEYS]
            + [("__custom__", "Custom key…", "type a flag not in the list")],
            subtitle="known llama.cpp flags for models.ini"))
        if not key:
            return
        if key == "__custom__":
            key = await self.push_screen_wait(PromptScreen(
                "Custom setting", "llama.cpp flag name", placeholder="e.g. top-nsigma"))
            if not key:
                return
        value = await self._pick_value(key)
        if value is None:
            return
        self.query_one("#newkey", Input).value = key
        self.query_one("#newvalue", Input).value = value
        self.add_key()

    @work(exclusive=True, group="cfg")
    async def pick_existing_value(self, idx: int) -> None:
        key = ""
        for line_idx, existing_key, _ in self.ini.kv_items(self.current_section()):
            if line_idx == idx:
                key = existing_key
                break
        if not key:
            return
        value = await self._pick_value(key)
        if value is None:
            return
        try:
            self.query_one(f"#kv-{idx}", Input).value = value
        except Exception:
            self.ini.set_value(idx, value)
        else:
            self.ini.set_value(idx, value)
        self._mark_dirty()
        self._set_status(f"{key} = {value} — press Save to write")

    async def _pick_value(self, key: str) -> str | None:
        choices = KEY_CHOICES.get(key)
        if choices:
            picked = await self.push_screen_wait(PickerScreen(
                f"{key} value",
                [(value, label, desc) for value, label, desc in choices]
                + [("__custom__", "Custom value…", "type a value")],
                subtitle=f"choose a value for {key}"))
            if picked is None:
                return None
            if picked != "__custom__":
                return picked
        return await self.push_screen_wait(PromptScreen(
            f"{key} value", f"value for {key}", placeholder="value"))

    @work(exclusive=True, group="cfg")
    async def browse_model(self) -> None:
        self._set_status("listing .gguf files on the server …")
        rc, out, err = await self._ssh(
            f"find {shlex.quote(self.models_dir)} -maxdepth 4 -type f -name '*.gguf' "
            f"-printf '%s\\t%p\\n' 2>/dev/null | sort -k2 | head -300", timeout=30)
        if rc != 0:
            self.notify(f"ssh failed: {short(err, 120)}", severity="error")
            return
        options: list[tuple[str, str, str]] = []
        for line in out.splitlines():
            if "\t" not in line:
                continue
            size, path = line.split("\t", 1)
            if looks_non_chat(path):
                continue
            try:
                size_text = human_size(int(size))
            except ValueError:
                size_text = "?"
            options.append((path, Path(path).name, size_text))
        if not options:
            self.notify("no .gguf files found", severity="warning")
            return
        path = await self.push_screen_wait(PickerScreen(
            "Choose a model file", options, subtitle=self.models_dir))
        if path:
            self.query_one("#newmodel", Input).value = path

    def add_key(self) -> None:
        self._collect_keys()
        section = self.current_section()
        key = self.query_one("#newkey", Input).value.strip()
        value = self.query_one("#newvalue", Input).value.strip()
        if not section or not key:
            self.notify("need a section and a key name", severity="error")
            return
        existing = {k for _, k, _ in self.ini.kv_items(section)}
        if key in existing:
            self.notify(f"{key} already in [{section}] — edit it instead", severity="warning")
            return
        self.ini.add_kv(section, key, value)
        self.query_one("#newkey", Input).value = ""
        self.query_one("#newvalue", Input).value = ""
        self._mark_dirty()
        self.render_keys()
        self._set_status(f"added {key} to [{section}] — press Save to write")

    def add_section(self, model_path: str | None) -> None:
        self._collect_keys()
        name = normalize_alias(self.query_one("#newsection", Input).value)
        if not name:
            self.notify("alias cannot be empty", severity="error")
            return
        if name in self.ini.sections:
            self.notify(f"[{name}] already exists", severity="warning")
            return
        self.ini.add_section(name)
        if model_path:
            self.ini.add_kv(name, "model", model_path)
        self.query_one("#newsection", Input).value = ""
        self.query_one("#newmodel", Input).value = ""
        self._refresh_ini_selects(name)
        self._mark_dirty()
        self.render_keys()
        self._set_status(f"added [{name}] — press Save to write")

    @work(exclusive=True, group="cfg")
    async def duplicate_section(self) -> None:
        source = self.current_section()
        name = self.query_one("#dupsectionname", Input).value.strip()
        if not source:
            self.notify("pick a section first", severity="error")
            return
        if not name:
            name = await self.push_screen_wait(PromptScreen(
                "Duplicate section", f"new name for [{source}]",
                value=f"{source}-copy", placeholder="letters, digits, . _ -"))
        if not name:
            return
        name = normalize_alias(name)
        if not name:
            self.notify("alias cannot be empty", severity="error")
            return
        if name in self.ini.sections:
            self.notify(f"[{name}] already exists", severity="warning")
            return
        self._collect_keys()
        self.ini.add_section(name)
        for _idx, key, value in self.ini.kv_items(source):
            self.ini.add_kv(name, key, value)
        self.query_one("#dupsectionname", Input).value = ""
        self._refresh_ini_selects(name)
        self._mark_dirty()
        self.render_keys()
        self._set_status(f"duplicated [{source}] → [{name}] — press Save")

    @work(exclusive=True, group="cfg")
    async def delete_section(self) -> None:
        section = self.current_section()
        if not section:
            self.notify("pick a section first", severity="error")
            return
        if section == "*":
            self.notify("refusing to delete global defaults [*]", severity="error")
            return
        ok = await self.push_screen_wait(ConfirmScreen(
            f"Delete [{section}]?",
            "The section and all its settings are removed from the in-memory config.\n"
            "Nothing is written until you press Save.",
            danger=True, yes="Delete section"))
        if not ok:
            return
        self.ini.remove_section(section)
        self._dirty = True
        self._refresh_ini_selects()
        self._update_config_label()
        self.render_keys()
        self._set_status(f"deleted [{section}] — press Save to write")

    async def _save_ini_now(self, confirm: bool = True) -> bool:
        self._collect_keys()
        if confirm:
            ok = await self.push_screen_wait(ConfirmScreen(
                "Write models.ini?",
                "A timestamped backup is made on the remote box first.\n"
                "Changes take effect only after a router restart.",
                danger=False, yes="Save"))
            if not ok:
                return False
        new_text = self.ini.render()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        backup = f"{self.ini_path}.bak-tui-{stamp}"
        marker = f"LLAMATUI_EOF_{hashlib.sha1(new_text.encode()).hexdigest()[:16]}"
        quoted = shlex.quote(self.ini_path)
        quoted_backup = shlex.quote(backup)
        parent = shlex.quote(str(Path(self.ini_path).parent))
        cmd = (
            f"mkdir -p {parent} && "
            f"if test -e {quoted}; then cp {quoted} {quoted_backup} || exit 3; fi; "
            f"cat > {quoted} <<'{marker}'\n{new_text}{marker}\necho SAVED"
        )
        rc, out, err = await self._ssh(cmd)
        if "SAVED" not in out:
            self._set_status(f"save failed: {short(err, 160)}")
            self.notify("save failed", severity="error")
            return False
        self.ini_text = new_text
        self._dirty = False
        self._update_config_label()
        self._set_status(f"saved (backup: {backup}) — restart router to apply")
        self.notify(f"saved, backup at {backup}")
        return True

    @work(exclusive=True, group="cfg")
    async def save_ini(self) -> None:
        await self._save_ini_now()

    @work(exclusive=True, group="cfg")
    async def save_and_restart(self) -> None:
        if await self._save_ini_now():
            await self._restart_router(confirm=False)

    # ---------------- recipes ----------------

    async def _compute_recipe(self, rid: str, section: str) -> tuple[dict[str, str], str]:
        kvs = self.ini.section_values(section)
        updates: dict[str, str] = {}
        note = ""
        if rid == "auto":
            model_path = kvs.get("model", "")
            script = (
                "V=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits "
                "2>/dev/null | awk '{s+=$1} END {print s+0}');"
                "R=$(awk '/MemTotal/ {print int($2/1024)}' /proc/meminfo);"
                f"M=$(stat -c %s {shlex.quote(model_path)} 2>/dev/null || echo 0);"
                "echo \"VRAM_MIB=$V RAM_MIB=$R MODEL_B=$M\"")
            rc, out, err = await self._ssh(script, timeout=30)
            if rc != 0:
                return {}, f"probe failed: {short(err, 120)}"
            vals = dict(line.split("=", 1) for line in out.split() if "=" in line)
            vram_mib = int(vals.get("VRAM_MIB", 0) or 0)
            ram_mib = int(vals.get("RAM_MIB", 0) or 0)
            model_b = int(vals.get("MODEL_B", 0) or 0)
            has_mmproj = bool(kvs.get("mmproj"))
            mmproj_b = 0
            if has_mmproj:
                rc2, out2, _ = await self._ssh(
                    f"stat -c %s {shlex.quote(kvs['mmproj'])} 2>/dev/null || echo 0",
                    timeout=15)
                try:
                    mmproj_b = int(out2.strip() or 0)
                except ValueError:
                    mmproj_b = 0
            total_b = model_b + mmproj_b
            vram_b = vram_mib * 1024 * 1024
            kv_type = "q4_0" if (vram_b == 0 or total_b > vram_b * 0.8) else "q8_0"
            try:
                ctx = int(kvs.get("ctx-size", "0"))
            except ValueError:
                ctx = 0
            if ctx >= 131072:
                kv_type = "q4_0"
                note = " (large ctx-size → q4_0 KV)"
            if ram_mib and total_b > ram_mib * 1024 * 1024 * 0.9:
                note = " (model near RAM limit — keep ctx modest)"
            updates = {"flash-attn": "on", "n-gpu-layers": "99",
                       "cache-type-k": kv_type, "cache-type-v": kv_type,
                       "ubatch-size": "256" if kv_type == "q4_0" else "512"}
            if has_mmproj and "mmproj-device" not in kvs:
                updates["mmproj-device"] = "none"
            note = (f"detected GPU {vram_mib / 1024:.0f} GiB, RAM {ram_mib / 1024:.0f} GiB, "
                    f"model {total_b / 2**30:.1f} GiB → {kv_type} KV cache{note}")
        elif rid == "safe":
            updates = {"flash-attn": "on", "jinja": "true", "n-gpu-layers": "99",
                       "cache-type-k": "q8_0", "cache-type-v": "q8_0"}
        elif rid == "bigctx":
            updates = {"flash-attn": "on", "n-gpu-layers": "99",
                       "cache-type-k": "q4_0", "cache-type-v": "q4_0",
                       "ubatch-size": "256"}
        elif rid == "speed":
            updates = {"flash-attn": "on", "n-gpu-layers": "99",
                       "cache-type-k": "q8_0", "cache-type-v": "q8_0",
                       "ubatch-size": "512"}
        elif rid == "vision":
            updates = {"flash-attn": "on", "n-gpu-layers": "99",
                       "cache-type-k": "q4_0", "cache-type-v": "q4_0",
                       "mmproj-device": "none"}
        return updates, note

    def _apply_updates(self, section: str, updates: dict[str, str]) -> None:
        for key, value in updates.items():
            self._set_ini_kv(section, key, value)
        self._mark_dirty()
        if self.current_section() == section:
            self.render_keys()

    @work(exclusive=True, group="cfg")
    async def preview_recipe(self) -> None:
        rid = select_value(self.query_one("#recipe", Select))
        section = self.current_section()
        if rid not in RECIPES:
            self.notify("pick a preset first", severity="error")
            return
        if not section:
            self.notify("pick a model section first", severity="error")
            return
        self._collect_keys()
        self._set_status(f"computing '{rid}' for [{section}] …")
        updates, note = await self._compute_recipe(rid, section)
        if not updates:
            self.notify(note or "recipe produced no settings", severity="error")
            self._set_status(note or "recipe failed")
            return
        chosen = await self.push_screen_wait(RecipePreviewScreen(
            f"Apply '{rid}' to [{section}]",
            note or RECIPES[rid], updates))
        if not chosen:
            return
        self._apply_updates(section, chosen)
        self._set_status(
            f"applied {len(chosen)} settings to [{section}] — review, then Save + Restart")
        self._recipe_desc(
            f"applied {len(chosen)} settings to [{section}]. Review below, then Save + Restart.")
        self.notify(f"preset applied to [{section}] — review, then Save")

    @work(exclusive=True, group="cfg")
    async def apply_recipe(self) -> None:
        """Apply the selected recipe directly (used by scripts/live test)."""
        rid = select_value(self.query_one("#recipe", Select))
        section = self.current_section()
        if rid not in RECIPES:
            self.notify("pick a preset first", severity="error")
            return
        if not section:
            self.notify("pick a model section first", severity="error")
            return
        self._collect_keys()
        updates, note = await self._compute_recipe(rid, section)
        if not updates:
            self.notify(note or "recipe failed", severity="error")
            return
        self._apply_updates(section, updates)
        self._set_status(f"applied '{rid}' to [{section}] — review rows, then Save + Restart")
        self._recipe_desc(f"applied {len(updates)} settings to [{section}]. {note} "
                          f"Review below, then Save + Restart.")
        self.notify(f"preset applied to [{section}] — review, then Save")

    # ---------------- settings / theme ----------------

    @work(exclusive=True, group="settings")
    async def open_settings(self) -> None:
        result = await self.push_screen_wait(SettingsScreen(self.cfg))
        if not result:
            return
        self.cfg.update(result)
        self._sync_from_cfg()
        self._apply_theme()
        self._persist()
        self.query_one("#backendurl", Input).value = self.backend_url
        self.query_one("#sshuser", Input).value = self.ssh_user
        self.query_one("#sshhost", Input).value = self.ssh_host
        self._set_status("settings saved — reconnecting")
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

    # ---------------- remote restart ----------------

    @work(exclusive=True, group="restart")
    async def ask_restart(self) -> None:
        await self._restart_router(confirm=True)

    async def _restart_router(self, confirm: bool) -> None:
        if confirm:
            ok = await self.push_screen_wait(ConfirmScreen(
                "Restart llama serve router?",
                "This kills the router and every loaded model, then relaunches it.\n\n"
                "WARNING: any active inference session drops — including opencode "
                "agents currently talking to this backend. Reconnect them after.\n\n"
                "models.ini changes only take effect after this restart.",
                danger=True, yes="Restart router"))
            if not ok:
                return
        self._set_status("restarting router …")
        # NOTE [.] in pattern so pkill does not match this shell's own cmdline.
        cmd = (f"pkill -f 'llama[.]cpp.*serve' ; sleep 3; "
               f"pgrep -x llama >/dev/null && pkill -9 -f 'llama[.]cpp.*serve'; "
               f"{self.router_cmd}")
        rc, out, err = await self._ssh(cmd, timeout=40)
        await asyncio.sleep(4)
        self.backend_up = False
        self._update_chips()
        self._set_status("router restarted — reconnecting when it answers")
        self.notify("router restart sent")
        self.connect()


def main() -> None:
    """Console-script entry point (`llama-tui [backend_url]`)."""
    import sys

    if len(sys.argv) > 1 and sys.argv[1] in ("-h", "--help"):
        print("usage: llama-tui [backend_url]")
        print("  backend_url  e.g. https://my-box:8080 — saved to settings")
        return

    app = LlamaTUI()
    if len(sys.argv) > 1:
        app.backend_url = normalize_url(sys.argv[1])
        app.cfg["backend_url"] = app.backend_url
        save_config(app.cfg)
    app.run()


if __name__ == "__main__":
    main()
