"""Small shared utilities: formatting, URL and model-name helpers."""

from __future__ import annotations

import re
from pathlib import Path
from urllib.parse import urlsplit

from textual.widgets import Select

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


def strip_userinfo(url: str) -> str:
    """URL without embedded credentials (user:pass@host) — pwds belong in auth, not settings."""
    parts = urlsplit(normalize_url(url))
    if not parts.hostname:
        return parts.geturl()
    host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
    netloc = host + (f":{parts.port}" if parts.port else "")
    return parts._replace(netloc=netloc).geturl()


def normalize_url(url: str) -> str:
    url = (url or "").strip().rstrip("/")
    if url and "://" not in url:
        url = "https://" + url
    return url


LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]"}


def auth_headers(url: str, token: str) -> dict[str, str]:
    """Bearer header, but never over cleartext http to a non-loopback host."""
    token = (token or "").strip()
    if not token:
        return {}
    parts = urlsplit(normalize_url(url))
    host = (parts.hostname or "").lower()
    if parts.scheme.lower() == "http" and host not in LOOPBACK_HOSTS:
        return {}
    return {"Authorization": f"Bearer {token}"}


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
