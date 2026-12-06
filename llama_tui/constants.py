"""Constants: defaults, model.ini key metadata, recipes, HuggingFace filters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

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
    "opencode_config": "",
    "opencode_provider": "llamacpp",
    "opencode_auto_sync": True,
    "engine": "auto",
    "active_server": "",
    "servers": [],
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
