"""Smart defaults database for common Ollama models.

Provides recommended max_tokens and context window (num_ctx) values
for benchmarking, based on known model specifications. Falls back to
parameter-size heuristics for unknown models.
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Known model defaults database
# ---------------------------------------------------------------------------
# Format: model_family -> {native_ctx, recommended_ctx, max_tokens, notes?}

MODEL_DEFAULTS: dict[str, dict[str, Any]] = {
    # Llama family
    "llama3.2": {
        "native_ctx": 131072,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
        "notes": "128K native, 8K recommended for benchmarking",
    },
    "llama3.1": {
        "native_ctx": 131072,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "llama3": {
        "native_ctx": 8192,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "llama2": {
        "native_ctx": 4096,
        "recommended_ctx": 4096,
        "max_tokens": 512,
    },
    "llama3.2-vision": {
        "native_ctx": 131072,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    # Qwen family
    "qwen3": {
        "native_ctx": 40960,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "qwen3.5": {
        "native_ctx": 40960,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "qwen2.5": {
        "native_ctx": 32768,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "qwen2.5-coder": {
        "native_ctx": 32768,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "qwen2": {
        "native_ctx": 32768,
        "recommended_ctx": 8192,
        "max_tokens": 1024,
    },
    # Gemma family
    "gemma3": {
        "native_ctx": 131072,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "gemma2": {
        "native_ctx": 8192,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "gemma": {
        "native_ctx": 8192,
        "recommended_ctx": 8192,
        "max_tokens": 1024,
    },
    # Mistral family
    "mistral": {
        "native_ctx": 32768,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "mixtral": {
        "native_ctx": 32768,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "mistral-nemo": {
        "native_ctx": 131072,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "mistral-small": {
        "native_ctx": 32768,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    # Phi family (Microsoft)
    "phi3": {
        "native_ctx": 4096,
        "recommended_ctx": 4096,
        "max_tokens": 1024,
    },
    "phi3.5": {
        "native_ctx": 131072,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "phi4": {
        "native_ctx": 16384,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    # DeepSeek
    "deepseek-r1": {
        "native_ctx": 65536,
        "recommended_ctx": 8192,
        "max_tokens": 4096,
        "notes": "Reasoning model, needs more output tokens",
    },
    "deepseek-coder-v2": {
        "native_ctx": 65536,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "deepseek-v2": {
        "native_ctx": 131072,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    # Code models
    "codellama": {
        "native_ctx": 16384,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "starcoder2": {
        "native_ctx": 16384,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "codegemma": {
        "native_ctx": 8192,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    # Vision models
    "llava": {
        "native_ctx": 4096,
        "recommended_ctx": 4096,
        "max_tokens": 1024,
    },
    "moondream": {
        "native_ctx": 2048,
        "recommended_ctx": 2048,
        "max_tokens": 512,
    },
    "bakllava": {
        "native_ctx": 4096,
        "recommended_ctx": 4096,
        "max_tokens": 1024,
    },
    # Small/efficient models
    "tinyllama": {
        "native_ctx": 2048,
        "recommended_ctx": 2048,
        "max_tokens": 512,
    },
    "orca-mini": {
        "native_ctx": 2048,
        "recommended_ctx": 2048,
        "max_tokens": 512,
    },
    "stablelm2": {
        "native_ctx": 4096,
        "recommended_ctx": 4096,
        "max_tokens": 1024,
    },
    # Other popular
    "command-r": {
        "native_ctx": 131072,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "yi": {
        "native_ctx": 4096,
        "recommended_ctx": 4096,
        "max_tokens": 1024,
    },
    "solar": {
        "native_ctx": 4096,
        "recommended_ctx": 4096,
        "max_tokens": 1024,
    },
    "vicuna": {
        "native_ctx": 2048,
        "recommended_ctx": 2048,
        "max_tokens": 512,
    },
    "neural-chat": {
        "native_ctx": 4096,
        "recommended_ctx": 4096,
        "max_tokens": 1024,
    },
    "nous-hermes2": {
        "native_ctx": 4096,
        "recommended_ctx": 4096,
        "max_tokens": 1024,
    },
    "dolphin-mixtral": {
        "native_ctx": 32768,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "wizard-vicuna": {
        "native_ctx": 2048,
        "recommended_ctx": 2048,
        "max_tokens": 512,
    },
    "samantha-mistral": {
        "native_ctx": 8192,
        "recommended_ctx": 8192,
        "max_tokens": 1024,
    },
    "internlm2": {
        "native_ctx": 32768,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
    "granite3": {
        "native_ctx": 131072,
        "recommended_ctx": 8192,
        "max_tokens": 2048,
    },
}


# ---------------------------------------------------------------------------
# Heuristic fallback by parameter size
# ---------------------------------------------------------------------------


def get_defaults_by_param_size(param_size_b: float) -> dict[str, Any]:
    """Return heuristic defaults when the model is not in the database.

    Parameters
    ----------
    param_size_b:
        Model parameter count in billions (e.g. 7.0 for a 7B model).
    """
    if param_size_b <= 0:
        return {
            "recommended_ctx": 4096,
            "max_tokens": 512,
            "notes": "Unknown parameter size, using conservative defaults",
        }
    if param_size_b <= 1.0:
        return {
            "recommended_ctx": 2048,
            "max_tokens": 256,
            "notes": "Very small model, limited context",
        }
    if param_size_b <= 3.0:
        return {"recommended_ctx": 4096, "max_tokens": 512}
    if param_size_b <= 8.0:
        return {"recommended_ctx": 8192, "max_tokens": 1024}
    if param_size_b <= 14.0:
        return {"recommended_ctx": 8192, "max_tokens": 2048}
    if param_size_b <= 34.0:
        return {"recommended_ctx": 8192, "max_tokens": 2048}
    return {
        "recommended_ctx": 8192,
        "max_tokens": 4096,
        "notes": "Large model, can handle more output",
    }


# ---------------------------------------------------------------------------
# Family name extraction / matching
# ---------------------------------------------------------------------------

# Tag pattern: strip `:7b`, `:latest`, `:1.5b-q4_0`, etc.
_TAG_RE = re.compile(r":.*$")


def _extract_family(model_name: str) -> str:
    """Strip the tag portion of an Ollama model name.

    Examples
    --------
    >>> _extract_family("qwen2.5-coder:1.5b")
    'qwen2.5-coder'
    >>> _extract_family("llama3.2:3b")
    'llama3.2'
    >>> _extract_family("mistral:latest")
    'mistral'
    >>> _extract_family("llama3.2-vision:11b")
    'llama3.2-vision'
    """
    return _TAG_RE.sub("", model_name).strip().lower()


def _find_family_match(family: str) -> str | None:
    """Try progressively shorter prefixes to find a matching family key.

    Given ``"llama3.2-vision"`` it first tries the full string, then
    falls back to ``"llama3.2"``, ``"llama3"``, ``"llama"`` etc. by
    splitting on ``-`` and ``.`` boundaries.

    Returns the matched key or ``None``.
    """
    # Exact match first
    if family in MODEL_DEFAULTS:
        return family

    # Try removing segments from the right, splitting on `-` then `.`
    # Build candidate list: "qwen2.5-coder" -> ["qwen2.5-coder", "qwen2.5", "qwen2", "qwen"]
    candidates: list[str] = []

    # Split by `-` first for compound names like "deepseek-coder-v2"
    dash_parts = family.split("-")
    for i in range(len(dash_parts), 0, -1):
        prefix = "-".join(dash_parts[:i])
        candidates.append(prefix)
        # Also try splitting by `.` within each dash-prefix
        dot_parts = prefix.split(".")
        for j in range(len(dot_parts), 0, -1):
            dot_prefix = ".".join(dot_parts[:j])
            if dot_prefix not in candidates:
                candidates.append(dot_prefix)

    for candidate in candidates:
        if candidate in MODEL_DEFAULTS:
            return candidate

    return None


# ---------------------------------------------------------------------------
# Main lookup function
# ---------------------------------------------------------------------------


def get_model_defaults(model_name: str, param_size_b: float = 0.0) -> dict[str, Any]:
    """Get recommended benchmark defaults for a model.

    First checks the known model database by matching the family name
    (e.g., ``"qwen2.5-coder:7b"`` matches ``"qwen2.5-coder"``).
    Falls back to parameter-size heuristics.

    Parameters
    ----------
    model_name:
        Full Ollama model name, optionally including tag (e.g. ``"llama3.2:3b"``).
    param_size_b:
        Model parameter count in billions. Used for heuristic fallback when
        the model family is not in the known database.

    Returns
    -------
    dict with keys:
        - ``native_ctx``: The model's advertised max context window (0 if unknown)
        - ``recommended_ctx``: Recommended ``num_ctx`` for benchmarking
        - ``max_tokens``: Recommended max output tokens
        - ``source``: ``"known"`` or ``"heuristic"``
        - ``matched_family``: The family key that was matched (only for ``"known"``)
        - ``notes``: Optional notes about the model
    """
    family = _extract_family(model_name)
    matched_key = _find_family_match(family)

    if matched_key is not None:
        entry = MODEL_DEFAULTS[matched_key]
        return {
            "native_ctx": entry.get("native_ctx", 0),
            "recommended_ctx": entry["recommended_ctx"],
            "max_tokens": entry["max_tokens"],
            "source": "known",
            "matched_family": matched_key,
            "notes": entry.get("notes", f"Based on {matched_key} specs"),
        }

    # Heuristic fallback
    heuristic = get_defaults_by_param_size(param_size_b)
    return {
        "native_ctx": 0,
        "recommended_ctx": heuristic["recommended_ctx"],
        "max_tokens": heuristic["max_tokens"],
        "source": "heuristic",
        "matched_family": None,
        "notes": heuristic.get(
            "notes",
            f"Estimated from {param_size_b:.1f}B parameter size"
            if param_size_b > 0
            else "Unknown model, using conservative defaults",
        ),
    }
