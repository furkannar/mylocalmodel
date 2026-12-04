"""Small helpers shared by the local engine, the Claude provider, and the web backend.

This module imports nothing heavy (no torch/transformers), so the web backend can
use it without loading the local model.
"""

import re
from datetime import datetime, timezone

_THINK_BLOCK = re.compile(r"<think\b[^>]*>.*?</think\s*>", re.DOTALL | re.IGNORECASE)
_THINK_UNCLOSED = re.compile(r"<think\b[^>]*>.*$", re.DOTALL | re.IGNORECASE)
_THINK_TAG = re.compile(r"</?think\s*>", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> blocks (and a trailing unclosed one) from a response."""
    text = _THINK_BLOCK.sub("", text)
    text = _THINK_UNCLOSED.sub("", text)
    return _THINK_TAG.sub("", text).strip()
