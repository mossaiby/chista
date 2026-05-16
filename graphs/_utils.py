"""
Shared utilities for the graphs package.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any


def make_gid(prefix: str, *parts: str) -> str:
    """Return a stable ``<prefix>_<sha256[:12]>`` ID."""
    raw = "_".join(parts)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return f"{prefix}_{digest}"


def to_json(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def from_json(s: str) -> Any:
    return json.loads(s)
