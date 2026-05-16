"""
Internal utilities shared by extractor modules.
"""

from __future__ import annotations

import hashlib


def make_eid(prefix: str, *parts: str) -> str:
    """Return a stable ``<prefix>_<sha256[:12]>`` ID.

    Uses the same algorithm as ``ingestion._utils.make_id``.
    """
    raw = "_".join(parts)
    digest = hashlib.sha256(raw.encode()).hexdigest()[:12]
    return f"{prefix}_{digest}"
