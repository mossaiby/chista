"""
API module — FastAPI application for the Chista service.

The router is intentionally thin at Phase 1; concrete endpoints will be
wired in later phases as retrieval and reasoning modules mature.
"""

from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(
    title="Chista",
    description="Probabilistic Structural Memory Architecture",
    version="0.1.0",
)


@app.get("/health", tags=["system"])
def health() -> dict[str, str]:
    """Return service liveness status."""
    return {"status": "ok", "version": "0.1.0"}


__all__ = ["app"]
