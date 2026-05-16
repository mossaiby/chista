"""
IngestionDispatcher — routes a file path to the correct ingester and
optionally persists the result to the archive.
"""

from __future__ import annotations

from pathlib import Path

from .html import HTMLIngester
from .markdown import MarkdownIngester
from .models import IngestionError, ParsedDocument
from .pdf import PDFIngester
from .text import PlainTextIngester

_DEFAULT_INGESTERS = [
    PDFIngester(),
    MarkdownIngester(),
    HTMLIngester(),
    PlainTextIngester(),
]


class IngestionDispatcher:
    """Selects and runs the appropriate ingester for a given file.

    Usage::

        dispatcher = IngestionDispatcher()
        doc = dispatcher.ingest(Path("paper.pdf"))
        # optionally persist:
        dispatcher.ingest(Path("paper.pdf"), save=True)
    """

    def __init__(self) -> None:
        self._ingesters = list(_DEFAULT_INGESTERS)

    def ingest(self, path: Path, *, save: bool = False) -> ParsedDocument:
        """Ingest *path* and return a :class:`~ingestion.models.ParsedDocument`.

        Parameters
        ----------
        path:
            Absolute or relative path to the source file.
        save:
            When ``True``, persist the result to ``archive/`` via
            :func:`ingestion.store.save`.
        """
        path = Path(path).resolve()
        if not path.exists():
            raise IngestionError(f"File not found: '{path}'")

        for ingester in self._ingesters:
            if ingester.supports(path):
                doc = ingester.ingest(path)
                if save:
                    from . import store
                    store.save(doc)
                return doc

        raise IngestionError(
            f"No ingester registered for '{path.suffix}' files."
        )

    def supports(self, path: Path) -> bool:
        """Return ``True`` if any registered ingester handles *path*."""
        return any(ing.supports(Path(path)) for ing in self._ingesters)
