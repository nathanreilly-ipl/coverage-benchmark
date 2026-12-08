"""Adapters (source specific: raw download -> rows) and annotators (generic: images -> columns)."""

from __future__ import annotations

import argparse
from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Iterable


class Adapter(ABC):
    """Reads one kind of raw download and yields manifest rows: id, path (relative to
    `source_root`), label, plus the adapter's own columns, each named `<name>.<column>`."""
    name: ClassVar[str]

    @classmethod
    def add_arguments(cls, p: argparse.ArgumentParser) -> None:
        """Source-specific flags of `prepare <name>`, named like __init__'s keywords and without
        defaults: unset flags fall back to config/prepare.yaml `adapters.<name>`."""

    def __init__(self, src: Path, **opts):
        self.src = Path(src)
        self.opts = opts

    @property
    def source_root(self) -> Path:
        return self.src

    @abstractmethod
    def columns(self) -> list[str]:
        """The adapter's own columns, prefixed with its name."""

    @abstractmethod
    def rows(self) -> Iterable[dict]: ...


class Annotator(ABC):
    """Reads images only and returns, per image, values for its `columns` (unprefixed; the
    annotate stage stores them as `<name>.<column>`)."""
    name: ClassVar[str]
    columns: ClassVar[tuple[str, ...]]

    @abstractmethod
    def identity(self) -> dict:
        """What must match for stored values to be reused: model id, revision, settings."""

    def provenance(self) -> dict:
        return self.identity()

    def bind(self, root: Path) -> None:
        """Called by the annotate stage with the prepared directory before annotate(); annotators
        that read the embedding cache key it by this directory, as the reference formats do."""

    @abstractmethod
    def annotate(self, paths: list[Path]) -> list[dict]: ...
