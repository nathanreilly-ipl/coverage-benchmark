"""Shared room categories: one vocabulary every dataset's labels map onto, or n/a.

The tables live in a YAML file (config/categories.yaml, chosen by run.categories): `vocabulary`
names the shared categories, `maps` holds one table per label source (native label -> shared
category). A synthetic format names its label source (`label_source`); a prepared reference
directory's source is the adapter that made it. Labels are matched lowercased, with hyphens and
spaces read as underscores; anything unlisted, and any source without a table, is n/a.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import yaml

NA = "n/a"


class CategoryError(ValueError):
    pass


def normalise(label: str | None) -> str:
    return re.sub(r"[-\s]+", "_", str(label or "").strip().lower())


@dataclass
class Categories:
    vocabulary: dict[str, str]
    maps: dict[str, dict[str, str]]
    path: str

    @property
    def names(self) -> list[str]:
        return list(self.vocabulary)

    def map(self, source: str | None, labels) -> list[str]:
        table = self.maps.get(source or "", {})
        return [table.get(normalise(lab), NA) for lab in labels]

    def provenance(self, source: str | None) -> dict:
        return {"file": self.path, "source": source, "has_table": (source or "") in self.maps}


def load(path: Path) -> Categories:
    path = Path(path)
    doc = yaml.safe_load(path.read_text()) or {}
    unknown = sorted(set(doc) - {"vocabulary", "maps"})
    if unknown:
        raise CategoryError(f"{path}: unknown keys {unknown}; expected vocabulary and maps")
    vocab = {str(k): str(v) for k, v in (doc.get("vocabulary") or {}).items()}
    if not vocab or NA in vocab:
        raise CategoryError(f"{path}: vocabulary must be a non-empty mapping without {NA!r}")
    maps = {}
    for source, table in (doc.get("maps") or {}).items():
        table = {normalise(k): str(v) for k, v in (table or {}).items()}
        bad = sorted({v for v in table.values() if v not in vocab})
        if bad:
            raise CategoryError(f"{path}: maps.{source} uses categories outside the vocabulary: {bad}")
        maps[str(source)] = table
    return Categories(vocab, maps, str(path))
