"""image-manifest-v1: the directory layout every prepared reference dataset ends up in.

manifest.csv   one row per candidate image. Required columns: id, path (relative to the source
               root), label, kept (1 or 0), reason. Every other column is named
               `<stage name>.<column>` after the adapter or annotator that wrote it.
dataset.json   `layout`, `source_root`, and `stages`: one record appended per adapt, annotate
               and filter run (options, models, predicates, counts, time).

Both files are written to a temporary name and renamed into place, so an interrupted stage
leaves the previous version intact.
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import os
from dataclasses import dataclass
from pathlib import Path

from ..formats.base import Validation

LAYOUT = "image-manifest-v1"
REQUIRED = ("id", "path", "label", "kept", "reason")
MANIFEST, META = "manifest.csv", "dataset.json"


class LayoutError(ValueError):
    pass


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


@dataclass
class Manifest:
    root: Path
    meta: dict
    columns: list[str]
    rows: list[dict[str, str]]

    @property
    def source_root(self) -> Path:
        return Path(self.meta["source_root"])

    def kept(self) -> list[dict[str, str]]:
        return [r for r in self.rows if r["kept"] == "1"]

    def image_path(self, row: dict[str, str]) -> Path:
        return self.source_root / row["path"]

    def add_columns(self, names) -> None:
        for n in names:
            if n not in self.columns:
                self.columns.append(n)
                for r in self.rows:
                    r[n] = ""

    def record(self, stage: str, name: str, **fields) -> dict:
        rec = {"stage": stage, "name": name, "at": now(), **fields}
        self.meta.setdefault("stages", []).append(rec)
        return rec

    def last_record(self, stage: str, name: str) -> dict | None:
        return next((r for r in reversed(self.meta.get("stages", [])) if r["stage"] == stage and r["name"] == name), None)


def validate(root: Path) -> Validation:
    root = Path(root)
    try:
        meta = json.loads((root / META).read_text())
    except FileNotFoundError:
        return Validation.reject(f"no {META}")
    except (OSError, ValueError) as e:
        return Validation.reject(f"{META} unreadable: {e}")
    if meta.get("layout") != LAYOUT:
        return Validation.reject(f"{META} layout is {meta.get('layout')!r}, not {LAYOUT!r}")
    if not (root / MANIFEST).exists():
        return Validation.reject(f"no {MANIFEST}")
    return Validation.accept(f"{LAYOUT} with source root {meta.get('source_root')}")


def read(root: Path) -> Manifest:
    root = Path(root)
    v = validate(root)
    if not v.ok:
        raise LayoutError(f"{root}: {v.reason}")
    meta = json.loads((root / META).read_text())
    with open(root / MANIFEST, newline="") as fh:
        reader = csv.DictReader(fh)
        columns = list(reader.fieldnames or [])
        rows = list(reader)
    missing = [c for c in REQUIRED if c not in columns]
    if missing:
        raise LayoutError(f"{root / MANIFEST}: missing required columns {missing}")
    return Manifest(root, meta, columns, rows)


def _replace(path: Path, write) -> None:
    tmp = path.with_name(f".{path.name}.tmp{os.getpid()}")
    with open(tmp, "w", newline="") as fh:
        write(fh)
    os.replace(tmp, path)


def write(m: Manifest) -> None:
    m.root.mkdir(parents=True, exist_ok=True)

    def rows(fh):
        w = csv.DictWriter(fh, fieldnames=m.columns)
        w.writeheader()
        w.writerows(m.rows)

    _replace(m.root / MANIFEST, rows)
    _replace(m.root / META, lambda fh: fh.write(json.dumps(m.meta, indent=1) + "\n"))


def create(out: Path, source_root: Path, rows: list[dict], own_columns: list[str], force: bool = False) -> Manifest:
    """A new prepared directory with every row kept. `own_columns` are the adapter's prefixed
    columns, in order."""
    out = Path(out)
    if (out / MANIFEST).exists() and not force:
        raise LayoutError(f"{out} already holds a {MANIFEST}; pass --force to replace it")
    ids = set()
    for r in rows:
        for c in ("id", "path", "label"):
            if not r.get(c):
                raise LayoutError(f"row without {c}: {r}")
        if r["id"] in ids:
            raise LayoutError(f"duplicate id {r['id']!r}")
        ids.add(r["id"])
    columns = list(REQUIRED) + list(own_columns)
    full = [{**{c: "" for c in columns}, **{k: str(v) for k, v in r.items()}, "kept": "1", "reason": ""} for r in rows]
    extra = {k for r in full for k in r} - set(columns)
    if extra:
        raise LayoutError(f"rows carry undeclared columns {sorted(extra)}")
    meta = {"layout": LAYOUT, "source_root": str(Path(source_root).resolve()), "created_at": now(), "stages": []}
    return Manifest(out, meta, columns, full)
