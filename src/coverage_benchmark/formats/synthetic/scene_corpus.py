"""dream-ssl scene corpora (make-corpus output): the synthetic format and its reader.

Layout under the root: `<room>__<variant>/<seed>/scene.json` beside `renders/<view>.png`, the
record's `render.files` listing the scene's renders. Views are recognised by name: `center_<x>`
(from near the middle of the room) and `<ne|nw|se|sw>_<upper|lower>` (from a corner, high or low);
`views` picks the kinds read (center, corner, or both: center,corner); `rooms` the rooms read
(comma-separated; default every room under the root, so name them while a corpus is still growing).
A room present under several variants (`__local-assets`, ...) is refused unless `variant` picks
one, so two copies of the same scenes never mix silently.

The reference format embeds every render read; `aggregate` decides the rows. none (the default):
one row per render, its scene as its group, so a reference photo's nearest synthetic row is the
best-matching view of any scene (best view) and cross-fitting keeps a scene's renders in one fold.
mean: one row per scene, the average of its renders rescaled to unit length. Scene ids are
`<room>__<variant>/<seed>`, render ids add `/<view>`; labels are the room (`dining-room`), in the
`scene-corpus` table of config/categories.yaml.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from ..base import EmbeddingSet, FormatError, Item, RFormat, SFormat, Validation

VIEW_KINDS = {"center": re.compile(r"center_[a-z0-9]+"), "corner": re.compile(r"(ne|nw|se|sw)_(upper|lower)")}
AGGREGATES = ("none", "mean")


def view_kind(view: str) -> str | None:
    return next((k for k, p in VIEW_KINDS.items() if p.fullmatch(view)), None)


@dataclass(frozen=True)
class Scene:
    id: str                     # <room>__<variant>/<seed>
    room: str
    variant: str
    renders: tuple[Item, ...]   # the renders read, by view name


def scene_records(root: Path) -> Iterator[tuple[Path, dict]]:
    """(scene directory, record) of every scene under `root` whose scene.json lists rendered files."""
    for p in sorted(Path(root).glob("*/*/scene.json")):
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and isinstance(rec.get("render"), dict) and rec["render"].get("files"):
            yield p.parent, rec


def read_scenes(root: Path, views: tuple[str, ...], variant: str | None = None,
                rooms: tuple[str, ...] | None = None) -> list[Scene]:
    root = Path(root)
    found = list(scene_records(root))
    if not found:
        raise FormatError(f"{root}: no <room>__<variant>/<seed>/scene.json listing render.files")
    if rooms is not None:
        present = sorted({d.parent.name.partition("__")[0] for d, _ in found})
        missing = [r for r in rooms if r not in present]
        if missing:
            raise FormatError(f"{root}: no rendered scenes of {', '.join(missing)}; rooms here: {', '.join(present)}")
        found = [(d, rec) for d, rec in found if d.parent.name.partition("__")[0] in rooms]
    variants = defaultdict(set)
    for d, _ in found:
        room, _, var = d.parent.name.partition("__")
        variants[room].add(var)
    mixed = {r: sorted(v) for r, v in variants.items() if len(v) > 1}
    if variant is None and mixed:
        listed = "; ".join(f"{r}: {', '.join(v)}" for r, v in mixed.items())
        raise FormatError(f"{root}: rooms under several variants ({listed}); pick one with variant=NAME")
    scenes = []
    for d, rec in found:
        room, _, var = d.parent.name.partition("__")
        if variant is not None and var != variant:
            continue
        items = []
        for f in rec["render"]["files"]:
            view = Path(f).stem
            kind = view_kind(view)
            if kind is None:
                raise FormatError(f"{d / 'renders' / f}: view {view!r} is neither center_<x> nor <ne|nw|se|sw>_<upper|lower>")
            if kind not in views:
                continue
            png = d / "renders" / f
            if not png.exists():
                raise FormatError(f"{png}: listed in {d / 'scene.json'} but missing")
            items.append(Item(f"{d.parent.name}/{d.name}/{view}", png, room))
        if items:
            scenes.append(Scene(f"{d.parent.name}/{d.name}", room, var, tuple(sorted(items, key=lambda it: it.id))))
    if not scenes:
        raise FormatError(f"{root}: no {'/'.join(views)} renders" + (f" under variant {variant!r}" if variant else ""))
    return scenes


class SceneCorpus(SFormat):
    name = "scene-corpus"
    label_source = "scene-corpus"

    def __init__(self, root: Path, views: str = "center", aggregate: str = "none", variant: str | None = None,
                 rooms: str | None = None):
        super().__init__(root)
        self.views = tuple(v.strip() for v in views.split(",") if v.strip())
        if not self.views or any(v not in VIEW_KINDS for v in self.views):
            raise FormatError(f"views={views!r}: a comma-separated list of {', '.join(VIEW_KINDS)}")
        if aggregate not in AGGREGATES:
            raise FormatError(f"aggregate={aggregate!r}: one of {', '.join(AGGREGATES)}")
        self.aggregate = aggregate
        self.variant = variant
        self.rooms = tuple(r.strip() for r in rooms.split(",") if r.strip()) if rooms else None
        self.scenes = read_scenes(self.root, self.views, variant, self.rooms)

    @classmethod
    def validate(cls, root: Path) -> Validation:
        for d, _ in scene_records(root):
            return Validation.accept(f"scene record {(d / 'scene.json').relative_to(root)}")
        return Validation.reject("no <room>__<variant>/<seed>/scene.json listing render.files")

    def items(self) -> list[Item]:
        """Every render read, scene by scene."""
        return [it for s in self.scenes for it in s.renders]

    def provenance(self) -> dict:
        return {"sformat": self.name, "root": str(self.root), "views": list(self.views), "aggregate": self.aggregate,
                "rooms": list(self.rooms) if self.rooms else "all",
                "variants": sorted({s.variant for s in self.scenes}), "scenes": len(self.scenes),
                "renders": sum(len(s.renders) for s in self.scenes),
                "scenes_by_room": dict(sorted(Counter(s.room for s in self.scenes).items()))}

    def collapse(self, E: EmbeddingSet) -> EmbeddingSet:
        """The rows to measure from the render vectors `E` (in items() order): under aggregate=none
        the renders, each grouped by its scene; under mean one row per scene, the mean of its renders
        rescaled to unit length (a point of the cosine spaces every reference format uses), its
        first render as the preview image."""
        if E.ids != [it.id for it in self.items()]:
            raise ValueError("render vectors are not in items() order")
        if self.aggregate == "none":
            return EmbeddingSet(E.X, E.ids, E.labels, E.provenance, sources=E.sources,
                                groups=[s.id for s in self.scenes for _ in s.renders])
        X, at = [], 0
        for s in self.scenes:
            m = E.X[at:at + len(s.renders)].astype(np.float64).mean(0)
            X.append(m / np.linalg.norm(m))
            at += len(s.renders)
        return EmbeddingSet(np.stack(X).astype(np.float32), [s.id for s in self.scenes], [s.room for s in self.scenes],
                            E.provenance, sources=[str(s.renders[0].path) for s in self.scenes])

    def accept(self, r: RFormat) -> EmbeddingSet:
        return r.visit_scene_corpus(self)
