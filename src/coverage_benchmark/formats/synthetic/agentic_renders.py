"""agentic-scenes scene directories with protocol renders: the synthetic format and its reader.

Layout, anywhere under the root: `<scene>/renders/<view>_<version>_<engine>__<room>.png` beside a
sidecar `.json` holding at least `view`, `row_id`, `room_type` and `protocol.hash`. One view is
read per run (`view`, default corner_eye). Renders made under several camera protocols are refused
unless `protocol` picks one, so differently framed images never mix silently.

Item ids are the render's path relative to the root: agentic-scenes row ids repeat across
corpora that reuse a spec. Labels are the room type, or, where agentic-scenes has none for it
(`other`), the type the room id declares ('craft-room_0/0' -> 'craft_room').
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..base import EmbeddingSet, FormatError, Item, RFormat, SFormat, Validation

SIDECAR_KEYS = ("view", "row_id", "room_type", "protocol")


@dataclass(frozen=True)
class Render:
    item: Item
    row_id: str
    view: str
    protocol: str


def sidecars(root: Path, ordered: bool = True) -> Iterator[tuple[Path, dict]]:
    """(sidecar path, record) of every render under `root` whose PNG exists; `ordered=False`
    yields in directory order, so a caller that stops at the first one does not walk the tree."""
    paths = Path(root).glob("**/renders/*.json")
    for p in sorted(paths) if ordered else paths:
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(rec, dict) and all(k in rec for k in SIDECAR_KEYS) and p.with_suffix(".png").exists():
            yield p, rec


def room_label(rec: dict) -> str:
    """The room type, or for `other` the type declared in the room id: 'craft-room_0/0' ->
    'craft_room', 3D-FRONT 'Balcony-3322' -> 'balcony'."""
    if rec["room_type"] != "other":
        return rec["room_type"]
    declared = re.sub(r"[-_]\d+(/\d+)?$", "", str(rec.get("room_id", "")))
    return re.sub(r"[-\s]+", "_", declared).lower() or "other"


def read_renders(root: Path, view: str = "corner_eye", protocol: str | None = None) -> list[Render]:
    root = Path(root)
    found = [(p, rec) for p, rec in sidecars(root) if rec["view"] == view]
    hashes = Counter(rec["protocol"]["hash"] for _, rec in found)
    if not found:
        raise FormatError(f"{root}: no {view!r} renders")
    if protocol is None and len(hashes) > 1:
        raise FormatError(f"{root}: {view!r} renders under {len(hashes)} camera protocols "
                          f"({', '.join(f'{h}: {n}' for h, n in hashes.most_common())}); pick one with protocol=HASH")
    if protocol is not None:
        found = [(p, rec) for p, rec in found if rec["protocol"]["hash"] == protocol]
        if not found:
            raise FormatError(f"{root}: no {view!r} renders under protocol {protocol}; have {dict(hashes)}")
    out = []
    for p, rec in found:
        png = p.with_suffix(".png")
        rel = png.relative_to(root).with_suffix("").as_posix()
        out.append(Render(Item(rel, png, room_label(rec)), rec["row_id"], rec["view"], rec["protocol"]["hash"]))
    return out


class AgenticRenders(SFormat):
    name = "agentic-renders"
    label_source = "agentic-renders"

    def __init__(self, root: Path, view: str = "corner_eye", protocol: str | None = None):
        super().__init__(root)
        self.view = view
        self.protocol = protocol
        self.renders = read_renders(self.root, view, protocol)

    @classmethod
    def validate(cls, root: Path) -> Validation:
        for p, rec in sidecars(root, ordered=False):
            return Validation.accept(f"render sidecar {p.relative_to(root)}")
        return Validation.reject("no renders/<view>_*.png with a sidecar JSON (view, row_id, room_type, protocol)")

    def items(self) -> list[Item]:
        return [r.item for r in self.renders]

    def provenance(self) -> dict:
        return {"sformat": self.name, "root": str(self.root), "view": self.view,
                "protocol": self.renders[0].protocol, "n": len(self.renders)}

    def accept(self, r: RFormat) -> EmbeddingSet:
        return r.visit_agentic_renders(self)
