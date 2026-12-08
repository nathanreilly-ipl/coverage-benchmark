"""Hold-out parts: a fixed pseudo-random part number per image, so one prepared directory can serve
as two disjoint sets, e.g. a reference (`--where "holdout.part < 10"`) and the adaptation pool it
must not overlap (`run.adapt.pool_where: "holdout.part >= 10"`), both reading the directory's
embedding cache.

Column: part, an integer in [0, parts), from a hash of the salt and the image's path relative to the
dataset's source root, so it does not depend on row order, on which rows are kept, or on where the
download lives. Every category is split in about the same proportion.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..base import Annotator

SALT = "coverage-benchmark/holdout/0"


class HoldoutAnnotator(Annotator):
    name = "holdout"
    columns = ("part",)

    def __init__(self, parts: int | str = 100, salt: str = SALT):
        self.parts, self.salt = int(parts), str(salt)
        if self.parts < 2:
            raise ValueError(f"holdout parts {self.parts}: at least 2")
        self._source_root: Path | None = None

    def identity(self) -> dict:
        return {"parts": self.parts, "salt": self.salt}

    def bind(self, root: Path) -> None:
        self._source_root = Path(json.loads((Path(root) / "dataset.json").read_text())["source_root"])

    def part(self, rel: str) -> int:
        h = hashlib.sha1(f"{self.salt}:{rel}".encode()).digest()
        return int.from_bytes(h[:8], "big") % self.parts

    def annotate(self, paths: list[Path]) -> list[dict]:
        def rel(p: Path) -> str:
            p = Path(p)
            if self._source_root is not None:
                try:
                    return p.relative_to(self._source_root).as_posix()
                except ValueError:
                    pass
            return p.as_posix()
        return [{"part": self.part(rel(p))} for p in paths]
