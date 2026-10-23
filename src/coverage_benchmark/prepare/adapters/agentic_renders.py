"""agentic-scenes protocol renders -> image-manifest-v1 (e.g. the 3D-FRONT parity reference).

Reads with the agentic-renders synthetic format's reader, so the two stay in step. label = the
room type; agentic-renders.row_id and agentic-renders.protocol record where each image came from.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ...formats.synthetic.agentic_renders import read_renders
from ..base import Adapter


class AgenticRendersAdapter(Adapter):
    name = "agentic-renders"

    @classmethod
    def add_arguments(cls, p: argparse.ArgumentParser) -> None:
        p.add_argument("--view", default="corner_eye")
        p.add_argument("--protocol", default=None, help="camera protocol hash, when the renders mix several")

    def __init__(self, src: Path, view: str = "corner_eye", protocol: str | None = None):
        super().__init__(src, view=view, protocol=protocol)
        self.view, self.protocol = view, protocol

    def columns(self) -> list[str]:
        return [f"{self.name}.row_id", f"{self.name}.protocol"]

    def rows(self):
        for r in read_renders(self.src, self.view, self.protocol):
            yield {"id": r.item.id, "path": r.item.path.relative_to(self.src).as_posix(), "label": r.item.label,
                   f"{self.name}.row_id": r.row_id, f"{self.name}.protocol": r.protocol}
