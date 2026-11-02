"""Any directory tree of images: the generic synthetic format, detected last.

Item id = the image's path relative to the root; label = its parent folder relative to the root
(none for images directly in the root).
"""

from __future__ import annotations

import os
from pathlib import Path

from ..base import IMAGE_SUFFIXES, EmbeddingSet, Item, RFormat, SFormat, Validation


def _walk_images(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for f in sorted(filenames):
            if f.lower().endswith(IMAGE_SUFFIXES):
                yield Path(dirpath) / f


def image_items(root: Path) -> list[Item]:
    root = Path(root)
    out = []
    for p in _walk_images(root):
        rel = p.relative_to(root)
        parent = rel.parent.as_posix()
        out.append(Item(rel.as_posix(), p, None if parent == "." else parent))
    return out


class ImageFolder(SFormat):
    name = "image-folder"

    def __init__(self, root: Path, label_source: str | None = None):
        """`label_source`: the table of config/categories.yaml its folder names use, if any."""
        super().__init__(root)
        self.label_source = label_source
        self._items = image_items(self.root)

    @classmethod
    def validate(cls, root: Path) -> Validation:
        for p in _walk_images(Path(root)):
            return Validation.accept(f"image {p.relative_to(root)}")
        return Validation.reject(f"no {'/'.join(IMAGE_SUFFIXES)} files")

    def items(self) -> list[Item]:
        return self._items

    def provenance(self) -> dict:
        return {"sformat": self.name, "root": str(self.root), "n": len(self._items)}

    def accept(self, r: RFormat) -> EmbeddingSet:
        return r.visit_image_folder(self)
