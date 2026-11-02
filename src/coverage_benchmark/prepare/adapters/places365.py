"""Places365-Standard -> image-manifest-v1 (validation or training split).

Raw layout under --src, as downloaded from data.csail.mit.edu/places/places365 plus
IO_places365.txt from github.com/CSAILVision/places365:

    val_large/Places365_val_00000001.jpg ...   (or val_256/; validation split)
    places365_val.txt           image name -> category index
    data_large/a/airfield/00000001.jpg ...     (or data_256/; training split)
    places365_train_standard.txt  '/a/airfield/00000001.jpg 0' ...
    categories_places365.txt    '/a/airfield 0' ...
    IO_places365.txt            '/a/airfield 2' ... (1 indoor, 2 outdoor)

label = the category without its letter prefix ('/c/church/indoor' -> 'church/indoor');
places365.category = the full category path; places365.io = indoor | outdoor.
id = 'Places365_val_00000001', or for the training split 'Places365_train_a_airfield_00000001'.
--categories reads only the listed labels, so the training images of those categories alone need
to be on disk. --per-category and --limit draw seeded random subsets. The subset is the source the
prepared directory describes, so rows outside it are not written.
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from ..base import Adapter

IO_NAMES = {"1": "indoor", "2": "outdoor"}
IMAGE_DIRS = {"val": ("val_large", "val_256"), "train": ("data_large", "data_256")}
LISTS = {"val": "places365_val.txt", "train": "places365_train_standard.txt"}


class Places365(Adapter):
    name = "places365"

    @classmethod
    def add_arguments(cls, p: argparse.ArgumentParser) -> None:
        p.add_argument("--split", choices=sorted(IMAGE_DIRS))
        p.add_argument("--images", help="image folder under --src (default: val_large, else val_256; "
                                        "for train: data_large, else data_256)")
        p.add_argument("--categories", help="comma-separated labels to read, e.g. living_room,library/indoor")
        p.add_argument("--per-category", type=int, help="random images per category")
        p.add_argument("--limit", type=int, help="random images overall (after --per-category)")
        p.add_argument("--seed", type=int)

    def __init__(self, src: Path, split: str = "val", images: str | None = None, categories: str | None = None,
                 per_category: int | None = None, limit: int | None = None, seed: int = 0):
        super().__init__(src, split=split, images=images, categories=categories, per_category=per_category,
                         limit=limit, seed=seed)
        if split not in IMAGE_DIRS:
            raise ValueError(f"split {split!r}: one of {sorted(IMAGE_DIRS)}")
        self.split = split
        self.categories = [c.strip() for c in categories.split(",") if c.strip()] if categories else None
        if images is None:
            images = next((d for d in IMAGE_DIRS[split] if (self.src / d).is_dir()), None)
            if images is None:
                raise FileNotFoundError(f"{self.src}: none of {IMAGE_DIRS[split]}")
        self.images = images
        self.per_category, self.limit, self.seed = per_category, limit, seed

    def columns(self) -> list[str]:
        return ["places365.category", "places365.io"]

    def _read_pairs(self, name: str) -> list[tuple[str, str]]:
        path = self.src / name
        if not path.exists():
            raise FileNotFoundError(f"{path} missing (see the module docstring for the raw layout)")
        return [tuple(line.split()) for line in path.read_text().splitlines() if line.strip()]

    def rows(self):
        categories = {idx: cat for cat, idx in self._read_pairs("categories_places365.txt")}
        io = {cat: IO_NAMES[v] for cat, v in self._read_pairs("IO_places365.txt")}
        images = self._read_pairs(LISTS[self.split])
        if self.categories is not None:
            wanted = {cat.split("/", 2)[2]: idx for cat, idx in self._read_pairs("categories_places365.txt")}
            unknown = [c for c in self.categories if c not in wanted]
            if unknown:
                raise ValueError(f"unknown Places365 categories: {unknown}")
            keep = {wanted[c] for c in self.categories}
            images = [x for x in images if x[1] in keep]
        rng = random.Random(self.seed)
        if self.per_category is not None:
            by_cat = defaultdict(list)
            for name, idx in images:
                by_cat[idx].append((name, idx))
            images = [x for idx in sorted(by_cat, key=int)
                      for x in rng.sample(by_cat[idx], min(self.per_category, len(by_cat[idx])))]
        if self.limit is not None and self.limit < len(images):
            images = rng.sample(images, self.limit)
        for name, idx in sorted(images):
            cat = categories[idx]
            path = f"{self.images}/{name.lstrip('/')}"
            if not (self.src / path).exists():
                raise FileNotFoundError(f"{self.src / path} listed in {LISTS[self.split]} but missing")
            # validation names are unique ('Places365_val_00000001.jpg'); training names repeat per category
            rid = Path(name).stem if self.split == "val" else "Places365_train_" + name.lstrip("/").rsplit(".", 1)[0].replace("/", "_")
            yield {"id": rid, "path": path, "label": cat.split("/", 2)[2],
                   "places365.category": cat, "places365.io": io[cat]}
