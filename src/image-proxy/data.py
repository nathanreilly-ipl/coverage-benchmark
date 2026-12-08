"""Photos for the image proxy: Places365 categories, fixed splits, and each design's training list.

Reads the benchmark's prepared manifests (data/places365_{train,val}_indoor/manifest.csv), read-only,
and keeps the photos the benchmark's reference keeps (`kept`: no people, room views).

Per category, photos are ordered by a hash of their id, so the split never depends on file order:
- TRAIN categories: the first N_TEST of the training pool are test photos, the next N_POOL are
  available to train on. A design takes the first n of those per category it includes.
- TEST_ONLY categories: the first N_TEST of the training pool are test photos; none is trained on.
- Every kept validation photo of either kind is a test photo too.

A design's training set always has about SET_SIZE photos: SET_SIZE / (categories included) from each.

The mixed designs (designs.MIX) give some categories more than an equal share, so they draw on a longer
pool: N_POOL_MAX photos per TRAIN category, the first N_POOL of which are the pool above. The extra
photos are listed in ROOT/splits_extra.json, so splits.json and everything built on it stay as they were.

uv run python src/image-proxy/data.py     # writes ROOT/splits.json and prints the counts
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
ROOT = Path("/mnt/data/nathan.reilly/image-proxy")
MANIFESTS = {"train": REPO / "data" / "places365_train_indoor", "val": REPO / "data" / "places365_val_indoor"}
TRAIN = ["bedroom", "living_room", "dining_room", "home_office", "kitchen", "bathroom", "recreation_room", "lobby",
         "office", "conference_room"]
TEST_ONLY = ["hotel_room", "childs_room", "restaurant", "art_studio", "classroom"]
N_TEST = 500
SET_SIZE = 15000
N_POOL = -(-SET_SIZE // (len(TRAIN) - 1))        # enough per category for a leave-one-out design: 1,667
N_POOL_MAX = 2137                                # what every TRAIN category has after its test photos (lobby: 2,637 kept)


def order(pid: str) -> str:
    return hashlib.sha1(pid.encode()).hexdigest()


def build(n_pool: int = N_POOL) -> dict:
    """{category: {"test": [...], "pool": [...]}} with each photo as {"id", "path"} (absolute path)."""
    by = {c: {"train": [], "val": []} for c in TRAIN + TEST_ONLY}
    for split, d in MANIFESTS.items():
        root = Path(json.loads((d / "dataset.json").read_text())["source_root"])
        with open(d / "manifest.csv") as f:
            for r in csv.DictReader(f):
                if r["kept"] == "1" and r["label"] in by:
                    by[r["label"]][split].append({"id": r["id"], "path": str(root / r["path"])})
    out = {}
    for c, d in by.items():
        pool = sorted(d["train"], key=lambda p: order(p["id"]))
        test = pool[:N_TEST] + sorted(d["val"], key=lambda p: order(p["id"]))
        out[c] = {"test": test, "pool": pool[N_TEST:N_TEST + n_pool] if c in TRAIN else []}
        assert len(pool) >= N_TEST + (n_pool if c in TRAIN else 0), (c, len(pool))
    return out


def splits() -> dict:
    p = ROOT / "splits.json"
    if not p.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(build()))
    return json.loads(p.read_text())


def extra_pool() -> dict:
    """{category: [photos]}: pool photos N_POOL .. N_POOL_MAX of each TRAIN category, in pool order."""
    p = ROOT / "splits_extra.json"
    if not p.exists():
        base, longer = splits(), build(N_POOL_MAX)
        out = {}
        for c in TRAIN:
            assert [x["id"] for x in longer[c]["pool"][:N_POOL]] == [x["id"] for x in base[c]["pool"]], c
            assert [x["id"] for x in longer[c]["test"]] == [x["id"] for x in base[c]["test"]], c
            out[c] = longer[c]["pool"][N_POOL:]
        p.write_text(json.dumps(out))
    return json.loads(p.read_text())


def design_categories(leave_out: list[str]) -> list[str]:
    return [c for c in TRAIN if c not in leave_out]


def per_category(leave_out: list[str]) -> int:
    return -(-SET_SIZE // len(design_categories(leave_out)))


if __name__ == "__main__":
    s = splits()
    for c, d in s.items():
        print(f"{c:16s} test {len(d['test']):4d}  pool {len(d['pool']):5d}  {'train' if c in TRAIN else 'test only'}")
    print("photos to encode:", sum(len(d["test"]) + len(d["pool"]) for d in s.values()))
