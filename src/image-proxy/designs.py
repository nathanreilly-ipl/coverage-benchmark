"""The fine-tune designs of step 1 (real photos only): which categories a run trains on, and its seed.

Every design trains on about data.SET_SIZE photos: an equal share from each category it includes.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import data as D

STEPS = 6000                # pilot (2026-11-17): the trained-vs-untrained gap grows with steps; 6,000 beat 3,000
BATCH = 16
RANK, ALPHA, LR = 64, 32.0, 1e-4
SCHED = "constant"          # learning-rate schedule after a 100-step warm-up: constant or cosine

DESIGNS: dict[str, dict] = {}
for s in (0, 1, 2):
    DESIGNS[f"all_s{s}"] = {"leave_out": [], "seed": s}
for c in D.TRAIN:
    DESIGNS[f"no_{c}_s0"] = {"leave_out": [c], "seed": 0}
for s in (1, 2):
    DESIGNS[f"no_bedroom_s{s}"] = {"leave_out": ["bedroom"], "seed": s}


# ---- Mixed designs (2026-11-20): how much of a category does a training set need? ----
# Each design keeps the total at SET_SIZE and reduces three categories to a low count; the other seven
# share the rest equally (1,886 to 2,136 each). Over the 30 designs every category is reduced 9 times
# (MIX_LEVELS), and every pair of categories is reduced together 1 to 3 times. The designs were drawn once by
# `python designs.py make-mix` and are kept in mix_designs.json, so they never depend on a random stream.
# A design's photos of a category are a random subset of its pool of data.N_POOL_MAX (mix_photos()).
MIX_LEVELS = [0, 0, 50, 50, 200, 200, 200, 800, 800]       # a category's nine reduced counts
MIX_N, MIX_REDUCED = 30, 3
MIX_FILE = Path(__file__).parent / "mix_designs.json"
MIX: dict[str, dict] = json.loads(MIX_FILE.read_text()) if MIX_FILE.exists() else {}
# Runs already made whose extra scoring block (score.py --block b) is wanted too.
RESCORE_B = ["pretrained", *DESIGNS]
TASKS = [*MIX, *RESCORE_B]                                 # the batch, in mix.sbatch array order


# ---- Noise-field designs (2026-11-24): training sets not tied to room types (noise_designs.py) ----
# nz_NN: equal neighbour weights; nw_NN (2026-11-26): distance-weighted, same starting noise.
NOISE: dict[str, dict] = {}
for _f in ("noise_designs.json", "noise_w_designs.json"):
    if (Path(__file__).parent / _f).exists():
        NOISE.update(json.loads((Path(__file__).parent / _f).read_text()))
NOISE_TASKS = [n for n in NOISE if n.startswith("nz_")]    # sbatch --array=0-25 --export=ALL,LIST=NOISE_TASKS mix.sbatch
NOISE_W_TASKS = [n for n in NOISE if n.startswith("nw_")]  # sbatch --array=0-23 --export=ALL,LIST=NOISE_W_TASKS mix.sbatch
_members: dict = {}


def design(name: str) -> dict:
    for group in (DESIGNS, MIX, NOISE):
        if name in group:
            return {"name": name, **group[name]}
    raise KeyError(name)


def pool_indices(d: dict, cat: str) -> np.ndarray:
    """Sorted indices into a category's pool (data.N_POOL_MAX long) of a design's training photos."""
    if "counts" in d:
        return mix_photos(d, cat)
    if "noise" in d:
        if not _members:
            for f in ("noise_members.npz", "noise_w_members.npz"):
                if (Path(__file__).parent / f).exists():
                    _members.update(np.load(Path(__file__).parent / f))
        return np.flatnonzero(_members[d["name"]][D.TRAIN.index(cat)])
    return np.arange(0 if cat in d["leave_out"] else D.per_category(d["leave_out"]))


def mix_photos(d: dict, cat: str) -> np.ndarray:
    """Sorted indices into a category's pool (the first data.N_POOL, then the extra photos) for a mixed design."""
    rng = np.random.default_rng([20261120, d["draw"], D.TRAIN.index(cat)])
    return np.sort(rng.permutation(D.N_POOL_MAX)[:d["counts"][cat]])


def make_mix(seed: int = 0, tries: int = 20000) -> dict:
    rng = np.random.default_rng(seed)
    C = len(D.TRAIN)
    best, best_score = None, None
    for _ in range(tries):                                 # which three categories each design reduces
        seq = np.concatenate([rng.permutation(C) for _ in range(MIX_N * MIX_REDUCED // C)]).reshape(MIX_N, MIX_REDUCED)
        if any(len(set(t)) < MIX_REDUCED for t in seq):
            continue
        pairs = np.zeros((C, C), int)
        for t in seq:
            for a in t:
                for b in t:
                    if a < b:
                        pairs[a, b] += 1
        p = pairs[np.triu_indices(C, 1)]
        score = (p.max() - p.min(), (p ** 2).sum())
        if best_score is None or score < best_score:
            best, best_score = seq, score
    while True:                                            # which level each of those gets
        level = {}
        for c in range(C):
            where = [i for i in range(MIX_N) if c in best[i]]
            for i, lv in zip(where, rng.permutation(MIX_LEVELS)):
                level[i, c] = int(lv)
        if all(sum(level[i, c] for c in best[i]) > 0 for i in range(MIX_N)):   # three zeros would need more than the pool
            break
    out = {}
    for i in range(MIX_N):
        low = {D.TRAIN[c]: level[i, c] for c in best[i]}
        rest = D.SET_SIZE - sum(low.values())
        full = -(-rest // (C - MIX_REDUCED))
        assert full <= D.N_POOL_MAX, (i, full)
        out[f"mix_{i:02d}"] = {"leave_out": [], "seed": 0, "draw": i, "reduced": low,
                               "counts": {c: low.get(c, full) for c in D.TRAIN}}
    print("pairs reduced together: min/max over pairs", best_score[0], "apart")
    return out


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["make-mix"]:
        assert not MIX_FILE.exists(), "mix_designs.json exists: the designs are fixed"
        MIX_FILE.write_text(json.dumps(make_mix(), indent=1))
    for name, d in (MIX or json.loads(MIX_FILE.read_text())).items():
        print(name, sum(d["counts"].values()), d["reduced"], "others", max(d["counts"].values()))
