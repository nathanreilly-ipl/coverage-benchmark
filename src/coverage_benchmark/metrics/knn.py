"""k-NN manifold metrics over any distance: radii, coverage, density, precision, recall.

Coverage and density follow Naeem et al. 2020: a ball around every reference point, its radius
the distance to the k-th nearest other reference point. Precision and recall follow Kynkaanniemi
et al. 2019, from the same distances. Distances are computed in row chunks, so memory grows with
chunk x n rather than n x n.

Coverage depends on the ratio of sample sizes, so `matched` reports it on repeated reference
subsamples of a fixed size, next to the ceiling: what a held-out reference sample of the
synthetic set's size scores against the same subsamples.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable

import numpy as np

Distance = Callable[[np.ndarray, np.ndarray], np.ndarray]
CHUNK = 2048
METRICS = ("coverage", "density", "precision", "recall")


def kth_neighbour_distance(X: np.ndarray, dist: Distance, k: int, chunk: int = CHUNK) -> np.ndarray:
    """Each row's distance to its k-th nearest other row of X."""
    if len(X) <= k:
        raise ValueError(f"need more than k={k} points, got {len(X)}")
    out = np.empty(len(X))
    for s in range(0, len(X), chunk):
        D = np.array(dist(X[s:s + chunk], X), dtype=np.float64)
        rows = np.arange(len(D))
        D[rows, s + rows] = np.inf                       # a point is not its own neighbour
        out[s:s + len(D)] = np.partition(D, k - 1, axis=1)[:, k - 1]
    return out


@dataclass
class PRDC:
    k: int
    n_ref: int
    n_syn: int
    precision: float
    recall: float
    density: float
    coverage: float
    ref_radius: np.ndarray            # per reference point
    ref_nearest: np.ndarray           # index of the nearest synthetic point
    ref_nearest_distance: np.ndarray
    ref_covered: np.ndarray           # bool: its ball holds a synthetic point

    def summary(self) -> dict:
        return {"k": self.k, "n_ref": self.n_ref, "n_syn": self.n_syn,
                **{m: float(getattr(self, m)) for m in METRICS}}


def prdc(ref: np.ndarray, syn: np.ndarray, dist: Distance, k: int = 5, chunk: int = CHUNK) -> PRDC:
    ref_radius = kth_neighbour_distance(ref, dist, k, chunk)
    syn_radius = kth_neighbour_distance(syn, dist, k, chunk)

    in_any_ball = np.zeros(len(syn), dtype=bool)         # precision
    balls_hit = 0                                        # density
    for s in range(0, len(syn), chunk):
        inside = np.asarray(dist(syn[s:s + chunk], ref)) < ref_radius[None, :]
        in_any_ball[s:s + len(inside)] = inside.any(axis=1)
        balls_hit += int(inside.sum())

    nearest = np.empty(len(ref), dtype=np.int64)
    nearest_d = np.empty(len(ref))
    recalled = np.zeros(len(ref), dtype=bool)
    for s in range(0, len(ref), chunk):
        D = np.asarray(dist(ref[s:s + chunk], syn))
        j = D.argmin(axis=1)
        nearest[s:s + len(D)] = j
        nearest_d[s:s + len(D)] = D[np.arange(len(D)), j]
        recalled[s:s + len(D)] = (D < syn_radius[None, :]).any(axis=1)
    covered = nearest_d < ref_radius

    return PRDC(k=k, n_ref=len(ref), n_syn=len(syn), precision=float(in_any_ball.mean()),
                recall=float(recalled.mean()), density=balls_hit / (k * len(syn)),
                coverage=float(covered.mean()), ref_radius=ref_radius, ref_nearest=nearest,
                ref_nearest_distance=nearest_d, ref_covered=covered)


def _stats(values: list[float]) -> dict:
    v = np.asarray(values, dtype=float)
    return {"mean": float(v.mean()), "std": float(v.std()), "min": float(v.min()), "max": float(v.max())}


def matched(ref: np.ndarray, syn: np.ndarray, dist: Distance, k: int = 5, ref_sample: int | None = None,
            repeats: int = 10, seed: int = 0, labels=None, chunk: int = CHUNK) -> dict:
    """PRDC with the reference subsampled to `ref_sample` rows (default: the synthetic set's
    size) `repeats` times, plus the ceiling from a held-out reference sample of len(syn) rows
    drawn alongside each subsample. `labels` (one per reference row) adds coverage per label as
    `by_label`; a dict {name: labels} adds one `by_<name>` per entry."""
    n_ref, n_syn = len(ref), len(syn)
    m = min(ref_sample or n_syn, n_ref)
    if m == n_ref:
        repeats = 1                                      # every draw would be the whole reference
    ceiling_ok = n_ref >= m + n_syn
    groups = {} if labels is None else (labels if isinstance(labels, dict) else {"label": labels})
    groups = {name: np.asarray(v, dtype=object) for name, v in groups.items()}
    rng = np.random.default_rng(seed)
    runs, ceilings = defaultdict(list), defaultdict(list)
    tallies = {name: defaultdict(lambda: {"drawn": 0, "covered": 0, "ceiling_covered": 0}) for name in groups}
    for _ in range(repeats):
        perm = rng.permutation(n_ref)
        sub = perm[:m]
        res = prdc(ref[sub], syn, dist, k, chunk)
        for name in METRICS:
            runs[name].append(getattr(res, name))
        ceil = None
        if ceiling_ok:
            ceil = prdc(ref[sub], ref[perm[m:m + n_syn]], dist, k, chunk)
            for name in METRICS:
                ceilings[name].append(getattr(ceil, name))
        for name, lab_arr in groups.items():
            for i, lab in enumerate(lab_arr[sub]):
                b = tallies[name][lab]
                b["drawn"] += 1
                b["covered"] += int(res.ref_covered[i])
                b["ceiling_covered"] += int(ceil.ref_covered[i]) if ceil is not None else 0
    out = {"k": k, "ref_sample": m, "repeats": repeats, "seed": seed, "n_ref": n_ref, "n_syn": n_syn,
           "metrics": {name: _stats(runs[name]) for name in METRICS},
           "ceiling": {name: _stats(ceilings[name]) for name in METRICS} if ceiling_ok else None}
    if not ceiling_ok:
        out["ceiling_note"] = f"needs {m + n_syn} reference rows (ref_sample + n_syn), have {n_ref}"
    for name, tally in tallies.items():
        out[f"by_{name}"] = {
            str(lab): {"drawn": b["drawn"], "coverage": b["covered"] / b["drawn"],
                       "ceiling": b["ceiling_covered"] / b["drawn"] if ceiling_ok else None}
            for lab, b in sorted(tally.items(), key=lambda kv: str(kv[0]))}
    return out


def closest_pairs(syn: np.ndarray, ref: np.ndarray, dist: Distance, n: int, chunk: int = CHUNK) -> list[tuple[int, int, float]]:
    """The n closest (synthetic, reference) pairs with no row of either set used twice, taken
    greedily by distance. Exact from each synthetic row's n nearest reference rows: when a pair is
    taken, fewer than n reference rows are already used."""
    m = min(n, len(ref))
    cand_d, cand_i, cand_j = [], [], []
    for s in range(0, len(syn), chunk):
        D = np.asarray(dist(syn[s:s + chunk], ref))
        j = np.argpartition(D, m - 1, axis=1)[:, :m] if m < len(ref) else np.tile(np.arange(len(ref)), (len(D), 1))
        cand_d.append(np.take_along_axis(D, j, axis=1).ravel())
        cand_i.append(np.repeat(np.arange(s, s + len(D)), m))
        cand_j.append(j.ravel())
    d, i, j = np.concatenate(cand_d), np.concatenate(cand_i), np.concatenate(cand_j)
    used_s, used_r, out = set(), set(), []
    for t in np.lexsort((j, i, d)):                      # by distance, ties by index
        if i[t] in used_s or j[t] in used_r:
            continue
        used_s.add(int(i[t]))
        used_r.add(int(j[t]))
        out.append((int(i[t]), int(j[t]), float(d[t])))
        if len(out) == n:
            break
    return out


def nn_summary(d: np.ndarray) -> dict:
    d = np.asarray(d, dtype=float)
    return {"median": float(np.median(d)), "mean": float(d.mean()),
            "p90": float(np.percentile(d, 90)), "max": float(d.max())}
