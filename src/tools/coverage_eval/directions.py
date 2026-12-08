"""Directions to remove from a space, fitted on pairs a person judged.

A pair is a photo and a synthetic image, as differences of their unit vectors. Pairs rated covered
(4-5) differ only by what the person does not count against coverage; pairs rated uncovered (1-2)
differ by that and by what they do count. A direction is worth removing when it carries a larger
share of the covered pairs' differences than of the uncovered pairs': removing it brings covered
pairs closer, relative to how far they are, than uncovered ones.

Both sides' second moments are normalised by their traces, so a direction's value on a side is
its share of that side's squared differences, and shrunk towards a multiple of the identity
(Ledoit-Wolf), which keeps a share defined with fewer pairs than dimensions. The top directions
are those of C - U, where the covered share most exceeds the uncovered one. (The ratio C w = r U w
was tried: on tens of pairs it leans towards noise directions the few uncovered pairs happen to
miss, and finds a planted direction far less well.) Fitted on tens of pairs, the top directions
still wobble with the pairs drawn, so they are bagged: refitted on resampled pairs, the candidates
being the principal directions of those top subspaces' average projection. A candidate's stability
is its eigenvalue there, the average squared share of it inside a refit's top subspace (1: in every
one). Resampling cannot tell a quirk of the particular covered pairs from a real difference, so
the gap is also tested against shuffled labels: the same pairs dealt at random into covered and
uncovered groups of the same sizes give the top gap chance alone gives. A candidate is kept when
its gap is above that gap's 1 - significance quantile, its stability at least min_stability, and
its ratio, covered share over uncovered share on all pairs, above min_ratio.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def lw_shrinkage(X: np.ndarray, p: int) -> float:
    """Ledoit-Wolf weight for shrinking the second moment X^T X / n towards (trace / p) I, from the
    rows' Gram matrix (n x n, so p can be large). As sklearn's ledoit_wolf_shrinkage, assume_centered."""
    n = len(X)
    if n < 2:
        return 1.0
    G = X @ X.T
    tr = np.trace(G) / n                          # trace of S
    fro2 = float((G ** 2).sum()) / n ** 2         # ||S||_F^2
    delta = fro2 - tr ** 2 / p                    # ||S - (tr/p) I||_F^2
    if delta <= 0:
        return 1.0
    sq = np.diag(G)                               # |x_i|^2
    xsx = (G ** 2).sum(1) / n                     # x_i^T S x_i
    beta = float((sq ** 2 - 2 * xsx + fro2).sum()) / n ** 2
    return float(min(beta, delta) / delta)


@dataclass
class Fit:
    directions: np.ndarray                         # (m, d) orthonormal: the candidates kept
    candidates: list[dict] = field(default_factory=list)   # per candidate: gap, ratio, stability, kept
    info: dict = field(default_factory=dict)       # shrinkage per side, the shuffled labels' gap


def _weighted(X: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Rows scaled so that their plain second moment is the w-weighted one."""
    return X * np.sqrt(w * len(w) / w.sum())[:, None]


def fit(covered: np.ndarray, uncovered: np.ndarray, weights: np.ndarray | None = None, dim: int | None = None,
        max_directions: int = 3, min_ratio: float = 1.0, resamples: int = 200, min_stability: float = 0.5,
        significance: float = 0.05, seed: int = 0) -> Fit:
    """`covered`, `uncovered`: pair differences (rows); `weights`: per covered pair; `dim`: the
    dimension the vectors span (the space's, less what was removed before)."""
    if len(covered) < 2 or len(uncovered) < 2:
        raise ValueError("need at least two covered and two uncovered pairs")
    w = np.ones(len(covered)) if weights is None else np.asarray(weights, dtype=np.float64)
    Xc, Xu = _weighted(np.asarray(covered, np.float64), w), np.asarray(uncovered, np.float64)
    p = dim or Xc.shape[1]
    # everything happens in the span of the differences: outside it both sides are their identity part
    _, s, Vt = np.linalg.svd(np.vstack([Xc, Xu]), full_matrices=False)
    Q = Vt[s > 1e-8 * s[0]]
    ac, au = lw_shrinkage(Xc, p), lw_shrinkage(Xu, p)

    def moment(Y: np.ndarray, a: float) -> np.ndarray:
        Yq = Y @ Q.T
        tr = float((Y ** 2).sum()) / len(Y)
        return ((1 - a) * Yq.T @ Yq / len(Y) + a * tr / p * np.eye(len(Q))) / tr

    m = min(max_directions, len(Q))
    rng = np.random.default_rng(seed)
    bag = np.zeros((len(Q), len(Q)))
    for _ in range(resamples):
        _, V = np.linalg.eigh(moment(Xc[rng.integers(0, len(Xc), len(Xc))], ac)
                              - moment(Xu[rng.integers(0, len(Xu), len(Xu))], au))
        B, _ = np.linalg.qr(V[:, ::-1][:, :m])         # orthonormal basis of the resample's top subspace
        bag += B @ B.T / resamples
    stability, E = np.linalg.eigh(bag)
    stability, E = stability[::-1][:m], E[:, ::-1][:, :m]
    C, U = moment(Xc, ac), moment(Xu, au)
    cs, us = np.einsum("ij,ik,kj->j", E, C, E), np.einsum("ij,ik,kj->j", E, U, E)
    gap, ratio = cs - us, cs / us
    both = np.vstack([Xc, Xu])
    null = []
    for _ in range(resamples):
        deal = rng.permutation(len(both))
        null.append(np.linalg.eigvalsh(moment(both[deal[:len(Xc)]], ac) - moment(both[deal[len(Xc):]], au))[-1])
    chance = float(np.quantile(null, 1 - significance))
    kept = (gap > chance) & (ratio > min_ratio) & (stability >= min_stability)
    return Fit((Q.T @ E[:, kept]).T, [{"gap": float(g), "ratio": float(r), "stability": float(st), "kept": bool(k)}
                                     for g, r, st, k in zip(gap, ratio, stability, kept)],
               {"shrinkage": {"covered": ac, "uncovered": au}, "chance_gap": chance, "significance": significance})


def share_along(X: np.ndarray, D: np.ndarray, weights: np.ndarray | None = None) -> float:
    """The share of the rows' squared length that lies along the orthonormal rows of D."""
    if not len(D) or not len(X):
        return 0.0
    w = np.ones(len(X)) if weights is None else np.asarray(weights, dtype=np.float64)
    return float((w * ((X @ D.T) ** 2).sum(1)).sum() / (w * (X ** 2).sum(1)).sum())


def category_shares(X: np.ndarray, labels: list, D: np.ndarray) -> dict:
    """Of the spread between label averages, and of the spread within labels, the shares along D:
    directions that leave category apart remove much less of the first than of the second."""
    labels = np.asarray(labels, dtype=object)
    mean = X.mean(0)
    between, within = [], []
    for lab in dict.fromkeys(labels.tolist()):
        rows = X[labels == lab]
        if len(rows) < 2:
            continue
        m = rows.mean(0)
        between.append(np.repeat((m - mean)[None], len(rows), 0))
        within.append(rows - m)
    if not between:
        return {"between": None, "within": None}
    return {"between": share_along(np.vstack(between), D), "within": share_along(np.vstack(within), D)}
