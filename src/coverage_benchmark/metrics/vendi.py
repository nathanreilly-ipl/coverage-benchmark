"""Vendi score (Friedman & Dieng 2023): the effective number of distinct items under a kernel.

Vendi = exp(Shannon entropy of the eigenvalues of K / n), K positive semi-definite with unit
diagonal: 1 when every row is identical, n when they are mutually orthogonal. When K = Phi Phi^T
(e.g. cosine similarity, Phi = unit rows) the non-zero eigenvalues of Phi Phi^T / n equal those
of Phi^T Phi / n, so the score costs a d x d eigendecomposition instead of n x n.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

EIG_FLOOR = 1e-12


def _score(eigenvalues: np.ndarray) -> float:
    lam = eigenvalues[eigenvalues > EIG_FLOOR]
    lam = lam / lam.sum()
    return float(np.exp(-(lam * np.log(lam)).sum()))


def from_kernel(K: np.ndarray) -> float:
    K = np.asarray(K, dtype=np.float64)
    n = len(K)
    if n == 0:
        return float("nan")
    return _score(np.linalg.eigvalsh((K + K.T) / (2.0 * n)))


def from_features(Phi: np.ndarray) -> float:
    Phi = np.asarray(Phi, dtype=np.float64)
    if len(Phi) == 0:
        return float("nan")
    return _score(np.linalg.eigvalsh(Phi.T @ Phi / len(Phi)))


def vendi(X: np.ndarray, similarity: Callable | None = None, kernel_features: Callable | None = None) -> float:
    """Through `kernel_features` when given (and when it returns features), else the n x n
    `similarity` matrix."""
    if kernel_features is not None:
        Phi = kernel_features(X)
        if Phi is not None:
            return from_features(Phi)
    if similarity is None:
        raise ValueError("vendi needs a similarity or kernel features")
    return from_kernel(similarity(X, X))


def matched(X: np.ndarray, n: int, repeats: int = 10, seed: int = 0, **kernel) -> dict:
    """Vendi of `repeats` random subsamples of `n` rows (mean, std), for comparisons at matched n."""
    n = min(n, len(X))
    reps = 1 if n == len(X) else repeats
    rng = np.random.default_rng(seed)
    vals = np.array([vendi(X[rng.choice(len(X), n, replace=False)], **kernel) for _ in range(reps)])
    return {"n": n, "repeats": reps, "mean": float(vals.mean()), "std": float(vals.std())}
