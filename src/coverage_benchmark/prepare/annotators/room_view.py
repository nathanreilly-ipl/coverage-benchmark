"""Room view: does an image show a usable view of a room, or a close-up, an outdoor scene or a
vehicle interior, and does it show an animal? Linear probes on the benchmark's three embeddings
(DINOv2, CLIP, SigLIP 2), trained on hand labels, averaged over the three spaces so that none of
the spaces the benchmark measures in decides alone.

Labels (`labels`, a CSV with id, path relative to `labels_root`, view, animal): view is R (room
view), C (close-up, or no usable view of a space), O (outdoor or exterior) or V (vehicle
interior); animal is 1 or 0. config/room_view_labels.csv holds 459 Places365 validation photos
labelled by hand: every kept photo of 18 doubtful categories, plus 200 at random from the rest.

Columns: score (P(room view), the mean over the spaces), close_up, outdoor, vehicle and animal
(means), and score_<space> per space. Scores, not decisions: the cutoff belongs to the filter
(`--where "room_view.score > 0.5"`, or a reference format's `where`). Per space: standardised
features and L2 logistic regression, strength chosen by inner 5-fold CV, one 4-way view probe and
one animal probe. An image the labels hold is scored out-of-fold (`folds`), so no image is scored
by a probe trained on it.

Vectors come through the embedding cache, keyed by the prepared directory as the reference formats
key it, so a directory the benchmark has already embedded is annotated without loading a model.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

import numpy as np

from ..base import Annotator

SPACES = {"dinov2": "dinov2-base", "clip": "clip-dfn5b", "siglip": "siglip2-so400m"}
VIEWS = ("R", "C", "O", "V")            # room view, close-up, outdoor, vehicle: the view probe's classes
CS = np.logspace(-4, 1, 11)             # regularisation strengths the inner CV chooses from


def _fit(X: np.ndarray, y: np.ndarray):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=CS, cv=5, max_iter=5000, scoring="neg_log_loss",
                                                                     l1_ratios=(0.0,), use_legacy_attributes=False)).fit(X, y)


def probes(X: np.ndarray, view: np.ndarray, animal: np.ndarray):
    """The view and animal probes fitted on X; returns score(Z) -> (P(view) per class in VIEWS
    order, P(animal)) for new rows Z."""
    v, a = _fit(X, view), _fit(X, animal)
    order = [list(v.classes_).index(c) for c in VIEWS]
    return lambda Z: (v.predict_proba(Z)[:, order], a.predict_proba(Z)[:, 1])


class RoomViewAnnotator(Annotator):
    name = "room_view"
    columns = ("score", "close_up", "outdoor", "vehicle", "animal", *(f"score_{s}" for s in SPACES))

    def __init__(self, labels: str = "config/room_view_labels.csv", labels_root: str = "", folds: int | str = 10,
                 seed: int | str = 0, embed: dict | None = None, log=print):
        """`embed`: embedder and cache settings (config/embed.yaml when None)."""
        from ... import config
        self._embed = embed if embed is not None else config.load()["embed"]
        if not labels_root:
            raise ValueError("room_view: labels_root (prepare.annotators.room_view.labels_root) must name the "
                             "directory the labels' paths are relative to")
        self.labels = config.resolve_path(labels)
        self.labels_root = Path(labels_root)
        self.folds, self.seed = int(folds), int(seed)
        self.log = log
        self.root: Path | None = None
        self._rows = list(csv.DictReader(open(self.labels)))
        bad = sorted({r["view"] for r in self._rows} - set(VIEWS))
        if bad:
            raise ValueError(f"{self.labels}: view labels {bad}; expected {', '.join(VIEWS)}")

    def _embedder(self, space: str):
        from ... import embedders
        name = SPACES[space]
        return embedders.make(name, **self._embed["embedders"].get(name, {}))

    def identity(self) -> dict:
        return {"labels_sha256": hashlib.sha256(self.labels.read_bytes()).hexdigest(), "labels": len(self._rows),
                "embedders": {s: self._embedder(s).tag for s in SPACES}, "folds": self.folds, "seed": self.seed}

    def provenance(self) -> dict:
        return {**self.identity(), "labels_file": str(self.labels), "labels_root": str(self.labels_root)}

    def bind(self, root: Path) -> None:
        self.root = Path(root)

    def _vectors(self, space: str, paths: list[Path], keys: list[str], namespace: Path) -> np.ndarray:
        from ... import config
        from ...embedders.cache import EmbeddingCache, embed_cached
        e = self._embedder(space)
        d = config.cache_dir({"embed": self._embed})
        return embed_cached(e, paths, EmbeddingCache(d, e.tag, namespace) if d else None, self.log, keys=keys)

    def annotate(self, paths: list[Path]) -> list[dict]:
        from sklearn.model_selection import StratifiedKFold

        from ...embedders.cache import image_keys
        if self.root is None:
            raise RuntimeError("room_view: bind() the prepared directory before annotate()")
        lab_paths = [self.labels_root / r["path"] for r in self._rows]
        view = np.array([r["view"] for r in self._rows])
        animal = np.array([r["animal"] == "1" for r in self._rows]).astype(int)
        lab_keys, keys = image_keys(lab_paths), image_keys(paths)
        labelled = {k.split("|")[0]: i for i, k in enumerate(lab_keys)}
        hits = [(j, labelled[k.split("|")[0]]) for j, k in enumerate(keys) if k.split("|")[0] in labelled]
        folds = list(StratifiedKFold(self.folds, shuffle=True, random_state=self.seed).split(lab_paths, view)) if hits else []
        cols = {c: np.zeros(len(paths)) for c in ("R", "C", "O", "V", "animal")}
        per_space = {}
        for space in SPACES:
            L = self._vectors(space, lab_paths, lab_keys, self.labels)
            X = self._vectors(space, paths, keys, self.root)
            pv, pa = probes(L, view, animal)(X)
            if hits:                    # labelled images: scores from probes trained without them
                oof_v, oof_a = np.zeros((len(L), len(VIEWS))), np.zeros(len(L))
                for tr, te in folds:
                    oof_v[te], oof_a[te] = probes(L[tr], view[tr], animal[tr])(L[te])
                j, i = map(list, zip(*hits))
                pv[j], pa[j] = oof_v[i], oof_a[i]
            for k, c in enumerate(VIEWS):
                cols[c] += pv[:, k] / len(SPACES)
            cols["animal"] += pa / len(SPACES)
            per_space[space] = pv[:, 0]
            self.log(f"  room_view: {space} scored ({len(hits)} labelled images out-of-fold)")
        return [{"score": float(cols["R"][j]), "close_up": float(cols["C"][j]), "outdoor": float(cols["O"][j]),
                 "vehicle": float(cols["V"][j]), "animal": float(cols["animal"][j]),
                 **{f"score_{s}": float(per_space[s][j]) for s in SPACES}} for j in range(len(paths))]
