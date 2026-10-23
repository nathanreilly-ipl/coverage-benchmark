"""A prepared image-manifest-v1 directory in DINOv2 space: the first reference format.

Reads the kept rows of the manifest (optionally narrowed by `where`, the filter's predicate
syntax, several separated by ';'), embeds images with an embedder (default dinov2-base: CLS token,
L2-normalised) and compares them by cosine distance. Synthetic formats that are image sets
convert by embedding their images the same way.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ... import embedders
from ...embedders.cache import EmbeddingCache, embed_cached
from ...prepare import filter as filt
from ...prepare import layout
from ..base import EmbeddingSet, Item, RFormat, Validation
from ..synthetic.agentic_renders import AgenticRenders
from ..synthetic.image_folder import ImageFolder


class ImageManifestDinov2(RFormat):
    name = "image-manifest-dinov2"

    def __init__(self, root: Path, embedder: str = "dinov2-base", device: str = "auto", batch: str = "64",
                 workers: str = "8", where: str | None = None, cache_dir: Path | None = None, log=print):
        super().__init__(root, cache_dir, log)
        self.manifest = layout.read(self.root)
        self.predicates = [filt.parse(w) for w in (where or "").split(";") if w.strip()]
        filt.check_columns(self.predicates, self.manifest.columns)
        self.embedder = embedders.make(embedder, device=device, batch=batch, workers=workers)

    @classmethod
    def validate(cls, root: Path) -> Validation:
        return layout.validate(root)

    def _embed(self, items: list[Item], namespace: Path, source: dict) -> EmbeddingSet:
        cache = EmbeddingCache(self.cache_dir, self.embedder.tag, namespace) if self.cache_dir else None
        X = embed_cached(self.embedder, [it.path for it in items], cache, self.log)
        prov = {"rformat": self.name, "embedder": self.embedder.provenance(), "distance": "cosine", "source": source}
        return EmbeddingSet(X, [it.id for it in items], [it.label for it in items], prov)

    def embed_reference(self) -> EmbeddingSet:
        rows = [r for r in self.manifest.kept() if not filt.failures(self.predicates, r)]
        items = [Item(r["id"], self.manifest.image_path(r), r["label"]) for r in rows]
        stages = [{k: v for k, v in s.items() if k in ("stage", "name", "options", "identity", "predicates", "counts")}
                  for s in self.manifest.meta.get("stages", [])]
        source = {"root": str(self.root), "layout": layout.LAYOUT, "source_root": str(self.manifest.source_root),
                  "where": [p.text for p in self.predicates], "stages": stages, "n": len(items)}
        return self._embed(items, self.root, source)

    def distance(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return np.clip(1.0 - A @ B.T, 0.0, 2.0)

    def similarity(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return A @ B.T

    def kernel_features(self, X: np.ndarray) -> np.ndarray:
        return X

    def visit_agentic_renders(self, s: AgenticRenders) -> EmbeddingSet:
        return self._embed(s.items(), s.root, s.provenance())

    def visit_image_folder(self, s: ImageFolder) -> EmbeddingSet:
        return self._embed(s.items(), s.root, s.provenance())
