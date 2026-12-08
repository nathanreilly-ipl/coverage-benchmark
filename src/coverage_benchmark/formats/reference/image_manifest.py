"""Reference formats over a prepared image-manifest-v1 directory, one per embedding space.

Each reads the kept rows of the manifest (optionally narrowed by `where`, the filter's predicate
syntax, several separated by ';'), embeds the images with its embedder and compares them by cosine
distance; synthetic formats that are image sets convert by embedding their images the same way
(a scene corpus then collapses each scene's renders into one row).
They validate the same layout, so auto-detection takes the first registered (DINOv2); name another
with --rformat.

Options: `where`, and any of the embedder's settings (`device`, `batch`, `workers`, ...), which
override config/embed.yaml `embedders.<embedder>` for this run. The CLIP and SigLIP 2 spaces are
centred on the reference mean by default (run.adapt.centre: auto; adapt.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import numpy as np

from ... import config, embedders
from ...embedders.cache import EmbeddingCache, embed_cached
from ...prepare import filter as filt
from ...prepare import layout
from ..base import EmbeddingSet, Item, RFormat, Validation
from ..synthetic.agentic_renders import AgenticRenders
from ..synthetic.image_folder import ImageFolder
from ..synthetic.scene_corpus import SceneCorpus


class ImageManifest(RFormat):
    """Shared base; concrete formats name their embedder."""
    embedder_name: ClassVar[str]

    def __init__(self, root: Path, where: str | None = None, cache_dir: Path | None = None, log=print,
                 embed: dict | None = None, **embedder_opts):
        super().__init__(root, cache_dir, log)
        self.manifest = layout.read(self.root)
        self.predicates = [filt.parse(w) for w in (where or "").split(";") if w.strip()]
        filt.check_columns(self.predicates, self.manifest.columns)
        embed = embed if embed is not None else config.load()["embed"]
        settings = embed["embedders"].get(self.embedder_name, {})
        self.embedder = embedders.make(self.embedder_name, **{**settings, **embedder_opts})

    @classmethod
    def validate(cls, root: Path) -> Validation:
        return layout.validate(root)

    @property
    def label_source(self) -> str | None:
        """The adapter that prepared the directory: its labels are in that source's language."""
        return next((s["name"] for s in self.manifest.meta.get("stages", []) if s["stage"] == "adapt"), None)

    def _embed(self, items: list[Item], namespace: Path, source: dict) -> EmbeddingSet:
        cache = EmbeddingCache(self.cache_dir, self.embedder.tag, namespace) if self.cache_dir else None
        X = embed_cached(self.embedder, [it.path for it in items], cache, self.log)
        prov = {"rformat": self.name, "embedder": self.embedder.provenance(), "distance": "cosine", "source": source}
        return EmbeddingSet(X, [it.id for it in items], [it.label for it in items], prov,
                            sources=[str(it.path) for it in items])

    def reference_items(self) -> list[Item]:
        rows = [r for r in self.manifest.kept() if not filt.failures(self.predicates, r)]
        return [Item(r["id"], self.manifest.image_path(r), r["label"]) for r in rows]

    def embed_reference(self, ids: set[str] | None = None) -> EmbeddingSet:
        items = self.reference_items()
        if ids is not None:
            items = [it for it in items if it.id in ids]
        stages = [{k: v for k, v in s.items() if k in ("stage", "name", "options", "identity", "predicates", "counts")}
                  for s in self.manifest.meta.get("stages", [])]
        source = {"root": str(self.root), "layout": layout.LAYOUT, "source_root": str(self.manifest.source_root),
                  "where": [p.text for p in self.predicates], "stages": stages, "n": len(items),
                  "subset": ids is not None}
        return self._embed(items, self.root, source)

    def distance(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return np.clip(1.0 - A @ B.T, 0.0, 2.0)

    def similarity(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        return A @ B.T

    def kernel_features(self, X: np.ndarray) -> np.ndarray:
        return X

    def null_samples(self, n: int, dim: int, rng: np.random.Generator) -> np.ndarray:
        """Random directions: uniform on the unit sphere."""
        X = rng.normal(size=(n, dim))
        return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)

    def mean_samples(self, ref: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
        """Unit vectors a hair from the direction of the reference mean."""
        m = ref.astype(np.float64).mean(0)
        X = m / np.linalg.norm(m) + 1e-3 * rng.normal(size=(n, ref.shape[1]))
        return (X / np.linalg.norm(X, axis=1, keepdims=True)).astype(np.float32)

    def visit_agentic_renders(self, s: AgenticRenders) -> EmbeddingSet:
        return self._embed(s.items(), s.root, s.provenance())

    def visit_image_folder(self, s: ImageFolder) -> EmbeddingSet:
        return self._embed(s.items(), s.root, s.provenance())

    def visit_scene_corpus(self, s: SceneCorpus) -> EmbeddingSet:
        return s.collapse(self._embed(s.items(), s.root, s.provenance()))


class ImageManifestDinov2(ImageManifest):
    """image-manifest-v1 in DINOv2 space (CLS token): tracks appearance, texture and lighting."""
    name = "image-manifest-dinov2"
    embedder_name = "dinov2-base"


class ImageManifestClip(ImageManifest):
    """image-manifest-v1 in CLIP space (DFN5B ViT-H/14): tracks semantics more than appearance."""
    name = "image-manifest-clip"
    embedder_name = "clip-dfn5b"
    centre = True


class ImageManifestSiglip(ImageManifest):
    """image-manifest-v1 in SigLIP 2 space (So400m/14): caption-trained like CLIP, other data and loss."""
    name = "image-manifest-siglip"
    embedder_name = "siglip2-so400m"
    centre = True
