"""Image embedders, by name. An embedder has a `tag` (model and revision, used as the cache key),
`provenance()`, and `embed(paths) -> (n, d) float32` with unit-length rows.

Factories import their dependencies lazily so that commands which never embed skip torch."""

from __future__ import annotations

from typing import Callable


def _dinov2(**opts):
    from .dinov2 import Dinov2Embedder
    return Dinov2Embedder(**opts)


def _clip(**opts):
    from .clip import ClipEmbedder
    return ClipEmbedder(**opts)


def _siglip(**opts):
    from .siglip import SiglipEmbedder
    return SiglipEmbedder(**opts)


EMBEDDERS: dict[str, Callable] = {"dinov2-base": _dinov2, "clip-dfn5b": _clip, "siglip2-so400m": _siglip}


def make(name: str, **opts):
    if name not in EMBEDDERS:
        raise ValueError(f"unknown embedder {name!r}; known: {', '.join(EMBEDDERS)}")
    return EMBEDDERS[name](**opts)
