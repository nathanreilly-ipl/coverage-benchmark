"""Embedding cache: one file per (dataset directory, embedder), never inside the dataset.

`<cache_dir>/<embedder tag>/<hash of the dataset directory>.npz` maps each image, keyed by its
resolved path, size and modification time, to its vector. A changed file gets a new key and is
embedded again; images a run no longer uses stay in the file, so re-filtering a reference does
not re-embed anything.
"""

from __future__ import annotations

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np


def image_key(path: Path) -> str:
    p = Path(path).resolve()
    st = p.stat()
    return f"{p}|{st.st_size}|{st.st_mtime_ns}"


def image_keys(paths: list[Path], workers: int = 32) -> list[str]:
    """image_key of every path, in order; threads, since on a network file system each is a
    round trip (403k pool images take minutes one at a time)."""
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(image_key, paths, chunksize=256))


class EmbeddingCache:
    def __init__(self, cache_dir: Path, embedder_tag: str, namespace: Path):
        ns = str(Path(namespace).resolve())
        self.namespace = ns
        self.path = Path(cache_dir) / embedder_tag.replace("/", "--") / f"{hashlib.sha1(ns.encode()).hexdigest()[:16]}.npz"

    def load(self) -> dict[str, np.ndarray]:
        if not self.path.exists():
            return {}
        z = np.load(self.path, allow_pickle=False)
        return dict(zip(z["keys"].tolist(), z["X"]))

    def save(self, stored: dict[str, np.ndarray]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.stem + f".tmp{os.getpid()}.npz")
        keys = list(stored)
        np.savez(tmp, keys=np.array(keys), X=np.stack([stored[k] for k in keys]).astype(np.float32),
                 namespace=np.array(self.namespace))
        os.replace(tmp, self.path)


def embed_cached(embedder, paths: list[Path], cache: EmbeddingCache | None, log: Callable = print,
                 keys: list[str] | None = None) -> np.ndarray:
    """Vectors for `paths` in order, embedding only the images the cache does not hold; `keys`:
    their image_keys, when the caller already has them."""
    if cache is None:
        log(f"  embedding {len(paths)} images with {embedder.tag} (no cache)")
        return embedder.embed(paths)
    keys = image_keys(paths) if keys is None else keys
    stored = cache.load()
    todo = [i for i, k in enumerate(keys) if k not in stored]
    log(f"  {len(paths) - len(todo)} of {len(paths)} images cached ({cache.path}); embedding {len(todo)} with {embedder.tag}")
    if todo:
        X = embedder.embed([paths[i] for i in todo])
        stored.update({keys[i]: X[j] for j, i in enumerate(todo)})
        cache.save(stored)
    return np.stack([stored[k] for k in keys]).astype(np.float32)
