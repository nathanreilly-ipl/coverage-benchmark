import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from coverage_benchmark import embedders


class FakeEmbedder:
    """Downsampled pixels as the vector: deterministic, distinct per image, no model."""
    tag = "fake@0"
    calls = 0

    def __init__(self, **_opts):
        pass

    def provenance(self):
        return {"embedder": "fake"}

    def embed(self, paths):
        FakeEmbedder.calls += len(paths)
        X = np.stack([np.asarray(Image.open(p).convert("RGB").resize((4, 4)), dtype=np.float32).ravel() + 1.0
                      for p in paths])
        return X / np.linalg.norm(X, axis=1, keepdims=True)


@pytest.fixture(autouse=True)
def fake_embedder(monkeypatch):
    """Every registered embedder is the fake in tests: no model weights are loaded."""
    for name in list(embedders.EMBEDDERS):
        monkeypatch.setitem(embedders.EMBEDDERS, name, FakeEmbedder)
    FakeEmbedder.calls = 0
    return FakeEmbedder


def write_png(path: Path, seed: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    px = np.random.default_rng(seed).integers(0, 255, size=(12, 16, 3), dtype=np.uint8)
    Image.fromarray(px).save(path)
    return path


def write_render(scene: Path, room: str, view: str = "corner_eye", protocol: str = "aaaa1111",
                 room_type: str = "bedroom", seed: int = 0) -> Path:
    png = write_png(scene / "renders" / f"{view}_v2_cycles__{room}.png", seed)
    rec = {"view": view, "row_id": f"{scene.name}:{room}", "room_type": room_type, "protocol": {"hash": protocol}}
    png.with_suffix(".json").write_text(json.dumps(rec))
    return png


@pytest.fixture
def render_tree(tmp_path):
    """Two scenes, 8 corner_eye rooms each, plus an opposite-corner view that must not be read."""
    root = tmp_path / "corpus"
    for s in range(2):
        for r in range(8):
            write_render(root / f"scene_{s}", f"room_{r}", room_type=("bedroom", "kitchen")[r % 2], seed=100 * s + r)
        write_render(root / f"scene_{s}", "room_0", view="corner_eye_opposite", protocol="bbbb2222", seed=999 + s)
    return root
