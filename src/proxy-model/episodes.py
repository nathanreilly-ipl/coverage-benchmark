"""Reading reference episodes for the proxy model (no model code here).

- Images and masks are centre-cropped to the proxy's aspect ratio and resized to its size
  (proxy_wan.SIZE), with K following.
- Camera poses are relative to the input camera. Orbit translations are divided by the subject's
  depth, so the scene sits at about unit depth, the scale of the RealEstate10K-style walkthroughs
  camera-control models are trained on (ORB-SLAM fixes the initial median depth to 1). Rotation
  episodes don't translate.
- Masks become latent-cell shares (8 x 8 pixel cells): hidden (0), visible (255), unknown (128).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

REF = Path("/mnt/data/nathan.reilly/proxy-model/reference_poc")
SIZE = (480, 720)


def fit(img: np.ndarray, K: np.ndarray, size=SIZE, nearest=False):
    """Centre-crop to the size's aspect ratio and resize; returns (image, K)."""
    H, W = img.shape[:2]
    th, tw = size
    if W / H > tw / th:
        cw, ch = int(round(H * tw / th)), H
    else:
        cw, ch = W, int(round(W * th / tw))
    x0, y0 = (W - cw) // 2, (H - ch) // 2
    im = Image.fromarray(img[y0:y0 + ch, x0:x0 + cw]).resize((tw, th), Image.NEAREST if nearest else Image.LANCZOS)
    K2 = K.astype(np.float64).copy()
    K2[0, 2] -= x0
    K2[1, 2] -= y0
    K2[:2] *= tw / cw
    return np.array(im), K2


def cell_shares(mask: np.ndarray, cell: int = 8):
    """(H, W) mask with 0 hidden / 255 visible / 128 unknown -> per-cell shares (h, w) of each."""
    H, W = mask.shape
    m = mask.reshape(H // cell, cell, W // cell, cell)
    return ((m == 0).mean((1, 3)), (m == 255).mean((1, 3)), (m == 128).mean((1, 3)))


@dataclass
class Target:
    image: np.ndarray        # SIZE
    mask: np.ndarray         # SIZE, 0 / 128 / 255
    rel_c2w: np.ndarray      # 4x4, translation normalised
    azimuth: float
    overlap: float


@dataclass
class Episode:
    id: str
    source: str
    group: str
    kind: str
    input: np.ndarray        # SIZE
    K: np.ndarray            # at SIZE
    scale: float             # the depth translations were divided by (1 for rotations)
    targets: list[Target]
    dir: Path


def episode_dir(e: dict) -> Path:
    return REF / "episodes" / e["source"] / e["scene"].replace("/", "_") / e["id"].split("/")[-1]


def load(e: dict, size=SIZE) -> Episode:
    d = episode_dir(e)
    m = json.loads((d / "meta.json").read_text())
    K0 = np.array(m["K"])
    inp, K = fit(np.array(Image.open(d / m["input"]["file"]).convert("RGB")), K0, size)
    scale = float(m.get("subject_depth") or 1.0) if m["kind"] == "orbit" else 1.0
    targets = []
    for t in m["targets"]:
        img, _ = fit(np.array(Image.open(d / t["file"]).convert("RGB")), K0, size)
        msk, _ = fit(np.array(Image.open(d / t["mask"])), K0, size, nearest=True)
        rel = np.array(t["rel_pose"], dtype=np.float64)
        rel[:3, 3] /= scale
        targets.append(Target(img, msk, rel, float(t["azimuth_deg"]), float(t["overlap"])))
    return Episode(m["id"], m["source"], m["group"], m["kind"], inp, K, scale, targets, d)


def index() -> list[dict]:
    return [json.loads(l) for l in open(REF / "episodes.jsonl")]
