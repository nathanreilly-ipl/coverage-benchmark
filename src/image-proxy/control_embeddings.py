"""Control embeddings for the gap predictor: how well does mix_predictor.py do when the embedding is poor?

The problem statement (docs/PLAN.md) judges an embedding by the accuracy a predictor reaches with it, so
the test has to tell a useless embedding from a useful one. Controls, each a vector per photo:

- `random`: 16 random numbers. Carries nothing: the chance level of the test.
- `pixel50`: the colour (RGB) of the 50th pixel of the photo file, in reading order (top row, column 50).
- `mean_colour`: the mean RGB of the photo.
- `thumb8`: the photo shrunk to 8 x 8 pixels, RGB (192 numbers).

Distance is Euclidean, divided by its median over test-pool pairs so every control uses the same grid of
soft-count widths. Same predictors, fitting and tests as mix_predictor.py.

.venv/bin/python src/image-proxy/control_embeddings.py
Out: ROOT/predictor/controls.npz (the vectors), ROOT/predictor/control_results.json
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import data as D  # noqa: E402
import designs as G  # noqa: E402
import mix_predictor as P  # noqa: E402
import mix_report as R  # noqa: E402
import score as S  # noqa: E402

TAUS = (0.02, 0.05, 0.1, 0.2, 0.5, 1.0)          # in units of the median test-pool distance


def photo_lists():
    """Test photos in score order, and each trained category's pool photos in pool order: [{"id", "path"}]."""
    s, extra = D.splits(), D.extra_pool()
    by_id = {p["id"]: p for c in s for p in s[c]["test"]}
    test = [by_id[i] for i in np.load(S.scores_dir("a") / "pretrained.npz")["ids"]]
    return test, {c: s[c]["pool"] + extra[c] for c in D.TRAIN}


def raw(path: str) -> np.ndarray:
    """pixel50 (3), mean colour (3), 8 x 8 thumbnail (192), all in [0, 1]."""
    im = Image.open(path).convert("RGB")
    px = im.getpixel((min(49, im.width - 1), 0))
    small = np.asarray(im.resize((8, 8), Image.BOX), np.float32)
    return np.concatenate([np.array(px, np.float32), small.reshape(-1, 3).mean(0), small.ravel()]) / 255.0


def build() -> dict:
    out = P.OUT / "controls.npz"
    if out.exists():
        return dict(np.load(out))
    test, pool = photo_lists()
    paths = [p["path"] for p in test] + [p["path"] for c in D.TRAIN for p in pool[c]]
    with ThreadPoolExecutor(32) as ex:
        X = np.stack(list(ex.map(raw, paths)))
    rng = np.random.default_rng(0)
    emb = {"random": rng.normal(size=(len(X), 16)).astype(np.float32), "pixel50": X[:, :3], "mean_colour": X[:, 3:6], "thumb8": X[:, 6:]}
    np.savez(out, **emb)
    return emb


def main():
    emb = build()
    cat = np.load(S.scores_dir("a") / "pretrained.npz")["category"]
    nt = len(cat)
    leave, mix = list(R.LEAVE.values()), list(G.MIX)
    gap = P.gaps(leave + mix, "ab")
    res = {}
    for name, X in emb.items():
        T = X[:nt].astype(np.float64)
        dist, scale = {}, None
        for k, c in enumerate(D.TRAIN):
            Pc = X[nt + k * D.N_POOL_MAX: nt + (k + 1) * D.N_POOL_MAX].astype(np.float64)
            d2 = (T ** 2).sum(1)[:, None] + (Pc ** 2).sum(1)[None] - 2 * T @ Pc.T
            dist[c] = np.sqrt(np.clip(d2, 0, None)).astype(np.float32)
        scale = float(np.median(np.concatenate([d[::7, ::7].ravel() for d in dist.values()])))
        dist = {c: d / scale for c, d in dist.items()}
        feat = P.features(None, None, leave + mix, dist=dist, taus=TAUS)
        for split, (fit, test) in {"leave-outs → mixed designs": (leave, mix), "mixed designs → leave-outs": (mix, leave)}.items():
            for model, (pred, cfg) in P.fit_predict(feat, gap, fit, test).items():
                e = P.evaluate(pred, gap, cat)
                res.setdefault(name, {})[f"{split} / {model}"] = {**e, **cfg}
                print(f"{name:12s} {split:28s} {model:8s} cells {e['cells_r']:+.2f}  photos {e['photos_r']:+.2f}  scale {cfg['scale']:+.3f} tau {cfg.get('tau')}", flush=True)
    (P.OUT / "control_results.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
