"""Cache the VAE latents of every photo the image proxy uses.

Each photo is centre-cropped to a square and resized to 512. Five latents are stored per photo: the
whole photo, then the photo with its left, right, top or bottom half greyed out (what the inpainting
model is shown). Training and scoring then run the denoiser only.

Out: ROOT/latents/<category>.npy, float16, [photos, 5, 4, 64, 64], test photos first then the
training pool, in data.splits() order; <category>.json lists their ids and the number of test photos.

The extra pool photos of the mixed designs (data.extra_pool()) go to <category>.extra.npy and
<category>.extra.json in the same form, so the files above stay as they were.

.venv/bin/python src/image-proxy/encode.py [category ...]      (resumes: finished categories are skipped)
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import model as M  # noqa: E402

OUT = M.ROOT / "latents"
BATCH = 16                                  # photos per step: 80 VAE encodes


def load(path: str) -> np.ndarray:
    """Centre-crop to a square, resize to SIZE: (SIZE, SIZE, 3) uint8."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((M.SIZE, M.SIZE), Image.LANCZOS)
    return np.asarray(im)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    splits = D.splits()
    cats = sys.argv[1:] or list(splits)
    net = M.Inpaint(vae=True)
    del net.unet
    keep = torch.stack([torch.ones(M.SIZE, M.SIZE)] + [torch.from_numpy(~M.mask_pixels(k)).float() for k in range(4)]).to(M.DEV)
    pool = ThreadPoolExecutor(8)
    def encode(photos: list[dict], stem: str, meta: dict):
        if (OUT / f"{stem}.json").exists():
            return
        lat = np.zeros((len(photos), 5, 4, M.LAT, M.LAT), np.float16)
        t0 = time.time()
        for s in range(0, len(photos), BATCH):
            imgs = np.stack(list(pool.map(load, [p["path"] for p in photos[s:s + BATCH]])))
            x = torch.from_numpy(imgs).to(M.DEV).permute(0, 3, 1, 2).float() / 127.5 - 1          # B, 3, H, W
            x = (x[:, None] * keep[None, :, None]).flatten(0, 1)                                   # B*5: hidden half -> 0 (grey)
            z = torch.cat([net.encode(x[i:i + 40]) for i in range(0, len(x), 40)])
            lat[s:s + BATCH] = z.view(-1, 5, 4, M.LAT, M.LAT).cpu().numpy().astype(np.float16)
        np.save(OUT / f"{stem}.npy", lat)
        (OUT / f"{stem}.json").write_text(json.dumps({"ids": [p["id"] for p in photos], **meta}))
        print(f"{stem}: {len(photos)} photos in {time.time() - t0:.0f} s", flush=True)

    for c in cats:
        encode(splits[c]["test"] + splits[c]["pool"], c, {"n_test": len(splits[c]["test"])})
    extra = D.extra_pool()
    for c in cats:
        if c in extra:
            encode(extra[c], f"{c}.extra", {})

if __name__ == "__main__":
    main()
