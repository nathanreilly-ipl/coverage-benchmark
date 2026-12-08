"""Score one model on every test photo: its denoising loss on the half it cannot see.

Per photo, two masks fixed by its id (one of left/right, one of top/bottom), LEVELS noise levels and
DRAWS noise draws. The noise is seeded by the photo id, so every model sees the same noise. For each
(mask, level, draw) the squared error of the predicted noise is averaged over the hidden half and
over the visible half of the latent.

**Blocks.** Block a is the scoring above. Block b (2026-11-20) scores the photo's other two halves with
fresh noise, so a and b together cover all four halves and double the draws behind a per-photo number.
Block a's numbers do not change when block b is added.

A run that is stopped part-way keeps the categories it finished (ROOT/scores_parts/) and continues.

Also inpaints a fixed set of test photos (SAMPLE_CATS, the first N_SAMPLES test photos of each, their
left/right mask, one seed), so every run's attempts can be looked at side by side.

.venv/bin/python src/image-proxy/score.py RUN [--limit N] [--block b]   RUN is a designs.py name, or "pretrained"
Out: ROOT/scores/RUN.npz (ids, category, hidden and visible [photo, mask, level, draw], masks [photo, 2])
     ROOT/scores_b/RUN.npz, the same for block b
     ROOT/samples/RUN/<photo id>.jpg (the inpainted photo; block a only), and once ROOT/samples/_real/ and _input/
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import data as D  # noqa: E402
import designs as G  # noqa: E402
import model as M  # noqa: E402

DRAWS = 2
PHOTOS = 24                                  # photos per step: x 2 masks x levels x draws forwards
SAMPLE_CATS = ["bedroom", "living_room", "kitchen", "office", "hotel_room", "restaurant"]
N_SAMPLES = 2


def photo_masks(pid: str, block: str = "a") -> tuple[int, int]:
    """The two masks scored for a photo: left or right, and top or bottom. Block b takes the other two."""
    h = zlib.crc32(pid.encode())
    lr, tb = h & 1, 2 + ((h >> 1) & 1)
    return (lr, tb) if block == "a" else (1 - lr, 5 - tb)


def noise_seed(pid: str, block: str = "a") -> int:
    return zlib.crc32((pid if block == "a" else f"{pid}#{block}").encode())


def scores_dir(block: str = "a") -> Path:
    return M.ROOT / ("scores" if block == "a" else f"scores_{block}")


def test_latents(cat: str, limit: int = 0):
    meta = json.loads((M.ROOT / "latents" / f"{cat}.json").read_text())
    n = min(limit, meta["n_test"]) if limit else meta["n_test"]
    lat = np.load(M.ROOT / "latents" / f"{cat}.npy", mmap_mode="r")[:n]
    return meta["ids"][:n], torch.from_numpy(np.ascontiguousarray(lat))


@torch.no_grad()
def score_photos(net: M.Inpaint, ids: list[str], lat: torch.Tensor, block: str = "a"):
    """hidden, visible: [photo, 2 masks, levels, draws] mean squared error on each half."""
    L = len(M.LEVELS)
    hid = np.zeros((len(ids), 2, L, DRAWS), np.float32)
    vis = np.zeros_like(hid)
    mlat = torch.stack([M.mask_latent(k) for k in range(4)])                      # 4, 1, h, w
    tl = torch.tensor(M.LEVELS, device=M.DEV)
    for s in range(0, len(ids), PHOTOS):
        b = lat[s:s + PHOTOS].to(M.DEV).float()                                    # B, 5, 4, h, w
        B = len(b)
        ks = torch.tensor([photo_masks(i, block) for i in ids[s:s + B]], device=M.DEV)    # B, 2
        eps = torch.stack([torch.randn((2, L, DRAWS, 4, M.LAT, M.LAT), generator=torch.Generator().manual_seed(noise_seed(i, block)))
                           for i in ids[s:s + B]]).to(M.DEV)                       # B, 2, L, R, 4, h, w
        x0 = b[:, 0][:, None, None, None].expand(-1, 2, L, DRAWS, -1, -1, -1)
        masked = b[torch.arange(B)[:, None], 1 + ks][:, :, None, None].expand(-1, -1, L, DRAWS, -1, -1, -1)
        mask = mlat[ks][:, :, None, None].expand(-1, -1, L, DRAWS, -1, -1, -1)     # B, 2, L, R, 1, h, w
        t = tl.view(1, 1, L, 1).expand(B, 2, L, DRAWS)
        f = lambda v: v.reshape(-1, *v.shape[4:])                                  # noqa: E731
        xt = net.noised(f(x0), t.reshape(-1), f(eps))
        out = []
        for i in range(0, len(xt), 192):
            out.append(net.eps(xt[i:i + 192], t.reshape(-1)[i:i + 192], f(mask)[i:i + 192], f(masked)[i:i + 192]))
        err = ((torch.cat(out) - f(eps)) ** 2).mean(1, keepdim=True)               # N, 1, h, w
        m = f(mask)
        h_ = (err * m).sum((1, 2, 3)) / m.sum((1, 2, 3))
        v_ = (err * (1 - m)).sum((1, 2, 3)) / (1 - m).sum((1, 2, 3))
        hid[s:s + B] = h_.view(B, 2, L, DRAWS).cpu().numpy()
        vis[s:s + B] = v_.view(B, 2, L, DRAWS).cpu().numpy()
    return hid, vis


def sample_photos() -> list[tuple[str, str, int]]:
    """(category, photo id, index among the category's test photos) of the fixed sample set."""
    out = []
    for c in SAMPLE_CATS:
        ids = json.loads((M.ROOT / "latents" / f"{c}.json").read_text())["ids"]
        out += [(c, ids[i], i) for i in range(N_SAMPLES)]
    return out


def write_samples(net: M.Inpaint, run: str):
    out = M.ROOT / "samples" / run
    out.mkdir(parents=True, exist_ok=True)
    picks = sample_photos()
    lat = torch.stack([test_latents(c, N_SAMPLES)[1][i] for c, _, i in picks]).to(M.DEV).float()
    ks = torch.tensor([photo_masks(pid)[0] for _, pid, _ in picks], device=M.DEV)
    mask = torch.stack([M.mask_latent(int(k)) for k in ks])
    masked = lat[torch.arange(len(picks)), 1 + ks]
    imgs = net.decode(net.sample(mask, masked, seed=0))
    real = net.decode(lat[:, 0])
    for (c, pid, _), im, re, k in zip(picks, imgs, real, ks.tolist()):
        keep = ~M.mask_pixels(k)
        im = np.where(keep[..., None], re, im)                                     # the visible half is the photo's own
        Image.fromarray(im).save(out / f"{pid}.jpg", quality=90)
        for name, arr in (("_real", re), ("_input", np.where(keep[..., None], re, 127).astype(np.uint8))):
            d = M.ROOT / "samples" / name
            d.mkdir(parents=True, exist_ok=True)
            if not (d / f"{pid}.jpg").exists():
                Image.fromarray(arr).save(d / f"{pid}.jpg", quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--limit", type=int, default=0, help="test photos per category (pilot)")
    ap.add_argument("--out", default=None, help="output name (default: the run)")
    ap.add_argument("--lora", type=Path, default=None, help="LoRA file to score instead of the run's final one (pilots)")
    ap.add_argument("--block", default="a", choices=("a", "b"))
    a = ap.parse_args()
    name = a.out or a.run
    parts = M.ROOT / "scores_parts" / f"{name}.{a.block}"
    parts.mkdir(parents=True, exist_ok=True)
    net = M.Inpaint(vae=True)
    net.load_lora(None if a.run == "pretrained" else a.lora or M.ROOT / "runs" / a.run / f"lora_step{G.STEPS}.pt", G.RANK, G.ALPHA)
    t0 = time.time()
    ids, cats, hid, vis = [], [], [], []
    for c in D.TRAIN + D.TEST_ONLY:
        i, lat = test_latents(c, a.limit)
        part = parts / f"{c}.npz"
        if part.exists():
            with np.load(part) as z:                       # closed before the clean-up below removes the file
                assert list(z["ids"]) == i, c
                h, v = z["hidden"], z["visible"]
        else:
            h, v = score_photos(net, i, lat, a.block)
            np.savez(parts / f"{c}.tmp.npz", ids=np.array(i), hidden=h, visible=v)
            (parts / f"{c}.tmp.npz").replace(part)
        ids += i
        cats += [c] * len(i)
        hid.append(h)
        vis.append(v)
        print(f"{c}: {len(i)} photos, {time.time() - t0:.0f} s", flush=True)
    out = scores_dir(a.block)
    out.mkdir(exist_ok=True)
    tmp = out / f"{name}.tmp.npz"
    np.savez(tmp, ids=np.array(ids), category=np.array(cats), hidden=np.concatenate(hid), visible=np.concatenate(vis),
             masks=np.array([photo_masks(i, a.block) for i in ids]), levels=np.array(M.LEVELS))
    if a.block == "a":
        write_samples(net, name)
    tmp.replace(out / f"{name}.npz")
    shutil.rmtree(parts, ignore_errors=True)
    print(f"done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
