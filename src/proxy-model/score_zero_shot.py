"""Phase 1: zero-shot loss of the pretrained proxy on every reference target.

For each target, the proxy predicts the velocity on the target's latent from the input image and
the target camera (proxy_wan.WanProxy.target_losses). It is scored at LEVELS noise levels, with
DRAWS independent noise draws each. The noise is seeded from the episode id, target and draw, so
every model scored later sees the same noise (common random numbers).

Per target, the squared error is averaged over latent cells that are hidden from the input (mask
share >= 0.5) and over cells visible in it, giving arrays (DRAWS, LEVELS). Results go to
OUT/zero_shot.jsonl, one line per target. Split-half reliability compares episode scores from draws
0..DRAWS/2-1 against the rest.

src/proxy-model/.venv/bin/python src/proxy-model/score_zero_shot.py [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import episodes as E  # noqa: E402
import proxy_wan as P  # noqa: E402

OUT = Path("/mnt/data/nathan.reilly/proxy-model/phase1")
LEVELS = np.round(np.arange(0.05, 1.0, 0.1), 3)          # sigma 0.05 ... 0.95 (10 levels)
DRAWS = 4


def noise_for(ep_id: str, k: int, shape) -> torch.Tensor:
    """(DRAWS * LEVELS, *shape) noise, fixed by episode id and target index."""
    out = []
    for r in range(DRAWS):
        g = torch.Generator().manual_seed(zlib.crc32(f"{ep_id}|{k}|{r}".encode()))
        out.append(torch.randn((len(LEVELS), *shape), generator=g))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="score only the first N episodes (timing)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    proxy = P.WanProxy()
    idx = E.index()
    if a.limit:
        idx = idx[:a.limit]
    sigmas = np.tile(LEVELS, DRAWS)
    done = set()
    path = a.out / "zero_shot.jsonl"
    if path.exists():
        done = {(r["episode"], r["target"]) for r in map(json.loads, open(path))}
    t0 = time.time()
    n = 0
    with open(path, "a", buffering=1) as f:
        for ei, e in enumerate(idx):
            if all((e["id"], k) in done for k in range(e["n_targets"])):
                continue
            ep = E.load(e)
            for k, t in enumerate(ep.targets):
                if (ep.id, k) in done:
                    continue
                hid, vis, unk = E.cell_shares(t.mask)
                h_cells, v_cells = hid >= 0.5, vis >= 0.5
                noises = noise_for(ep.id, k, (16, 2, P.SIZE[0] // 8, P.SIZE[1] // 8))
                err = proxy.target_losses(ep.input, t.image, ep.K, t.rel_c2w, sigmas, noises).cpu().numpy()   # S, h, w
                err = err.reshape(DRAWS, len(LEVELS), *err.shape[1:])
                def region(m):
                    return err[:, :, m].mean(-1).round(6).tolist() if m.any() else None
                f.write(json.dumps({"episode": ep.id, "source": ep.source, "group": ep.group, "kind": ep.kind, "target": k,
                                    "azimuth": t.azimuth, "overlap": t.overlap, "hidden_share": round(float(h_cells.mean()), 4),
                                    "visible_share": round(float(v_cells.mean()), 4), "levels": LEVELS.tolist(),
                                    "hidden": region(h_cells), "visible": region(v_cells), "all": err.mean((-1, -2)).round(6).tolist()}) + "\n")
                n += 1
            if ei % 20 == 0:
                rate = n / max(time.time() - t0, 1e-6)
                print(f"episode {ei}/{len(idx)}: {n} targets, {rate:.2f} targets/s", flush=True)
    print(f"done: {n} targets in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
