"""Phase 1: zero-shot loss of the pretrained proxy on every reference clip.

Each clip (build_clips.py) is noised at LEVELS noise levels (mid to high: low noise mostly measures copying visible detail) with DRAWS independent draws each. The
noise is seeded from the clip id and draw, so every model scored later sees the same noise. The
proxy predicts the velocity from the input frame and the camera path
(proxy_wan.WanProxy.clip_losses).

Per latent frame k = 1..8 (real frames 4k-3..4k), the squared error is averaged over latent cells
that are hidden from the input (mask share >= 0.5 over those four frames) and over visible cells.
That gives arrays (DRAWS, LEVELS), recorded with how far the camera has turned and travelled by
frame 4k. The output is OUT/zero_shot_clips.jsonl, one line per clip; it resumes where it left off.

src/proxy-model/.venv/bin/python src/proxy-model/score_clips.py [--clips DIR] [--limit N]

Phase 2 scores a fine-tuned proxy the same way, with the same noise: --lora RUN/lora_stepN.pt (rank and
alpha from RUN/config.json) --name NAME writes OUT/NAME_clips.jsonl. With --shard i/n (score_clips.sbatch, a
Slurm array), each shard writes its own part; load_scores merges them.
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
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import episodes as E  # noqa: E402
import proxy_wan as P  # noqa: E402

CLIPS = Path("/mnt/data/nathan.reilly/proxy-model/clips_poc")
OUT = Path("/mnt/data/nathan.reilly/proxy-model/phase1")
LEVELS = np.array([0.15, 0.3, 0.45, 0.6, 0.75, 0.9])       # mid-high noise carries the hidden-region signal
DRAWS = 2                     # pilot split-half reliability was 0.95-1.0 within a source with 4 draws


def noise_for(clip_id: str, shape) -> torch.Tensor:
    """(DRAWS * LEVELS, *shape), fixed by the clip id."""
    out = []
    for r in range(DRAWS):
        g = torch.Generator().manual_seed(zlib.crc32(f"{clip_id}|{r}".encode()))
        out.append(torch.randn((len(LEVELS), *shape), generator=g))
    return torch.cat(out)


def load_clip(d: Path):
    m = json.loads((d / "meta.json").read_text())
    n = len(m["rel_c2w"])
    frames = np.stack([np.array(Image.open(d / "frames" / f"{f:02d}.jpg").convert("RGB")) for f in range(n)])
    masks = np.stack([np.array(Image.open(d / "masks" / f"{f:02d}.png")) for f in range(1, n)])
    return m, frames, masks, np.array(m["K"]), np.array(m["rel_c2w"])


def parts(out: Path, name: str) -> list[Path]:
    """Every file holding scores for NAME: the unsharded file and any shard parts."""
    return [p for p in [out / f"{name}_clips.jsonl", *sorted(out.glob(f"{name}_part*of*.jsonl"))] if p.exists()]


def load_scores(out: Path, name: str) -> dict:
    """clip id -> record, merged over all of NAME's files."""
    return {r["clip"]: r for p in parts(out, name) for r in map(json.loads, open(p))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", type=Path, default=CLIPS)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--lora", type=Path, default=None, help="phase 2: LoRA weights from train_lora.py")
    ap.add_argument("--name", default="zero_shot", help="output name: OUT/NAME_clips.jsonl")
    ap.add_argument("--shard", default=None, help="i/n: score every n-th clip from the i-th, into OUT/NAME_part<i>of<n>.jsonl")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.name}_clips.jsonl"
    done = {json.loads(l)["clip"] for p in parts(a.out, a.name) for l in open(p)}   # any earlier run, sharded or not
    clips = [json.loads(l) for l in open(a.clips / "clips.jsonl")]
    if a.limit:
        clips = clips[:a.limit]
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        clips = clips[i::n]
        path = a.out / f"{a.name}_part{i}of{n}.jsonl"
    proxy = P.WanProxy()
    if a.lora:
        import train_lora as T
        cfg = json.loads((a.lora.parent / "config.json").read_text())
        T.load_lora(proxy.transformer, a.lora, cfg["rank"], cfg["alpha"])
    sigmas = np.tile(LEVELS, DRAWS)
    t0, n = time.time(), 0
    with open(path, "a", buffering=1) as f:
        for i, c in enumerate(clips):
            if c["id"] in done:
                continue
            m, frames, masks, K, rels = load_clip(a.clips / c["id"])
            Fl = (len(frames) - 1) // 4 + 1
            noises = noise_for(c["id"], (16, Fl, P.SIZE[0] // 8, P.SIZE[1] // 8))
            err = proxy.clip_losses(frames, K, rels, sigmas, noises).cpu().numpy()          # S, Fl-1, h, w
            err = err.reshape(DRAWS, len(LEVELS), Fl - 1, *err.shape[2:])
            lat = []
            for k in range(1, Fl):
                group = masks[4 * k - 4:4 * k]                                               # frames 4k-3..4k
                hid = np.mean([E.cell_shares(g)[0] for g in group], 0) >= 0.5
                vis = np.mean([E.cell_shares(g)[1] for g in group], 0) >= 0.5
                e = err[:, :, k - 1]
                lat.append({"k": k, "turn_deg": m["turn_deg"][4 * k], "travel": m["travel"][4 * k],
                            "hidden_share": round(float(hid.mean()), 4), "visible_share": round(float(vis.mean()), 4),
                            "hidden": e[:, :, hid].mean(-1).round(6).tolist() if hid.any() else None,
                            "visible": e[:, :, vis].mean(-1).round(6).tolist() if vis.any() else None,
                            "all": e.mean((-1, -2)).round(6).tolist()})
            f.write(json.dumps({"clip": c["id"], "source": c["source"], "kind": c["kind"], "scene": c["scene"],
                                "group": c["group"], "levels": LEVELS.tolist(), "latents": lat}) + "\n")
            n += 1
            if n % 10 == 0:
                print(f"{i + 1}/{len(clips)}: {n} clips, {(time.time() - t0) / n:.1f} s/clip", flush=True)
    print(f"done: {n} clips in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
