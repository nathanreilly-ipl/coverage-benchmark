"""Training clips for the phase 2 fine-tunes, encoded once so training only runs the transformer.

A training clip has the same shape as a phase 1 scoring clip (build_clips.py):
- CLIP_LEN frames at the proxy's size;
- turning at most MAX_DEG_PER_FRAME per step, and at least MIN_TOTAL_DEG overall;
- cameras relative to frame 0, with translation divided by frame 0's median depth.

Two designs:
- **dreamssl:** the dream-ssl corpus renders (render_corpus.py). Windows every STRIDE frames along each
  rotation (circular) and each walk (forward and backward).
- **dl3dv:** the real control. DL3DV scenes not used anywhere in the reference, taken in the
  candidate ranking's order, with the same windows and the same person screen as the reference.
  The scene counts match the corpus: 126 train and 9 val.

Each clip is saved as a .pt holding:
- the VAE latents (16 x 9 x 60 x 90, bf16);
- CLIP features of frame 0;
- K and rel_c2w.

Val clips also keep their frames, for sample videos. A design's index is OUT/<design>/index.jsonl.

uv run --with av python src/proxy-model/build_train_clips.py dreamssl|dl3dv [--limit N]
"""

from __future__ import annotations

import argparse
import csv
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
sys.path.insert(0, str(HERE.parent))           # coverage_benchmark, for the person detector
import build_clips as BC  # noqa: E402
import episodes as E  # noqa: E402

OUT = Path("/mnt/data/nathan.reilly/proxy-model/train_clips")
RENDERS = Path("/mnt/data/nathan.reilly/proxy-model/synth_dreamssl/renders")
REFERENCE_SCENES = Path("/mnt/data/nathan.reilly/proxy-model/reference_poc/scenes.jsonl")
CLIP_LEN, MAX_DEG, MIN_TOTAL_DEG = BC.CLIP_LEN, BC.MAX_DEG_PER_FRAME, BC.MIN_TOTAL_DEG
STRIDE = 8
MAX_PER_SCENE = 24
VAL_PER_SCENE = 8
N_TRAIN, N_VAL = 126, 9


class Encoder:
    def __init__(self):
        import proxy_wan as P
        self.P = P
        self.proxy = P.WanProxy()
        del self.proxy.transformer                       # only the VAE and CLIP are needed here
        torch.cuda.empty_cache()

    def save(self, path: Path, frames: np.ndarray, K: np.ndarray, rels: np.ndarray, meta: dict, keep_frames: bool):
        lat = self.proxy.encode(frames)[0].cpu()
        fea = self.proxy.clip_features(frames[0])[0].cpu()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"latents": lat, "clip_fea": fea, "K": torch.tensor(K, dtype=torch.float32),
                    "rel_c2w": torch.tensor(rels, dtype=torch.float32), **meta}, path)
        if keep_frames:
            d = path.with_suffix("")
            d.mkdir(exist_ok=True)
            for f, im in enumerate(frames):
                Image.fromarray(im).save(d / f"{f:02d}.jpg", quality=92)
        else:
            Image.fromarray(frames[0]).resize((240, 160)).save(path.with_suffix(".jpg"), quality=85)


def turn_ok(c2w: np.ndarray) -> tuple[bool, float]:
    R = c2w[:, :3, :3]
    steps = [BC.angle(R[i].T @ R[i + 1]) for i in range(len(R) - 1)]
    tot = BC.angle(R[0].T @ R[-1])
    return max(steps) <= MAX_DEG and tot >= MIN_TOTAL_DEG, tot


def relative(c2w: np.ndarray, scale: float) -> np.ndarray:
    w2c0 = np.linalg.inv(c2w[0])
    rels = np.stack([w2c0 @ c for c in c2w])
    rels[:, :3, 3] /= scale
    return rels


def pick(cands: list, n: int, key: str) -> list:
    """n candidates spread evenly, in a fixed order per scene."""
    if len(cands) <= n:
        return cands
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    return [cands[i] for i in sorted(rng.choice(len(cands), n, replace=False))]


def dreamssl(enc: Encoder, out: Path, limit: int):
    scenes = [json.loads(l) for l in open(RENDERS / "scenes.jsonl")]
    done = {json.loads(l)["scene"] for l in open(out / "index.jsonl")} if (out / "index.jsonl").exists() else set()
    with open(out / "index.jsonl", "a", buffering=1) as idx:
        for n, sc in enumerate(scenes[:limit or None]):
            d = RENDERS / sc["id"]
            if sc["id"] in done or not (d / "done.json").exists():
                continue
            cams = json.loads((d / "cameras.json").read_text())
            cands = []
            for p_i, p in enumerate(cams["paths"]):
                c2w, md, cnt = np.array(p["c2w"]), np.array(p["median_depth"]), p["count"]
                if p["kind"] == "rotation":
                    seqs = [[(s + f) % cnt for f in range(CLIP_LEN)] for s in range(0, cnt, STRIDE)]
                else:
                    fw = [list(range(s, s + CLIP_LEN)) for s in range(0, cnt - CLIP_LEN + 1, STRIDE)]
                    seqs = fw + [list(reversed(q)) for q in fw]
                for q in seqs:
                    ok, tot = turn_ok(c2w[q])
                    if ok:
                        cands.append((p_i, q, tot))
            keep = pick(cands, VAL_PER_SCENE if sc["split"] == "val" else MAX_PER_SCENE, sc["id"])
            t0 = time.time()
            for p_i, q, tot in keep:
                p = cams["paths"][p_i]
                c2w, md = np.array(p["c2w"]), np.array(p["median_depth"])
                frames = np.stack([np.array(Image.open(d / "frames" / f"{p['first'] + j:05d}.jpg").convert("RGB")) for j in q])
                K = np.array(p["K"])
                rels = relative(c2w[q], float(md[q[0]]))
                cid = f"{sc['id'].replace('/', '_')}_p{p_i}_{q[0]}{'+' if q[1] == (q[0] + 1) % p['count'] else '-'}"
                meta = {"id": cid, "design": "dreamssl", "split": sc["split"], "scene": sc["id"], "group": sc["room"],
                        "kind": p["kind"], "frames": q, "total_deg": round(tot, 2), "scale": float(md[q[0]])}
                enc.save(out / sc["split"] / f"{cid}.pt", frames, K, rels, meta, keep_frames=sc["split"] == "val")
                idx.write(json.dumps(meta) + "\n")
            print(f"[{n + 1}/{len(scenes)}] {sc['id']} ({sc['split']}): {len(keep)} of {len(cands)} windows, "
                  f"{time.time() - t0:.0f} s", flush=True)


def dl3dv(enc: Encoder, out: Path, limit: int):
    import build_episodes as B
    B.SCREEN = B.PersonScreen()
    used = {json.loads(l)["scene"] for l in open(REFERENCE_SCENES)}
    cands = [r for r in csv.DictReader(open(HERE / "selection" / "dl3dv_candidates.csv")) if r["key"] not in used]
    cands.sort(key=lambda r: (int(r["rank"]), r["group"]))          # round-robin over groups, best first
    rows = [json.loads(l) for l in open(out / "index.jsonl")] if (out / "index.jsonl").exists() else []
    tried = {json.loads(l)["key"] for l in open(out / "tried.jsonl")} if (out / "tried.jsonl").exists() else set()
    n_scenes = {s: len({r["scene"] for r in rows if r["split"] == s}) for s in ("train", "val")}
    with open(out / "index.jsonl", "a", buffering=1) as idx, open(out / "tried.jsonl", "a", buffering=1) as tr:
        for c in cands:
            if n_scenes["train"] >= N_TRAIN and n_scenes["val"] >= N_VAL:
                break
            if limit and len(tried) >= limit:
                break
            if c["key"] in tried:
                continue
            split = "val" if n_scenes["val"] < N_VAL and len(tried) % 14 == 13 else "train"
            if split == "train" and n_scenes["train"] >= N_TRAIN:
                split = "val"
            t0 = time.time()
            try:
                src = B.DL3DV(c["key"], {"group": c["group"]})
            except Exception as e:                                    # missing files: skip
                tr.write(json.dumps({"key": c["key"], "error": repr(e)}) + "\n")
                tried.add(c["key"])
                continue
            wins = []
            for s in range(0, len(src.c2w) - CLIP_LEN + 1, STRIDE):
                fw = list(range(s, s + CLIP_LEN))
                for q in (fw, list(reversed(fw))):
                    ok, tot = turn_ok(src.c2w[q])
                    if ok:
                        wins.append((q, tot))
            keep, kept = pick(wins, (VAL_PER_SCENE if split == "val" else MAX_PER_SCENE) * 2, c["key"]), []
            for q, tot in keep:
                if len(kept) >= (VAL_PER_SCENE if split == "val" else MAX_PER_SCENE):
                    break
                pf = [q[f] for f in BC.PERSON_FRAMES]
                if not all(B.SCREEN.clear(src.key, pf, [src.image(j) for j in pf])):
                    continue
                d0 = src.depth(q[0])
                scale = float(np.median(d0[d0 > 0])) if (d0 > 0).any() else 1.0
                frames, K = [], None
                for j in q:
                    im, K = E.fit(src.image(j), src.K)
                    frames.append(im)
                rels = relative(src.c2w[q], scale)
                cid = f"{c['key'].replace('/', '_')}_f{q[0]}{'+' if q[1] > q[0] else '-'}"
                meta = {"id": cid, "design": "dl3dv", "split": split, "scene": c["key"], "group": c["group"],
                        "kind": "video", "frames": q, "total_deg": round(tot, 2), "scale": scale}
                enc.save(out / split / f"{cid}.pt", np.stack(frames), K, rels, meta, keep_frames=split == "val")
                idx.write(json.dumps(meta) + "\n")
                kept.append(cid)
            src._full.clear()
            tr.write(json.dumps({"key": c["key"], "split": split, "windows": len(wins), "kept": len(kept),
                                 "seconds": round(time.time() - t0, 1)}) + "\n")
            tried.add(c["key"])
            if kept:
                n_scenes[split] += 1
            print(f"{c['key']} ({c['group']}, {split}): {len(kept)} clips of {len(wins)} windows, "
                  f"{time.time() - t0:.0f} s; scenes {n_scenes}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("design", choices=("dreamssl", "dl3dv"))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = OUT / a.design
    out.mkdir(parents=True, exist_ok=True)
    enc = Encoder()
    (dreamssl if a.design == "dreamssl" else dl3dv)(enc, out, a.limit)


if __name__ == "__main__":
    main()
