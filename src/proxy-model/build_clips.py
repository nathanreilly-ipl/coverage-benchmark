"""Reference clips for scoring the proxy: an input frame, then real frames along a smooth camera path.

The proxy (Wan2.1-Fun camera control) only follows smooth paths at walkthrough speed; one-step
jumps to far orbit targets give copies of the input or smears (phase-1 preview). So it is scored
on real clips of CLIP_LEN frames that move at most MAX_DEG_PER_FRAME:

- DL3DV: per scene, up to WINDOWS_PER_SCENE non-overlapping windows of the real video whose turn per
  frame stays under the limit, choosing those that turn most. Each window is played forward and
  backward, so its first and its last frame each serve as an input.
  - Kept when the person detector finds no one.
  - Translation is divided by the input frame's median depth.
  - Masks come from the splat depth.
- ScanNet++: for each rotation episode's panorama, a sweep each way from its input yaw, at
  SWEEP_DEG per frame. The camera only turns, so a pixel is visible exactly when its ray falls
  inside the input's frustum.

Clips are stored at the proxy's size (480 x 720):
OUT/<source>/<clip>/frames/NN.jpg, masks/NN.png (frame NN against frame 0: 255 visible, 0 hidden,
128 no depth), and meta.json (K, cameras relative to frame 0, per-frame turn and travel). There is
also OUT/clips.jsonl.

uv run --with av python src/proxy-model/build_clips.py [--pilot]
"""

from __future__ import annotations

import argparse
import functools
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import build_episodes as B  # noqa: E402
import episodes as E  # noqa: E402
import geometry as G  # noqa: E402
import scannetpp as SPP  # noqa: E402

OUT = Path("/mnt/data/nathan.reilly/proxy-model/clips_poc")
CLIP_LEN = 33                 # 4k + 1 frames: 9 latent frames
MAX_DEG_PER_FRAME = 2.5
WINDOWS_PER_SCENE = 2         # DL3DV: non-overlapping windows, each played forward and backward
MIN_TOTAL_DEG = 8.0           # a clip that barely moves reveals little
SWEEP_DEG = 1.5
PERSON_FRAMES = (0, 8, 16, 24, 32)

# panorama crops reread the same files: cache them
SPP.read_pano = functools.lru_cache(maxsize=4)(SPP.read_pano)
SPP.scanner_poses = functools.lru_cache(maxsize=8)(SPP.scanner_poses)


VIS_TOL = 0.15               # DL3DV: relative depth agreement for "visible" (splat depth is noisy)
FAR = 4.0                    # DL3DV: beyond FAR x the input's median depth, parallax is negligible


def visibility_robust(K, c2w_src, c2w_dst, depth_dst, depth_src, scale):
    """Pixels of camera dst visible from camera src, tolerant of noisy depth: the back-projected point
    lands inside src's image and either agrees with src's depth within VIS_TOL, or one of the two
    depths is beyond FAR x scale (far content barely moves over a short clip). Returns (visible, known)."""
    H, W = depth_dst.shape
    vv, uu = np.mgrid[0:H, 0:W]
    rays = np.linalg.inv(K) @ np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(H * W)])
    z = depth_dst.ravel()
    known = z > 0
    pts = c2w_dst[:3, :3] @ (rays * np.where(known, z, FAR * scale * 2)) + c2w_dst[:3, 3:4]
    w2c = np.linalg.inv(c2w_src)
    q = w2c[:3, :3] @ pts + w2c[:3, 3:4]
    uv = (K @ q)[:2] / np.maximum(q[2], 1e-6)
    us, vs = np.floor(uv[0]).astype(int), np.floor(uv[1]).astype(int)
    inside = (q[2] > 1e-3) & (us >= 0) & (us < W) & (vs >= 0) & (vs < H)
    vis = np.zeros(H * W, bool)
    i = np.flatnonzero(inside)
    ds = depth_src[vs[i], us[i]]
    far = (q[2, i] > FAR * scale) | (ds > FAR * scale) | ~known[i]
    vis[i] = far | ((ds > 0) & (np.abs(q[2, i] - ds) < VIS_TOL * np.maximum(ds, 1e-6)))
    return vis.reshape(H, W), np.ones((H, W), bool)


def pano_K() -> np.ndarray:
    """Pinhole intrinsics of panorama crops: ScanNet++'s output size and field of view."""
    H, W = SPP.OUT_HW
    f = (W / 2) / np.tan(np.radians(SPP.OUT_HFOV / 2))
    return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def angle(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def write_clip(out: Path, frames, masks, K, rels, meta: dict):
    (out / "frames").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    for f, img in enumerate(frames):
        Image.fromarray(img).save(out / "frames" / f"{f:02d}.jpg", quality=92)
    for f, m in enumerate(masks, start=1):
        Image.fromarray(m).save(out / "masks" / f"{f:02d}.png")
    turn = [angle(r[:3, :3]) for r in rels]
    travel = [float(np.linalg.norm(r[:3, 3])) for r in rels]
    meta = {**meta, "K": K.round(4).tolist(), "size": list(E.SIZE), "rel_c2w": [r.round(6).tolist() for r in rels],
            "turn_deg": [round(t, 2) for t in turn], "travel": [round(t, 4) for t in travel],
            "hidden_share": [round(float((m == 0).mean()), 4) for m in masks]}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return meta


def windows(c2w: np.ndarray) -> list[int]:
    """Start frames of up to WINDOWS_PER_SCENE non-overlapping CLIP_LEN windows whose every step turns
    at most MAX_DEG_PER_FRAME and whose total turn is at least MIN_TOTAL_DEG, largest total first."""
    R = c2w[:, :3, :3]
    step = np.array([angle(R[i].T @ R[i + 1]) for i in range(len(R) - 1)])
    cand = []
    for i in range(0, len(R) - CLIP_LEN + 1):
        if step[i:i + CLIP_LEN - 1].max() <= MAX_DEG_PER_FRAME:
            tot = angle(R[i].T @ R[i + CLIP_LEN - 1])
            if tot >= MIN_TOTAL_DEG:
                cand.append((tot, i))
    chosen = []
    for tot, i in sorted(cand, reverse=True):
        if all(abs(i - j) >= CLIP_LEN for j in chosen):
            chosen.append(i)
        if len(chosen) == WINDOWS_PER_SCENE:
            break
    return sorted(chosen)


def dl3dv_clips(scene_key: str, group: str, labels: dict, out_root: Path):
    """Clips from a DL3DV scene's slow windows, each forward and backward."""
    src = B.DL3DV(scene_key, {**labels, "group": group})
    rows = []
    for start in windows(src.c2w):
        for direction in (1, -1):
            i0 = start if direction > 0 else start + CLIP_LEN - 1
            idx = [i0 + direction * f for f in range(CLIP_LEN)]
            steps = [angle(src.c2w[a][:3, :3].T @ src.c2w[b][:3, :3]) for a, b in zip(idx[:-1], idx[1:])]
            ep_id = None
            ok = B.SCREEN.clear(src.key, [idx[f] for f in PERSON_FRAMES], [src.image(idx[f]) for f in PERSON_FRAMES])
            if not all(ok):
                continue
            d0 = src.depth(i0)
            scale = float(np.median(d0[d0 > 0])) if (d0 > 0).any() else 1.0
            w2c0 = np.linalg.inv(src.c2w[i0])
            frames, masks, rels = [], [], []
            for f, j in enumerate(idx):
                img, K = E.fit(src.image(j), src.K)
                frames.append(img)
                r = w2c0 @ src.c2w[j]
                r[:3, 3] /= scale
                rels.append(r)
                if f:
                    vis, valid = visibility_robust(src.K, src.c2w[i0], src.c2w[j], src.depth(j), d0, scale)
                    m = np.where(valid, np.where(vis, 255, 0), 128).astype(np.uint8)
                    masks.append(E.fit(m, src.K, nearest=True)[0])
            cid = f"{scene_key.replace('/', '_')}_f{i0}{'+' if direction > 0 else '-'}"
            meta = write_clip(out_root / "dl3dv" / cid, frames, masks, K, rels,
                              {"id": f"dl3dv/{cid}", "source": "dl3dv", "kind": "video", "scene": scene_key, "group": group,
                               "episode": ep_id, "input_frame": i0, "direction": direction, "frames": idx, "scale": scale,
                               "max_deg_per_frame": round(max(steps), 3)})
            rows.append(meta)
        src._full.clear()
    return rows


def pano_sweeps(sid: str, k: int, yaw0: float, ep_id: str, group: str, out_root: Path):
    """Two sweeps (either way) from yaw0 on panorama k."""
    rows = []
    for direction in (1, -1):
        crops = [B.pano_crop(sid, k, yaw0 + direction * SWEEP_DEG * f, pano_K(), SPP.OUT_HW) for f in range(CLIP_LEN)]
        ok = B.SCREEN.clear(f"{sid}/pano{k}/{direction}", list(PERSON_FRAMES), [crops[f][0] for f in PERSON_FRAMES])
        if not all(ok):
            continue
        frames, K = [], None
        for img, _, _ in crops:
            im, K = E.fit(img, pano_K())
            frames.append(im)
        c0 = np.linalg.inv(crops[0][2])
        rels = [c0 @ c[2] for c in crops]
        H, W = E.SIZE
        vv, uu = np.mgrid[0:H, 0:W]
        rays = np.linalg.inv(K) @ np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(H * W)])
        masks = []
        for f in range(1, CLIP_LEN):
            r_in = rels[f][:3, :3] @ rays                      # target rays in the input camera's axes
            uv = (K @ r_in)[:2] / np.maximum(r_in[2], 1e-6)
            vis = (r_in[2] > 0) & (uv[0] >= 0) & (uv[0] < W) & (uv[1] >= 0) & (uv[1] < H)
            masks.append(np.where(vis.reshape(H, W), 255, 0).astype(np.uint8))
        cid = f"{sid}_pano{k}{'+' if direction > 0 else '-'}"
        meta = write_clip(out_root / "scannetpp" / cid, frames, masks, K, rels,
                          {"id": f"scannetpp/{cid}", "source": "scannetpp", "kind": "sweep", "scene": sid, "group": group,
                           "episode": ep_id, "panorama": k, "yaw0": yaw0, "direction": direction, "scale": 1.0,
                           "max_deg_per_frame": SWEEP_DEG})
        rows.append(meta)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true", help="two scenes per source")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--resume", action="store_true", help="skip scenes listed in scenes_done.txt and append to clips.jsonl")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    B.SCREEN = B.PersonScreen()
    done_path = a.out / "scenes_done.txt"
    done = set(done_path.read_text().split("\n")) if a.resume and done_path.exists() else set()
    idx = E.index()
    by_scene: dict = {}
    for e in idx:
        by_scene.setdefault((e["source"], e["scene"]), []).append(e)
    keys = sorted(by_scene)
    if a.pilot:
        keys = [k for k in keys if k[0] == "scannetpp"][:2] + [k for k in keys if k[0] == "dl3dv"][:2]
    t0 = time.time()
    mode = "a" if a.resume else "w"
    with open(a.out / "clips.jsonl", mode, buffering=1) as f, open(done_path, mode, buffering=1) as done_f:
        for n, (source, scene) in enumerate(keys):
            if f"{source}\t{scene}" in done:
                continue
            eps = by_scene[(source, scene)]
            metas = [json.loads((E.episode_dir(e) / "meta.json").read_text()) for e in eps]
            rows = []
            if source == "dl3dv":
                for d in (a.out / "dl3dv").glob(f"{scene.replace('/', '_')}_f*"):
                    shutil.rmtree(d)
                rows = dl3dv_clips(scene, eps[0]["group"], metas[0].get("labels", {}), a.out)
            else:
                for m in metas:
                    if m["kind"] == "rotation":
                        rows += pano_sweeps(scene, m["panorama"], m["input"]["yaw_deg"], m["id"], m["group"], a.out)
            for r in rows:
                f.write(json.dumps({k: r[k] for k in ("id", "source", "kind", "scene", "group", "episode")}
                                   | {"turn_end": r["turn_deg"][-1], "hidden_end": r["hidden_share"][-1]}) + "\n")
            done_f.write(f"{source}\t{scene}\n")
            print(f"{n + 1}/{len(keys)} {source} {scene[:20]}: {len(rows)} clips, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
