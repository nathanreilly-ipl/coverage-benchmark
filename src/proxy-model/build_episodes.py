"""Build reference episodes (phase 0, proof of concept): an input photo, then real views of the
same scene in an orbit around a subject point (or, for ScanNet++ panoramas, a camera rotating in
place), each with a visible/hidden mask. Frames with a person (the benchmark's RT-DETR person
detector, max score >= 0.5) are screened out: as an input the episode is skipped, as a target the
view is dropped.

Episode layout: OUT/episodes/<source>/<scene>/<episode>/
    input.jpg, targets/NN.jpg, masks/NN.png (255 visible from the input, 0 hidden, 128 unknown
    depth), meta.json (cameras, subject point, per-target azimuth and overlap, labels)
and OUT/episodes.jsonl with one summary line per episode, OUT/scenes.jsonl one line per scene tried.

uv run --with av python src/proxy-model/build_episodes.py --pilot          # pilot scenes
uv run --with av python src/proxy-model/build_episodes.py --all            # every selected scene
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import scannetpp as SPP  # noqa: E402

OUT = Path("/mnt/data/nathan.reilly/proxy-model/reference_poc")
SEL = HERE / "selection"

ORBIT = dict(n_cand=40, n_episodes=2, max_targets=12, centre_frac=0.4, dist_range=(0.6, 1.6),
             step_deg=20.0, tol_deg=7.0, min_subject_sep=0.25)   # separation as a share of scene depth
ROTATION = dict(step_deg=30, max_panos=2)
QC = dict(pairs=6, angle_deg=10.0, max_err=18.0, min_visible=0.2)
PERSON_MAX_SCORE = 0.5      # as the Places365 reference's filter: person.max_score < 0.5 is kept


class PersonScreen:
    """The benchmark's person detector (RT-DETR, coverage_benchmark.prepare.annotators.person) on
    in-memory images; highest person score per image, cached per (scene, frame)."""

    def __init__(self):
        from coverage_benchmark.prepare.annotators.person import PersonAnnotator
        self.ann = PersonAnnotator()
        self.cache: dict = {}
        self.checked = self.flagged = 0

    def scores(self, key, frames: list, images: list[np.ndarray]) -> list[float]:
        todo = [k for k, f in enumerate(frames) if (key, f) not in self.cache]
        if todo:
            processor, model = self.ann._load()
            for s in range(0, len(todo), 16):
                batch = [Image.fromarray(images[k]) for k in todo[s:s + 16]]
                inputs = processor(images=batch, return_tensors="pt")
                with torch.inference_mode():
                    out = model(pixel_values=inputs["pixel_values"].to(self.ann.device))
                sizes = torch.tensor([[im.height, im.width] for im in batch], device=self.ann.device)
                res = processor.post_process_object_detection(out, target_sizes=sizes, threshold=0.0)
                for k, r in zip(todo[s:s + 16], res):
                    sc = r["scores"][r["labels"] == self.ann._person]
                    v = float(sc.max()) if len(sc) else 0.0
                    self.cache[(key, frames[k])] = v
                    self.checked += 1
                    self.flagged += v >= PERSON_MAX_SCORE
        return [self.cache[(key, f)] for f in frames]

    def clear(self, key, frames: list, images: list[np.ndarray]) -> list[bool]:
        return [v < PERSON_MAX_SCORE for v in self.scores(key, frames, images)]


SCREEN: PersonScreen | None = None


# ------------------------------------------------------------------ sources

class ScanNetPP:
    name = "scannetpp"

    def __init__(self, sid: str, group: str):
        self.sc = SPP.load(sid)
        self.key, self.group, self.labels = sid, group, {"scene_type_group": group}
        self.K, self.c2w, self.hw = self.sc.K, self.sc.c2w, SPP.OUT_HW
        self.up = np.array([0.0, 0.0, 1.0])     # the mesh world is z-up
        self.is_test = self.sc.is_test
        self._low = {}

    def image(self, i):
        return self.sc.image(i)

    def depth(self, i):
        return self.sc.depth(i, scale=0.5)

    def depth_low(self, i):
        if i not in self._low:
            H, W = self.hw
            Ks = self.K * np.array([[0.25], [0.25], [1.0]])
            self._low[i] = G.rasterize_depth(*self.sc.mesh(), self.c2w[i], Ks, (H // 4, W // 4))
        return self._low[i]


class DL3DV:
    name = "dl3dv"

    def __init__(self, key: str, labels: dict):
        import dl3dv_local as D
        self.D = D
        self.sc = D.load(key)
        self.key, self.group, self.labels = key, labels["group"], labels
        self.K, self.c2w, self.hw = self.sc.K, self.sc.c2w, self.sc.hw
        self.up = G.up_vector(self.c2w)
        self.is_test = np.zeros(len(self.c2w), bool)
        self._full, self._low = {}, {}

    def image(self, i):
        return self.sc.frames[i]

    def depth(self, i):
        if i not in self._full:
            self._full[i] = self.D.depth_map(self.sc, i, scale=0.5)
        return self._full[i]

    def depth_low(self, i):
        if i not in self._low:
            d = self.depth(i)
            self._low[i] = d[2::4, 2::4]
        return self._low[i]


def depth_at_low(src, j, u, v):
    d = src.depth_low(j)
    h, w = d.shape
    H, W = src.hw
    x, y = int(u * w / W), int(v * h / H)
    return float(d[y, x]) if 0 <= x < w and 0 <= y < h else 0.0


# ------------------------------------------------------------------ checks

def depth_check(src) -> dict:
    """Reprojection error between frames about QC['angle_deg'] apart, at QC['pairs'] places along
    the capture: median error (0-255) and visible share."""
    n = len(src.c2w)
    R = src.c2w[:, :3, :3]
    errs, vis = [], []
    for i in np.linspace(0, n - 1, QC["pairs"] + 2)[1:-1].astype(int):
        ang = [np.degrees(np.arccos(np.clip((np.trace(R[i].T @ R[j]) - 1) / 2, -1, 1))) for j in range(i + 1, n)]
        hits = [k for k, a in enumerate(ang) if a >= QC["angle_deg"]]
        if not hits:
            continue
        j = i + 1 + hits[0]
        e, v = G.reprojection_error(src.image(i), src.image(j), src.K, src.c2w[i], src.c2w[j], src.depth(i), src.depth(j))
        if not np.isnan(e):
            errs.append(e)
            vis.append(v)
    e, v = (float(np.median(errs)), float(np.median(vis))) if errs else (float("nan"), 0.0)
    return {"err": e, "visible": v, "pairs": len(errs), "pass": bool(errs) and e <= QC["max_err"] and v >= QC["min_visible"]}


# ------------------------------------------------------------------ orbit episodes

def orbit_episodes(src) -> list[dict]:
    n = len(src.c2w)
    H, W = src.hw
    Kinv = np.linalg.inv(src.K)
    # typical depth of the scene, for relative thresholds
    sample = [src.depth_low(i) for i in np.linspace(0, n - 1, 12).astype(int)]
    scene_depth = float(np.median(np.concatenate([d[d > 0] for d in sample])))
    cands = []
    for i in np.linspace(0, n - 1, ORBIT["n_cand"]).astype(int):
        if src.is_test[i]:
            continue
        d = src.depth_low(i)
        h, w = d.shape
        c = d[int(h * 0.45):int(h * 0.55), int(w * 0.45):int(w * 0.55)]
        c = c[c > 0]
        if len(c) < 5 or np.mean(d == 0) > 0.2:
            continue
        zc = float(np.median(c))
        if zc < 0.5 * scene_depth:            # a close-up
            continue
        subject = src.c2w[i][:3, :3] @ (Kinv @ np.array([W / 2, H / 2, 1.0]) * zc) + src.c2w[i][:3, 3]
        tg = G.orbit(src.c2w, src.K, src.hw, i, subject, src.up, depth_at=lambda j, u, v: depth_at_low(src, j, u, v),
                     centre_frac=ORBIT["centre_frac"], dist_range=ORBIT["dist_range"],
                     step_deg=ORBIT["step_deg"], tol_deg=ORBIT["tol_deg"])
        if len(tg) < 3:
            continue
        az = [a for _, a in tg]
        span = max(az + [0]) - min(az + [0])
        cands.append({"input": int(i), "subject": subject, "subject_depth": zc, "targets": tg, "span": span,
                      "score": span + 5 * len(tg)})
    cands.sort(key=lambda c: -c["score"])
    chosen = []
    screened = {"inputs_with_person": 0, "targets_with_person": 0}
    for c in cands:
        if not all(np.linalg.norm(c["subject"] - o["subject"]) > ORBIT["min_subject_sep"] * scene_depth for o in chosen):
            continue
        # no people: skip an input with a person, drop targets with one
        if not SCREEN.clear(src.key, [c["input"]], [src.image(c["input"])])[0]:
            screened["inputs_with_person"] += 1
            continue
        frames = [j for j, _ in c["targets"]]
        ok = SCREEN.clear(src.key, frames, [src.image(j) for j in frames])
        screened["targets_with_person"] += sum(not o for o in ok)
        c["targets"] = [t for t, o in zip(c["targets"], ok) if o]
        if len(c["targets"]) < 3:
            continue
        az = [a for _, a in c["targets"]]
        c["span"] = max(az + [0]) - min(az + [0])
        chosen.append(c)
        if len(chosen) == ORBIT["n_episodes"]:
            break
    src.screened = screened
    for c in chosen:
        tg = c["targets"]
        if len(tg) > ORBIT["max_targets"]:       # keep the extremes, spread the rest
            idx = np.unique(np.linspace(0, len(tg) - 1, ORBIT["max_targets"]).round().astype(int))
            c["targets"] = [tg[k] for k in idx]
        c["scene_depth"] = scene_depth
    return chosen


def write_orbit(src, ep: dict, out: Path) -> dict:
    (out / "targets").mkdir(parents=True, exist_ok=True)
    (out / "masks").mkdir(exist_ok=True)
    i = ep["input"]
    Image.fromarray(src.image(i)).save(out / "input.jpg", quality=92)
    d_in = src.depth(i)
    w2c_in = np.linalg.inv(src.c2w[i])
    targets = []
    for k, (j, az) in enumerate(ep["targets"]):
        Image.fromarray(src.image(j)).save(out / "targets" / f"{k:02d}.jpg", quality=92)
        vis, _, valid = G.visibility(src.K, src.c2w[i], src.c2w[j], src.depth(j), d_in)
        m = np.where(valid, np.where(vis, 255, 0), 128).astype(np.uint8)
        Image.fromarray(m).save(out / "masks" / f"{k:02d}.png")
        q = np.linalg.inv(src.c2w[j]) @ np.append(ep["subject"], 1)
        uv = (src.K @ q[:3])[:2] / q[2]
        targets.append({"file": f"targets/{k:02d}.jpg", "mask": f"masks/{k:02d}.png", "frame": int(j),
                        "azimuth_deg": round(float(az), 2), "overlap": round(float(vis[valid].mean()) if valid.any() else 0.0, 4),
                        "known_depth": round(float(valid.mean()), 4),
                        "subject_px": [round(float(uv[0]), 1), round(float(uv[1]), 1)],
                        "c2w": src.c2w[j].round(6).tolist(),
                        "rel_pose": (w2c_in @ src.c2w[j]).round(6).tolist(),
                        "off_path": bool(src.is_test[j])})
    az = [t["azimuth_deg"] for t in targets]
    return {"kind": "orbit", "input": {"file": "input.jpg", "frame": i, "c2w": src.c2w[i].round(6).tolist()},
            "subject": [round(float(x), 5) for x in ep["subject"]], "subject_depth": round(ep["subject_depth"], 4),
            "scene_depth": round(ep["scene_depth"], 4), "up": src.up.round(5).tolist(),
            "azimuth_span_deg": round(max(az + [0]) - min(az + [0]), 1), "targets": targets}


# ------------------------------------------------------------------ rotation episodes (panoramas)

def pano_crop(sid: str, k: int, yaw_deg: float, K: np.ndarray, hw):
    """Pinhole crop of panorama k looking horizontally at yaw (scanner frame, z up): RGB, z-depth,
    camera-to-world (mesh world)."""
    rgb, rng, az, el = SPP.read_pano(sid, k)
    valid = (az > 0) | (el > 0)
    yy, xx = np.nonzero(valid)
    ca = np.polyfit(xx[::50], az[yy[::50], xx[::50]], 1)     # az = ca0 * col + ca1 (ca0 < 0)
    ce = np.polyfit(yy[::50], el[yy[::50], xx[::50]], 1)     # el = ce0 * row + ce1
    H, W = hw
    y = np.radians(yaw_deg)
    fwd = np.array([np.cos(y), np.sin(y), 0.0])
    up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, up)
    R = np.stack([right, -up, fwd], 1)                       # camera (OpenCV) -> scanner
    vv, uu = np.mgrid[0:H, 0:W]
    rays = np.linalg.inv(K) @ np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(H * W)])
    rays /= np.linalg.norm(rays, axis=0)
    ds = R @ rays
    a = np.mod(np.arctan2(ds[1], ds[0]), 2 * np.pi)
    e = np.arccos(np.clip(ds[2], -1, 1))
    col = np.mod((a - ca[1]) / ca[0], rgb.shape[1])
    row = (e - ce[1]) / ce[0]
    gh, gw = rgb.shape[:2]
    grid = torch.as_tensor(np.stack([col / gw * 2 - 1, row / gh * 2 - 1], -1).reshape(1, H, W, 2), dtype=torch.float32)
    t = torch.as_tensor(rgb).permute(2, 0, 1)[None].float()
    img = torch.nn.functional.grid_sample(t, grid, mode="bilinear", align_corners=False)[0].permute(1, 2, 0).clamp(0, 255).byte().numpy()
    dr = torch.nn.functional.grid_sample(torch.as_tensor(rng)[None, None], grid, mode="nearest", align_corners=False)[0, 0].numpy()
    depth = dr * rays[2].reshape(H, W)
    c2w = SPP.scanner_poses(sid)[k] @ np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
    return img, depth, c2w


def rotation_episodes(src: ScanNetPP, out_root: Path, tree) -> list[dict]:
    sid = src.key
    K, hw = src.K, src.hw
    H, W = hw
    metas = []
    ids = [k for k in SPP.pano_ids(sid) if SPP.pano_mesh_distance(sid, k, tree) < 0.03]
    for k in ids[:ROTATION["max_panos"]]:
        yaws = np.arange(0, 360, ROTATION["step_deg"])
        crops = [pano_crop(sid, k, float(y), K, hw) for y in yaws]
        ok = SCREEN.clear(f"{sid}/pano{k}", list(range(len(yaws))), [c[0] for c in crops])
        if sum(ok) < 4:
            continue
        depths = [np.median(c[1][c[1] > 0]) if (c[1] > 0).any() and o else 0 for c, o in zip(crops, ok)]
        i0 = int(np.argmax(depths))                    # input looks into the room, not at a wall (and has no person)
        out = out_root / f"pano{k}"
        (out / "targets").mkdir(parents=True, exist_ok=True)
        (out / "masks").mkdir(exist_ok=True)
        Image.fromarray(crops[i0][0]).save(out / "input.jpg", quality=92)
        R_in = crops[i0][2][:3, :3]
        targets = []
        order = sorted(range(len(yaws)), key=lambda t: ((yaws[t] - yaws[i0] + 180) % 360) - 180)
        for n_t, t in enumerate([t for t in order if t != i0 and ok[t]]):
            img, dep, c2w = crops[t]
            Image.fromarray(img).save(out / "targets" / f"{n_t:02d}.jpg", quality=92)
            # same centre: a target pixel is visible when its ray falls inside the input's frustum
            vv, uu = np.mgrid[0:H, 0:W]
            rays = np.linalg.inv(K) @ np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(H * W)])
            r_in = R_in.T @ (c2w[:3, :3] @ rays)
            uv = (K @ r_in)[:2] / np.maximum(r_in[2], 1e-6)
            vis = (r_in[2] > 0) & (uv[0] >= 0) & (uv[0] < W) & (uv[1] >= 0) & (uv[1] < H)
            vis = vis.reshape(H, W)
            valid = dep > 0
            Image.fromarray(np.where(valid, np.where(vis, 255, 0), 128).astype(np.uint8)).save(out / "masks" / f"{n_t:02d}.png")
            az = ((yaws[t] - yaws[i0] + 180) % 360) - 180
            targets.append({"file": f"targets/{n_t:02d}.jpg", "mask": f"masks/{n_t:02d}.png", "yaw_deg": float(yaws[t]),
                            "azimuth_deg": float(az), "overlap": round(float(vis.mean()), 4), "known_depth": round(float(valid.mean()), 4),
                            "c2w": c2w.round(6).tolist(), "rel_pose": (np.linalg.inv(crops[i0][2]) @ c2w).round(6).tolist()})
        meta = {"kind": "rotation", "panorama": k, "input": {"file": "input.jpg", "yaw_deg": float(yaws[i0]), "c2w": crops[i0][2].round(6).tolist()},
                "input_median_depth": round(float(depths[i0]), 4), "azimuth_span_deg": 360 - ROTATION["step_deg"], "targets": targets}
        metas.append((out, meta))
    return metas


# ------------------------------------------------------------------ driver

def common_meta(src, ep_id):
    return {"id": ep_id, "source": src.name, "scene": src.key, "group": src.group, "labels": src.labels,
            "K": src.K.round(4).tolist(), "hw": list(src.hw)}


def run_scene(src, out_root: Path, log) -> list[dict]:
    t0 = time.time()
    rows = []
    scene_dir = out_root / "episodes" / src.name / src.key.replace("/", "_")
    if scene_dir.exists():
        shutil.rmtree(scene_dir)
    qc = depth_check(src)
    rec = {"source": src.name, "scene": src.key, "group": src.group, "depth_check": qc}
    if src.name == "dl3dv" and not qc["pass"]:
        rec.update(episodes=0, seconds=round(time.time() - t0, 1))
        log.write(json.dumps(rec) + "\n")
        print(f"  {src.key[:20]} depth check failed: err {qc['err']:.1f}, visible {qc['visible']:.2f}", flush=True)
        return rows
    for n, ep in enumerate(orbit_episodes(src)):
        ep_dir = scene_dir / f"orbit{n}"
        meta = {**common_meta(src, f"{src.name}/{src.key}/orbit{n}"), **write_orbit(src, ep, ep_dir), "depth_check": qc}
        (ep_dir / "meta.json").write_text(json.dumps(meta, indent=1))
        rows.append(meta)
    if src.name == "scannetpp" and SPP.pano_ids(src.key):
        from scipy.spatial import cKDTree
        tree = cKDTree(src.sc.mesh()[0].cpu().numpy()[::3])
        for ep_dir, m in rotation_episodes(src, scene_dir, tree):
            meta = {**common_meta(src, f"{src.name}/{src.key}/{ep_dir.name}"), **m, "depth_check": qc}
            (ep_dir / "meta.json").write_text(json.dumps(meta, indent=1))
            rows.append(meta)
    rec.update(episodes=len(rows), seconds=round(time.time() - t0, 1), person_screen=getattr(src, "screened", {}))
    log.write(json.dumps(rec) + "\n")
    print(f"  {src.key[:20]} {len(rows)} episodes, depth check err {qc['err']:.1f}, people screened "
          f"{getattr(src, 'screened', {})}, {rec['seconds']} s", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--resume", action="store_true", help="reuse scenes already built (recorded in scenes.jsonl)")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    global SCREEN
    SCREEN = PersonScreen()
    types = json.loads((SPP.ROOT.parent / "metadata" / "scene_types.json").read_text())
    from select_scenes import SCANNETPP_GROUPS
    sc_ids = (SEL / ("scannetpp_pilot.txt" if a.pilot else "scannetpp_reference.txt")).read_text().split()
    cands = list(csv.DictReader(open(SEL / "dl3dv_candidates.csv")))
    pilot_keys = set((SEL / "dl3dv_pilot.txt").read_text().split())
    pilot_groups = {c["group"] for c in cands if c["key"] in pilot_keys}
    done = {}
    if a.resume and (a.out / "scenes.jsonl").exists():
        for line in open(a.out / "scenes.jsonl"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            done[(r["source"], r["scene"])] = r
    # line-buffered, so a crash keeps every finished scene's records for --resume
    with open(a.out / "episodes.jsonl", "w", buffering=1) as idx, open(a.out / "scenes.jsonl", "w", buffering=1) as log:
        def reuse(source, key):
            """Re-emit a finished scene's records; returns its episode count, or None if not done."""
            r = done.get((source, key))
            if r is None:
                return None
            log.write(json.dumps(r) + "\n")
            for mf in sorted((a.out / "episodes" / source / key.replace("/", "_")).glob("*/meta.json")):
                m = json.loads(mf.read_text())
                idx.write(json.dumps({k: m[k] for k in ("id", "source", "scene", "group", "kind", "azimuth_span_deg")}
                                     | {"n_targets": len(m["targets"]), "overlaps": [t["overlap"] for t in m["targets"]],
                                        "azimuths": [t["azimuth_deg"] for t in m["targets"]]}) + "\n")
            return r.get("episodes", 0)

        print("ScanNet++", flush=True)
        for sid in sc_ids:
            if reuse("scannetpp", sid) is not None:
                continue
            if not SPP.available(sid):
                log.write(json.dumps({"source": "scannetpp", "scene": sid, "skipped": "no mesh"}) + "\n")
                continue
            for m in run_scene(ScanNetPP(sid, SCANNETPP_GROUPS.get(types.get(sid, "").strip(), "other")), a.out, log):
                idx.write(json.dumps({k: m[k] for k in ("id", "source", "scene", "group", "kind", "azimuth_span_deg")}
                                     | {"n_targets": len(m["targets"]), "overlaps": [t["overlap"] for t in m["targets"]],
                                        "azimuths": [t["azimuth_deg"] for t in m["targets"]]}) + "\n")
        print("DL3DV", flush=True)
        by_group = {}
        for c in sorted(cands, key=lambda c: (c["group"], int(c["rank"]))):
            by_group.setdefault(c["group"], []).append(c)
        for g, rows in by_group.items():
            if a.pilot and g not in pilot_groups:
                continue
            quota = 1 if a.pilot else int(rows[0]["quota"])
            kept = 0
            for c in rows:
                if kept >= quota:
                    break
                n_done = reuse("dl3dv", c["key"])
                if n_done is not None:
                    kept += bool(n_done)
                    continue
                ms = run_scene(DL3DV(c["key"], dict(c)), a.out, log)
                for m in ms:
                    idx.write(json.dumps({k: m[k] for k in ("id", "source", "scene", "group", "kind", "azimuth_span_deg")}
                                         | {"n_targets": len(m["targets"]), "overlaps": [t["overlap"] for t in m["targets"]],
                                            "azimuths": [t["azimuth_deg"] for t in m["targets"]]}) + "\n")
                kept += bool(ms)
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
