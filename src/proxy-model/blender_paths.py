"""Inside Blender: plan camera paths through one dream-ssl corpus scene and render them.

Run by render_corpus.py, not by hand:
    blender -b scene__local-assets.blend --python blender_paths.py -- --out DIR --seed N [--samples S]

The paths mirror what the proxy is scored on (phase 1's reference clips):
- **Rotations:** the camera turns in place through 360 degrees at eye height, from near the
  corpus's own centre views. Like ScanNet++'s panorama sweeps.
- **Walks:** a slow, smooth walk between free points in the room, looking around as it goes. Like
  DL3DV's walkthroughs.

Free space comes from ray casts against the evaluated scene, so furniture counts. Each path has its
own horizontal field of view. Every frame's camera is written in OpenCV convention (x right, y down,
z forward), with the median depth of a coarse ray grid, which normalises translation as phase 1 did.
The scene's own look is kept: sun and sky, AgX, and the corpus's per-scene exposure.

Out: DIR/frames/NNNNN.jpg (all paths, back to back), DIR/cameras.json, DIR/done.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

W, H = 720, 480                         # the proxy's size, 3:2
ROT_DEG_PER_FRAME = 2.0                 # rotations: 180 frames for 360 degrees
WALK_FRAMES = 120
WALK_SPEED = 0.03                       # metres per frame
MAX_TURN = 2.2                          # degrees per frame, below phase 1's 2.5 limit
EYE = (1.3, 1.7)                        # camera height range, metres
HFOV = (60.0, 90.0)                     # per path, degrees
CLEAR = 0.35                            # minimum distance from any surface, metres
DIRS = [Vector(d).normalized() for d in
        [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) != (0, 0, 0)]]
CV = Matrix(((1, 0, 0, 0), (0, -1, 0, 0), (0, 0, -1, 0), (0, 0, 0, 1)))  # Blender camera -> OpenCV


def args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--rotations", type=int, default=2)
    ap.add_argument("--walks", type=int, default=1)
    ap.add_argument("--plan-only", action="store_true")
    ap.add_argument("--test-frames", type=int, default=0, help="render only every frame up to this many (timing)")
    return ap.parse_args(argv)


class Space:
    """Ray casts against the evaluated scene (instanced furniture included)."""

    def __init__(self, scene):
        self.scene = scene
        self.dg = bpy.context.evaluated_depsgraph_get()
        room = scene.objects.get("room")
        pts = [room.matrix_world @ Vector(c) for c in room.bound_box] if room else [Vector((-5, -5, 0)), Vector((5, 5, 3))]
        self.lo = Vector([min(p[i] for p in pts) for i in range(3)])
        self.hi = Vector([max(p[i] for p in pts) for i in range(3)])

    def cast(self, o, d, dist=50.0):
        hit, loc, *_ = self.scene.ray_cast(self.dg, o, d, distance=dist)
        return (loc - o).length if hit else None

    def free(self, p, clear=CLEAR) -> bool:
        """Inside the room (enclosed in most directions, floor below) and clear of every surface."""
        hits = [self.cast(p, d) for d in DIRS]
        if sum(h is not None for h in hits) < len(DIRS) - 4:        # windows and doors let some rays out
            return False
        if min(h for h in hits if h is not None) < clear:
            return False
        down = self.cast(p, Vector((0, 0, -1)))
        return down is not None and down > 0.8

    def segment_free(self, a, b, clear=CLEAR) -> bool:
        d = b - a
        if d.length < 1e-6:
            return True
        hit = self.cast(a, d.normalized(), d.length + clear)
        if hit is not None:
            return False
        n = max(2, int(d.length / 0.25))
        return all(self.free(a.lerp(b, i / n), clear) for i in range(n + 1))

    def random_point(self, rng, z):
        return Vector((rng.uniform(self.lo.x, self.hi.x), rng.uniform(self.lo.y, self.hi.y), z))


def look(pos: Vector, yaw: float, pitch: float) -> Matrix:
    """Camera-to-world (Blender camera axes) at pos, looking along yaw (from +x, about +z) and pitch."""
    fwd = Vector((math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)))
    right = fwd.cross(Vector((0, 0, 1))).normalized()
    up = right.cross(fwd)
    R = Matrix((right, up, -fwd)).transposed()
    M = R.to_4x4()
    M.translation = pos
    return M


def rotation_path(space: Space, rng, start: Vector):
    """360 degrees in place near `start`, at a random height, pitch and direction."""
    for _ in range(200):
        p = start + Vector((rng.uniform(-0.4, 0.4), rng.uniform(-0.4, 0.4), 0))
        p.z = rng.uniform(*EYE)
        if space.free(p):
            break
    else:
        return None
    n = int(round(360 / ROT_DEG_PER_FRAME))
    yaw0, sign, pitch = rng.uniform(0, 2 * math.pi), rng.choice((-1, 1)), math.radians(rng.uniform(-12, 2))
    return [look(p, yaw0 + sign * math.radians(ROT_DEG_PER_FRAME) * i, pitch) for i in range(n)]


def catmull(pts, t):
    i = min(int(t), len(pts) - 2)
    u = t - i
    p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(pts) - 1)]
    return 0.5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)


def walk_path(space: Space, rng):
    """A smooth walk through free waypoints at WALK_SPEED, looking around the direction of travel
    with yaw changes capped at MAX_TURN per frame."""
    z = rng.uniform(*EYE)
    for _ in range(60):
        pts = []
        tries = 0
        while len(pts) < 5 and tries < 400:
            tries += 1
            q = space.random_point(rng, z)
            if not space.free(q, 0.5):
                continue
            if pts and ((q - pts[-1]).length < 1.0 or not space.segment_free(pts[-1], q, 0.4)):
                continue
            pts.append(q)
        if len(pts) < 3:
            continue
        dense = [catmull(pts, t) for t in [i * (len(pts) - 1) / 2000 for i in range(2001)]]
        poses, acc, cur = [dense[0]], 0.0, dense[0]
        for q in dense[1:]:
            acc += (q - cur).length
            cur = q
            if acc >= WALK_SPEED:
                poses.append(q.copy())
                acc = 0.0
        poses = poses[:WALK_FRAMES]
        if len(poses) < 60 or not all(space.free(p, 0.3) for p in poses[::4]):
            continue
        heading = [math.atan2(*(reversed((poses[min(i + 5, len(poses) - 1)] - poses[max(i - 5, 0)]).xy[:])))
                   for i in range(len(poses))]
        amp, per, ph = math.radians(rng.uniform(20, 45)), rng.uniform(60, 140), rng.uniform(0, 2 * math.pi)
        want = [h + amp * math.sin(2 * math.pi * i / per + ph) for i, h in enumerate(heading)]
        yaw = [want[0]]
        cap = math.radians(MAX_TURN)
        for w_ in want[1:]:
            d = (w_ - yaw[-1] + math.pi) % (2 * math.pi) - math.pi
            yaw.append(yaw[-1] + max(-cap, min(cap, d)))
        p0, pa = math.radians(rng.uniform(-10, 0)), math.radians(rng.uniform(0, 5))
        return [look(p, y, p0 + pa * math.sin(2 * math.pi * i / 90)) for i, (p, y) in enumerate(zip(poses, yaw))]
    return None


def median_depth(space: Space, M: Matrix, hfov: float) -> float:
    """Median distance along the optical axis over a 12 x 18 ray grid."""
    tx = math.tan(math.radians(hfov) / 2)
    ty = tx * H / W
    R = M.to_3x3()
    o = M.translation
    zs = []
    for j in range(12):
        for i in range(18):
            d_cam = Vector(((2 * (i + 0.5) / 18 - 1) * tx, -(2 * (j + 0.5) / 12 - 1) * ty, -1.0))
            hit = space.cast(o, (R @ d_cam).normalized())
            if hit is not None:
                zs.append(hit / d_cam.length)
    zs.sort()
    return zs[len(zs) // 2] if zs else 1.0


def setup_render(scene, samples: int):
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            devs = [d for d in prefs.devices if d.type == kind]
            if devs:
                for d in prefs.devices:
                    d.use = d.type == kind
                break
        except TypeError:
            continue
    scene.render.engine = "CYCLES"
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True
    scene.cycles.use_adaptive_sampling = True
    scene.render.use_persistent_data = True
    scene.render.use_motion_blur = False
    scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = W, H, 100
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.quality = 92


def main():
    a = args()
    rng = random.Random(a.seed)
    scene = bpy.context.scene
    space = Space(scene)
    starts = [o.matrix_world.translation.copy() for o in scene.objects if o.type == "CAMERA" and o.name.startswith("center")]
    if not starts:
        starts = [(space.lo + space.hi) / 2]
    paths = []
    for r in range(a.rotations):
        ms = rotation_path(space, rng, starts[r % len(starts)])
        if ms:
            paths.append(("rotation", ms))
    for _ in range(a.walks):
        ms = walk_path(space, rng)
        if ms:
            paths.append(("walk", ms))

    cam_data = bpy.data.cameras.new("proxy_cam")
    cam_data.sensor_fit, cam_data.sensor_width = "HORIZONTAL", 36.0
    cam = bpy.data.objects.new("proxy_cam", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    record, frame = [], 1
    for kind, ms in paths:
        hfov = rng.uniform(*HFOV)
        lens = 18.0 / math.tan(math.radians(hfov) / 2)
        f = (W / 2) / math.tan(math.radians(hfov) / 2)
        start = frame
        for M in ms:
            cam.matrix_world = M
            cam.keyframe_insert("location", frame=frame)
            cam.keyframe_insert("rotation_euler", frame=frame)
            cam_data.lens = lens
            cam_data.keyframe_insert("lens", frame=frame)
            frame += 1
        record.append({"kind": kind, "first": start, "count": len(ms), "hfov": round(hfov, 3),
                       "K": [[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]],
                       "c2w": [[list(r) for r in (M @ CV)] for M in ms],
                       "median_depth": [round(median_depth(space, M, hfov), 4) for M in ms]})
    # frames are rendered only at whole frames, exactly on the keyframes, so interpolation never applies
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cameras.json").write_text(json.dumps({"size": [H, W], "paths": record,
                                                     "exposure": scene.view_settings.exposure}))
    if a.plan_only:
        return
    setup_render(scene, a.samples)
    scene.frame_start, scene.frame_end = 1, (min(a.test_frames, frame - 1) if a.test_frames else frame - 1)
    scene.render.filepath = str(a.out / "frames" / "#####")
    t0 = time.time()
    bpy.ops.render.render(animation=True)
    (a.out / "done.json").write_text(json.dumps({"frames": frame - 1, "seconds": round(time.time() - t0, 1),
                                                 "samples": a.samples}))


main()
